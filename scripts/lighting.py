#!/usr/bin/env python3
"""Day vs dusk vs night: detection, coverage and speed error by distance, per lighting condition.

Only TUMTraf-V2X has low-light footage. Its south2 train split holds 10 recordings: 0-6 on 2023-07-06 at
08:42-09:05 (day) and 7-9 on 2023-10-23 at 18:17-18:32, after sunset. The condition of each recording
comes from the sun's elevation at the site (NOAA approximation) and the image brightness:
  day    sun > 6 deg
  dusk   sun 0 to -6 deg (civil twilight) and mean image brightness > 30/255: sky still light, headlights on
  night  darker than that: here recording 9 (sun about -4 deg, but the camera image is already dark,
         brightness 17/255, with long exposure and motion blur), which is the darkest footage available
The I24-3D scenes are all daytime (15:58, 09:00 snow, 08:26 local), so I24 only contributes the
day-time reference (sun elevation and brightness are tabulated for completeness).

Detection uses the saved detections and the same matching as evaluate.py (IoU 0.3 main for TUMTraf, 0.5
alongside); speed uses the saved tracks (moving vehicles >= 10 km/h). Recall confidence intervals come
from a bootstrap over vehicles (labels of one vehicle are strongly correlated). Because the conditions
have different distance mixes, recall is also standardised to the night distance mix
(sum_b recall_day[b] * n_night[b] / n_night), over 0-100 m and over 0-80 m (beyond 80 m the dusk and
night recordings have only 3-6 vehicles, at other image positions than by day).

The val split (100 frames held out from the same 10 recordings, 0.1 s from a train frame; not
independent) is evaluated as a consistency check if its detections exist (tumtraf_val.sbatch).

Usage: python scripts/lighting.py
Writes outputs/results/yolo11l/report/lighting_*.csv and report/figures/fig9_day_night_tumtraf.png.
"""
import os, sys, datetime, zoneinfo
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import datasets as DS
from evaluate import eval_detection, match_tracks, binlabel, bin_names, MOVING_KMH

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = "yolo11l"
OUT = os.path.join(PROJ, "outputs/results", MODEL, "report")
FIG = os.path.join(PROJ, "report/figures")
CONFIGS = [("full640agn", "Full image @640"), ("cm640o25i640f640r60", "Crop-and-merge"),
           ("full1280agn", "Full image @1280"), ("full1920agn", "Full image @1920")]
CONDS = ["day", "dusk", "night"]
SITE = {"tumtraf": (48.241, 11.648, "Europe/Berlin"), "i24": (36.05, -86.62, "America/Chicago")}
EDGES = list(range(0, 101, 20))   # TUMTraf conclusions stop at 100 m (gantry beyond, Section 5.6)
rng = np.random.default_rng(0)


def sun_elevation(t, lat, lon):
    """Solar elevation (deg) at unix time t, NOAA low-precision formula (error < 0.5 deg)."""
    d = datetime.datetime.fromtimestamp(t, datetime.timezone.utc)
    doy = d.timetuple().tm_yday; hr = d.hour + d.minute / 60 + d.second / 3600
    g = 2 * np.pi / 365 * (doy - 1 + (hr - 12) / 24)
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g)
            - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    ha = np.radians((hr * 60 + eqt + 4 * lon) / 4 - 180)
    la = np.radians(lat)
    return np.degrees(np.arcsin(np.sin(la) * np.sin(decl) + np.cos(la) * np.cos(decl) * np.cos(ha)))


def condition(sun, bright):
    if sun > 6:
        return "day"
    return "dusk" if bright > 30 else "night"


def brightness(ds, frames, mask):
    import cv2
    out = {}
    for f, im in ds.frames(max(frames)):
        if f in frames:
            g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            out[f] = float(g[mask > 0].mean())
    return out


def tumtraf_conditions(ds, gt):
    lat, lon, tz = SITE["tumtraf"]
    mask = ds.mask_full()
    fr = gt.groupby("frame").agg(seq=("seq", "first"), t=("t", "first"))
    br = brightness(ds, set(fr.index), mask)
    fr["bright"] = pd.Series(br)
    rows = []
    for s, g in fr.groupby("seq"):
        t0 = g.t.min()
        sun = sun_elevation(t0, lat, lon)
        rows.append(dict(seq=s, start=datetime.datetime.fromtimestamp(t0, zoneinfo.ZoneInfo(tz)).strftime("%Y-%m-%d %H:%M"),
                         sun_deg=round(sun, 1), bright=round(g.bright.mean(), 1), frames=len(g),
                         condition=condition(sun, g.bright.mean())))
    return pd.DataFrame(rows), fr


def boot_recall(G, n=1000):
    """95% CI of recall, resampling vehicles."""
    by = G.groupby("id").tp.agg(["sum", "size"]).values
    if len(by) < 2:
        return np.nan, np.nan
    idx = rng.integers(0, len(by), (n, len(by)))
    r = by[idx, 0].sum(1) / by[idx, 1].sum(1)
    return np.percentile(r, 2.5), np.percentile(r, 97.5)


def eval_split(ds, gt, cond_of_frame, iou, speed=True, oracle=True):
    mask = ds.mask_full()
    gt = gt.copy()
    gt["cond"] = gt.frame.map(cond_of_frame)
    gt["bin"] = binlabel(gt.dist_m, EDGES)
    summ, bins = [], []
    cfgs = CONFIGS + ([("gt", "Oracle (label boxes)")] if speed and oracle else [])
    for cfg, name in cfgs:
        if cfg == "gt":
            tp = os.path.join(PROJ, "outputs/tracks/oracle", "%s_gt.csv.gz" % ds.key)
            g = gt.copy(); g["tp"] = True; det_state = np.zeros(0); dfr = np.zeros(0); conf = np.zeros(0)
        else:
            p = os.path.join(PROJ, "outputs/dets", MODEL, "%s_%s.npz" % (ds.key, cfg))
            if not os.path.exists(p):
                continue
            dets = np.load(p)["dets"]
            g = gt.copy()
            g["tp"], g["iou"], det_state, _ = eval_detection(g, dets, 0.25, iou, mask, ds)
            keep = dets[:, 5] >= 0.25
            dfr = dets[keep, 0].astype(int); conf = dets[keep, 5]
            tp = os.path.join(PROJ, "outputs/tracks", MODEL, "%s_%s.csv.gz" % (ds.key, cfg))
        if speed:
            tr = pd.read_csv(tp)
            mi = match_tracks(g, tr, iou)
            g["v_est"] = np.where(mi >= 0, tr.v_kmh.values[mi.clip(0)], np.nan)
        G = g[g.in_mask & (g.bin != "out")]
        dcond = pd.Series(dfr).map(cond_of_frame).values
        for c in CONDS:
            Gc = G[G.cond == c]
            if not len(Gc):
                continue
            st = det_state[dcond == c] if len(det_state) else np.zeros(0)
            st = st[st >= 0]
            lo, hi = boot_recall(Gc) if cfg != "gt" else (np.nan, np.nan)
            r = dict(config=cfg, setup=name, cond=c, iou=iou, n_gt=len(Gc), n_veh=Gc.id.nunique(),
                     n_frames=Gc.frame.nunique(), recall=Gc.tp.mean(), recall_lo=lo, recall_hi=hi,
                     recall_vis=Gc.tp[Gc.occ < 0.5].mean(),
                     precision=(st == 1).mean() if len(st) else np.nan, n_fp=int((st == 0).sum()),
                     fp_per_frame=(st == 0).sum() / Gc.frame.nunique() if len(st) else np.nan,
                     tp_conf_median=np.nan)
            if cfg != "gt":
                # median confidence of true-positive detections in this condition
                tpc = conf[(dcond == c) & (det_state == 1)] if len(det_state) else []
                r["tp_conf_median"] = float(np.median(tpc)) if len(tpc) else np.nan
            if speed:
                E = Gc[Gc.v_ref_kmh.notna()]
                M = E[E.v_ref_kmh >= MOVING_KMH]
                err = (M.v_est - M.v_ref_kmh).abs()
                r.update(coverage=E.v_est.notna().mean(), coverage_moving=M.v_est.notna().mean(),
                         n_moving=len(M), mae_moving=err.mean(), rel_err_moving=(err / M.v_ref_kmh).mean(),
                         n_moving_covered=int(err.notna().sum()))
            summ.append(r)
            b = Gc.groupby("bin").agg(n=("tp", "size"), recall=("tp", "mean"))
            if speed:
                Mb = Gc[Gc.v_ref_kmh >= MOVING_KMH]
                b = b.join(Mb.groupby("bin").apply(lambda x: pd.Series(dict(
                    n_moving=len(x), coverage_moving=x.v_est.notna().mean(),
                    mae_moving=(x.v_est - x.v_ref_kmh).abs().mean())), include_groups=False))
            b = b.reindex([n for n in bin_names(EDGES) if n in b.index]).reset_index()
            b.insert(0, "cond", c); b.insert(0, "setup", name); b.insert(0, "config", cfg); b.insert(3, "iou", iou)
            bins.append(b)
    return pd.DataFrame(summ), pd.concat(bins, ignore_index=True), gt


def standardised(bins, summ):
    """Day and dusk recall re-weighted to the night distance mix (removes the distance-mix confound)."""
    rows = []
    for (cfg, iou), b in bins[bins.config != "gt"].groupby(["config", "iou"]):
        w = b[b.cond == "night"].set_index("bin").n
        for c in b.cond.unique():
            rc = b[b.cond == c].set_index("bin").recall.reindex(w.index)
            ok = rc.notna()
            k = ok & w.index.isin(["0-20", "20-40", "40-60", "60-80"])   # beyond 80 m too few low-light vehicles
            rows.append(dict(config=cfg, iou=iou, cond=c,
                             recall_night_mix=float((rc[ok] * w[ok]).sum() / w[ok].sum()),
                             recall_night_mix_0_80=float((rc[k] * w[k]).sum() / w[k].sum())))
    return pd.DataFrame(rows)


def i24_reference():
    import cv2
    lat, lon, tz = SITE["i24"]
    rows = []
    for s in (1, 2, 3):
        ds = DS.I24(s)
        t = ds.timestamps()[0]
        mask = cv2.resize(ds.mask_full(), (ds.W, ds.H)) if ds.mask_full().shape[0] != ds.H else ds.mask_full()
        br = [float(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)[mask > 0].mean()) for f, im in ds.frames(900) if f % 300 == 0]
        rows.append(dict(scene=s, start=datetime.datetime.fromtimestamp(t, zoneinfo.ZoneInfo(tz)).strftime("%Y-%m-%d %H:%M"),
                         sun_deg=round(sun_elevation(t, lat, lon), 1), bright=round(np.mean(br), 1),
                         condition=condition(sun_elevation(t, lat, lon), np.mean(br))))
    return pd.DataFrame(rows)


def plot(bins, summ, ms, path):
    """(a) recall vs distance, (b) moving vs stopped recall, (c) label time-shift sweep, (d) speed error;
    full image @1280, IoU 0.3."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    NC = "night, labels +%gs" % NIGHT_SHIFT
    col = {"day": "#d18f00", "dusk": "#6a5acd", "night": "#1b2a49", NC: "#2a9d8f"}
    mids = {n: (a + b) / 2 for n, a, b in zip(bin_names(EDGES), EDGES[:-1], EDGES[1:])}
    cfg = "full1280agn"
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.4))
    B = bins[(bins.iou == 0.3)]
    for c in CONDS + [NC]:
        ls = ":" if c == NC else "-"
        b = B[(B.config == cfg) & (B.cond == c) & (B.n >= 50)]
        ax[0].plot(b.bin.map(mids), b.recall, ls, color=col[c], marker="o", ms=4, label=c)
        b = B[(B.config == cfg) & (B.cond == c) & (B.n_moving >= 30)]
        ax[3].plot(b.bin.map(mids), b.mae_moving, ls, color=col[c], marker="o", ms=4, label=c)
        o = B[(B.config == "gt") & (B.cond == c) & (B.n_moving >= 30)]
        if len(o):
            ax[3].plot(o.bin.map(mids), o.mae_moving, "--", color=col[c], marker="s", ms=3, alpha=.6, label=c + ", oracle")
    ax[0].set(xlabel="distance from camera (m)", ylabel="recall (IoU ≥ 0.3)", title="(a) Recall by distance (bins ≥ 50 labels)", ylim=(0, 1.02))
    ax[3].set(xlabel="distance from camera (m)", ylabel="MAE, moving vehicles (km/h)", title="(d) Speed error (bins ≥ 30 moving obs.)")
    M = ms[(ms.config == cfg) & (ms.iou == 0.3) & (ms.seq == "all")]
    x = np.arange(2); w = 0.2
    for k, c in enumerate(CONDS + [NC]):
        sh = NIGHT_SHIFT if c == NC else 0.0
        cc = "night" if c == NC else c
        r = M[(M.cond == cc) & (M.shift_s == sh)].set_index("motion").reindex(["stopped", "moving"])
        ax[1].bar(x + (k - 1.5) * w, r.recall, w, color=col[c], label=c, hatch="//" if c == NC else None)
    ax[1].set_xticks(x, ["stopped (< 10 km/h)", "moving (≥ 10 km/h)"])
    ax[1].set(ylabel="recall 0–100 m (IoU ≥ 0.3)", title="(b) Stopped vs moving vehicles", ylim=(0, 1))
    for c in CONDS:
        r = M[(M.cond == c) & (M.motion == "moving")].sort_values("shift_s")
        ax[2].plot(r.shift_s, r.recall, "-", color=col[c], marker="o", ms=4, label=c)
    ax[2].axvline(0, color="grey", lw=.8)
    ax[2].set(xlabel="labels moved in time (s)", ylabel="recall of moving vehicles (IoU ≥ 0.3)",
              title="(c) Label/image time-offset sweep", ylim=(0, 1))
    for a in ax:
        a.grid(alpha=.3); a.legend(fontsize=7.5)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


SHIFTS = (-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8)
NIGHT_SHIFT = 0.5   # recording 9's labels lag its images by about 0.5 s (motion_and_shift)


def motion_and_shift(ds, gt, cof):
    """Recall of moving (>= 10 km/h) vs stopped vehicles per condition, and how it changes when the labels
    are moved in time (GT rebuilt with build_gt_tumtraf.py --time-shift S --out-suffix _tsS; the
    labelled-region flags of the unshifted GT are kept so every shift scores the same labels)."""
    mask = ds.mask_full()
    rows = []
    for sh in SHIFTS:
        p = ds.gt_path if sh == 0 else ds.gt_path.replace("_gt.csv.gz", "_gt_ts%s.csv.gz" % ("%g" % sh))
        if not os.path.exists(p):
            print("missing", p); continue
        g0 = pd.read_csv(p)
        assert len(g0) == len(gt) and g0.uuid.equals(gt.uuid) and g0.frame.equals(gt.frame)
        g0["in_mask"] = gt.in_mask.values
        g0["cond"] = g0.frame.map(cof)
        g0["moving"] = np.where(gt.v_ref_kmh.values >= MOVING_KMH, "moving",
                                np.where(gt.v_ref_kmh.notna().values, "stopped", "unknown"))
        for cfg, name in CONFIGS:
            dets = np.load(os.path.join(PROJ, "outputs/dets", MODEL, "%s_%s.npz" % (ds.key, cfg)))["dets"]
            for iou in (0.3, 0.5):
                tp, iouv, _, _ = eval_detection(g0, dets, 0.25, iou, mask, ds)
                G = g0.assign(tp=tp, iouv=iouv)
                G = G[G.in_mask & (G.dist_m < 100)]
                for (c, m), x in G.groupby(["cond", "moving"]):
                    rows.append(dict(shift_s=sh, config=cfg, setup=name, iou=iou, cond=c, seq="all", motion=m, n=len(x),
                                     n_veh=x.id.nunique(), recall=x.tp.mean(), iou_median_tp=np.nanmedian(x.iouv)))
                for (c, q, m), x in G.groupby(["cond", "seq", "moving"]):   # per recording
                    rows.append(dict(shift_s=sh, config=cfg, setup=name, iou=iou, cond=c, seq=str(q), motion=m, n=len(x),
                                     n_veh=x.id.nunique(), recall=x.tp.mean(), iou_median_tp=np.nanmedian(x.iouv)))
    return pd.DataFrame(rows)


def night_corrected(ds, gt, cof, shift=NIGHT_SHIFT):
    """Night recording(s) re-scored with labels moved by `shift` s (the sync fix found by the sweep).
    Only the 2D boxes change; reference speeds and distances are kept. No oracle (its tracks are built
    from the unshifted boxes)."""
    p = ds.gt_path.replace("_gt.csv.gz", "_gt_ts%g.csv.gz" % shift)
    gs = pd.read_csv(p)
    assert len(gs) == len(gt) and gs.uuid.equals(gt.uuid)
    g = gt.copy()
    night = (g.frame.map(cof) == "night").values
    for k in ("x1", "y1", "x2", "y2", "bx", "by"):
        g.loc[night, k] = gs.loc[night, k].values
    S, B = [], []
    for iou in (0.3, 0.5):
        s_, b_, _ = eval_split(ds, g, cof, iou, oracle=False)
        S.append(s_[s_.cond == "night"]); B.append(b_[b_.cond == "night"])
    S = pd.concat(S); B = pd.concat(B)
    lab = "night, labels +%gs" % shift
    S["cond"] = lab; B["cond"] = lab
    return S, B


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="main,motion,val,i24", help="comma list of: main, motion, val, i24")
    parts = ap.parse_args().parts.split(",")
    os.makedirs(OUT, exist_ok=True)
    ds = DS.TumTraf("train", "south2")
    gt = pd.read_csv(ds.gt_path)
    seqs, fr = tumtraf_conditions(ds, gt)
    cof = fr.seq.map(seqs.set_index("seq").condition)
    print(seqs.to_string(index=False))
    seqs.to_csv(os.path.join(OUT, "lighting_tumtraf_sequences.csv"), index=False)
    S, B = [], []
    for iou in ((0.3, 0.5) if "main" in parts else ()):
        s, b, _ = eval_split(ds, gt, cof, iou)
        S.append(s); B.append(b)
    pd.set_option("display.width", 250)
    if "main" in parts:
        S = pd.concat(S); B = pd.concat(B)
        Sn, Bn = night_corrected(ds, gt, cof)
        S = pd.concat([S, Sn], ignore_index=True); B = pd.concat([B, Bn], ignore_index=True)
        std = standardised(B, S)
        S = S.merge(std, on=["config", "iou", "cond"], how="left")
        S.to_csv(os.path.join(OUT, "lighting_tumtraf_summary.csv"), index=False, float_format="%.4f")
        B.to_csv(os.path.join(OUT, "lighting_tumtraf_bins.csv"), index=False, float_format="%.4f")
        print(S.round(3).to_string(index=False))
        print(B[B.iou == 0.3].round(3).to_string(index=False))
    if "motion" in parts:
        ms = motion_and_shift(ds, gt, cof)
        ms.to_csv(os.path.join(OUT, "lighting_tumtraf_motion_shift.csv"), index=False, float_format="%.4f")
        print(ms[(ms.shift_s == 0) & (ms.iou == 0.3) & (ms.seq == "all")].round(3).to_string(index=False))
    if "main" in parts or "plot" in parts:
        S = pd.read_csv(os.path.join(OUT, "lighting_tumtraf_summary.csv"))
        B = pd.read_csv(os.path.join(OUT, "lighting_tumtraf_bins.csv"))
        ms = pd.read_csv(os.path.join(OUT, "lighting_tumtraf_motion_shift.csv"), dtype={"seq": str})
        plot(B, S, ms, os.path.join(FIG, "fig9_day_night_tumtraf.png"))

    # consistency check on the val frames (detection only)
    if "val" in parts and os.path.exists(os.path.join(PROJ, "outputs/dets", MODEL, "tumtraf_val_south2_full640agn.npz")):
        dv = DS.TumTraf("val", "south2")
        gv = pd.read_csv(dv.gt_path)
        lat, lon, _ = SITE["tumtraf"]
        fv = gv.groupby("frame").t.first()
        bv = brightness(dv, set(fv.index), dv.mask_full())
        cv = pd.Series({f: condition(sun_elevation(t, lat, lon), bv[f]) for f, t in fv.items()})
        sv, bvn, _ = eval_split(dv, gv, cv, 0.3, speed=False)
        sv.to_csv(os.path.join(OUT, "lighting_tumtraf_val_summary.csv"), index=False, float_format="%.4f")
        bvn.to_csv(os.path.join(OUT, "lighting_tumtraf_val_bins.csv"), index=False, float_format="%.4f")
        print("val:"); print(sv.round(3).to_string(index=False))

    if "i24" not in parts:
        return
    ref = i24_reference()
    ref.to_csv(os.path.join(OUT, "lighting_i24_scenes.csv"), index=False)
    print(ref.to_string(index=False))


if __name__ == "__main__":
    main()
