#!/usr/bin/env python3
"""Extra tables and figures for the report. Output goes to outputs/results/<model>/report/.

  iou_sensitivity.csv / .png      recall at IoU thresholds 0.3 to 0.7, for every dataset and setup
  speed_common.csv                speed error on the observations that EVERY setup tracked, so the comparison is
  fair
                                  (MAE, bias, 90th percentile, relative error)
  speed_common_bins.csv / .png    the same by distance bin, with the oracle for reference
  speed_scale.csv                 one speed scale factor per setup, fitted on scene 1 (tuning) and applied to the
                                  other datasets; error before and after
  nms_effect.csv                  ID switches, precision and recall with per-class NMS and with class-agnostic NMS
  runtime_h100.csv / tradeoff_h100.png   runtime when every setup runs on the same GPU type (H100)

Main setups: the full-image runs with class-agnostic NMS (<config>agn) and the chosen crop-and-merge setup.
Main IoU threshold: 0.5 on I24. On TUMTraf it is 0.3, because its boxes come from loose lidar boxes; 0.5 is also
shown.
Usage: python scripts/analysis.py [--model yolo11l]
"""
import argparse, glob, json, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from summarize import SLOTS, MARKERS, INK, INK2, GRID, SURF, label, slot, style
from evaluate import bin_names

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Datasets in plot order: tuning scene, test scene, snow scene, intersection.
KEYS = ["scene1_p1c1", "scene3_p1c1", "scene2_p1c1", "tumtraf_train_south2"]
NAMES = {"scene1_p1c1": "I24 scene 1 (tuning)", "scene3_p1c1": "I24 scene 3 (test)",
         "scene2_p1c1": "I24 scene 2 (snow)", "tumtraf_train_south2": "TUMTraf (short range)"}
CM = {"tumtraf_train_south2": "cm640o25i640f640r60"}
CM_I24 = "cm960o25i640f640r120"
IOUS = [0.3, 0.4, 0.5, 0.6, 0.7]
MAIN_IOU = {"tumtraf_train_south2": 0.3}
FAR = {"tumtraf_train_south2": ["60-80", "80-100", "100-120"]}
# Bins used for far-range recall.
FAR_I24 = ["180-200", "200-220", "220-240", "240-260"]
EDGES = {"tumtraf_train_south2": list(range(0, 141, 20))}
EDGES_I24 = list(range(80, 261, 20))          # main I24 range; 60-80 m is left out


def setups(key):
    """Return the four main setups of a dataset. The crop-and-merge setup differs between datasets."""
    return ["full640agn", CM.get(key, CM_I24), "full1280agn", "full1920agn"]


def evname(key, cfg, iou, conf=25, tag=""):
    """Return the file name (without extension) of one evaluation result."""
    return "%s_%s%s%s_c%02d" % (key, cfg, tag, "" if iou == 0.5 else "_iou%02d" % round(iou * 100), conf)


def load_json(model, key, cfg, iou):
    """Load one evaluation result, or return None if it does not exist."""
    p = os.path.join(PROJ, "outputs/eval", model, evname(key, cfg, iou) + ".json")
    return json.load(open(p)) if os.path.exists(p) else None


def load_obs(model, key, cfg, iou):
    """Load the per-observation table of one evaluation, or return None if it does not exist."""
    p = os.path.join(PROJ, "outputs/eval", model, "obs", evname(key, cfg, iou) + ".csv.gz")
    return pd.read_csv(p) if os.path.exists(p) else None


def top_legend(fig, axes, ncol=5):
    """Draw one legend above all panels. Each entry appears only once."""
    seen = {}
    for ax in np.atleast_1d(axes):
        for h, l in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(l, h)
    fig.legend(list(seen.values()), list(seen.keys()), loc="upper center", ncol=ncol, frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, 0.995))
    fig.tight_layout(rect=(0, 0, 1, 0.86))


def plt_():
    """Import matplotlib without a screen and return pyplot."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def iou_sensitivity(model, od):
    """Collect recall and far-range recall at each IoU threshold. Save a table and a plot."""
    rows = []
    for key in KEYS:
        far = FAR.get(key, FAR_I24)
        for cfg in setups(key):
            for iou in IOUS:
                r = load_json(model, key, cfg, iou)
                if r is None:
                    continue
                b = pd.DataFrame(r["bins"])
                fb = b[b.bin.isin(far)]
                rows.append(dict(dataset=NAMES[key], key=key, setup=label(cfg), config=cfg, iou=iou,
                                 recall=r["recall"], precision=r["precision"],
                                 far_recall=(fb.recall * fb.n).sum() / max(fb.n.sum(), 1),
                                 far_range="%s-%s m" % (far[0].split("-")[0], far[-1].split("-")[1])))
    t = pd.DataFrame(rows)
    t.round(4).to_csv(os.path.join(od, "iou_sensitivity.csv"), index=False)
    plt = plt_()
    fig, axes = plt.subplots(1, len(KEYS), figsize=(15, 3.8), facecolor=SURF, sharey=True)
    for ax, key in zip(axes, KEYS):
        style(ax)
        for cfg in setups(key):
            d = t[(t.key == key) & (t.config == cfg)].sort_values("iou")
            if len(d):
                i = slot(cfg)
                ax.plot(d.iou, d.recall, color=SLOTS[i], marker=MARKERS[i], lw=2, ms=6, label=label(cfg),
                        markeredgecolor=SURF)
        ax.axvline(MAIN_IOU.get(key, 0.5), color=INK2, lw=0.8, ls=":")
        ax.set_title(NAMES[key], loc="left", fontsize=10, color=INK)
        ax.set_xlabel("IoU threshold for a match", fontsize=8, color=INK2)
        ax.set_xticks(IOUS); ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("Recall (all distances)", fontsize=9, color=INK2)
    top_legend(fig, axes)
    fig.savefig(os.path.join(od, "iou_sensitivity.png"), dpi=160, facecolor=SURF); plt.close(fig)
    return t


def speed_common(model, od):
    """Compare speed errors on the same observations for every setup.

    An observation is kept only if every setup and the oracle gave it a speed. Otherwise a setup that misses hard,
    far vehicles would look more accurate than it is. Also fit one speed scale factor per setup on scene 1.
    """
    rows, brow, scale = [], [], []
    obs_all = {}
    for key in KEYS:
        iou = MAIN_IOU.get(key, 0.5)
        edges = EDGES.get(key, EDGES_I24)
        cfgs = setups(key)
        obs = {c: load_obs(model, key, c, iou) for c in cfgs}
        orc = load_obs("oracle", key, "gt", iou)
        if any(o is None for o in obs.values()):
            continue
        k = ["frame", "id"]
        common = None
        for c, o in obs.items():
            ok = o[o.v_est.notna() & o.v_ref_kmh.notna()][k]
            # Keep only the observations that every setup measured.
            common = ok if common is None else common.merge(ok, on=k)
        if orc is not None:
            # The oracle must have measured them too.
            common = common.merge(orc[orc.v_est.notna()][k], on=k)
        n_elig = int(obs[cfgs[0]].v_ref_kmh.notna().sum())
        moving_only = key.startswith("tumtraf")
        for c in cfgs + (["gt"] if orc is not None else []):
            # Speed errors of each setup on the shared observations.
            o = (orc if c == "gt" else obs[c]).merge(common, on=k)
            if moving_only:
                o = o[o.v_ref_kmh >= 10]
            e = o.v_est - o.v_ref_kmh
            mv = o.v_ref_kmh >= 10
            rows.append(dict(dataset=NAMES[key], key=key, setup=label(c), config=c, iou=iou,
                             subset="moving vehicles (>= 10 km/h), tracked by all" if moving_only else "tracked by all setups",
                             n_obs=len(o), share_of_eligible=len(o) / n_elig,
                             mae=e.abs().mean(), bias=e.mean(), p90=e.abs().quantile(.9),
                             rel_err_pct=100 * (e.abs() / o.v_ref_kmh)[mv].mean()))
            o = o.assign(err=e, bin=pd.cut(o.dist_m, edges, right=False))
            for b, g in o.groupby("bin", observed=True):
                brow.append(dict(key=key, config=c, setup=label(c), bin="%d-%d" % (b.left, b.right), n=len(g),
                                 mae=g.err.abs().mean(), bias=g.err.mean()))
            obs_all[(key, c)] = o
    t = pd.DataFrame(rows); B = pd.DataFrame(brow)
    t.round(3).to_csv(os.path.join(od, "speed_common.csv"), index=False)
    B.round(3).to_csv(os.path.join(od, "speed_common_bins.csv"), index=False)

    # One speed scale factor per setup: the median of (reference / estimate) on scene 1.
    # The same factor is then applied to every dataset.
    for c in setups("scene1_p1c1") + ["gt"]:
        o1 = obs_all.get(("scene1_p1c1", c))
        if o1 is None:
            continue
        s = float(np.nanmedian(o1.v_ref_kmh / o1.v_est.where(o1.v_est > 1)))
        for key in KEYS:
            cc = c if c in ("gt",) or not c.startswith("cm") else setups(key)[1]
            o = obs_all.get((key, cc))
            if o is None:
                continue
            e0, e1 = o.v_est - o.v_ref_kmh, o.v_est * s - o.v_ref_kmh
            scale.append(dict(dataset=NAMES[key], setup=label(cc), scale_from_scene1=s,
                              mae_before=e0.abs().mean(), bias_before=e0.mean(),
                              mae_after=e1.abs().mean(), bias_after=e1.mean()))
    pd.DataFrame(scale).round(4).to_csv(os.path.join(od, "speed_scale.csv"), index=False)

    plt = plt_()
    fig, axes = plt.subplots(1, len(KEYS), figsize=(15, 3.8), facecolor=SURF)
    for ax, key in zip(axes, KEYS):
        style(ax)
        for c in setups(key) + ["gt"]:
            d = B[(B.key == key) & (B.config == c) & (B.n >= 50)]
            if not len(d):
                continue
            x = [int(b.split("-")[0]) + 10 for b in d.bin]
            if c == "gt":
                ax.plot(x, d.mae, color=INK2, lw=1.5, ls="--", label="Oracle boxes (GT)")
            else:
                i = slot(c)
                ax.plot(x, d.mae, color=SLOTS[i], marker=MARKERS[i], lw=2, ms=5, label=label(c), markeredgecolor=SURF)
        ax.set_title(NAMES[key], loc="left", fontsize=10, color=INK)
        ax.set_xlabel("Distance (m, bin centre)", fontsize=8, color=INK2)
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("Speed MAE (km/h), same vehicles", fontsize=9, color=INK2)
    top_legend(fig, axes, ncol=6)
    fig.savefig(os.path.join(od, "speed_common_bins.png"), dpi=160, facecolor=SURF); plt.close(fig)
    return t


def nms_effect(model, od):
    """Compare per-class NMS (the library default) with class-agnostic NMS for the full-image setups."""
    rows = []
    for key in KEYS:
        for base in ["full640", "full1280", "full1920"]:
            for cfg, nm in ((base, "per-class (Ultralytics default)"), (base + "agn", "class-agnostic")):
                r = load_json(model, key, cfg, 0.5)
                if r:
                    rows.append(dict(dataset=NAMES[key], setup=label(base), nms=nm, recall=r["recall"],
                                     precision=r["precision"], coverage=r.get("coverage"), id_switches=r.get("id_switches")))
        r = load_json(model, key, CM.get(key, CM_I24), 0.5)
        if r:
            rows.append(dict(dataset=NAMES[key], setup=label(CM.get(key, CM_I24)), nms="class-agnostic (merge step)",
                             recall=r["recall"], precision=r["precision"], coverage=r.get("coverage"),
                             id_switches=r.get("id_switches")))
    t = pd.DataFrame(rows)
    t.round(3).to_csv(os.path.join(od, "nms_effect.csv"), index=False)
    return t


def runtime_h100(model, od):
    """Read the runtimes measured on the H100 and plot far-range recall against time per frame."""
    d = os.path.join(PROJ, "outputs/dets_h100", model)
    if not os.path.isdir(d):
        return None
    rows = []
    for p in sorted(glob.glob(os.path.join(d, "*.npz"))):
        n = os.path.basename(p)[:-4]
        key = next((k for k in KEYS if n.startswith(k + "_")), None)
        if key is None:
            continue
        cfg = n[len(key) + 1:]
        z = np.load(p)
        rows.append(dict(key=key, dataset=NAMES[key], config=cfg, setup=label(cfg), ntiles=int(z["ntiles"]),
                         ms_median=float(np.median(z["ms"])), ms_p90=float(np.percentile(z["ms"], 90)),
                         fps=1000 / float(np.median(z["ms"]))))
    if not rows:
        return None
    t = pd.DataFrame(rows)
    t.round(2).to_csv(os.path.join(od, "runtime_h100.csv"), index=False)
    # Plot far-range recall against the H100 time per frame.
    plt = plt_()
    keys = [k for k in KEYS if k in set(t.key)]
    fig, axes = plt.subplots(1, len(keys), figsize=(6.2 * len(keys), 4.2), facecolor=SURF)
    axes = np.atleast_1d(axes)
    for ax, key in zip(axes, keys):
        style(ax); ax.grid(axis="x", color=GRID, linewidth=0.8)
        far = FAR.get(key, FAR_I24)
        pts = []
        for cfg in setups(key):
            base = cfg[:-3] if cfg.endswith("agn") else cfg
            rt = t[(t.key == key) & (t.config == base)]
            r = load_json(model, key, cfg, MAIN_IOU.get(key, 0.5))
            if not len(rt) or r is None:
                continue
            b = pd.DataFrame(r["bins"]); fb = b[b.bin.isin(far)]
            pts.append((cfg, float(rt.ms_median.iloc[0]), (fb.recall * fb.n).sum() / max(fb.n.sum(), 1)))
        pts.sort(key=lambda p: p[1])
        for k, (cfg, ms, fr) in enumerate(pts):
            i = slot(cfg)
            ax.scatter(ms, fr, s=80, color=SLOTS[i], marker=MARKERS[i], edgecolor=SURF, linewidth=1.5, zorder=3,
                       label=label(cfg))
        if pts:
            ax.set_xlim(0, max(p[1] for p in pts) * 1.25)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("Detector wall time per frame on an H100 (ms, median)", fontsize=9, color=INK2)
        ax.set_ylabel("Recall, %s-%s m" % (far[0].split("-")[0], far[-1].split("-")[1]), fontsize=9, color=INK2)
        ax.set_title(NAMES[key], loc="left", fontsize=10, color=INK)
    top_legend(fig, axes, ncol=5)
    fig.savefig(os.path.join(od, "tradeoff_h100.png"), dpi=160, facecolor=SURF); plt.close(fig)
    return t


def main():
    """Run every analysis in turn and print the main tables."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11l")
    a = ap.parse_args()
    od = os.path.join(PROJ, "outputs/results", a.model, "report")
    os.makedirs(od, exist_ok=True)
    pd.set_option("display.width", 220)
    t = iou_sensitivity(a.model, od)
    print("== recall vs IoU (overall / far)"); print(t.pivot_table(index=["dataset", "setup"], columns="iou",
          values="recall").round(3).to_string())
    print(t.pivot_table(index=["dataset", "setup"], columns="iou", values="far_recall").round(3).to_string())
    s = speed_common(a.model, od)
    print("\n== speed on the common subset"); print(s.drop(columns=["key", "config"]).round(3).to_string(index=False))
    print("\n== speed scale from scene 1"); print(pd.read_csv(os.path.join(od, "speed_scale.csv")).round(3).to_string(index=False))
    n = nms_effect(a.model, od)
    print("\n== NMS effect"); print(n.round(3).to_string(index=False))
    r = runtime_h100(a.model, od)
    if r is not None:
        print("\n== H100 runtime"); print(r.round(1).to_string(index=False))
    print("->", od)


if __name__ == "__main__":
    main()
