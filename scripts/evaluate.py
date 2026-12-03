#!/usr/bin/env python3
"""Evaluate one setup by distance: detection, speed and runtime.

Detection, frame by frame (only detections with confidence >= --conf; vehicle classes are treated as one class):
  - Detections are matched to labels in order of confidence. A match needs IoU >= --iou.
    A detection first tries to match a label inside the labelled region.
    If it can only match a label outside the region, it is ignored (not counted as right or wrong).
  - An unmatched detection outside the labelled region is ignored. Any other unmatched detection is a false
  positive.
  - Recall is computed per distance bin of the label. Precision is computed per distance bin of the detection.

Speed (tracks come from track_speed.py; tracks are matched to labels in each frame with IoU >= --iou):
  - An observation counts if its label is inside the region and has a reference speed.
  - Coverage is the share of these observations that got a speed estimate.
  - MAE is the mean absolute speed error in km/h. Bias is the mean signed error.
  - An ID switch is counted when a vehicle's matched track ID changes.
  - Errors are also given for moving vehicles only (reference speed >= 10 km/h).

Runtime: detector time per frame from the detection file, plus tracker time per frame.

Usage: python scripts/evaluate.py --scene 1 --config full640 [--conf 0.25] [--model yolo11l]
       python scripts/evaluate.py --ds tumtraf:train:south2 --config full640
Output: outputs/eval/<model>/<key>_<config><tag>_c<conf>.json, and a table printed on screen.
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import datasets as DS

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EDGES = list(range(60, 281, 20))   # I24 default; the dataset adapter supplies its own
MOVING_KMH = 10.0                  # speed error is also reported for vehicles at >= 10 km/h


def iou_mat(a, b):
    """Return the IoU (overlap) of every box in a with every box in b. Boxes are (x1, y1, x2, y2)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = (x2 - x1).clip(0) * (y2 - y1).clip(0)
    ar = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / (ar(a)[:, None] + ar(b)[None, :] - inter + 1e-9)


def bin_names(edges):
    """Return bin names such as '60-80' for a list of bin edges."""
    return ["%d-%d" % (a, b) for a, b in zip(edges[:-1], edges[1:])]


def binlabel(d, edges=None):
    """Return the distance-bin name of each distance in metres. Values outside the bins get 'out'."""
    edges = EDGES if edges is None else edges
    names = bin_names(edges)
    i = np.searchsorted(edges, np.asarray(d, float), side="right") - 1
    return np.where((i >= 0) & (i < len(names)), np.array(names + ["out"])[i.clip(0, len(names))], "out")


def eval_detection(gt, dets, conf, iou_thr, mask, ds):
    """Match detections to labels in every frame.

    Returns four arrays: which labels were found, their IoU, the state of each detection
    (1 = correct, 0 = false positive, -1 = ignored), and each detection's ground distance.
    """
    dets = dets[dets[:, 5] >= conf]
    g_by = gt.groupby("frame").indices
    d_by = pd.Series(np.arange(len(dets))).groupby(dets[:, 0].astype(int)).indices if len(dets) else {}
    gt_tp = np.zeros(len(gt), bool); gt_iou = np.full(len(gt), np.nan)
    det_state = np.zeros(len(dets), int)   # 1 TP, 0 FP, -1 ignored
    G = gt[["x1", "y1", "x2", "y2"]].values; inm = gt.in_mask.values
    for f in set(g_by) | set(d_by):
        gi = np.asarray(g_by.get(f, []), int); di = np.asarray(d_by.get(f, []), int)
        if len(di) == 0:
            continue
        # Go through the detections from the highest to the lowest confidence.
        di = di[np.argsort(-dets[di, 5])]
        M = iou_mat(dets[di, 1:5], G[gi])
        used = np.zeros(len(gi), bool)
        for k, d in enumerate(di):
            if len(gi) == 0:
                break
            # First try labels inside the region, then labels outside it.
            for want_in in (True, False):
                cand = np.where(~used & (inm[gi] == want_in) & (M[k] >= iou_thr))[0]
                if len(cand):
                    j = cand[np.argmax(M[k, cand])]
                    used[j] = True
                    if want_in:
                        det_state[d] = 1; gt_tp[gi[j]] = True; gt_iou[gi[j]] = M[k, j]
                    else:
                        det_state[d] = -1
                    break
    # unmatched detections outside the mask -> ignored
    # Use the bottom-centre of each detection to decide if it is inside the region.
    bx = (dets[:, 1] + dets[:, 3]) / 2; by = dets[:, 4]
    sx, sy = mask.shape[1] / ds.W, mask.shape[0] / ds.H
    u = (bx * sx).round().astype(int).clip(0, mask.shape[1] - 1); v = (by * sy).round().astype(int).clip(0, mask.shape[0] - 1)
    out = ~((bx >= 0) & (bx < ds.W) & (by >= 0) & (by < ds.H) & (mask[v, u] > 0))
    det_state[(det_state == 0) & out] = -1
    ddist = ds.dist(np.c_[bx, by]) if len(dets) else np.zeros(0)
    return gt_tp, gt_iou, det_state, ddist


def match_tracks(gt, tr, iou_thr):
    """Match track boxes to labels in every frame with the Hungarian method.

    Returns, for each label row, the matched track row, or -1 if there is no match.
    """
    from scipy.optimize import linear_sum_assignment
    m = np.full(len(gt), -1)
    g_by = gt.groupby("frame").indices; t_by = tr.groupby("frame").indices
    G = gt[["x1", "y1", "x2", "y2"]].values; B = tr[["x1", "y1", "x2", "y2"]].values
    for f, gi in g_by.items():
        ti = t_by.get(f)
        if ti is None:
            continue
        M = iou_mat(B[ti], G[gi])
        r, c = linear_sum_assignment(-M)
        ok = M[r, c] >= iou_thr
        m[gi[c[ok]]] = ti[r[ok]]
    return m


def main():
    """Read the options, run the detection and speed evaluation, and save the results."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", type=int, default=None, help="I24-3D scene (or use --ds)")
    ap.add_argument("--cam", default="p1c1")
    ap.add_argument("--ds", default=None, help="dataset spec, e.g. tumtraf:train:south2 (datasets.py)")
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", default="yolo11l")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--tag", default="", help="track file suffix (from track_speed --tag)")
    ap.add_argument("--no-speed", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--dump-obs", action="store_true",
                    help="also save the per-observation table (in-mask labels: tp, iou, track id, speeds) to outputs/eval/<model>/obs/")
    a = ap.parse_args()
    import cv2

    ds = DS.get(a.ds, a.scene, a.cam)
    edges = ds.edges
    gt = pd.read_csv(ds.gt_path)
    z = np.load(os.path.join(PROJ, "outputs/dets", a.model, "%s_%s.npz" % (ds.key, a.config)))
    dets, ms = z["dets"], z["ms"]
    gt = gt[gt.frame < len(ms)].reset_index(drop=True)
    mask = ds.mask_full()

    gt_tp, gt_iou, det_state, ddist = eval_detection(gt, dets, a.conf, a.iou, mask, ds)
    gt["tp"], gt["iou"] = gt_tp, gt_iou
    # Detection results per distance bin.
    gt["bin"] = binlabel(gt.dist_m, edges)
    G = gt[gt.in_mask]
    tab = G.groupby("bin", sort=False).agg(n=("tp", "size"), recall=("tp", "mean"),
                                           recall_vis=("tp", lambda s: s[G.loc[s.index, "occ"] < 0.5].mean()),
                                           iou_med=("iou", "median"))
    st = det_state[det_state >= 0]
    db = binlabel(ddist[det_state >= 0], edges)
    pb = pd.DataFrame({"tp": st == 1, "bin": db}).groupby("bin").agg(n_det=("tp", "size"), precision=("tp", "mean"))
    tab = tab.join(pb, how="left")
    res = dict(key=ds.key, dataset=type(ds).__name__, edges=edges,
               scene=getattr(ds, "scene", None), cam=getattr(ds, "cam", None), config=a.config, model=a.model, conf=a.conf, iou=a.iou,
               n_frames=int(len(ms)), det_ms_median=float(np.median(ms)), det_ms_mean=float(np.mean(ms)),
               ntiles=int(z["ntiles"]) if "ntiles" in z else 0,
               recall=float(G.tp.mean()), precision=float((st == 1).mean()) if len(st) else float("nan"),
               n_gt=int(len(G)), n_tp=int(G.tp.sum()), n_fp=int((st == 0).sum()), n_ign=int((det_state == -1).sum()))

    if not a.no_speed:
        tp = os.path.join(PROJ, "outputs/tracks", a.model, "%s_%s%s.csv.gz" % (ds.key, a.config, a.tag))
        tr = pd.read_csv(tp)
        tms = np.load(tp.replace(".csv.gz", "_trackms.npy"))
        mi = match_tracks(gt, tr, a.iou)
        gt["tid"] = np.where(mi >= 0, tr.tid.values[mi.clip(0)], -1)
        gt["v_est"] = np.where(mi >= 0, tr.v_kmh.values[mi.clip(0)], np.nan)
        # Speed results: only labels inside the region that have a reference speed.
        E = gt[gt.in_mask & gt.v_ref_kmh.notna()].copy()
        E["covd"] = E.v_est.notna()
        E["err"] = E.v_est - E.v_ref_kmh
        E["err_mov"] = E.err.where(E.v_ref_kmh >= MOVING_KMH)
        sp = E.groupby("bin", sort=False).agg(n_elig=("covd", "size"), coverage=("covd", "mean"),
                                              track_match=("tid", lambda s: (s >= 0).mean()),
                                              mae=("err", lambda s: s.abs().mean()), bias=("err", "mean"),
                                              p90=("err", lambda s: s.abs().quantile(.9)),
                                              mae_moving=("err_mov", lambda s: s.abs().mean()),
                                              n_moving=("err_mov", "count"))
        # ID switches per GT vehicle, binned at the switch
        sw = []
        for gid, g in gt[gt.tid >= 0].sort_values("frame").groupby("id"):
            ch = g.tid.values[1:] != g.tid.values[:-1]
            sw += list(g.bin.values[1:][ch])
        sp["id_sw"] = pd.Series(sw, dtype=str).value_counts().reindex(sp.index).fillna(0).astype(int)
        tab = tab.join(sp, how="left")
        mv = E.v_ref_kmh >= MOVING_KMH
        rel = (E.err.abs() / E.v_ref_kmh).where(mv)
        res.update(speed_p90=float(E.err.abs().quantile(.9)), speed_rel_err_moving=float(rel.mean()))
        res.update(coverage=float(E.covd.mean()), speed_mae=float(E.err.abs().mean()), speed_bias=float(E.err.mean()),
                   coverage_moving=float(E.covd[mv].mean()), speed_mae_moving=float(E.err_mov.abs().mean()),
                   n_elig_moving=int(mv.sum()),
                   n_elig=int(len(E)), id_switches=int(len(sw)), n_tracks=int(tr.tid.nunique()),
                   track_ms_mean=float(tms.mean()))
    tab = tab.loc[[b for b in bin_names(edges) if b in tab.index]]
    res["bins"] = json.loads(tab.reset_index().to_json(orient="records"))
    od = os.path.join(PROJ, "outputs/eval", a.model)
    os.makedirs(od, exist_ok=True)
    tagc = "%s%s_c%02d" % (a.tag, "" if a.iou == 0.5 else "_iou%02d" % round(a.iou * 100), round(a.conf * 100))
    p = os.path.join(od, "%s_%s%s.json" % (ds.key, a.config, tagc))
    json.dump(res, open(p, "w"), indent=1)
    if a.dump_obs:
        os.makedirs(os.path.join(od, "obs"), exist_ok=True)
        cols = [c for c in ["frame", "id", "class", "dist_m", "bin", "occ", "tp", "iou", "tid", "v_est", "v_ref_kmh",
                            "x1", "y1", "x2", "y2"] if c in gt]
        gt.loc[gt.in_mask, cols].to_csv(os.path.join(od, "obs", "%s_%s%s.csv.gz" % (ds.key, a.config, tagc)),
                                        index=False, float_format="%.3f")
    if not a.quiet:
        print("== %s %s conf %.2f: recall %.3f precision %.3f  det %.1f ms/frame%s"
              % (ds.key, a.config, a.conf, res["recall"], res["precision"], res["det_ms_median"],
                 "" if a.no_speed else "  coverage %.3f  speed MAE %.2f km/h  ID sw %d" % (res["coverage"], res["speed_mae"], res["id_switches"])))
        print(tab.round(3).to_string())
        print("->", p)


if __name__ == "__main__":
    main()
