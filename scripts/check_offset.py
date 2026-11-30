#!/usr/bin/env python3
"""Estimate the label-to-video frame offset of an I24-3D camera from detector output.

For each window of label frames and each candidate shift k, pair label frame f with video frame f+k and
take, for every in-mask labelled box, the best IoU with any detection (conf >= 0.4); the median over boxes
with best IoU > 0.3 (detected vehicles; missed ones carry no timing information) scores the shift. The shift
with the highest score is reported per window. The ground truth must have been built with --frame-offset 0.

2026-11-18 smoke test (scene 1, frames 0-120, full640): k=+1 gave median IoU 0.78 vs 0.69 at k=0,
i.e. video frame f+1 shows label frame f.

Usage: python scripts/check_offset.py --scene 1 --config full1920 [--model yolo11l] [--win 300]
"""
import argparse, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import iou_mat

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", type=int, required=True)
    ap.add_argument("--cam", default="p1c1")
    ap.add_argument("--config", default="full1920")
    ap.add_argument("--model", default="yolo11l")
    ap.add_argument("--win", type=int, default=300)
    ap.add_argument("--shifts", default="-3,-2,-1,0,1,2,3")
    a = ap.parse_args()
    gt = pd.read_csv(os.path.join(PROJ, "outputs/gt/scene%d_%s_gt.csv.gz" % (a.scene, a.cam)))
    lf = gt.label_frame if "label_frame" in gt else gt.frame
    if (gt.frame != lf).any():
        sys.exit("ground truth already shifted; rebuild with --frame-offset 0 first")
    gt = gt[gt.in_mask]
    d = np.load(os.path.join(PROJ, "outputs/dets", a.model, "scene%d_%s_%s.npz" % (a.scene, a.cam, a.config)))["dets"]
    d = d[d[:, 5] >= 0.4]
    by = pd.Series(np.arange(len(d))).groupby(d[:, 0].astype(int)).indices
    shifts = [int(s) for s in a.shifts.split(",")]
    rows = []
    for w0 in range(0, int(gt.frame.max()) + 1, a.win):
        g = gt[(gt.frame >= w0) & (gt.frame < w0 + a.win)]
        r = {"frames": "%d-%d" % (w0, w0 + a.win - 1)}
        for k in shifts:
            best = []
            for f, gg in g.groupby("frame"):
                ix = by.get(f + k)
                if ix is None:
                    continue
                best += list(iou_mat(gg[["x1", "y1", "x2", "y2"]].values, d[ix, 1:5]).max(1))
            best = np.asarray(best)
            best = best[best > 0.3]          # detected vehicles only: misses (e.g. in snow) carry no timing information
            r[k] = np.median(best) if len(best) >= 50 else np.nan
        if any(np.isnan(r[k]) for k in shifts):
            continue          # window not fully covered by detections
        r["best"] = max(shifts, key=lambda k: r[k])
        rows.append(r)
    if not rows:
        sys.exit("no window fully covered by detections")
    t = pd.DataFrame(rows).set_index("frames")
    print("scene %d %s, median best IoU per shift (video frame = label frame + k):" % (a.scene, a.config))
    print(t.round(3).to_string())
    print("overall best shift (mode): %+d" % t.best.mode().iloc[0])


if __name__ == "__main__":
    main()
