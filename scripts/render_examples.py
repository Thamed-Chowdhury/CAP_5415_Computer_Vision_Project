#!/usr/bin/env python3
"""Draw two setups side by side on the same frame, together with the ground truth.

Colours: green = labelled vehicle that was found (IoU >= 0.5), red = labelled vehicle that was missed,
blue = detection that matches a label, magenta = false positive, grey = ignored (outside the labelled region).
Each label shows its distance in metres.

Without --frames, frames are picked automatically: the frames where setup B finds the most vehicles that setup A
misses, and the frames where both miss the most.

Usage: python scripts/render_examples.py --ds i24:1 --a full640 --b cm640o25i640f640r120 [--crop far] [--n 3]
Output: outputs/results/<model>/examples/<key>_<a>_vs_<b>_f<frame>.jpg
"""
import argparse, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import datasets as DS
from evaluate import eval_detection

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GREEN, RED, BLUE, MAGENTA, GREY = (60, 200, 60), (40, 40, 230), (230, 140, 40), (200, 60, 200), (150, 150, 150)


def state(ds, gt, cfg, model, conf, mask):
    """Load the detections of one setup and match them to the labels. Return what was found and each detection's state.
    """
    z = np.load(os.path.join(PROJ, "outputs/dets", model, "%s_%s.npz" % (ds.key, cfg)))
    d = z["dets"]
    tp, _, st, _ = eval_detection(gt, d, conf, 0.5, mask, ds)
    return tp, d[d[:, 5] >= conf], st


def draw(im, gt_f, tp_f, d_f, st_f, title, scale):
    """Draw the labels and the detections of one frame in the colours described above."""
    import cv2
    for r, ok in zip(gt_f.itertuples(), tp_f):
        if not r.in_mask:
            continue
        c = GREEN if ok else RED
        cv2.rectangle(im, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), c, max(2, int(3 * scale)))
        cv2.putText(im, "%.0f" % r.dist_m, (int(r.x1), int(r.y1) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * scale, c, 2)
    for b, s in zip(d_f, st_f):
        c = BLUE if s == 1 else (MAGENTA if s == 0 else GREY)
        cv2.rectangle(im, (int(b[1]), int(b[2])), (int(b[3]), int(b[4])), c, max(1, int(2 * scale)))
    return im


def title_bar(p, title):
    """Add a black bar with the setup name above a panel."""
    import cv2
    h = max(40, p.shape[0] // 14)
    bar = np.zeros((h, p.shape[1], 3), np.uint8)
    cv2.putText(bar, title, (12, int(h * 0.72)), cv2.FONT_HERSHEY_SIMPLEX, h / 45, (255, 255, 255), 2)
    return np.concatenate([bar, p], 0)


def main():
    """Pick the frames, draw both setups on each one, and save the images."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", default="i24:1")
    ap.add_argument("--a", default="full640")
    ap.add_argument("--b", default="cm640o25i640f640r120")
    ap.add_argument("--model", default="yolo11l")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--frames", default=None, help="comma-separated frame list (default: automatic)")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--crop", default="far", choices=["far", "full"], help="far: crop to labelled boxes >= 150 m")
    a = ap.parse_args()
    import cv2
    ds = DS.get(a.ds)
    gt = pd.read_csv(ds.gt_path)
    mask = ds.mask_full()
    tpa, da, sta = state(ds, gt, a.a, a.model, a.conf, mask)
    tpb, db, stb = state(ds, gt, a.b, a.model, a.conf, mask)
    gt["tpa"], gt["tpb"] = tpa, tpb
    gin = gt[gt.in_mask]
    if a.frames:
        picks = [("pick", int(f)) for f in a.frames.split(",")]
    else:
        # Count, per frame, the vehicles found only by B and the vehicles both setups missed.
        gain = gin.assign(g=gin.tpb & ~gin.tpa).groupby("frame").g.sum()
        both = gin.assign(m=~gin.tpb & ~gin.tpa).groupby("frame").m.sum()
        picks = [("gain", f) for f in gain.sort_values(ascending=False).index[:a.n]] + \
                [("fail", f) for f in both.sort_values(ascending=False).index[:a.n]]
    od = os.path.join(PROJ, "outputs/results", a.model, "examples")
    os.makedirs(od, exist_ok=True)
    want = {f for _, f in picks}
    frames = {f: im for f, im in ds.frames(max(want)) if f in want}   # read the video in order and keep only the chosen frames
    for kind, f in picks:
        im = frames[f]
        g = gt[gt.frame == f]
        # Crop to the far vehicles (150 m or more), so they are big enough to see.
        if a.crop == "far" and (g.in_mask & (g.dist_m >= 150)).any():
            gf = g[g.in_mask & (g.dist_m >= 150)]
            pad = int(0.05 * ds.W)
            x1, y1 = max(0, int(gf.x1.min()) - pad), max(0, int(gf.y1.min()) - pad)
            x2, y2 = min(ds.W, int(gf.x2.max()) + pad), min(ds.H, int(gf.y2.max()) + pad)
        else:
            x1, y1, x2, y2 = 0, 0, ds.W, ds.H
        panels = []
        for name, tp, d, st in ((a.a, tpa, da, sta), (a.b, tpb, db, stb)):
            sel = d[:, 0] == f
            gi = gt.index[gt.frame == f]
            p = draw(im.copy(), g, tp[gi], d[sel], st[sel] if len(st) == len(d) else np.zeros(sel.sum()),
                     name, ds.W / 3840 * 2)
            panels.append(title_bar(np.ascontiguousarray(p[y1:y2, x1:x2]), name))
        out = np.concatenate(panels, 1)
        s = min(1.0, 2400 / out.shape[1])
        out = cv2.resize(out, None, fx=s, fy=s)
        p = os.path.join(od, "%s_%s_vs_%s_%s_f%04d.jpg" % (ds.key, a.a, a.b, kind, f))
        cv2.imwrite(p, out, [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(kind, f, "->", p)


if __name__ == "__main__":
    main()
