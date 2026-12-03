#!/usr/bin/env python3
"""Apply class-agnostic NMS to saved full-image detections.

Why: the detector library removes overlapping boxes only within the same class. So one vehicle can keep two boxes,
for example a pickup labelled both 'car' and 'truck'. The tracker then switches between the two boxes, which causes
ID switches. Crop-and-merge already removes such pairs when it merges its tiles.
This script does the same for the full-image setups, so all setups are post-processed in the same way.

Output: outputs/dets/<model>/<key>_<config>agn.npz. The runtime array is copied; NMS itself takes almost no time.
Usage: python scripts/agnostic_nms.py --ds i24:3 --configs full640,full1280,full1920
"""
import argparse, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import datasets as DS
from detect import nms

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    """For each setup, load the detections, run class-agnostic NMS frame by frame, and save the result."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True)
    ap.add_argument("--configs", default="full640,full1280,full1920")
    ap.add_argument("--model", default="yolo11l")
    ap.add_argument("--iou", type=float, default=0.5)
    a = ap.parse_args()
    ds = DS.get(a.ds)
    for c in a.configs.split(","):
        p = os.path.join(PROJ, "outputs/dets", a.model, "%s_%s.npz" % (ds.key, c))
        z = dict(np.load(p))
        d = z["dets"]
        out = []
        for f in np.unique(d[:, 0]):
            kept = nms(d[d[:, 0] == f, 1:7], a.iou)          # columns: x1, y1, x2, y2, confidence, class
            out.append(np.c_[np.full(len(kept), f), kept])
        z["dets"] = np.concatenate(out).astype(np.float32) if out else d[:0]
        q = os.path.join(PROJ, "outputs/dets", a.model, "%s_%sagn.npz" % (ds.key, c))
        np.savez_compressed(q, **z)
        print("%s %s: %d -> %d boxes (%.1f%% removed as cross-class duplicates)"
              % (ds.key, c, len(d), len(z["dets"]), 100 * (1 - len(z["dets"]) / max(len(d), 1))))


if __name__ == "__main__":
    main()
