#!/usr/bin/env python3
"""Control experiment for the ID-switch gap: apply the crop-and-merge merging step (class-agnostic NMS,
IoU 0.5) to saved full-image detections, which Ultralytics suppresses per class only.

Ultralytics' default NMS is class-aware, so one vehicle can keep two overlapping boxes with different
classes (e.g. a pickup as both 'car' and 'truck'); the tracker can then alternate between them.
Crop-and-merge applies class-agnostic NMS after merging tiles, which removes such pairs.

Writes outputs/dets/<model>/<key>_<config>agn.npz (same runtime array; NMS cost is negligible).
Usage: python scripts/agnostic_nms.py --ds i24:3 --configs full640,full1280,full1920
"""
import argparse, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import datasets as DS
from detect import nms

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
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
            kept = nms(d[d[:, 0] == f, 1:7], a.iou)          # x1, y1, x2, y2, conf, cls
            out.append(np.c_[np.full(len(kept), f), kept])
        z["dets"] = np.concatenate(out).astype(np.float32) if out else d[:0]
        q = os.path.join(PROJ, "outputs/dets", a.model, "%s_%sagn.npz" % (ds.key, c))
        np.savez_compressed(q, **z)
        print("%s %s: %d -> %d boxes (%.1f%% removed as cross-class duplicates)"
              % (ds.key, c, len(d), len(z["dets"]), 100 * (1 - len(z["dets"]) / max(len(d), 1))))


if __name__ == "__main__":
    main()
