#!/usr/bin/env python3
"""Make "oracle" detections: the ground-truth boxes saved in the same format as the detector output.

We run the same tracker and speed estimator on these perfect boxes. The error that remains comes from the speed
method itself, not from the detector.

Boxes used: on I24, every labelled box. On TUMTraf, vehicle classes only (car, van, emergency vehicle, truck, bus,
motorcycle) with a box inside the image. Every box gets confidence 1 and class 2 (car). No noise is added.
The runtime is saved as 0 ms.

Output: outputs/dets/<model>/<key>_gt.npz (model name "oracle" by default). Then run it like a detector:
  python scripts/track_speed.py --ds i24:3 --config gt --model oracle
  python scripts/evaluate.py    --ds i24:3 --config gt --model oracle
Usage: python scripts/make_oracle.py --ds i24:3 [--model oracle]
"""
import argparse, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import datasets as DS

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TUMTRAF_VEHICLES = ["CAR", "VAN", "EMERGENCY_VEHICLE", "TRUCK", "BUS", "MOTORCYCLE"]


def main():
    """Load the ground truth, keep the boxes described above, and save them as detections."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True, help="dataset spec: i24:1 | i24:2 | i24:3 | tumtraf:train:south2")
    ap.add_argument("--model", default="oracle", help="output folder name under outputs/dets/")
    a = ap.parse_args()
    ds = DS.get(a.ds)
    gt = pd.read_csv(ds.gt_path)
    # Keep only boxes with a real size (not empty).
    keep = (gt.x2 > gt.x1) & (gt.y2 > gt.y1)
    if isinstance(ds, DS.TumTraf):
        keep &= gt["class"].isin(TUMTRAF_VEHICLES)
    g = gt[keep]
    # Same columns as the detector output: frame, x1, y1, x2, y2, confidence, class.
    dets = np.c_[g.frame, g.x1, g.y1, g.x2, g.y2, np.ones(len(g)), np.full(len(g), 2)].astype(np.float32)
    od = os.path.join(PROJ, "outputs/dets", a.model)
    os.makedirs(od, exist_ok=True)
    p = os.path.join(od, "%s_gt.npz" % ds.key)
    np.savez_compressed(p, dets=dets, ms=np.zeros(int(gt.frame.max()) + 1), ntiles=0)
    print("%s: %d oracle boxes -> %s" % (ds.key, len(dets), p))


if __name__ == "__main__":
    main()
