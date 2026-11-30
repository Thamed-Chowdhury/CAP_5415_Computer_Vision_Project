#!/usr/bin/env python3
"""Tuning report on the tuning scene (I24 scene 1): confidence-threshold sweep and config comparison.

Reads outputs/eval/<model>/<key>_<config>_tdet_cXX.json (detection-only sweep) and prints, per config and
threshold: recall, precision, F1, recall >= 180 m, detector ms/frame. One threshold is chosen for ALL
configs (the proposal fixes it): the one with the highest mean F1 across configs.

Usage: python scripts/tune.py [--key scene1_p1c1] [--model yolo11l]
"""
import argparse, glob, json, os
import pandas as pd

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAR = ["180-200", "200-220", "220-240", "240-260"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", default="scene1_p1c1")
    ap.add_argument("--model", default="yolo11l")
    a = ap.parse_args()
    rows = []
    for p in glob.glob(os.path.join(PROJ, "outputs/eval", a.model, "%s_*_tdet_c*.json" % a.key)) + \
             glob.glob(os.path.join(PROJ, "outputs/eval", a.model, "%s_*_c25.json" % a.key)):
        r = json.load(open(p))
        if "_tdet_" not in p and os.path.basename(p) != "%s_%s_c25.json" % (a.key, r["config"]):
            continue   # main evaluation at 0.25 only; skip other tagged runs
        b = pd.DataFrame(r["bins"])
        far = b[b.bin.isin(FAR)]
        rows.append(dict(config=r["config"], conf=r["conf"], recall=r["recall"], precision=r["precision"],
                         far_recall=(far.recall * far.n).sum() / max(far.n.sum(), 1), ms=r["det_ms_median"]))
    t = pd.DataFrame(rows).drop_duplicates(["config", "conf"])
    t["f1"] = 2 * t.recall * t.precision / (t.recall + t.precision)
    piv = t.pivot(index="conf", columns="config", values="f1")
    best = piv.mean(axis=1).idxmax()
    pd.set_option("display.width", 200)
    print("F1 by threshold (rows) and config (columns):")
    print(piv.round(3).to_string())
    print("\nmean F1 per threshold:", piv.mean(axis=1).round(3).to_dict())
    print("chosen threshold (highest mean F1): %.2f\n" % best)
    print(t[t.conf == best].sort_values("ms")[["config", "recall", "precision", "f1", "far_recall", "ms"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
