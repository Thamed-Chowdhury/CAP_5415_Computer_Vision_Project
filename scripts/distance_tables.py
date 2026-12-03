#!/usr/bin/env python3
"""Make tables of recall and precision by distance, for every dataset and the four main setups.

  recall     share of labelled vehicles that were found, grouped by the vehicle's true distance
  precision  share of detections that match a label, grouped by the detection's estimated distance
             (bottom-centre of the box mapped to the road). Detections outside the labelled region are ignored.

Thresholds follow the report. I24 uses IoU >= 0.5 and leaves out 60-80 m, where vehicles are cut off by the image
bottom. TUMTraf uses IoU >= 0.3 (main) and 0.5, for 0-100 m. Beyond 100 m most TUMTraf labels are hidden behind a
sign
gantry. All setups use confidence 0.25 and YOLO11-l. Full-image setups use class-agnostic NMS.

Input: bins.csv and bins_iou30.csv from summarize.py.
Output: outputs/results/yolo11l/distance_precision_recall.csv and outputs/results/DISTANCE_PRECISION_RECALL.md.
Usage: python scripts/distance_tables.py
"""
import os
import pandas as pd

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(PROJ, "outputs/results")
SETUPS = {  # setup name -> readable label; crop-and-merge uses different tiles on each dataset
    "full640agn": "Full image @640",
    "cm960o25i640f640r120": "Crop-and-merge (960 px tiles > 120 m)",
    "cm640o25i640f640r60": "Crop-and-merge (640 px tiles > 60 m)",
    "full1280agn": "Full image @1280",
    "full1920agn": "Full image @1920",
}
DATASETS = [  # key, title, IoU threshold, file suffix, first and last distance kept
    ("scene3_p1c1", "I24-3D scene 3 (test scene, clear, dense traffic)", 0.5, "", 80, 260),
    ("scene1_p1c1", "I24-3D scene 1 (tuning scene, clear, free-flowing)", 0.5, "", 80, 260),
    ("scene2_p1c1", "I24-3D scene 2 (heavy snow, stress test)", 0.5, "", 80, 260),
    ("tumtraf_train_south2", "TUMTraf-V2X, camera south2 (intersection), IoU ≥ 0.3 (main threshold)", 0.3, "_iou30", 0, 100),
    ("tumtraf_train_south2", "TUMTraf-V2X, camera south2 (intersection), IoU ≥ 0.5", 0.5, "", 0, 100),
]


def lo(b):
    """Return the lower edge of a bin name, for example 80 for '80-100'."""
    return int(b.split("-")[0])


def main():
    """Build the CSV table, then write the same numbers as a readable Markdown page."""
    rows = []
    for key, title, iou, suf, dmin, dmax in DATASETS:
        B = pd.read_csv(os.path.join(RES, "yolo11l", "bins%s.csv" % suf))
        B = B[(B.key == key) & B.config.isin(SETUPS) & B.bin.map(lambda b: dmin <= lo(b) < dmax)]
        for r in B.itertuples():
            rows.append(dict(dataset=key, iou=iou, setup=SETUPS[r.config], config=r.config, distance_m=r.bin,
                             n_labels=int(r.n), recall=round(r.recall, 3),
                             n_detections=int(r.n_det) if pd.notna(r.n_det) else 0,
                             precision=round(r.precision, 3) if pd.notna(r.precision) else None,
                             _title=title))
    T = pd.DataFrame(rows)
    T.drop(columns="_title").to_csv(os.path.join(RES, "yolo11l", "distance_precision_recall.csv"), index=False)

    # Write the Markdown page: an explanation, then one recall table and one precision table per dataset.
    md = ["# Recall and precision by distance", "",
          "YOLO11-l (COCO, no retraining), confidence ≥ 0.25. Distance bins are 20 m wide.", "",
          "- **Recall:** share of labelled vehicles that were detected, binned by the vehicle's true (labelled) distance.",
          "- **Precision:** share of detections that match a labelled vehicle, binned by the detection's *estimated* "
          "distance (box bottom-centre mapped to the road). Detections outside the labelled region are ignored, and "
          "some real vehicles inside it are unlabelled, so precision is a lower bound.",
          "- **I24** uses IoU ≥ 0.5. The 60–80 m bin is left out because vehicles there are cut off by the bottom of the image.",
          "- **TUMTraf** uses IoU ≥ 0.3 as the main threshold, because its 2D boxes come from loose lidar cuboids "
          "(report Section 5.5); IoU 0.5 is shown too. Bins stop at 100 m, beyond which most labels are hidden "
          "behind a sign gantry.",
          "- Full-image setups use class-agnostic NMS, as in the report.", "",
          "Machine-readable version: [`yolo11l/distance_precision_recall.csv`](yolo11l/distance_precision_recall.csv). "
          "All metrics per bin (coverage, speed error, ID switches, ...): `yolo11l/bins.csv` and `yolo11l/bins_iou30.csv`.", ""]
    order = list(dict.fromkeys(SETUPS.values()))
    for key, title, iou, suf, dmin, dmax in DATASETS:
        t = T[(T.dataset == key) & (T.iou == iou)]
        bins = sorted(t.distance_m.unique(), key=lo)
        setups = [s for s in order if s in set(t.setup)]
        md += ["## " + title, ""]
        for metric, what in (("recall", "Recall (by true distance)"), ("precision", "Precision (by estimated distance)")):
            md += ["**%s**" % what, "", "| Setup | " + " | ".join(b + " m" for b in bins) + " |",
                   "|---|" + "---:|" * len(bins)]
            if metric == "recall":
                n = t.drop_duplicates("distance_m").set_index("distance_m").n_labels
                md.append("| *Labelled boxes* | " + " | ".join("*{:,}*".format(int(n[b])) for b in bins) + " |")
            for s in setups:
                v = t[t.setup == s].set_index("distance_m")[metric]
                md.append("| %s | " % s + " | ".join("—" if pd.isna(v.get(b)) else "%.3f" % v[b] for b in bins) + " |")
            md.append("")
    open(os.path.join(RES, "DISTANCE_PRECISION_RECALL.md"), "w").write("\n".join(md))
    print("->", os.path.join(RES, "DISTANCE_PRECISION_RECALL.md"), len(T), "rows")


if __name__ == "__main__":
    main()
