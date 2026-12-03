#!/usr/bin/env python3
"""Compare two box points for speed: the bottom-centre (the default) and the box centre.

Both are mapped to the road and turned into speeds. We compare them on the same observations.
The bottom-centre touches the road. The box centre is above the road, so the mapping places it too far away.

This needs evaluate.py --dump-obs runs with and without --tag _ctr
(the _ctr runs come from track_speed.py --point center --tag _ctr).
Output: outputs/results/yolo11l/report/point_ablation.csv and point_ablation_bins.csv.
"""
import os
import numpy as np, pandas as pd
PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
E = os.path.join(PROJ, "outputs/eval")
# Datasets to compare. TUMTraf uses the IoU 0.3 results.
RUNS = [("I24 scene 1", "scene1_p1c1", ""), ("I24 scene 3", "scene3_p1c1", ""), ("TUMTraf", "tumtraf_train_south2", "_iou30")]
CFG = {"scene1_p1c1": "cm960o25i640f640r120", "scene3_p1c1": "cm960o25i640f640r120", "tumtraf_train_south2": "cm640o25i640f640r60"}
# Tall and long vehicles are reported separately, because their box bottom is far from their centre.
TALL = {"semi", "truck", "TRUCK", "BUS"}
rows, brow = [], []
for name, key, iou in RUNS:
    for model, cfg, lab in (("yolo11l", "full1280agn", "Full image @1280"), ("yolo11l", CFG[key], "Crop-and-merge"), ("oracle", "gt", "Oracle boxes")):
        b = pd.read_csv(os.path.join(E, model, "obs", "%s_%s%s_c25.csv.gz" % (key, cfg, iou)))
        c = pd.read_csv(os.path.join(E, model, "obs", "%s_%s_ctr%s_c25.csv.gz" % (key, cfg, iou)))
        # Keep observations where both points gave a speed, and the vehicle is moving (>= 10 km/h).
        m = b.merge(c[["frame", "id", "v_est"]], on=["frame", "id"], suffixes=("", "_ctr"))
        m = m[m.v_est.notna() & m.v_est_ctr.notna() & (m.v_ref_kmh >= 10)]
        for grp, g in (("all", m), ("cars/vans/pickups", m[~m["class"].isin(TALL)]), ("trucks/semis/buses", m[m["class"].isin(TALL)])):
            if len(g) < 30:
                continue
            e0, e1 = g.v_est - g.v_ref_kmh, g.v_est_ctr - g.v_ref_kmh
            rows.append(dict(dataset=name, setup=lab, vehicles=grp, n=len(g),
                             mae_bottom=e0.abs().mean(), bias_bottom=e0.mean(),
                             mae_center=e1.abs().mean(), bias_center=e1.mean(),
                             rel_bias_center_pct=100 * (e1 / g.v_ref_kmh).mean()))
        # Also compare the two points by distance.
        edges = [0, 20, 40, 60, 80, 100] if key.startswith("tumtraf") else list(range(80, 261, 40))
        for bb, g in m.groupby(pd.cut(m.dist_m, edges), observed=True):
            brow.append(dict(dataset=name, setup=lab, bin="%d-%d" % (bb.left, bb.right), n=len(g),
                             mae_bottom=(g.v_est - g.v_ref_kmh).abs().mean(), mae_center=(g.v_est_ctr - g.v_ref_kmh).abs().mean()))
od = os.path.join(PROJ, "outputs/results/yolo11l/report")
t = pd.DataFrame(rows); t.round(2).to_csv(os.path.join(od, "point_ablation.csv"), index=False)
B = pd.DataFrame(brow); B.round(2).to_csv(os.path.join(od, "point_ablation_bins.csv"), index=False)
pd.set_option("display.width", 200)
print(t.round(2).to_string(index=False)); print(); print(B.round(2).to_string(index=False))
