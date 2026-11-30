#!/usr/bin/env python3
"""Track saved detections with Ultralytics ByteTrack and estimate each track's speed.

Per frame: detections (outputs/dets/...) -> BYTETracker -> track boxes. Per track: box bottom-centre
-> road plane (i24_tools.im_to_road: homography + curvature) -> x(t) with the camera's corrected
timestamps -> speed = |slope| of a least-squares line over +-W/2 s (same estimator and window as the
reference speed in build_gt.py). A speed is valid only if the window holds >= MIN_N track points
spanning >= 0.6 W, so short or fragmented tracks give no estimate (this defines coverage).

Output: outputs/tracks/<model>/scene{S}_{cam}_{config}.csv.gz with
  frame, t, tid, x1, y1, x2, y2, score, cls, rx, ry (ground, metres), v_kmh (NaN if not valid)
and the tracking time per frame in ms printed.

Usage: python scripts/track_speed.py --scene 1 --config full640 [--tracker bytetrack.yaml] [--win 1.0]
"""
import argparse, os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import datasets as DS
from build_gt import local_slope

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def make_tracker(cfg_name, frame_rate=30):
    from ultralytics.utils import IterableSimpleNamespace, YAML
    from ultralytics.utils.checks import check_yaml
    from ultralytics.trackers.track import TRACKER_MAP
    cfg = IterableSimpleNamespace(**YAML.load(check_yaml(cfg_name)))
    return TRACKER_MAP[cfg.tracker_type](args=cfg)


def run_tracker(dets, n_frames, tracker_cfg, seq=None, im_hw=(2160, 3840)):
    """Track frame by frame; a new tracker is started whenever seq[frame] changes (TUMTraf sequences).
    Track ids are made unique across sequences (seq * 100000 + id)."""
    from ultralytics.engine.results import Boxes
    trk, cur = make_tracker(tracker_cfg), None
    by_f = {int(f): i for f, i in pd.Series(np.arange(len(dets))).groupby(dets[:, 0].astype(int)).groups.items()} if len(dets) else {}
    rows, ms = [], []
    for f in range(n_frames):
        idx = by_f.get(f)
        d = dets[np.asarray(idx)][:, 1:7] if idx is not None else np.zeros((0, 6), np.float32)
        if seq is not None and seq[f] != cur:
            trk, cur = make_tracker(tracker_cfg), seq[f]
        b = Boxes(d.astype(np.float32), im_hw)
        s = time.perf_counter()
        out = trk.update(b, None)        # [M, 8] x1,y1,x2,y2,id,score,cls,idx
        ms.append((time.perf_counter() - s) * 1e3)
        for o in out:
            rows.append((f, int(o[4]) + (0 if cur is None else int(cur) * 100000), *o[:4], o[5], int(o[6])))
    tr = pd.DataFrame(rows, columns=["frame", "tid", "x1", "y1", "x2", "y2", "score", "cls"])
    return tr, np.asarray(ms)


def add_speed(tr, ds, win, min_n, point="bottom"):
    """Bottom-centre -> ground (metres); speed from local linear fits over +-win/2 s:
    'along' = |dx/dt| (I24, x runs along the road), '2d' = |(dx/dt, dy/dt)| (TUMTraf intersection)."""
    tr["t"] = ds.timestamps()[tr.frame.values]
    # 'bottom' = bottom-centre of the box (closest box point to the road; the default);
    # 'center' = box centre (ablation: it is above the road, so the ground homography misplaces it)
    v_img = tr.y2 if point == "bottom" else (tr.y1 + tr.y2) / 2
    road = ds.road(np.c_[(tr.x1 + tr.x2) / 2, v_img])
    tr["rx"], tr["ry"] = road[:, 0], road[:, 1]
    tr["v_kmh"] = np.nan
    for tid, idx in tr.groupby("tid").indices.items():
        vx = local_slope(tr.t.values[idx], tr.rx.values[idx], win, min_n=min_n)
        if ds.speed_mode == "2d":
            vx = np.hypot(vx, local_slope(tr.t.values[idx], tr.ry.values[idx], win, min_n=min_n))
        tr.loc[tr.index[idx], "v_kmh"] = np.abs(vx) * 3.6
    return tr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", type=int, default=None, help="I24-3D scene (or use --ds)")
    ap.add_argument("--cam", default="p1c1")
    ap.add_argument("--ds", default=None, help="dataset spec, e.g. tumtraf:train:south2 (datasets.py)")
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", default="yolo11l")
    ap.add_argument("--tracker", default="bytetrack.yaml")
    ap.add_argument("--win", type=float, default=1.0)
    ap.add_argument("--min-n", type=int, default=None, help="default: dataset's (I24 10 at 30 Hz, TUMTraf 6 at 10 Hz)")
    ap.add_argument("--tag", default="", help="suffix for the output file (tuning runs)")
    ap.add_argument("--point", default="bottom", choices=["bottom", "center"],
                    help="which box point is mapped to the road for speed (default bottom-centre)")
    a = ap.parse_args()

    ds = DS.get(a.ds, a.scene, a.cam)
    z = np.load(os.path.join(PROJ, "outputs/dets", a.model, "%s_%s.npz" % (ds.key, a.config)))
    dets, n_frames = z["dets"], len(z["ms"])
    seq = ds.seq()
    tr, ms = run_tracker(dets, n_frames, a.tracker, seq if seq.max() > 0 else None, (ds.H, ds.W))
    tr = add_speed(tr, ds, a.win, a.min_n or ds.min_n, a.point)
    od = os.path.join(PROJ, "outputs/tracks", a.model)
    os.makedirs(od, exist_ok=True)
    p = os.path.join(od, "%s_%s%s.csv.gz" % (ds.key, a.config, a.tag))
    tr[["frame", "t", "tid", "x1", "y1", "x2", "y2", "score", "cls", "rx", "ry", "v_kmh"]].to_csv(
        p, index=False, float_format="%.3f")
    np.save(p.replace(".csv.gz", "_trackms.npy"), ms)
    print("%s: %d track boxes, %d tracks, %.1f%% with speed, tracker %.2f ms/frame -> %s"
          % (a.config, len(tr), tr.tid.nunique(), 100 * tr.v_kmh.notna().mean(), ms.mean(), p))


if __name__ == "__main__":
    main()
