#!/usr/bin/env python3
"""Build the ground-truth table for one I24-3D camera (camera p1c1 by default).

The table has one row per labelled vehicle per frame. The main columns are:
  frame          video frame (label frame + --frame-offset)
  label_frame    frame number in the original labels
  t              time of the frame in seconds
  id, class      vehicle id and class; coco is the matching detector class (car or truck)
  x, y           road position in feet; x is the back of the vehicle
  dist_m         ground distance from the camera pole to the centre of the vehicle, in metres
  x1, y1, x2, y2 2D box around the projected 3D box, in 4K pixels
  trunc          part of the box that falls outside the image
  bx, by         centre of the vehicle footprint in the image
  in_mask        True if the vehicle is inside the labelled region
  occ            part of the box hidden by nearer vehicles
  v_ref_kmh      reference speed in km/h, from the labelled positions
  v_spl_kmh      speed from the dataset's smoothed tracks, used only as a check

Reference speed: we fit a straight line to the labelled positions over a 1 s window.
The slope of the line is the speed. The window needs at least 10 positions that cover 0.6 s.
The speed estimator in track_speed.py uses the same rule, so both are smoothed in the same way.

Usage: python scripts/build_gt.py --scene 1 [--cam p1c1] [--win 1.0] [--frame-offset 1]
Output: outputs/gt/scene{S}_{cam}_gt.csv.gz
"""
import argparse, json, os, sys, warnings
import numpy as np
warnings.filterwarnings("ignore", category=RuntimeWarning)
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import i24_tools as T

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COCO_MAP = {"sedan": "car", "midsize": "car", "pickup": "car", "van": "car",
            "semi": "truck", "truck": "truck"}
W4K, H4K = 3840, 2160


def local_slope(t, x, win, min_n=10, min_span_frac=0.6):
    """Return the speed dx/dt at every sample.

    For each sample, fit a straight line to all samples within +-win/2 seconds. The slope is the speed.
    If the window has fewer than min_n samples, or covers less than min_span_frac of the window, the result is NaN.
    """
    t = np.asarray(t, float); x = np.asarray(x, float)
    o = np.argsort(t); t, x = t[o], x[o]
    v = np.full(len(t), np.nan)
    lo = np.searchsorted(t, t - win / 2, "left")
    hi = np.searchsorted(t, t + win / 2, "right")
    for i in range(len(t)):
        a, b = lo[i], hi[i]
        if b - a < min_n or t[b - 1] - t[a] < min_span_frac * win:
            continue
        tt = t[a:b] - t[a:b].mean()
        v[i] = (tt * (x[a:b] - x[a:b].mean())).sum() / (tt * tt).sum()
    out = np.empty_like(v); out[o] = v
    return out


def occlusion(boxes, dist):
    """Return how much of each box is hidden by boxes of nearer vehicles (0 to 1).

    To keep it fast, the boxes are drawn on a grid 8 times smaller than the image.
    """
    n = len(boxes)
    occ = np.zeros(n)
    if n < 2:
        return occ
    s = 8.0
    b = np.round(boxes / s).astype(int)
    order = np.argsort(dist)
    for k, i in enumerate(order):
        x1, y1, x2, y2 = b[i]
        if x2 <= x1 or y2 <= y1:
            continue
        cov = np.zeros((y2 - y1, x2 - x1), bool)
        for j in order[:k]:
            a1, c1, a2, c2 = b[j]
            ix1, iy1, ix2, iy2 = max(x1, a1), max(y1, c1), min(x2, a2), min(y2, c2)
            if ix2 > ix1 and iy2 > iy1:
                cov[iy1 - y1:iy2 - y1, ix1 - x1:ix2 - x1] = True
        occ[i] = cov.mean()
    return occ


def build(scene, cam, win, frame_offset=0):
    """Build the ground-truth table of one scene and camera. See the top of this file for the columns."""
    import cv2
    hg = T.load_hg(scene)
    ann = T.load_annotations(scene)
    a = ann[ann.camera == cam].copy().reset_index(drop=True)
    ts = pd.read_csv(os.path.join(T.ROOT, "data/ts/scene%d_ts.csv" % scene)).set_index("frame")[cam]
    # Use the camera's own timestamps.
    a["t"] = ts.loc[a.frame].values
    a["label_frame"] = a.frame
    a["frame"] = a.frame + frame_offset   # video frame showing this label (see check_offset.py)

    # 2D boxes from projected 3D corners (4K)
    st = a[["x", "y", "l", "w", "h", "direction"]].values
    cor = T.project_states(st, hg, cam, (W4K, H4K))
    raw = np.c_[cor.min(1), cor.max(1)]
    clip = raw.copy()
    clip[:, [0, 2]] = clip[:, [0, 2]].clip(0, W4K)
    clip[:, [1, 3]] = clip[:, [1, 3]].clip(0, H4K)
    area = lambda b: (b[:, 2] - b[:, 0]).clip(0) * (b[:, 3] - b[:, 1]).clip(0)
    a[["x1", "y1", "x2", "y2"]] = clip
    a["trunc"] = 1 - area(clip) / np.maximum(area(raw), 1e-6)

    # footprint centre: mean of the 4 bottom corners (projected)
    # Footprint centre = mean of the 4 ground corners.
    a["bx"], a["by"] = cor[:, :4, 0].mean(1), cor[:, :4, 1].mean(1)
    a["cx_ft"] = a.x + a.direction * a.l / 2
    # Distance is measured from the point on the road below the camera.
    nx, ny = T.camera_nadir(hg, cam)
    a["dist_m"] = np.hypot(a.cx_ft - nx, a.y - ny) * T.FT2M

    # The mask is at 1080p, so divide 4K pixel positions by 2.
    mask = cv2.imread(os.path.join(T.ROOT, "data/mask/scene%d/%s_mask_1080.png" % (scene, cam)), 0)
    u = (a.bx / 2).round().astype(int).clip(0, mask.shape[1] - 1)
    v = (a.by / 2).round().astype(int).clip(0, mask.shape[0] - 1)
    inside = (a.bx >= 0) & (a.bx < W4K) & (a.by >= 0) & (a.by < H4K)
    a["in_mask"] = inside & (mask[v, u] > 0)

    a["coco"] = a["class"].map(COCO_MAP)

    # occlusion by nearer vehicles, per frame
    a["occ"] = 0.0
    for f, idx in a.groupby("frame").indices.items():
        a.loc[a.index[idx], "occ"] = occlusion(clip[idx], a.dist_m.values[idx])

    # reference speed from the labelled positions (per id, camera timestamps)
    a["v_ref_kmh"] = np.nan
    for i, idx in a.groupby("id").indices.items():
        vx = local_slope(a.t.values[idx], a.x.values[idx], win)
        a.loc[a.index[idx], "v_ref_kmh"] = np.abs(vx) * T.FT2M * 3.6

    # cross-check: speed from spl_obj at the same timestamps
    a["v_spl_kmh"] = np.nan
    # Load the dataset's smoothed tracks (spl_obj). We only use them to check our speeds.
    objs = {e["id"]: e for e in json.load(open(os.path.join(T.ROOT, "data/spl_obj/scene%d_splobj.json" % scene)))}
    for i, idx in a.groupby("id").indices.items():
        e = objs.get(i)
        if e is None:
            continue
        tt, xx = np.asarray(e["timestamp"]), np.asarray(e["x_position"])
        if len(tt) < 3:
            continue
        vv = np.gradient(xx, tt)
        q = a.t.values[idx]
        ok = (q >= tt[0]) & (q <= tt[-1])
        a.loc[a.index[idx[ok]], "v_spl_kmh"] = np.abs(np.interp(q[ok], tt, vv)) * T.FT2M * 3.6

    cols = ["frame", "label_frame", "t", "id", "class", "coco", "direction", "gen", "x", "y", "l", "w", "h", "cx_ft",
            "dist_m", "x1", "y1", "x2", "y2", "trunc", "bx", "by", "in_mask", "occ", "v_ref_kmh", "v_spl_kmh"]
    return a[cols]


def main():
    """Read the options, build the table, save it, and print a short summary."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", type=int, required=True)
    ap.add_argument("--cam", default="p1c1")
    ap.add_argument("--win", type=float, default=1.0, help="speed fit window (s)")
    ap.add_argument("--frame-offset", type=int, default=0,
                    help="video frame = label frame + offset (measured with check_offset.py)")
    ap.add_argument("--out", default=os.path.join(PROJ, "outputs/gt"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    gt = build(a.scene, a.cam, a.win, a.frame_offset)
    out = os.path.join(a.out, "scene%d_%s_gt.csv.gz" % (a.scene, a.cam))
    gt.to_csv(out, index=False, float_format="%.4f")
    m = gt.in_mask
    print("scene %d %s: %d rows, %d frames, %d ids, in_mask %.1f%% -> %s"
          % (a.scene, a.cam, len(gt), gt.frame.nunique(), gt.id.nunique(), 100 * m.mean(), out))
    d = gt[m & gt.v_ref_kmh.notna() & gt.v_spl_kmh.notna()]
    if len(d):
        e = (d.v_ref_kmh - d.v_spl_kmh).abs()
        print("v_ref vs v_spl |diff| km/h: median %.2f  p90 %.2f  (n=%d)" % (e.median(), e.quantile(.9), len(d)))
    print("v_ref valid: %.1f%%, median speed %.1f km/h" % (100 * gt.v_ref_kmh.notna().mean(), gt.v_ref_kmh.median()))


if __name__ == "__main__":
    main()
