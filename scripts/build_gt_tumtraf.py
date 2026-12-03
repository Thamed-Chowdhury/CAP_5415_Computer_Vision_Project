#!/usr/bin/env python3
"""Build the ground-truth table for one TUMTraf-V2X camera. The layout matches build_gt.py (I24-3D).

The table has one row per labelled object per frame. Frames are the label files in time order.
Positions x, y, z are in metres in the lidar frame. The other columns are as in build_gt.py.

Which objects are evaluated (in_mask = True):
  - vehicles only. Trailers are skipped, because the detector puts a truck and its trailer in one box.
  - the object is in front of the camera and inside the image.
  - the object is inside the labelled region. This region is the outline of all label positions in the split.
    It is saved as outputs/gt/tumtraf_<split>_<cam>_mask.png. Detections outside it are ignored.
Pedestrians and bicycles stay in the table with in_mask = False, so detections on them are ignored too.

Other steps:
  - A gap of more than 1 s between label frames starts a new sequence.
  - Labels are made at lidar time. The camera image can be up to 0.1 s earlier or later.
    So each box is moved to the image time, using the object's own speed.
  - Reference speed: fit straight lines to x(t) and y(t) over a 1 s window and combine them.
    We use both directions because vehicles turn at the intersection.

Usage: python scripts/build_gt_tumtraf.py [--split train] [--cam s110_camera_basler_south2_8mm] [--mask-from train]
Output: outputs/gt/tumtraf_<split>_<camera>_gt.csv.gz (camera is a short name such as south2)
"""
import argparse, glob, json, os, sys, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_gt import local_slope, occlusion
from check_calibration import corners, lidar_to_cam_P, LABELS, DATA

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COCO_MAP = {"CAR": "car", "VAN": "car", "EMERGENCY_VEHICLE": "car", "TRUCK": "truck", "TRAILER": "truck",
            "BUS": "bus", "MOTORCYCLE": "motorcycle", "BICYCLE": None, "PEDESTRIAN": None}
VEHICLE = {"CAR", "VAN", "EMERGENCY_VEHICLE", "TRUCK", "BUS", "MOTORCYCLE"}
IM_W, IM_H = 1920, 1200


def camera_center(P):
    """Return the camera centre in lidar coordinates. It is the null vector of the projection matrix P."""
    _, _, vt = np.linalg.svd(P)
    c = vt[-1]
    return c[:3] / c[3]


def load_frames(split, cam):
    """Read all label files of a split. Return one row per object per frame, with frame and sequence numbers."""
    rows = []
    files = sorted(glob.glob(os.path.join(DATA, split, LABELS, "*.json")))
    for fi, p in enumerate(files):
        F = next(iter(json.load(open(p))["openlabel"]["frames"].values()))
        fp = F["frame_properties"]
        img = [n for n in fp["image_file_names"] if cam in n]
        for uid, o in F["objects"].items():
            od = o["object_data"]
            rows.append(dict(t=float(fp["timestamp"]), image=img[0] if img else "", uuid=uid,
                             cls=od["type"], val=od["cuboid"]["val"]))
    df = pd.DataFrame(rows)
    ft = np.sort(df.t.unique())
    # Number the frames in time order.
    df["frame"] = np.searchsorted(ft, df.t)
    # A gap of more than 1 s starts a new sequence.
    seq = np.r_[0, np.cumsum(np.diff(ft) > 1.0)]
    df["seq"] = seq[df.frame]
    return df


def build(split, cam, win, min_n, time_shift=0.0, mask_from=None, save_mask=True):
    """Build the ground-truth table and the labelled-region mask. Return the table, the camera centre and the short
    camera name.
    """
    from PIL import Image, ImageDraw
    P = lidar_to_cam_P(cam)
    if P is None:
        raise SystemExit("no lidar_south -> %s projection" % cam)
    C = camera_center(P)
    df = load_frames(split, cam)
    df = df[np.abs([v[2] for v in df.val]) < 30].reset_index(drop=True)   # one corrupt TRAILER track (z = -42161)
    cor = np.stack([corners(v) for v in df.val])                          # [N,8,3], 0-3 bottom face
    # The labels are at lidar time; the camera image was taken up to ~0.1 s earlier or later. Move each box
    # to the image timestamp with the object's local velocity (same +-win/2 fit as the reference speed),
    # otherwise moving vehicles' projected boxes lag the image and fail IoU 0.5 (recall 0.34 at > 30 km/h
    # vs 0.65 for stopped vehicles before this correction).
    t_img = np.array([float(n.split("_")[0]) + float(n.split("_")[1]) * 1e-9 if n else np.nan for n in df.image])
    dt = np.nan_to_num(t_img - df.t.values) + time_shift
    fc0 = cor[:, :4].mean(1)
    vel = np.zeros((len(df), 2))
    uid = pd.factorize(df.uuid)[0]
    for (s_, i_), idx in pd.DataFrame({"s": df.seq, "i": uid}).groupby(["s", "i"]).indices.items():
        for k in (0, 1):
            vel[idx, k] = np.nan_to_num(local_slope(df.t.values[idx], fc0[idx, k], win, min_n=min_n))
    cor[:, :, :2] += (vel * dt[:, None])[:, None, :]
    # Project the 8 box corners into the image.
    uvw = np.concatenate([cor.reshape(-1, 3), np.ones((len(df) * 8, 1))], 1) @ P.T
    uv = (uvw[:, :2] / uvw[:, 2:3]).reshape(-1, 8, 2); depth = uvw[:, 2].reshape(-1, 8)
    # Keep only boxes that are fully in front of the camera.
    front = (depth > 0).all(1)
    raw = np.c_[uv.min(1), uv.max(1)]
    clip = raw.copy(); clip[:, [0, 2]] = clip[:, [0, 2]].clip(0, IM_W); clip[:, [1, 3]] = clip[:, [1, 3]].clip(0, IM_H)
    area = lambda b: (b[:, 2] - b[:, 0]).clip(0) * (b[:, 3] - b[:, 1]).clip(0)
    fc = cor[:, :4].mean(1)                                               # footprint centre (x, y, z)
    fuv = np.concatenate([fc, np.ones((len(df), 1))], 1) @ P.T
    out = pd.DataFrame({"frame": df.frame, "seq": df.seq, "t": df.t, "t_img": t_img, "image": df.image, "uuid": df.uuid,
                        "class": df.cls, "coco": df.cls.map(COCO_MAP),
                        "x": fc[:, 0], "y": fc[:, 1], "z": fc[:, 2],
                        "dist_m": np.hypot(fc[:, 0] - C[0], fc[:, 1] - C[1]),
                        "x1": clip[:, 0], "y1": clip[:, 1], "x2": clip[:, 2], "y2": clip[:, 3],
                        "trunc": 1 - area(clip) / np.maximum(area(raw), 1e-6),
                        "bx": fuv[:, 0] / fuv[:, 2], "by": fuv[:, 1] / fuv[:, 2]})
    out["id"] = pd.factorize(out.uuid)[0]
    inimg = front & (out.bx >= 0) & (out.bx < IM_W) & (out.by >= 0) & (out.by < IM_H)
    out.loc[~front, ["x1", "y1", "x2", "y2"]] = 0

    # labelled region: convex hull of projected footprints of in-image vehicle labels
    from scipy.spatial import ConvexHull
    pts = out.loc[inimg & out["class"].isin(VEHICLE), ["bx", "by"]].values
    hull = pts[ConvexHull(pts).vertices]
    m = Image.new("L", (IM_W, IM_H), 0)
    ImageDraw.Draw(m).polygon([tuple(p) for p in hull], fill=255)
    camshort = cam.split("_")[3]
    if mask_from:   # reuse another split's labelled region (val has only 100 frames, so its own hull is smaller)
        m = Image.open(os.path.join(PROJ, "outputs/gt", "tumtraf_%s_%s_mask.png" % (mask_from, camshort))).convert("L")
    mask = np.array(m)
    os.makedirs(os.path.join(PROJ, "outputs/gt"), exist_ok=True)
    if save_mask:   # sweeps (--out-suffix) must not overwrite the mask the main GT is scored with
        m.save(os.path.join(PROJ, "outputs/gt", "tumtraf_%s_%s_mask.png" % (split, camshort)))
    u = out.bx.clip(0, IM_W - 1).round().astype(int); v = out.by.clip(0, IM_H - 1).round().astype(int)
    out["in_mask"] = inimg & (mask[v, u] > 0) & out["class"].isin(VEHICLE)

    # occlusion by nearer objects (front-facing boxes only)
    out["occ"] = 0.0
    for f, idx in out.groupby("frame").indices.items():
        idx = idx[front[idx]]
        if len(idx) > 1:
            out.loc[out.index[idx], "occ"] = occlusion(out[["x1", "y1", "x2", "y2"]].values[idx] / 1.0,
                                                       out.dist_m.values[idx])
    # Reference speed: combine the speed in x and in y. Each sequence and object is fitted on its own.
    out["v_ref_kmh"] = np.nan
    for (s, i), idx in out.groupby(["seq", "id"]).indices.items():
        vx = local_slope(out.t.values[idx], out.x.values[idx], win, min_n=min_n)
        vy = local_slope(out.t.values[idx], out.y.values[idx], win, min_n=min_n)
        out.loc[out.index[idx], "v_ref_kmh"] = np.hypot(vx, vy) * 3.6
    return out, C, camshort


def main():
    """Read the options, build the table, save it, and print a short summary."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--cam", default="s110_camera_basler_south2_8mm")
    ap.add_argument("--win", type=float, default=1.0)
    ap.add_argument("--min-n", type=int, default=6, help="10 Hz labels: 6 samples in a 1 s window")
    ap.add_argument("--time-shift", type=float, default=0.0,
                    help="extra constant label latency (s) added before moving boxes to the image time")
    ap.add_argument("--out-suffix", default="", help="suffix for the output file name (sweeps)")
    ap.add_argument("--mask-from", default=None, help="use this split's labelled-region mask (e.g. train for val)")
    a = ap.parse_args()
    gt, C, cs = build(a.split, a.cam, a.win, a.min_n, a.time_shift, a.mask_from, save_mask=not a.out_suffix)
    p = os.path.join(PROJ, "outputs/gt", "tumtraf_%s_%s_gt%s.csv.gz" % (a.split, cs, a.out_suffix))
    gt.to_csv(p, index=False, float_format="%.4f")
    e = gt[gt.in_mask]
    print("%s %s: camera at (%.1f, %.1f, %.1f) m; %d rows, %d frames, %d seqs, %d evaluated boxes -> %s"
          % (a.split, cs, *C, len(gt), gt.frame.nunique(), gt.seq.nunique(), len(e), p))
    print("evaluated: dist p50/p90/max %s m; v_ref valid %.0f%%, median %.1f km/h"
          % (np.percentile(e.dist_m, [50, 90, 100]).round(0), 100 * e.v_ref_kmh.notna().mean(), e.v_ref_kmh.median()))
    print(e.groupby(pd.cut(e.dist_m, range(0, 201, 20))).agg(n=("id", "size"), ids=("id", "nunique"),
          h_px=("y2", lambda s: (s - e.loc[s.index, "y1"]).median())).to_string())


if __name__ == "__main__":
    main()
