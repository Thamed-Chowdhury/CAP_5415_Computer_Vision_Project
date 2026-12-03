#!/usr/bin/env python3
"""Small tools for the I24-3D dataset. They need only NumPy, pandas and OpenCV.

The projection code follows the official dataset code (third_party/i24_3d_code/homography.py).
A vehicle state (x, y, l, w, h, direction) is given in feet on the road. We turn it into 8 corners
of a 3D box and project them into the 4K image.

Command-line use:
  python i24_tools.py frame   --scene 1 --cam p1c1 --frame 0      # draw the labels on one frame
  python i24_tools.py cameras --scene 1                           # print each camera's position and range
  python i24_tools.py clip    --scene 1 --cam p1c1 --start 0 --n 300   # write a labelled video clip
"""
import argparse, json, os
import numpy as np
import pandas as pd

ROOT = os.environ.get("I24_ROOT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "i24_3d"))
FT2M = 0.3048
WB_Y = 60.0  # feet: boxes with y > 60 use the WB calibration (as in homography.py)
HG_RES = (1920, 1080)  # P / H / corr_pts are in 1080p pixels; videos are 3840x2160


def load_hg(scene):
    """Load the calibration of one scene. It has one set for eastbound (EB) and one for westbound (WB) lanes."""
    hg = json.load(open(os.path.join(ROOT, "data/hg/scene%d_hg.json" % scene)))
    for d in hg.values():
        for c in d.values():
            for k in ("P", "H", "H_inv", "corr_pts", "space_pts"):
                c[k] = np.asarray(c[k], float)
            c["P"] = c["P"].reshape(3, 4)
    return hg


def load_annotations(scene):
    """Load the label table of one scene."""
    return pd.read_csv(os.path.join(ROOT, "data/obj/scene%d_annotations.csv" % scene))


def state_to_corners(s):
    """Turn vehicle states into 3D box corners.

    Input: an array of rows (x, y, l, w, h, direction) in feet. Output: 8 corners per vehicle.
    x is the BACK of the vehicle. The front is at x + direction * length.
    Corners 0-3 are on the ground. Corners 4-7 are on the roof.
    """
    s = np.asarray(s, float)
    x, y, l, w, h, d = s.T
    c = np.zeros((len(s), 8, 3))
    c[:, [0, 1, 4, 5], 0] = (x + d * l)[:, None]
    c[:, [2, 3, 6, 7], 0] = x[:, None]
    c[:, [0, 2, 4, 6], 1] = (y - d * w / 2)[:, None]
    c[:, [1, 3, 5, 7], 1] = (y + d * w / 2)[:, None]
    c[:, 4:8, 2] = -h[:, None]
    return c


def corners_to_image(corners, cam_hg, direction_key):
    """Project 3D box corners into the image.

    The result is in 1080p pixels, because the calibration was made at 1080p.
    The road is slightly curved, so we shift y by the curve first, as the official code does.
    """
    pts = corners.copy()
    p2, p1, p0 = cam_hg["curve"]
    back = (pts[:, 2, 0] + pts[:, 3, 0]) / 2
    off = back ** 2 * p2 + back * p1 + p0
    if direction_key == "WB":
        off = off - cam_hg["space_pts"][0][1]
    pts[:, :, 1] += off[:, None]
    X = np.concatenate([pts.reshape(-1, 3), np.ones((pts.shape[0] * 8, 1))], 1)
    uvw = X @ cam_hg["P"].T
    return (uvw[:, :2] / uvw[:, 2:3]).reshape(-1, 8, 2)


def project_states(states, hg, cam, im_size=(3840, 2160)):
    """Project vehicle states into an image of size im_size.

    Each box uses the eastbound or westbound calibration, chosen by its y position.
    """
    states = np.asarray(states, float)
    out = np.zeros((len(states), 8, 2))
    for key, m in (("EB", states[:, 1] <= WB_Y), ("WB", states[:, 1] > WB_Y)):
        if m.any() and cam in hg[key]:
            out[m] = corners_to_image(state_to_corners(states[m]), hg[key][cam], key)
    return out * [im_size[0] / HG_RES[0], im_size[1] / HG_RES[1]]


def camera_nadir(hg, cam, key="EB"):
    """Return the road point straight below the camera, in feet.

    We find it by mapping the vertical vanishing point to the road.
    Note: P is not a normal metric camera matrix, so we cannot take its null vector.
    """
    c = hg[key][cam]
    v = c["H"] @ np.array([c["vps"][2][0], c["vps"][2][1], 1.0])
    return v[:2] / v[2]


def im_to_road(uv, hg, cam, im_size=(3840, 2160)):
    """Map image points on the road surface to road coordinates (x, y) in feet.

    This is the inverse of the projection: apply the homography H, then remove the curve offset.
    Points with y > 60 ft are on the westbound side, so they are mapped again with the westbound calibration.
    """
    # Scale the points to 1080p, the resolution of the calibration.
    uv = np.asarray(uv, float).reshape(-1, 2) * [HG_RES[0] / im_size[0], HG_RES[1] / im_size[1]]
    X = np.c_[uv, np.ones(len(uv))]

    def one(key):
        """Map all points with the calibration of one direction (EB or WB)."""
        c = hg[key][cam]
        g = X @ c["H"].T
        xy = g[:, :2] / g[:, 2:3]
        p2, p1, p0 = c["curve"]
        off = xy[:, 0] ** 2 * p2 + xy[:, 0] * p1 + p0
        if key == "WB":
            off = off - c["space_pts"][0][1]
        xy[:, 1] -= off
        return xy

    out = one("EB")
    wb = out[:, 1] > WB_Y
    if wb.any() and cam in hg["WB"]:
        out[wb] = one("WB")[wb]
    return out


def read_frame(video, idx):
    """Read one frame of a video. Raise an error if the frame does not exist."""
    import cv2
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, im = cap.read()
    cap.release()
    if not ok:
        raise IOError("cannot read frame %d of %s" % (idx, video))
    return im


EDGES = [(0, 1), (1, 3), (3, 2), (2, 0), (4, 5), (5, 7), (7, 6), (6, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


def draw(im, df, hg, cam, nadir=None):
    """Draw the 3D label boxes of one frame. Eastbound is green and westbound is orange."""
    import cv2
    if len(df) == 0:
        return im
    boxes = project_states(df[["x", "y", "l", "w", "h", "direction"]].values, hg, cam,
                           (im.shape[1], im.shape[0]))
    for (_, r), b in zip(df.iterrows(), boxes):
        col = (0, 255, 0) if r.direction == 1 else (0, 165, 255)   # EB green, WB orange (BGR)
        b = b.astype(int)
        for i, j in EDGES:
            cv2.line(im, tuple(b[i]), tuple(b[j]), col, 3)
        lab = "%d %s" % (r.id, r["class"])
        if nadir is not None:
            lab += " %.0fm" % (np.hypot(r.x - nadir[0], r.y - nadir[1]) * FT2M)
        cv2.putText(im, lab, tuple(b[4]), cv2.FONT_HERSHEY_SIMPLEX, 1.0, col, 2)
    return im


def main():
    """Command-line entry point. See the top of this file for the commands."""
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["frame", "cameras", "clip"])
    ap.add_argument("--scene", type=int, default=1)
    ap.add_argument("--cam", default="p1c1")
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--out", default=os.path.join(ROOT, "viz"))
    a = ap.parse_args()
    import cv2
    hg = load_hg(a.scene)
    ann = load_annotations(a.scene)
    os.makedirs(a.out, exist_ok=True)
    video = os.path.join(ROOT, "video/scene%d/%s.mp4" % (a.scene, a.cam))

    # Print where each camera stands and how far away its labelled vehicles are.
    if a.cmd == "cameras":
        rows = []
        for cam in sorted(hg["EB"]):
            nx, ny = camera_nadir(hg, cam)
            sub = ann[ann.camera == cam]
            d = np.hypot(sub.x - nx, sub.y - ny) * FT2M
            if len(d):
                rows.append((cam, nx, len(sub), *np.percentile(d, [5, 50, 95]), d.max(), 100 * (d > 200).mean()))
        print(pd.DataFrame(rows, columns=["cam", "nadir_x_ft", "boxes", "p5_m", "p50_m", "p95_m", "max_m", "pct_gt200m"])
              .round(1).to_string(index=False))
        return

    nadir = camera_nadir(hg, a.cam)
    if a.cmd == "frame":
        im = read_frame(video, a.frame)
        sub = ann[(ann.frame == a.frame) & (ann.camera == a.cam)]
        im = draw(im, sub, hg, a.cam, nadir)
        out = os.path.join(a.out, "scene%d_%s_f%04d.jpg" % (a.scene, a.cam, a.frame))
        cv2.imwrite(out, cv2.resize(im, (1920, 1080)), [cv2.IMWRITE_JPEG_QUALITY, 85])
        print("%d labelled boxes -> %s" % (len(sub), out))
    else:
        cap = cv2.VideoCapture(video)
        cap.set(cv2.CAP_PROP_POS_FRAMES, a.start)
        out = os.path.join(a.out, "scene%d_%s_%04d-%04d.mp4" % (a.scene, a.cam, a.start, a.start + a.n))
        vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), 30, (1920, 1080))
        g = dict(tuple(ann[ann.camera == a.cam].groupby("frame")))
        for f in range(a.start, a.start + a.n):
            ok, im = cap.read()
            if not ok:
                break
            im = draw(im, g.get(f, ann.iloc[:0]), hg, a.cam, nadir)
            vw.write(cv2.resize(im, (1920, 1080)))
        vw.release()
        print("wrote", out)


if __name__ == "__main__":
    main()
