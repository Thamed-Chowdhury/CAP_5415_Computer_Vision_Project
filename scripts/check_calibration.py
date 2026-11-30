#!/usr/bin/env python3
"""Project TUMTraf-V2X 3D labels (s110_lidar_ouster_south frame) into the roadside
cameras with the dev-kit calibration, and save overlay images for a visual check.

  python scripts/check_calibration.py --split train --frames 0 400 799
"""
import argparse, glob, json, os
import numpy as np
from PIL import Image, ImageDraw

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = PROJ + "/data/tumtraf_v2x"
CALIB = PROJ + "/third_party/devkit/calib"
LABELS = "labels_point_clouds/s110_lidar_ouster_south_and_vehicle_lidar_robosense_registered"
CAMS = {  # camera -> calibration file (the R4 file exists only for south1)
    "s110_camera_basler_south1_8mm": "s110_camera_basler_south1_8mm_R4.json",
    "s110_camera_basler_south2_8mm": "s110_camera_basler_south2_8mm.json",
    "s110_camera_basler_north_8mm": "s110_camera_basler_north_8mm.json",
    "s110_camera_basler_east_8mm": "s110_camera_basler_east_8mm.json",
}
EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
         (0, 4), (1, 5), (2, 6), (3, 7)]
COLORS = {"CAR": "lime", "VAN": "cyan", "TRUCK": "orange", "TRAILER": "yellow",
          "BUS": "red", "PEDESTRIAN": "magenta", "BICYCLE": "blue", "MOTORCYCLE": "blue"}


# south1 was re-aimed for R04 (TUMTraf-V2X). Its calib JSON still holds the R02 (TUMTraf-I)
# matrix; the R04 one is hard-coded in devkit src/utils/vis_utils.py get_projection_matrix().
SOUTH1_R04_K = np.array([[-1301.42, 0, 940.389], [0, -1299.94, 674.417], [0, 0, 1]])
SOUTH1_R04_E = np.array([[-0.41205, 0.910783, -0.0262516, 15.0787],
                         [0.453777, 0.230108, 0.860893, 2.52926],
                         [0.790127, 0.342818, -0.508109, 3.67868]])


def lidar_to_cam_P(cam):
    if cam == "s110_camera_basler_south1_8mm":
        return SOUTH1_R04_K @ SOUTH1_R04_E
    f = os.path.join(CALIB, CAMS[cam])
    if not os.path.exists(f):   # no dev-kit clone: use the saved projection (identical for the south cameras)
        saved = json.load(open(os.path.join(PROJ, "data/calibration_v2x_south_cams.json")))["cameras"]
        return np.array(saved[cam]["P_lidar_south_to_image"]) if cam in saved else None
    c = json.load(open(f))
    P = np.array(c.get("projection_from_s110_lidar_ouster_south") or [])
    return P if P.shape == (3, 4) else None


def corners(val):
    x, y, z, qx, qy, qz, qw, l, w, h = val
    R = np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])
    s = np.array([[1, 1, -1], [1, -1, -1], [-1, -1, -1], [-1, 1, -1],
                  [1, 1, 1], [1, -1, 1], [-1, -1, 1], [-1, 1, 1]]) * [l / 2, w / 2, h / 2]
    return s @ R.T + [x, y, z]  # 8x3, first 4 = bottom face


def project(P, pts):
    uvw = np.c_[pts, np.ones(len(pts))] @ P.T
    return uvw[:, :2] / uvw[:, 2:3], uvw[:, 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--frames", type=int, nargs="+", default=[0])
    ap.add_argument("--out", default=PROJ + "/outputs/calib_check")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(DATA, a.split, LABELS, "*.json")))
    for fi in a.frames:
        F = next(iter(json.load(open(files[fi]))["openlabel"]["frames"].values()))
        imgs = {n.split("_", 2)[2][:-4]: n for n in F["frame_properties"]["image_file_names"]}
        for cam in CAMS:
            P = lidar_to_cam_P(cam)
            if P is None or cam not in imgs:
                print("frame %d %s: no lidar_south->camera projection" % (fi, cam)); continue
            im = Image.open(os.path.join(DATA, a.split, "images", cam, imgs[cam])).convert("RGB")
            W, H = im.size
            d = ImageDraw.Draw(im)
            n_in = 0
            for o in F["objects"].values():
                od = o["object_data"]
                uv, depth = project(P, corners(od["cuboid"]["val"]))
                if (depth <= 0).any():
                    continue
                if not ((uv[:, 0] > 0) & (uv[:, 0] < W) & (uv[:, 1] > 0) & (uv[:, 1] < H)).any():
                    continue
                n_in += 1
                col = COLORS.get(od["type"], "white")
                for i, j in EDGES:
                    d.line([tuple(uv[i]), tuple(uv[j])], fill=col, width=2)
            out = os.path.join(a.out, "%s_f%03d_%s.jpg" % (a.split, fi, cam))
            im.resize((W // 2, H // 2)).save(out, quality=85)
            print("frame %d %-31s %3d boxes in view -> %s" % (fi, cam, n_in, out))


if __name__ == "__main__":
    main()
