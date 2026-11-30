"""Dataset adapters so detect / track_speed / evaluate run unchanged on I24-3D and TUMTraf-V2X.

Spec strings (the --ds option; I24 scripts may still pass --scene N):
  i24:<scene>[:<cam>]            e.g. i24:1  (camera p1c1)
  tumtraf:<split>:<cam short>    e.g. tumtraf:train:south2

Every adapter provides
  key                 file stem for outputs (I24: scene1_p1c1, TUMTraf: tumtraf_train_south2)
  W, H, fps
  gt_path             ground-truth table (build_gt.py / build_gt_tumtraf.py)
  n_frames            number of frames to process
  frames()            yields (frame index, BGR image) in order
  mask_full()         labelled-region mask at full image resolution (uint8, nonzero = labelled)
  timestamps()        array t[frame] in seconds
  seq()               array seq[frame] (tracker is reset when it changes)
  road(uv)            image points [N,2] -> ground-plane coordinates in METRES
  dist(uv)            image points -> ground distance from the camera (m)
  speed_mode          'along' (I24: x along the road) or '2d' (TUMTraf: intersection, vehicles turn)
  min_n               minimum samples in the speed window (scaled to the frame rate)
  edges               distance-bin edges (m)
"""
import json, os
import numpy as np
import pandas as pd

import i24_tools as T

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class I24:
    W, H, fps = 3840, 2160, 30
    speed_mode, min_n = "along", 10
    edges = list(range(60, 281, 20))

    def __init__(self, scene, cam="p1c1"):
        self.scene, self.cam = int(scene), cam
        self.key = "scene%d_%s" % (self.scene, cam)
        self.gt_path = os.path.join(PROJ, "outputs/gt", self.key + "_gt.csv.gz")
        self.hg = T.load_hg(self.scene)
        self.nadir = T.camera_nadir(self.hg, cam)
        ann = T.load_annotations(self.scene)
        self.n_frames = int(ann[ann.camera == cam].frame.max()) + 1

    def frames(self, last=None):
        import cv2
        cap = cv2.VideoCapture(os.path.join(T.ROOT, "video/scene%d/%s.mp4" % (self.scene, self.cam)))
        for f in range(self.n_frames if last is None else last + 1):
            ok, im = cap.read()
            if not ok:
                print("video ended at frame", f); return
            yield f, im

    def mask_full(self):
        import cv2
        return cv2.imread(os.path.join(T.ROOT, "data/mask/scene%d/%s_mask.png" % (self.scene, self.cam)), 0)

    def timestamps(self):
        ts = pd.read_csv(os.path.join(T.ROOT, "data/ts/scene%d_ts.csv" % self.scene)).set_index("frame")[self.cam]
        return ts.reindex(range(int(ts.index.max()) + 1)).interpolate().values

    def seq(self):
        return np.zeros(len(self.timestamps()), int)

    def road(self, uv):
        return T.im_to_road(uv, self.hg, self.cam, (self.W, self.H)) * T.FT2M

    def dist(self, uv):
        r = self.road(uv)
        return np.hypot(r[:, 0] - self.nadir[0] * T.FT2M, r[:, 1] - self.nadir[1] * T.FT2M)


class TumTraf:
    W, H, fps = 1920, 1200, 10
    speed_mode, min_n = "2d", 6
    edges = list(range(0, 141, 20))
    CAMS = {"south1": "s110_camera_basler_south1_8mm", "south2": "s110_camera_basler_south2_8mm"}

    def __init__(self, split="train", cam="south2"):
        self.split, self.short, self.cam = split, cam, self.CAMS[cam]
        self.key = "tumtraf_%s_%s" % (split, cam)
        self.gt_path = os.path.join(PROJ, "outputs/gt", self.key + "_gt.csv.gz")
        gt = pd.read_csv(self.gt_path, usecols=["frame", "seq", "t", "image"])
        fr = gt.groupby("frame").first()
        self.n_frames = int(fr.index.max()) + 1
        self._t, self._seq, self._img = fr.t.values, fr.seq.values, fr.image.values
        c = json.load(open(os.path.join(PROJ, "data/calibration_v2x_south_cams.json")))["cameras"][self.cam]
        self.Hroad = np.asarray(c["H_image_to_road"], float)
        P = np.asarray(c["P_lidar_south_to_image"], float)
        v = np.linalg.svd(P)[2][-1]
        self.C = v[:3] / v[3]

    def frames(self, last=None):
        import cv2
        d = os.path.join(PROJ, "data/tumtraf_v2x", self.split, "images", self.cam)
        for f in range(self.n_frames if last is None else last + 1):
            yield f, cv2.imread(os.path.join(d, self._img[f]))

    def mask_full(self):
        import cv2
        return cv2.imread(os.path.join(PROJ, "outputs/gt", self.key + "_mask.png"), 0)

    def timestamps(self):
        return self._t

    def seq(self):
        return self._seq

    def road(self, uv):
        uv = np.asarray(uv, float).reshape(-1, 2)
        g = np.c_[uv, np.ones(len(uv))] @ self.Hroad.T
        return g[:, :2] / g[:, 2:3]

    def dist(self, uv):
        r = self.road(uv)
        return np.hypot(r[:, 0] - self.C[0], r[:, 1] - self.C[1])


def get(spec=None, scene=None, cam="p1c1"):
    if spec is None:
        return I24(scene, cam)
    p = spec.split(":")
    if p[0] == "i24":
        return I24(p[1], p[2] if len(p) > 2 else "p1c1")
    if p[0] == "tumtraf":
        return TumTraf(p[1] if len(p) > 1 else "train", p[2] if len(p) > 2 else "south2")
    raise ValueError(spec)
