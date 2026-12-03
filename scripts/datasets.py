"""Dataset adapters for I24-3D and TUMTraf-V2X.

The pipeline scripts (detect, track_speed, evaluate) call these adapters. This lets the same code run on both
datasets.

Choose a dataset with the --ds option:
  i24:<scene>[:<cam>]            for example i24:1 (camera p1c1 is the default)
  tumtraf:<split>:<camera>       for example tumtraf:train:south2

Each adapter gives the same fields and methods:
  key            short name used in output file names
  W, H, fps      image size and frame rate
  gt_path        path of the ground-truth table
  n_frames       number of frames to process
  frames()       yields (frame index, image) in order
  mask_full()    image of the labelled region; nonzero pixels are labelled
  timestamps()   time of each frame in seconds
  seq()          sequence number of each frame; the tracker restarts when it changes
  road(uv)       maps image points to road coordinates in metres
  dist(uv)       maps image points to their ground distance from the camera in metres
  speed_mode     'along' measures speed along the road (I24); '2d' measures it in any direction (TUMTraf)
  min_n          fewest positions needed to compute a speed
  edges          edges of the distance bins in metres
"""
import json, os
import numpy as np
import pandas as pd

import i24_tools as T

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class I24:
    """Adapter for one I24-3D camera. Videos are 4K at 30 frames per second."""
    W, H, fps = 3840, 2160, 30
    # I24: vehicles drive straight, so we measure speed along the road. 10 of up to 31 frames are needed.
    speed_mode, min_n = "along", 10
    edges = list(range(60, 281, 20))

    def __init__(self, scene, cam="p1c1"):
        """Load the calibration and the labels of one scene."""
        self.scene, self.cam = int(scene), cam
        self.key = "scene%d_%s" % (self.scene, cam)
        self.gt_path = os.path.join(PROJ, "outputs/gt", self.key + "_gt.csv.gz")
        self.hg = T.load_hg(self.scene)
        self.nadir = T.camera_nadir(self.hg, cam)
        ann = T.load_annotations(self.scene)
        self.n_frames = int(ann[ann.camera == cam].frame.max()) + 1

    def frames(self, last=None):
        """Read the video frame by frame and yield (frame index, image)."""
        import cv2
        cap = cv2.VideoCapture(os.path.join(T.ROOT, "video/scene%d/%s.mp4" % (self.scene, self.cam)))
        for f in range(self.n_frames if last is None else last + 1):
            ok, im = cap.read()
            if not ok:
                print("video ended at frame", f); return
            yield f, im

    def mask_full(self):
        """Return the labelled-region mask that comes with the dataset."""
        import cv2
        return cv2.imread(os.path.join(T.ROOT, "data/mask/scene%d/%s_mask.png" % (self.scene, self.cam)), 0)

    def timestamps(self):
        """Return the time of every frame in seconds. Missing frames are filled by interpolation."""
        ts = pd.read_csv(os.path.join(T.ROOT, "data/ts/scene%d_ts.csv" % self.scene)).set_index("frame")[self.cam]
        return ts.reindex(range(int(ts.index.max()) + 1)).interpolate().values

    def seq(self):
        """I24 videos are one continuous sequence, so every frame gets sequence 0."""
        return np.zeros(len(self.timestamps()), int)

    def road(self, uv):
        """Map image points to road coordinates. The dataset works in feet; we convert to metres."""
        return T.im_to_road(uv, self.hg, self.cam, (self.W, self.H)) * T.FT2M

    def dist(self, uv):
        """Return the ground distance from the point below the camera, in metres."""
        r = self.road(uv)
        return np.hypot(r[:, 0] - self.nadir[0] * T.FT2M, r[:, 1] - self.nadir[1] * T.FT2M)


class TumTraf:
    """Adapter for one TUMTraf-V2X camera. Images are 1920x1200 at 10 frames per second."""
    W, H, fps = 1920, 1200, 10
    # TUMTraf: vehicles turn, so we measure speed in any direction. 6 of up to 11 frames are needed.
    speed_mode, min_n = "2d", 6
    edges = list(range(0, 141, 20))
    CAMS = {"south1": "s110_camera_basler_south1_8mm", "south2": "s110_camera_basler_south2_8mm"}

    def __init__(self, split="train", cam="south2"):
        """Read frame times and sequences from the ground truth, and load the camera calibration."""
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
        # The camera centre is the null vector of the projection matrix P.
        v = np.linalg.svd(P)[2][-1]
        self.C = v[:3] / v[3]

    def frames(self, last=None):
        """Read the images in time order and yield (frame index, image)."""
        import cv2
        d = os.path.join(PROJ, "data/tumtraf_v2x", self.split, "images", self.cam)
        for f in range(self.n_frames if last is None else last + 1):
            yield f, cv2.imread(os.path.join(d, self._img[f]))

    def mask_full(self):
        """Return the labelled-region mask made by build_gt_tumtraf.py."""
        import cv2
        return cv2.imread(os.path.join(PROJ, "outputs/gt", self.key + "_mask.png"), 0)

    def timestamps(self):
        """Return the time of every frame in seconds."""
        return self._t

    def seq(self):
        """Return the sequence number of every frame."""
        return self._seq

    def road(self, uv):
        """Map image points to the road plane with our homography. The result is in metres."""
        uv = np.asarray(uv, float).reshape(-1, 2)
        g = np.c_[uv, np.ones(len(uv))] @ self.Hroad.T
        return g[:, :2] / g[:, 2:3]

    def dist(self, uv):
        """Return the ground distance from the camera, in metres."""
        r = self.road(uv)
        return np.hypot(r[:, 0] - self.C[0], r[:, 1] - self.C[1])


def get(spec=None, scene=None, cam="p1c1"):
    """Return the adapter for a --ds string. Without a string, return the I24 adapter for `scene`."""
    if spec is None:
        return I24(scene, cam)
    p = spec.split(":")
    if p[0] == "i24":
        return I24(p[1], p[2] if len(p) > 2 else "p1c1")
    if p[0] == "tumtraf":
        return TumTraf(p[1] if len(p) > 1 else "train", p[2] if len(p) > 2 else "south2")
    raise ValueError(spec)
