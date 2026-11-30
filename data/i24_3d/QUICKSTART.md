# I24-3D quickstart

I24-3D (BMVC 2023) has 3 scenes of 4K, 30 fps traffic video from roadside poles on Interstate 24 near Nashville. Each scene is filmed by 16–18 cameras covering about 2,000 ft (600 m) of road. Every vehicle inside the labeled region has a hand-labeled 3D box in road coordinates, and there are smoothed per-vehicle trajectories.

Everything below was run and checked on 2026-11-18. Commands run from the repository root.

## 1. Setup

```bash
source venv/bin/activate          # Python 3.12: opencv-python-headless, numpy, pandas, matplotlib
```

- OpenCV reads the MP4s directly, so `ffmpeg` is not needed.
- Upstream code (needs torch and a GPU video decoder, so not required here): `../../third_party/i24_3d_code/` (cloned from github.com/I24-MOTION/I24-3D-dataset).
- Lightweight tools used in this guide: `../../scripts/i24_tools.py` (NumPy and OpenCV only).

## 2. What's in this folder

| Path | Contents |
|---|---|
| `video/sceneN/pXcY.mp4` | One video per camera (pole X, camera Y). 3840×2160, 30 fps. 51 videos: scene 1 has 18 cameras, scene 2 has 17, scene 3 has 16. |
| `data/obj/sceneN_annotations.csv` | **One row per vehicle per camera per frame**: `frame, camera, id, x, y, l, w, h, direction, class, gen`. |
| `data/spl_obj/sceneN_splobj.json` | **One entry per vehicle**: smoothed trajectory with `timestamp[]`, `x_position[]`, `y_position[]` at 30 Hz, plus `l, w, h, class, direction, id`. Use this for reference speeds. |
| `data/hg/sceneN_hg.json` | Calibration: `{"EB"/"WB": {cam: {P, H, H_inv, curve, vps, corr_pts, space_pts}}}`. |
| `data/mask/sceneN/pXcY_mask_1080.png` | Labeled region per camera. Nonzero pixels are labeled; outside the mask nothing is labeled. A 4K version without `_1080` is also included. |
| `data/ts/sceneN_ts.csv` | Corrected timestamp (seconds) per frame and camera. `_orig` holds the raw timestamps. |
| `data/track/sceneN_tracklets.json` | Baseline tracker output from the paper (not ground truth). |
| `viz/` | Example overlays produced by the commands below. |
| `I24-3D.zip`, `README.txt`, `README_(I24-3D).txt` | The original archive (53.5 GB, can be deleted), the dataset README, and the terms of use. |

## 3. Conventions (the parts that are easy to get wrong)

- **Units are feet.** Multiply by 0.3048 for metres.
- **Road coordinates:**
  - `x` runs along the road and `y` across it.
  - `y > 60 ft` is the WB (westbound) carriageway and uses the `WB` calibration; otherwise use `EB`.
  - `direction` is `1` for EB (the side nearer the cameras) and `-1` for WB.
- **`x` is the back of the vehicle.** The front is at `x + direction*l`, and `y` is the lateral center.
- **Label frame *i* = video frame *i*** (checked visually). Labels cover only the first part of each video: frames 0–3412 in scene 1 and 0–1801 in scenes 2 and 3.
- **The calibration is in 1080p pixels, but the videos are 4K.** Multiply projected coordinates by 2 for full-resolution frames. `i24_tools.project_states(..., im_size)` does this for you.
- **`P` is not a metric camera matrix.** Its z-column is the vertical vanishing point × 0.01, so you can't recover the camera position from it. The road point directly below a camera is `H @ vps[2]` (`i24_tools.camera_nadir`). This puts the poles at x ≈ 700, 1,200 and 1,700 ft, 500 ft apart as expected.
- **Road curvature:** projection adds a curvature correction based on `x` (the `curve` field) to `y`. Without it, boxes drift sideways.

## 4. View the data

```bash
# Draw labels on one frame (saved at 1920x1080 in viz/). Boxes show id, class and distance from the camera.
python scripts/i24_tools.py frame --scene 1 --cam p1c1 --frame 0

# Render a short labeled video clip (about 5 s per 60 frames)
python scripts/i24_tools.py clip --scene 1 --cam p1c1 --start 0 --n 300

# Every camera's road position and the distance range of its labeled vehicles
python scripts/i24_tools.py cameras --scene 1
```

Open the resulting JPG or MP4 in VS Code. In the overlays, green boxes are EB vehicles and orange are WB. Examples are already in `viz/`, including `scene1_p1c1_mask_overlay.jpg`, which shows the labeled region.

To see the raw rows:

```python
import pandas as pd
ann = pd.read_csv("data/i24_3d/data/obj/scene1_annotations.csv")
ann.head()                                       # one row = one vehicle in one camera at one frame
ann[(ann.frame == 0) & (ann.camera == "p1c1")]   # everything p1c1 sees in frame 0
ann.groupby("camera").size()                     # labeled boxes per camera
```

## 5. Common tasks in Python

```python
import sys, json, numpy as np
sys.path.insert(0, "scripts")
import i24_tools as T

hg  = T.load_hg(1)                      # calibration for scene 1
ann = T.load_annotations(1)

# Project labeled 3D boxes into a 4K frame -> [N, 8, 2] pixels (corners 0-3 bottom, 4-7 top)
sub = ann[(ann.frame == 0) & (ann.camera == "p1c1")]
corners = T.project_states(sub[["x", "y", "l", "w", "h", "direction"]].values, hg, "p1c1",
                           im_size=(3840, 2160))
boxes2d = np.c_[corners.min(1), corners.max(1)]   # x1, y1, x2, y2 ground-truth 2D boxes for detection recall

# Ground distance from the camera to each vehicle (metres)
nx, ny = T.camera_nadir(hg, "p1c1")
dist_m = np.hypot(sub.x - nx, sub.y - ny) * T.FT2M

# Reference speed from the smoothed trajectories (km/h)
objs = json.load(open("data/i24_3d/data/spl_obj/scene1_splobj.json"))
o = objs[0]
t, x = np.array(o["timestamp"]), np.array(o["x_position"])
speed_kmh = np.abs(np.gradient(x, t)) * 0.3048 * 3.6   # about 100 km/h on I-24

# Map an image point (4K pixels, e.g. a detection's bottom-center) to the road plane (feet)
u, v = 1500, 1400
g = hg["EB"]["p1c1"]["H"] @ [u / 2, v / 2, 1]           # H expects 1080p pixels
road_xy = g[:2] / g[2]   # still needs the curvature correction (homography.py im_to_space)
                         # before comparing y across lanes
```

## 6. Which camera and scene to use for the CAP 5415 distance study

**Camera p1c1** is the only camera that looks along the highway: the others cover short sections between poles. p1c1's labeled vehicles range from about 80 m to about 260 m (ground distance from the pole):

| Scene | Recorded | Conditions | Labeled frames | p1c1 boxes | p1c1 median / 95th pct / share > 200 m |
|---|---|---|---|---|---|
| 1 | Jun 16 2021 | Clear daytime, light traffic | 3,413 (114 s) | 43,096 | 151 m / 231 m / 19% |
| 2 | Jan 6 2022 | **Heavy snow**, very low visibility | 1,802 (60 s) | 21,764 | 147 m / 218 m / 15% |
| 3 | Aug 4 2021 | Clear daytime, dense traffic | 1,802 (60 s) | 60,258 | 167 m / 254 m / 33% |

How the scene 1 p1c1 boxes spread across 20 m bins:

| Distance bin | 60–80 m | 80–100 | 100–120 | 120–140 | 140–160 | 160–180 | 180–200 | 200–220 | 220–240 | 240–260 | 260+ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Boxes | 1,448 | 5,682 | 5,640 | 5,614 | 5,582 | 5,554 | 5,333 | 4,250 | 2,975 | 846 | 64 |

- **Labels stop at the mask edge**, about 240–260 m for p1c1. Vehicles farther away are visible in the video but unlabeled. When measuring precision, ignore detections whose bottom-center falls outside `pXcY_mask_1080.png`; otherwise correct detections count as false positives.
- **Scenes 1 and 3 match the proposal's clear-weather daytime scope.** Scene 2 (snow) is better treated as a separate stress test.
- **Calibration is verified:** I drew labels on scene 1 frames 0, 1700 and 3400, scene 2 frame 900 and scene 3 frame 900, and the boxes sit on the vehicles.

## 7. Citation (required by the terms of use)

> Gloudemans, D., Work, D., Wang, Y., Gumm, G., and Barbour, W., 2023. The Interstate-24 3D Dataset: a new benchmark for 3D multi-camera vehicle tracking. BMVC 2023.
>
> Gloudemans, D., Wang, Y., Ji, J., Zachar, G., Barbour, W., Hall, E., Cebelak, M., Smith, L. and Work, D.B., 2023. I-24 MOTION: An instrument for freeway traffic science. Transportation Research Part C, 155, 104311.

BibTeX entries are in `README_(I24-3D).txt`. Academic and commercial use is allowed, re-identifying individuals is prohibited, and derivatives must keep these terms.

## 8. Troubleshooting

- **`unzip` fails with "overlapped components (possible zip bomb)":** a malformed entry in the archive triggers a false alarm. Re-extract with `python3 -I scripts/extract_i24_3d.py data/i24_3d/I24-3D.zip data/i24_3d`, which also checks every file's checksum.
- **Boxes land up and to the left of the vehicles:** you forgot the 1080p → 4K ×2 scaling.
- **Boxes are shifted sideways on the far lanes:** you used the wrong direction's calibration (EB/WB) or skipped the curvature correction.
- **Seeking in the 4K video is slow:** `cv2.CAP_PROP_POS_FRAMES` decodes from the nearest keyframe. For long ranges, read frames in order, as the `clip` command does.
