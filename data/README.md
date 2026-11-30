# Data

The datasets are not part of this repository. Download them into this folder so that the layout is:

```
data/
├── i24_3d/                          I24-3D (about 54 GB extracted)
│   ├── video/scene{1,2,3}/pXcY.mp4
│   ├── data/{obj,spl_obj,hg,mask,ts,track}/
│   └── QUICKSTART.md                (tracked) file formats and conventions
├── tumtraf_v2x/                     TUMTraf-V2X, release R4 (about 15 GB; 9,000 files)
│   ├── train/ val/ test/
│   │   ├── images/s110_camera_basler_south2_8mm/*.jpg   (and the other cameras)
│   │   └── labels_point_clouds/s110_lidar_ouster_south_and_vehicle_lidar_robosense_registered/*.json
├── calibration_v2x_south_cams.json  (tracked) TUMTraf south-camera projection + road homography
└── i24_links.txt                    (tracked) official I24-3D / I-24 MOTION download links
```

Other locations work too: point `I24_ROOT` / `TUMTRAF_ROOT` at them, or use symbolic links.

## I24-3D

- **Source:** the official Vanderbilt Box share listed in `i24_links.txt` (video + labels, one 53.5 GB zip). See also
  <https://github.com/I24-MOTION/I24-3D-dataset>.
- **Download and extract:**
  ```bash
  sbatch slurm/download_i24_3d.sbatch        # or run its curl command directly; resumes on failure
  python scripts/extract_i24_3d.py           # `unzip` wrongly rejects the archive as a zip bomb
  ```
- **Used:** camera p1c1 (the only camera that sees beyond 200 m) in scenes 1 (tuning), 3 (test) and 2 (snow).
- **Terms:** free for academic and commercial use. Published work must cite the I24-3D (BMVC 2023) and I-24 MOTION
  (TR-C 2023) papers. Re-identifying individuals is prohibited.
- **Gotchas** (details in `i24_3d/QUICKSTART.md`): units are feet. The calibration is in 1080p pixels while the
  videos are 4K. Video frame f+1 shows label frame f in scenes 1 and 3; the ground-truth builder takes
  `--frame-offset`.

## TUMTraf-V2X

- **Source:** <https://innovation-mobility.com/tumtraf-dataset> (registration required). Project page:
  <https://tum-traffic-dataset.github.io/tumtraf-v2x/>. Use release R4.
- **Used:** camera `s110_camera_basler_south2_8mm`, train split (10 recordings × about 10 s at 10 Hz). The test
  labels are withheld. Val is a sparse set of frames taken from the same recordings, used only as a consistency check.
- **Terms:** CC BY-NC-ND 4.0 (non-commercial, no derivatives). Cite the TUMTraf-V2X paper (CVPR 2024).
- **Gotchas:** the label files have no camera calibration. `calibration_v2x_south_cams.json` holds the lidar →
  camera projections for the south cameras (from the dev-kit; south1 uses the R04 matrix hard-coded in the dev-kit)
  and a road-plane homography fitted to the labels. One trailer track has corrupt heights (z = −42161) and is
  filtered out. The labels of recording 9 (the night recording) lag its images by about 0.5 s (report Section 5.9).
