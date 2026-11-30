# Third-party code

Upstream repositories used for reference and calibration utilities. They are not vendored; clone them here:

```bash
git clone https://github.com/tum-traffic-dataset/tum-traffic-dataset-dev-kit.git third_party/devkit
git -C third_party/devkit checkout efa1963

git clone https://github.com/I24-MOTION/I24-3D-dataset.git third_party/i24_3d_code
git -C third_party/i24_3d_code checkout d7d5cdc
```

| Folder | Used for | Licence |
|---|---|---|
| `devkit/` | TUMTraf camera calibration files (`calib/`) for `scripts/check_calibration.py`; box-corner and projection code that `scripts/build_gt_tumtraf.py` follows | MIT |
| `i24_3d_code/` | Reference for the I24-3D projection conventions (`homography.py`) reimplemented in `scripts/i24_tools.py`; not imported | see the repository |

The pipeline itself (`scripts/`) runs without either clone. Without `devkit/calib`, the TUMTraf projection is read from
`data/calibration_v2x_south_cams.json` (identical values for the south cameras). The calibration overlays for the
north and east cameras in `check_calibration.py` need the clone.
