# Pipeline scripts

Distance-binned evaluation of vehicle detection and speed estimation, full-image vs crop-and-merge inference.
Datasets: I24-3D camera p1c1 (long range, 80–260 m) and TUMTraf-V2X camera south2 (short range, 0–140 m).

## Environment

Run everything from the repository root (each script finds the root as the parent of `scripts/`):

```bash
source venv/bin/activate   # Python 3.12, torch 2.14.1+cu126 (V100 + H100), Ultralytics 8.4, OpenCV, pandas, scipy
```
Use the **cu126** torch build: the default cu130 wheel has no V100 (sm_70) kernels. See `requirements.txt`.
Data paths: `data/i24_3d` and `data/tumtraf_v2x` (override with `I24_ROOT` / `TUMTRAF_ROOT` for the I24 tools
and the TUMTraf viewer).

## Pipeline

| Step | Script | Output |
|---|---|---|
| Ground truth (I24) | `build_gt.py --scene S [--frame-offset K]` | `outputs/gt/sceneS_p1c1_gt.csv.gz` |
| Ground truth (TUMTraf) | `build_gt_tumtraf.py [--split train --cam s110_camera_basler_south2_8mm]` | `outputs/gt/tumtraf_train_south2_gt.csv.gz` + `_mask.png` |
| Oracle boxes | `make_oracle.py --ds i24:3` (then `track_speed.py` / `evaluate.py` with `--config gt --model oracle`) | `outputs/dets/oracle/<key>_gt.npz` |
| Detection (GPU) | `detect.py --scene S` or `--ds tumtraf:train:south2`, `--configs ...` | `outputs/dets/<model>/<key>_<config>.npz` (boxes + ms/frame) |
| Tracking + speed | `track_speed.py --ds ... --config C` | `outputs/tracks/<model>/<key>_<config>.csv.gz` |
| Evaluation | `evaluate.py --ds ... --config C [--conf 0.25]` | `outputs/eval/<model>/<key>_<config>_cXX.json` |
| Tables + plots | `summarize.py [--oracle] [--configs ...]` | `outputs/results/<model>/` |
| Recall / precision by distance | `distance_tables.py` (after `summarize.py`, incl. `--suffix _iou30`) | `outputs/results/DISTANCE_PRECISION_RECALL.md`, `outputs/results/yolo11l/distance_precision_recall.csv` |
| Tuning report | `tune.py --key scene1_p1c1` | printed |
| Label/video offset | `check_offset.py --scene S --config full1920` | printed |
| Example frames | `render_examples.py --ds i24:1 --a full640 --b cm640o25i640f640r120` | `outputs/results/<model>/examples/` |
| Class-agnostic NMS variant | `agnostic_nms.py --ds i24:3` | `<key>_full*agn.npz` (main full-image setups) |
| IoU sweep 0.3–0.7 | `iou_sweep.sh` | eval JSONs `*_iouXX_*` + per-observation tables `outputs/eval/<model>/obs/` |
| Report analyses | `analysis.py` | `outputs/results/<model>/report/` (IoU sensitivity, same-vehicle speed error, scale factor, NMS effect, H100 runtime) |
| H100 runtime | `slurm/runtime_h100.sbatch` | `outputs/dets_h100/` |
| Bottom-centre vs box-centre speed | `track_speed.py --point center --tag _ctr`, then `point_ablation.py` | `report/point_ablation*.csv` |
| Appendix images | `render_appendix.py [--only setups,nms,...]` | `report/figures/appendix/` |
| Day/dusk/night (TUMTraf) | GT sweeps `build_gt_tumtraf.py --time-shift S --out-suffix _tsS` (S = -0.3…0.8; don't overwrite the mask), then `lighting.py [--parts main,motion,val,i24,plot]` | `outputs/results/<model>/report/lighting_*.csv`, `report/figures/fig9_day_night_tumtraf.png` |
| TUMTraf val (lighting check) | `build_gt_tumtraf.py --split val --mask-from train`, `slurm/tumtraf_val.sbatch` (detection only) | `outputs/dets/<model>/tumtraf_val_south2_*.npz` |
| Pipeline figure | `make_pipeline_figure.py` | `report/figures/fig0_pipeline.pdf` and `.png` |
| Report | `render_report.py` | `report/report.html` from `report/report.md` |
| Report (PDF) | `render_report_latex.py` | `report/main.tex` and `report/report.pdf` (needs xelatex) |

Batch jobs (in `slurm/`, submitted from the repository root): `detect.sbatch` (I24, array over scenes 1–3:
detection → tracking/eval → sweep → summary), `tumtraf.sbatch`, `runtime_h100.sbatch`, `tumtraf_val.sbatch` and
`download_i24_3d.sbatch`. Each job sources `slurm/gpu_guard.sh`, which waits for a busy GPU and records hung nodes in
`exp/bad_gpu_nodes.txt`; add `--exclude=$(sort -u exp/bad_gpu_nodes.txt | paste -sd,)` to `sbatch` to avoid them.
The class-agnostic variants (`agnostic_nms.py`) are made after detection; then re-track and evaluate them with
`bash scripts/run_eval.sh <ds> 0.25 yolo11l track`.
`run_eval.sh <ds> [conf] [model] [eval|track|sweep]` re-evaluates on CPU, e.g. after rebuilding the GT.

Dataset specs (`datasets.py`): `i24:1`, `i24:2`, `i24:3`, `tumtraf:train:south2`. I24 scripts also accept `--scene N`.

## Data and calibration tools

| Script | Purpose |
|---|---|
| `extract_i24_3d.py` | Extract `I24-3D.zip` with Python (`unzip` wrongly rejects it as a zip bomb) |
| `i24_tools.py` | I24 calibration helpers (projection, camera position, image → road) and a frame / clip viewer with labels drawn in |
| `check_calibration.py` | Draw TUMTraf 3D labels into the camera images to check the calibration (needs `third_party/devkit`) |
| `view_tumtraf.py` | TUMTraf label summary and CSV export (standard library only) |

## Inference configs (`detect.py`)

- `full<S>`: whole frame letterboxed to S px.
- `cm<T>o<O>i<S>f<F>r<D>`: crop-and-merge. T×T px tiles with O% overlap, each run at S px, plus a full-frame
  pass at F px; tiles cover the labelled region beyond D m (from the calibration), or the whole mask
  without `r`. Tile boxes touching an interior tile edge are dropped; then class-agnostic NMS (IoU 0.5).
- Detector: YOLO11-l (COCO), classes car/motorcycle/bus/truck, matched class-agnostically; boxes saved
  at conf ≥ 0.05, the evaluation threshold (0.25) is applied later.
- Main results use **class-agnostic NMS for every setup** (`full*agn`); Ultralytics' default per-class NMS keeps
  car+truck duplicate boxes, which multiplies tracker ID switches.

## Evaluation rules

- Recall per ground-truth distance bin (IoU ≥ 0.5, greedy by confidence); precision overall and per
  estimated-distance bin. Labels outside the labelled-region mask, and unmatched detections whose
  bottom-centre is outside it, are ignored.
- Speed: box bottom-centre → ground plane → linear fit over ±0.5 s (same estimator as the reference speed,
  which is fitted to the labelled positions). Coverage = share of eligible labelled observations matched to a
  track with a valid speed. MAE also reported for moving vehicles (≥ 10 km/h).
- Oracle (`outputs/*/oracle/`): the exact ground-truth boxes (no added noise) through the same tracker and
  speed estimator = the floor of the speed method on I24. Not a strict floor on TUMTraf (lidar labels are
  loose, and noisy in sequence 5).
- TUMTraf recording 9 (the only night recording) has labels ~0.5 s behind its images (`lighting.py` sweep);
  the main tables keep the labels as provided, `lighting.py` reports it both ways.
- I24: the 60–80 m bin is excluded (boxes cut off at the image bottom). Video frame f+1 shows label frame
  f (`check_offset.py`); rebuild the GT with `--frame-offset` once confirmed per scene.

## Credits

Ultralytics YOLO and ByteTrack; I24-3D projection and calibration conventions follow the dataset's
`homography.py` (third_party/i24_3d_code); TUMTraf corner and projection code follows the TUMTraf dev-kit
(third_party/devkit). Citations: I24-3D (BMVC 2023), I-24 MOTION (TRC 2023), TUMTraf-V2X (CVPR 2024).
