# CAP 5415 project: to-do list

**Project:** distance-based evaluation of vehicle detection and speed estimation from a roadside camera, comparing full-image inference against crop-and-merge (see `docs/proposal.pdf`).
**Datasets:** I24-3D camera p1c1 (long range, about 80–260 m; guide: `data/i24_3d/QUICKSTART.md`) and TUMTraf-V2X (kept as the short-range dataset; about 10–100 m).
**Last updated:** 2026-11-29 (day/night analysis added, report v3; v2 kept as `report/report_v2.md`). **Report v2: `report/report.md` (+ `report/report.html`; v1 kept as `report_v1.md`), 2026-11-20: noise-free oracle, TUMTraf speed section, Q&A section, bottom-centre ablation, 13-image appendix.**

---

## Done

- [x] Read the proposal
- [x] TUMTraf-V2X: copied from the lab NAS (`data/tumtraf_v2x/`), label viewer and CSV export written, calibration fixed and checked (the south1 camera needs the R04 matrix)
  - [x] Found its limits: test labels withheld, val too sparse for speed, range only about 100–160 m
- [x] Compared other datasets (I24-3D, BrnoCompSpeed, drone datasets, DRaT) and chose **I24-3D** for its >200 m range
- [x] Downloaded I24-3D (53.5 GB), extracted it, and checked every file's checksum (`data/i24_3d/`)
- [x] Checked I24-3D calibration against video in all 3 scenes (overlays in `data/i24_3d/viz/`)
- [x] Wrote `scripts/i24_tools.py` (projection, camera position, frame and clip viewer, `im_to_road`) and `data/i24_3d/QUICKSTART.md`
- [x] Project environment `venv/`: OpenCV, NumPy, pandas, matplotlib, scipy, **torch 2.14.1+cu126** (runs on V100 *and* H100; the default cu130 wheel has no V100 kernels), torchvision, Ultralytics 8.4 (+ `lap`). Weights in `models/yolo11l.pt`.

## Decisions taken (2026-11-18)

- Keep TUMTraf-V2X as a second, short-range dataset. Proposal text is not being updated for now.
- Split: **scene 1 = tuning, scene 3 = test, scene 2 (snow) = stress test.**
- Detector: YOLO11-l (COCO), classes car/motorcycle/bus/truck, matched **class-agnostically** (I24 class → COCO map is stored in the GT for reference: sedan/midsize/pickup/van → car, semi/truck → truck).
- Reference speed: **local linear fit of the labelled positions** over ±0.5 s (`build_gt.py`), not `spl_obj` — scene 1's `spl_obj` does not match the labels after about frame 2700 (46 vehicles off by hundreds to thousands of feet). On scenes 2 and 3 the two agree to a median of 0.15–0.3 km/h.
- Distance bins: 20 m from 80 to 260 m. The 60–80 m bin is excluded: boxes are cut off at the bottom of the image, so even perfect boxes give a 6.6 km/h speed bias there.
- Evaluation ignores labelled vehicles outside the mask and unmatched detections outside the mask.

## Results (2026-11-18, YOLO11-l, conf 0.25, IoU 0.5) — `outputs/results/yolo11l/`

> First-pass numbers with Ultralytics' default per-class NMS. **Superseded by `report/report.md`**, which uses class-agnostic NMS for all setups, H100 runtimes and same-vehicle speed errors.

Tuning (scene 1): confidence 0.25 (best mean F1 across configs, ties 0.20); crop-and-merge variant **cm960o25i640f640r120** (960 px tiles over the > 120 m region + full-frame 640 pass; best F1 0.851). Frozen for scenes 3, 2 and TUMTraf.

| Scene 3 (test) | Recall | Precision | Coverage | Speed MAE | ID sw | ms/frame (V100) |
|---|---|---|---|---|---|---|
| Full image @640 (baseline) | 0.719 | 0.951 | 0.748 | 2.52 | 275 | 15.0 |
| Crop-and-merge 960 px > 120 m | 0.968 | 0.909 | 0.967 | 2.74 | 43 | 68.1 |
| Full image @1280 | 0.962 | 0.908 | 0.943 | 2.74 | 528 | 17.6 |
| Full image @1920 | 0.973 | 0.898 | 0.955 | 2.71 | 481 | 28.2 |
| Oracle (label boxes) | 1.000 | 1.000 | 0.999 | 1.52 | 0 | — |

- Full image @640 loses far vehicles: recall 0.9 at 120 m → 0.2 at 240 m (scene 3). Crop-and-merge and simply raising the input to 1280/1920 all keep ≥ 0.9 to 260 m.
- **Raising the input size gives the same recall as crop-and-merge at a quarter to half the cost** (17–28 vs 68 ms on V100; 16–17 vs 39 ms on H100 in scene 1). Crop-and-merge's advantage is tracking: **~10× fewer ID switches** (43 vs 481–528) and slightly higher coverage. Worth explaining in the report (likely fewer duplicate/jittery boxes after NMS merging; check).
- Speed MAE barely depends on the config (2.5–2.7 km/h in scene 3, 3.5–3.8 in scene 1 at 116 km/h); it sits 1–2.5 km/h above the oracle floor and grows with distance. Scene 1 has a −2.9 km/h bias (oracle −1.25).
- MAE is averaged over each config's covered observations, so configs are compared on different subsets. TODO: also report MAE on the observations covered by all configs.
- Dip at 140–160 m in every config: the overhead sign gantry. Boxes crossing its image rows (y 890–1030 px) have recall 0.89–0.92 vs 0.99 for the rest (scenes 1 and 3).
- Scene 2 (snow): recall 0.60–0.69 for every config; long stretches where the detector finds 1–2 of ~10 vehicles. Crop-and-merge helps little.
- Runtime: scene 1 ran on an H100, scenes 2/3 and TUMTraf on V100-16GB (`outputs/dets/yolo11l/*_gpu.txt`); compare runtimes within a scene only. On H100 the full-image time is dominated by preprocessing the 4K frame (640 vs 1920 input: 14 vs 17 ms).

**TUMTraf (south2, train, 10 × 10 s, settings frozen from I24):**
- IoU 0.5 is too strict for 2D boxes projected from lidar cuboids (recall 0.44–0.68 even at 0–40 m). At IoU 0.3: 0.88–0.94 within 40 m, falling to ~0.3 at 100 m. **Report IoU 0.3 as the main TUMTraf number, IoU 0.5 alongside, and state the deviation from the proposal.** Files: `*_iou30_*`.
- Crop-and-merge (640 px tiles > 60 m) helps at 60–80 m (recall 0.76 vs 0.62 for full640 at IoU 0.3); overall 0.79 vs 0.72.
- 58% of labelled vehicles are stopped at the lights; speed error is reported for moving vehicles (≥ 10 km/h): ~2.5 km/h at 20–40 m, rising to 13–17 km/h at 100 m, close to the oracle floor → the flat-ground mapping limits speed here, not detection.
- Not a timing problem: labels moved to the camera timestamp (|dt| ≤ 0.033 s at p95) and a ±0.3 s latency sweep: 0 s is best.

## Findings so far

- **Label/video offset (measured per scene with `check_offset.py`, applied):** video frame f+1 shows label frame f in **scenes 1 and 3** (median IoU of detected vehicles 0.80–0.85 at +1 vs 0.63–0.77 at 0, every 300-frame window); **scene 2: 0** (0 and +1 alternate, about half a frame). GT rebuilt with `--frame-offset 1/0/1`; scene 1 recall rose from ~0.90 to ~0.96.
- Projected 3D boxes are tight around vehicles out to 260 m (`outputs/gt_check/`). The remaining IoU loss is mostly the offset above plus about 1–1.5 m label noise.
- Some vehicles inside the mask are not labelled (mask edge, a pickup with trailer at the image's right edge) → precision is a lower bound. Say so in the report.
- Oracle (GT boxes + 4 px jitter, through the same tracker and speed estimator): speed MAE 1.4–1.8 km/h, coverage ≥ 99.5%. This is the floor of the bottom-centre + homography speed method; the bias grows from −0.6 to −2.9 km/h with distance (the box bottom drifts relative to the footprint).
- Box sizes at 4K: about 190 px tall at 90 m and 57 px at 230 m; at 640 input (6× downscale) about 9 px tall at 230 m.
- Traffic differs: scene 1 is free-flowing (median 116 km/h), scene 3 congested (41 km/h), scene 2 snow (45 km/h).

---

## 2. Data preparation (I24-3D)

- [x] Ground-truth builder `scripts/build_gt.py` → `outputs/gt/scene{S}_p1c1_gt.csv.gz` (box, distance, mask flag, occlusion, reference speed, `spl_obj` cross-check)
- [x] Box tightness checked visually (`outputs/gt_check/`)
- [x] Class map and per-bin counts (≥ 4,000 boxes per 20 m bin up to 220 m in scenes 1 and 3; 240–260 m only in scene 3)
- [x] Offsets measured per scene, GT rebuilt (+1 / 0 / +1 for scenes 1 / 2 / 3), everything re-evaluated

## 3–4. Detection, tracking, speed (both inference modes)

- [x] `scripts/detect.py`: decodes each frame once; configs `full640`, `full1280`, `full1920`, and crop-and-merge `cm640o25i640f640r120`, `cm960o25i640f640r120`, `cm1280o25i640f640` (full-frame 640 pass + overlapping tiles over the far field (> 120 m, from the calibration) or the whole mask; edge-touching tile boxes dropped; class-agnostic NMS 0.5). Per-frame GPU-synced runtime is logged.
- [x] `scripts/track_speed.py`: Ultralytics ByteTrack (default settings) on saved detections; bottom-centre → road; speed over the same 1 s window; valid only if ≥ 10 points spanning ≥ 0.6 s.
- [x] `scripts/evaluate.py`: per-bin recall (and recall on boxes < 50% occluded), median IoU, precision per estimated-distance bin, speed MAE/bias/p90, coverage, ID switches, runtime.
- [x] `scripts/summarize.py`: `outputs/results/<model>/summary.csv`, `bins.csv`, `scene{S}_vs_distance.png`, `scene{S}_tradeoff.png`.
- [x] Pipeline checked end-to-end (oracle run + 120-frame CPU smoke test; smoke outputs since removed)
- [x] Detection jobs done: I24 job 1217946 (scenes 1–3), TUMTraf job 1217960. Logs in `logs/`.
- [x] Tuning on scene 1 (`scripts/tune.py`): conf 0.25, crop-and-merge cm960o25i640f640r120
- [x] Final numbers on scene 3, stress test on scene 2, TUMTraf with frozen settings
- [x] Speed window checked on scene 1 (0.5 / 1 / 2 s): 1 s kept (2 s gains only 0.1–0.2 km/h)
- [x] Speed error on the observations tracked by every setup + relative error + p90 (`scripts/analysis.py` → `outputs/results/yolo11l/report/speed_common*.csv`)
- [x] ID-switch gap explained: Ultralytics' per-class NMS keeps car+truck duplicate boxes; class-agnostic NMS (`scripts/agnostic_nms.py`, configs `full*agn`) removes it. **All main results now use class-agnostic NMS.**
- [x] Runtime of all configs on one H100 (job 1218004, `outputs/dets_h100/`, `report/runtime_h100.csv`, `tradeoff_h100.png`)
- [x] IoU sweep 0.3–0.7 for every dataset/setup (`scripts/iou_sweep.sh`, `report/iou_sensitivity.*`); per-observation tables in `outputs/eval/yolo11l/obs/`
- [x] One speed scale factor fitted on scene 1 (×1.016) and applied to scenes 2/3/TUMTraf (`report/speed_scale.csv`)

## TUMTraf-V2X (short range)

- [x] GT builder `build_gt_tumtraf.py` (south2; 10 sequences; boxes moved to the camera timestamp; TRAILER/pedestrian/bicycle ignored; labelled region = hull of projected footprints)
- [x] `datasets.py` adapters: detect / track_speed / evaluate / summarize run on both datasets (`--ds tumtraf:train:south2`)
- [x] Detection + evaluation done (IoU 0.5 and 0.3)
- [x] > 100 m TUMTraf labels: mostly hidden behind the overhead gantry at the image edge → excluded from conclusions (`report/figures/fig8_tumtraf_far_labels.jpg`)

## 6. Results and figures

- [x] Plots against distance: `outputs/results/yolo11l/<key>_vs_distance.png` (TUMTraf also `_iou30`)
- [x] Accuracy–runtime trade-off plots: `<key>_tradeoff.png`
- [x] Example frames: `outputs/results/yolo11l/examples/` (`render_examples.py`, scene 3 full640 vs crop-and-merge)
- [x] Tables: `summary.csv`, `bins.csv` (per-bin values with counts), `summary_iou30.csv`, `bins_iou30.csv`

## 7. Report and deliverables

- [x] Short report: problem, data, method, evaluation, results, limitations → `report/report.md` (render: `python scripts/render_report.py`)
- [ ] Read through the report, then decide on the final format (course template / PDF) and add the proposal-deviation notes (dataset switch, TUMTraf IoU 0.3) if the instructor needs them
  - [x] Limitations: speeds derived from labels, the flat-road plus curvature model, labels ending at the mask edge, unlabelled vehicles inside the mask, the one-frame label/video offset, a single camera and highway site, offset of the box bottom-center from the vehicle's true position, sign-gantry occlusion at 140–160 m, mixed GPU types, TUMTraf IoU 0.3 and loose cuboid projections
- [x] Credit reused components: Ultralytics, I24-3D code and calibration, TUMTraf dev kit
- [x] Citations: I24-3D (BMVC 2023) and I-24 MOTION (TRC 2023), both required by the terms of use; TUMTraf-V2X (CVPR 2024)
- [x] Reproduction README for the pipeline: `scripts/README.md` (data download still described in `data/i24_3d/QUICKSTART.md`)
- [x] Smoke-test leftovers removed

## Day vs night (2026-11-29) — report Section 5.9, Figure 9, Tables 9–13, Appendix A14

- [x] I24-3D: all 3 scenes are daytime (15:58 / 09:00 snow / 08:26 local) → no night evaluation possible on I24; stated in the report
- [x] TUMTraf south2 train: recordings 0–6 day (Jul 6 morning), 7–8 dusk (Oct 23 18:17, sun −2°), 9 night (18:32, sun −4°, brightness 18/255) — `scripts/lighting.py`
- [x] Per-condition recall by distance (95% CI over vehicles, distance-standardised), precision, FP/frame, TP confidence, moving-vehicle coverage + speed MAE, oracle
- [x] **Found: recording 9's labels lag its images by ~0.5 s** (label time-shift sweep per recording); night moving recall 0.33 → 0.61 when corrected. Main TUMTraf tables keep labels as provided (effect on overall: recall < +0.01, coverage +0.03)
- [x] Result: within 80 m dusk/night recall ≥ day (same-distance 0.74 / 0.85 / 0.81 @1280); speed MAE 3.5 km/h night (fixed) vs 3.5 day; > 80 m too few vehicles (3–6)
- [x] Val split (27 evening frames, same recordings, detection only) as consistency check: `tumtraf_val.sbatch` (job 1266949)
- [ ] Optional: tell the TUMTraf maintainers about the recording-9 timing offset

## Housekeeping

- [ ] Delete `data/i24_3d/I24-3D.zip` (53.5 GB) once the extracted data has been in use for a while
- [ ] Remove the TUMTraf-V2X point clouds (about 12 GB) — camera-only use, but keep the label JSONs
- [ ] Remove the unused CUDA 13 `nvidia-*` packages from `venv/` (left over from the first torch install)
- [ ] Add the course deadlines below

## Deadlines

- [ ] Progress check: _TBD_
- [ ] Final report and code: _TBD_
