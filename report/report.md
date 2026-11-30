# How far can a roadside camera see? Distance-based evaluation of vehicle detection and speed estimation

**CAP 5415 course project.** Md Thamed Bin Zaman Chowdhury, University of Central Florida, November 2026

---

## Summary

A camera on a pole sees nearby vehicles as large objects and distant vehicles as a few pixels. A single overall accuracy score hides where a detection-and-speed system stops working. This project measures how **detection** and **speed estimation** change with **distance from the camera**. It also tests whether **crop-and-merge inference** extends the useful range. Crop-and-merge means running the detector on overlapping zoomed-in tiles of the image and merging the results.

We use a pretrained YOLO11-l detector, the ByteTrack tracker, and a calibrated ground-plane speed estimator. These run on two datasets: **I24-3D**, a highway camera with labelled vehicles from 80 to 260 m, and **TUMTraf-V2X**, an urban intersection with vehicles from 0 to about 100 m.

Main findings:

1. **At the detector's default input size (640 px), detection collapses with distance.** On the I24 test scene, recall falls from 0.98–0.99 at 80–120 m to 0.30 at 220–240 m and 0.21 at 240–260 m.
2. **Crop-and-merge fixes this:** recall stays at 0.88–0.99 out to 260 m. However, **simply feeding the whole image at a higher resolution (1280 or 1920 px) gives the same recall** at about a third of the cost on an H100 GPU (15–17 ms vs 44 ms per 4K frame).
3. Crop-and-merge first looked much better for **tracking**, with about 10× fewer identity switches. We traced this to a post-processing detail rather than the tiling: the default non-maximum suppression in the detector library is class-aware. Applying the same class-agnostic suppression to whole-image inference gives equally stable tracks.
4. **Speed error is small and nearly independent of the inference setup.** Measured on vehicles that every setup tracked, the error is 2.4–2.5 km/h on the test scene (about 5% of the speed) and 3.4–3.6 km/h on the free-flowing scene (about 3%). With perfect (labelled) boxes the same speed method reaches 0.8 and 1.5 km/h. So most of the error comes from the detected boxes, mainly where their bottom edge lands on long trucks. About 3% of it is a consistent underestimate, and a correction factor learned on the tuning scene removes most of that on the test scene.
5. The inference setup matters less than **conditions and geometry**. In heavy snow, recall drops to 0.6–0.7 for every setup, and to nearly zero beyond 220 m. At the intersection, speed error for moving vehicles is about 2.5 km/h within 40 m but 8–18 km/h beyond 80 m, mostly because the flat-ground assumption breaks down there.
6. **Night (TUMTraf only; I24-3D has no night footage).** Within 80 m, detection at dusk and at early night under street lights is no worse than in daylight. Compared at the same distances, full image @1280 recall is 0.74 by day, 0.85 at dusk and 0.81 at night. This holds only once a data problem is fixed: the labels of the one night recording lag its images by about 0.5 s. Uncorrected, this made moving vehicles look like night-time misses (recall 0.33 instead of 0.61). Night data beyond 80 m is too sparse to judge (3 vehicles), and the whole night condition rests on 19 vehicles in one 8-second recording.

---

## 1. Problem

The question is: *how do detection and speed estimation degrade with camera-to-vehicle distance, and does crop-and-merge inference increase the useful range?*

- **Detection** means finding each vehicle in each video frame with a bounding box.
- **Speed** means the vehicle's speed along the road in km/h, computed from where its box touches the road in consecutive frames.
- All results are reported in **20 m distance bins**, so it is visible where performance drops off.

## 2. Data

| | I24-3D (main) | TUMTraf-V2X (short range) |
|---|---|---|
| Scene | Interstate 24 near Nashville, 8-lane freeway | Urban intersection near Munich |
| Camera | p1c1: 4K (3840×2160), 30 fps, looks along the road | south2: 1920×1200, 10 Hz |
| Labels | Hand-made 3D box per vehicle per frame | 3D boxes made from lidar |
| Used | Scene 1 (clear, free-flowing, 114 s): **tuning**. Scene 3 (clear, dense, 60 s): **test**. Scene 2 (heavy snow, 60 s): **stress test** | Train split: 10 sequences × 10 s, used only as a held-out check |
| Distances | 80–260 m (about 4,000–6,000 labelled boxes per 20 m bin) | 0–100 m |

**I24-3D** was chosen over the originally proposed TUMTraf-V2X because it is the only dataset we found with labelled vehicles beyond 200 m. TUMTraf-V2X is kept as a short-range comparison.

**Ground truth.**

- Each labelled 3D box is projected into the image; the smallest rectangle around it is the 2D ground-truth box (Appendix A1).
- Distance is measured on the ground from the camera pole to the centre of the vehicle's footprint.
- The **reference speed** is the slope of a straight line fitted to the labelled positions over a 1-second window. It is derived from the labels; it is not an independent radar or GPS measurement.
- Only vehicles inside the dataset's *labelled region* are scored. Beyond it, vehicles are visible but unlabelled.

## 3. Method

```
video frame ─► YOLO11-l detector ─► boxes ─► ByteTrack tracker ─► tracks
                                                  │
                     bottom-centre of each box ─► road plane (calibration) ─► position over time ─► speed
```

- **Detector:** YOLO11-l, pretrained on COCO (Ultralytics), with no retraining. Vehicle classes are car, motorcycle, bus and truck, and the confidence threshold is 0.25 for every setup. The threshold was chosen on scene 1 as the best mean F1 across setups; 0.20 tied.
- **Tracker:** ByteTrack with default settings.
- **Speed:** the bottom-centre of each tracked box is mapped onto the road with the dataset's calibration (Section 6.3 explains calibration; Section 6.2 explains why the bottom-centre). Speed is the slope of a straight line fitted to position over a 1 s window. A speed is "valid" only if the window has enough points: 10 at 30 fps, or 6 at 10 Hz.
- **Inference setups compared.** All use the same detector, tracker and speed settings, so only the inference changes.

| Setup | What the detector sees | Detector calls per frame |
|---|---|---|
| Full image @640 (baseline) | Whole 4K frame shrunk to 640 px wide (6× smaller) | 1 |
| Full image @1280 / @1920 | Whole frame shrunk 3× / 2× | 1 |
| **Crop-and-merge** | A full-frame 640 pass plus overlapping 960×960 tiles (25% overlap) over the far part of the road (beyond 120 m on I24), each shrunk to 640. Boxes are mapped back to the full image, boxes cut by a tile edge are dropped, and duplicates are removed with class-agnostic NMS (Appendix A3) | 1 + 6–8 tiles (6 on scene 1, 8 on scene 3) |

The crop-and-merge variant was chosen on scene 1 among tiles of 640, 960 and 1280 px; the 960 px tiles had the best F1. On TUMTraf the frames are smaller and the cameras closer, so the far region starts at 60 m and the tiles are 640 px.

**Oracle.** We also feed the *ground-truth boxes* through the same tracker and speed estimator, in place of the detector. This shows how good speed could be with perfect detection, and so separates detector error from the error of the speed method itself (Section 6.4).

## 4. How performance is measured

- **IoU** (intersection over union) measures how well a predicted box overlaps a labelled box: 1 is perfect, 0 is no overlap. A detection counts as correct if its IoU is at least 0.5. Results at 0.3–0.7 are also reported in Section 5.5.
- **Recall** is the share of labelled vehicles that were detected, per distance bin. **Precision** is the share of detections that are real vehicles.
- **Coverage** is the share of labelled vehicle observations that received a valid speed estimate. Speed error alone would hide missed vehicles, so coverage is reported next to it.
- **Speed MAE** is the mean absolute difference between estimated and reference speed in km/h. Section 5.4 compares setups on the *same* vehicles, so a setup that only tracks easy vehicles does not look better than it is.
- **Runtime** is the detector's wall time per frame. The final runtime comparison was re-run on one GPU type (an NVIDIA H100).
- **Distance bins** are 20 m wide. On I24 the 60–80 m bin is excluded, because vehicles there are cut off by the bottom edge of the image.

---

## 5. Results

### 5.1 Detection falls off sharply with distance at the default input size

![Example frame](figures/fig1_example_scene3.jpg)
*Figure 1. I24 scene 3, frame 1442, far part of the image. Left: full image at 640 px. Right: crop-and-merge. Green = labelled vehicle that was detected, red = labelled vehicle that was missed, blue = detection; numbers are distances in metres. At 640 px most vehicles beyond about 150 m are missed. Crop-and-merge finds nearly all of them. All four setups on this frame: Appendix A4.*

![Scene 3 by distance](figures/fig2_scene3_vs_distance.png)
*Figure 2. I24 scene 3 (test) by distance. Left: detection recall. Middle: speed error. Right: share of vehicles with a valid speed. The dashed line is the oracle (perfect boxes).*

**Table 1. Recall by distance, I24 scene 3 (test), IoU ≥ 0.5.**

| Distance (m) | 80–100 | 100–120 | 120–140 | 140–160 | 160–180 | 180–200 | 200–220 | 220–240 | 240–260 |
|---|---|---|---|---|---|---|---|---|---|
| Labelled boxes | 6,155 | 5,873 | 5,812 | 5,773 | 5,851 | 6,032 | 6,234 | 6,797 | 4,273 |
| Full image @640 | 0.99 | 0.98 | 0.90 | 0.63 | 0.88 | 0.80 | 0.64 | 0.30 | 0.21 |
| Crop-and-merge | 0.99 | 0.98 | 0.99 | 0.90 | 0.99 | 0.98 | 0.99 | 0.97 | 0.88 |
| Full image @1280 | 0.99 | 0.99 | 0.99 | 0.84 | 0.99 | 0.98 | 0.98 | 0.96 | 0.90 |
| Full image @1920 | 0.99 | 0.99 | 0.99 | 0.89 | 1.00 | 0.98 | 0.99 | 0.97 | 0.94 |

- With the default 640 px input, a car 230 m away is about 9 pixels tall when it reaches the detector, and recall drops to 0.2–0.3.
- Any way of giving the detector more pixels fixes this: tiles, or a larger input image.
- The dip at 140–160 m appears in every setup, including the near-perfect ones. An **overhead sign gantry** crosses the road there (Appendix A6). Vehicles whose boxes overlap the gantry's image rows are found 89–92% of the time, against 99% elsewhere, in both clear scenes.

### 5.2 Crop-and-merge works, but a larger input image is cheaper

**Table 2. Overall results, I24 scene 3 (test). Runtime is measured on an H100 GPU.**

| Setup | Recall | Precision | Speed coverage | ID switches | ms per 4K frame | Frames per second |
|---|---|---|---|---|---|---|
| Full image @640 | 0.719 | 0.974 | 0.749 | 101 | 13.5 | 74 |
| **Crop-and-merge** | **0.968** | 0.909 | **0.967** | **43** | 43.6 | 23 |
| Full image @1280 | 0.961 | 0.945 | 0.953 | 59 | 15.4 | 65 |
| Full image @1920 | **0.973** | 0.930 | 0.965 | 48 | 16.6 | 60 |
| Oracle (perfect boxes) | 1.000 | 1.000 | 0.999 | 0 | — | — |

![Trade-off](figures/fig3_tradeoff_h100.png)
*Figure 3. Far-range recall against detector time per frame, all on an H100. Left: I24 scene 3, vehicles at 180–260 m. Right: TUMTraf, 60–120 m.*

- Crop-and-merge raises far-range recall (180–260 m) from 0.50 to 0.96.
- Raising the input to 1280 or 1920 px reaches 0.96–0.97 as well, at about a third of the time. On the H100, the whole-image cost hardly grows with input size (13.5 → 16.6 ms), because preparing the 4K frame dominates the time. Crop-and-merge runs 9 detector passes per frame.
- Precision is slightly lower for the high-resolution setups (0.91–0.95 vs 0.97). Part of this is not real error: some detected vehicles inside the labelled region have no label, so precision is a lower bound for every setup.

### 5.3 Tracking: the gap came from duplicate-box suppression, not from tiling

With the detector library's default settings, the whole-image setups produced about **10× more identity switches** than crop-and-merge (481–528 vs 43 on scene 3). An identity switch is when a vehicle's track ID changes.

The cause is that the library's default duplicate-removal step (NMS) works *per class*. One pickup truck can keep two overlapping boxes, one labelled "car" and one "truck" (Appendix A5), and the tracker jumps between them. Crop-and-merge removes such pairs with class-agnostic NMS when it merges tiles.

Applying the same class-agnostic NMS to the whole-image results, with no new inference, closes the gap:

**Table 3. Effect of class-agnostic NMS on whole-image inference, I24 scene 3.**

| Setup | ID switches, default NMS | ID switches, class-agnostic | Precision, default | Precision, class-agnostic |
|---|---|---|---|---|
| Full image @640 | 275 | 101 | 0.951 | 0.974 |
| Full image @1280 | 528 | 59 | 0.908 | 0.945 |
| Full image @1920 | 481 | 48 | 0.898 | 0.930 |
| Crop-and-merge (already class-agnostic) | — | 43 | — | 0.909 |

Recall is unchanged, precision rises by 2–10 points, and the same holds on scenes 1 and 2 and on TUMTraf. **All other results in this report use class-agnostic NMS for every setup.** This is a useful practical lesson: for vehicle tracking, use class-agnostic suppression.

### 5.4 Speed on the highway: accurate within about 3–5%, and the detector's boxes set the limit

To compare setups fairly, speed error is computed only on the observations that *every* setup and the oracle tracked: 74% of eligible observations on scene 3 and 80% on scene 1.

**Table 4. Speed error on the same vehicles, IoU ≥ 0.5.**

| | Scene 1 (tuning), median 116 km/h | | Scene 3 (test), median 41 km/h | |
|---|---|---|---|---|
| Setup | MAE (km/h) | Relative error | MAE (km/h) | Relative error |
| Full image @640 | 3.65 | 3.2% | 2.47 | 5.4% |
| Crop-and-merge | 3.57 | 3.1% | 2.41 | 5.2% |
| Full image @1280 | 3.49 | 3.0% | 2.41 | 5.2% |
| Full image @1920 | 3.43 | 3.0% | 2.38 | 5.1% |
| Oracle (perfect boxes) | 1.55 | 1.3% | 0.80 | 1.4% |

![Speed on the same vehicles](figures/fig4_speed_same_vehicles.png)
*Figure 4. Speed error by distance, on vehicles tracked by every setup.*

- **The inference setup barely changes speed error** (differences under 0.3 km/h). Once a vehicle is tracked, its speed is about equally good. What crop-and-merge or a larger input buys is *coverage*, meaning more distant vehicles get a speed at all: 0.97 vs 0.75 on scene 3.
- **Most of the error comes from the detected boxes, not from the speed method.** With perfect boxes, scene 3 error stays at 0.2–0.8 km/h from 100 m to 260 m. With detected boxes it grows from about 0.8–1.0 km/h at 100–140 m to 3.3–4.9 km/h at 200–240 m. The detector's box bottom wobbles from frame to frame and, for long trucks, sits at the trailer's rear corner, far from the vehicle's centre (Appendix A12). Trucks have 2.4–3.2× the error of cars.
- Both clear scenes show a bump in speed error at 160–180 m, just beyond the gantry. A possible cause is that vehicles emerging from behind the gantry have less stable boxes; we have not verified this.
- **There is a consistent underestimate:** −3.0 km/h on scene 1 and −1.4 km/h on scene 3, about 2.5–3.5% of the speed. Even the oracle shows part of it (−1.3 and −0.7 km/h). The reason is that the bottom edge of a box is not exactly where the vehicle's footprint is, and the gap changes as the vehicle moves away.
- A single scale factor fitted on scene 1 (×1.016) and applied unchanged to scene 3 reduces the bias from −1.4 to −0.5 km/h and the MAE from 2.41 to 2.23 km/h (crop-and-merge). The underestimate is therefore systematic, and it can be calibrated once per camera.
- The 1 s speed window was checked on scene 1. A 0.5 s window raises MAE by 0.5–0.9 km/h; a 2 s window lowers it by only 0.1–0.2 km/h and slightly reduces coverage. 1 s is kept.
- Appendix A11 shows tracked vehicles with their estimated and reference speeds on one frame.

### 5.5 Sensitivity to the IoU threshold

![IoU sensitivity](figures/fig5_iou_sensitivity.png)
*Figure 5. Recall at IoU thresholds from 0.3 to 0.7. The dotted line marks the threshold used for each dataset's main results.*

**Table 5. Recall (all distances) at different IoU thresholds.**

| Dataset | Setup | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 |
|---|---|---|---|---|---|---|
| I24 scene 3 (test) | Full image @640 | 0.73 | 0.73 | 0.72 | 0.70 | 0.64 |
| | Crop-and-merge | 0.97 | 0.97 | 0.97 | 0.94 | 0.85 |
| | Full image @1920 | 0.98 | 0.98 | 0.97 | 0.94 | 0.85 |
| I24 scene 2 (snow) | Crop-and-merge | 0.69 | 0.67 | 0.65 | 0.63 | 0.55 |
| TUMTraf | Full image @640 | 0.71 | 0.65 | 0.52 | 0.33 | 0.13 |
| | Crop-and-merge | 0.79 | 0.70 | 0.55 | 0.36 | 0.15 |
| | Full image @1920 | 0.77 | 0.68 | 0.54 | 0.36 | 0.14 |

- **On I24 the conclusions do not depend on the threshold.** Recall changes by less than 0.02 between 0.3 and 0.5, and the ranking of setups is the same at every threshold. Beyond 0.6 all setups drop together, because the labels are only accurate to about 1–1.5 m.
- **On TUMTraf, recall depends strongly on the threshold** (0.79 at 0.3 vs 0.55 at 0.5). Its 2D boxes come from 3D lidar boxes, and their outline is larger than the visible vehicle seen from a high camera, so many correct detections overlap the label by only 0.3–0.5 (Appendix A8). Moving the labels in time does not help, which we checked by shifting them up to ±0.3 s, so this is a box-shape mismatch, not a timing one. **For TUMTraf we therefore use IoU ≥ 0.3 as the main threshold** and report 0.5 alongside, a deliberate departure from the proposal's 0.5.

### 5.6 Short range: detection at the TUMTraf intersection

![TUMTraf](figures/fig6_tumtraf_vs_distance.png)
*Figure 6. TUMTraf (IoU ≥ 0.3). Speed error is for moving vehicles (≥ 10 km/h) only, because 58% of labelled vehicles are stopped at traffic lights.*

**Table 6. TUMTraf recall by distance (IoU ≥ 0.3).**

| Distance (m) | 0–20 | 20–40 | 40–60 | 60–80 | 80–100 |
|---|---|---|---|---|---|
| Labelled boxes | 279 | 1,866 | 3,932 | 1,875 | 650 |
| Full image @640 | 0.90 | 0.94 | 0.74 | 0.62 | 0.43 |
| Crop-and-merge (640 px tiles > 60 m) | 0.90 | 0.94 | 0.83 | 0.76 | 0.51 |
| Full image @1280 | 0.90 | 0.94 | 0.82 | 0.71 | 0.52 |

- The same pattern holds at short range. Recall falls with distance, and both crop-and-merge and a larger input recover part of it. Crop-and-merge is best at 60–80 m (0.76 vs 0.62).
- Recall is lower than on I24 at the same pixel size. The causes are frequent occlusion at the intersection (queues of cars behind trucks) and the loose label boxes. Low light is a smaller factor than it first appeared: Section 5.9 shows that most of the night-time drop comes from a label timing error in the night recording, not from the detector.
- Labels beyond 100 m are excluded from conclusions. Most of them are hidden behind an overhead sign gantry at the image edge (Appendix A9), so the camera cannot see them.

### 5.7 Short range: speed at the TUMTraf intersection

Speed is evaluated only for **moving vehicles (reference speed ≥ 10 km/h)**, since 58% of labelled vehicles are stopped at lights.

**Table 7. TUMTraf speed error for moving vehicles, by distance (km/h, IoU ≥ 0.3).**

| Distance (m) | 0–20 | 20–40 | 40–60 | 60–80 | 80–100 | 100–120 |
|---|---|---|---|---|---|---|
| Moving observations (oracle) | 221 | 727 | 685 | 375 | 206 | 68 |
| Full image @640 | 4.8 | 2.5 | 3.0 | 5.3 | 8.0 | 15.7 |
| Crop-and-merge | 4.8 | 2.4 | 3.2 | 5.2 | 11.0 | 15.8 |
| Full image @1280 | 5.3 | 2.4 | 3.1 | 5.0 | 10.9 | 17.5 |
| Oracle (label boxes) | 4.8 | 2.1 | 2.9 | 6.1 | 5.8 | 11.5 |

**Table 8. TUMTraf speed overall, moving vehicles.**

| Setup | Coverage (all vehicles) | MAE on the same 1,187 observations | Relative error |
|---|---|---|---|
| Full image @640 | 0.63 | 3.24 | 13.1% |
| Crop-and-merge | 0.71 | 3.23 | 13.0% |
| Full image @1280 | 0.69 | 3.18 | 12.8% |
| Full image @1920 | 0.70 | 3.23 | 13.0% |
| Oracle (label boxes) | 0.98 | 3.44 | 13.9% |

What this shows:

1. **The setup doesn't matter for speed here either.** On the same vehicles all setups are within 0.06 km/h. Crop-and-merge and larger inputs only raise coverage (0.63 → about 0.70).
2. **Relative error is much higher than on I24** (about 13% vs 3–5%). Intersection traffic moves at 10–50 km/h, so a 3 km/h error is a big share of the speed.
3. **Error depends strongly on distance.** Within 60 m it is 2–3 km/h. Beyond 80 m it rises to 8–18 km/h, mostly because of the **flat-ground assumption**: our ground model is off by under 1 m within 60 m, about 1.5 m at 60–80 m, 2.7 m at 80–100 m and 7 m or more beyond 100 m.
4. **The 0–20 m bin is also high** (about 5 km/h, even with label boxes). Vehicles that close are partly cut off at the image edge.
5. **The oracle is not a true floor here.** On the same observations it is slightly *worse* than the detectors (3.44 vs 3.18–3.24 km/h), and worse at 60–80 m (6.1 vs 5.0–5.3 km/h). Section 6.5 traces this to noisy labels in one recording sequence.
6. **Few observations far out:** 206 at 80–100 m and 68 at 100–120 m, from a handful of vehicles. Differences between setups there (e.g. 8.0 vs 11.0 km/h) are not meaningful.
7. The scale factor learned on I24 does not transfer to this camera (it makes TUMTraf slightly worse, 3.23 → 3.29), as expected for a different camera.

### 5.8 Snow: conditions matter more than the inference setup

![Snow](figures/fig7_scene2_snow_vs_distance.png)
*Figure 7. I24 scene 2, heavy snow. Example frame: Appendix A7.*

- In heavy snow, every setup reaches only 0.60–0.66 recall. Recall is 0.83–0.92 at 60–100 m, falls to 0.2–0.3 at 200–220 m, and is nearly zero beyond 220 m.
- There are stretches of the video where the detector finds 1–2 of about 10 visible vehicles.
- Crop-and-merge and larger inputs do not help here: the limit is visibility, not pixels. The full image @1920 is even slightly worse (0.60), probably because it resolves snowflake detail.
- Speed error on the vehicles that are tracked stays low (about 1.4 km/h, at a median of 45 km/h).

### 5.9 Day, dusk and night

**What data allows this.** I24-3D has no night footage. Its three scenes were filmed at 15:58 (scene 1), 09:00 (scene 2, snow) and 08:26 (scene 3) local time, with the sun 19–47° above the horizon. The I24 results above are therefore daytime results only, and long-range (> 100 m) night performance cannot be measured with these datasets. TUMTraf-V2X does contain low light. Seven of its 10 recordings were made on a July morning, and the other three on an October evening after sunset. We label each recording by the sun's elevation at the site and by the image's mean brightness inside the labelled region:

**Table 9. TUMTraf recordings by lighting (camera south2, 0–100 m).**

| Condition | Recordings | Local time | Sun elevation | Brightness (0–255) | Frames | Labelled boxes | Vehicles | Moving observations |
|---|---|---|---|---|---|---|---|---|
| Day | 0–6 | 2023-07-06, 08:42–09:05 | +31 to +35° | 132–136 | 549 | 5,365 | 100 | 1,705 |
| Dusk | 7, 8 | 2023-10-23, 18:17–18:19 | −2° | 46–56 | 168 | 1,998 | 31 | 375 |
| Night | 9 | 2023-10-23, 18:32 | −4° | 18 | 83 | 1,239 | 19 | 258 |

"Night" here means a dark sky with street lights and headlights at the end of civil twilight (Appendix A14). It is the darkest footage available, but not deep night. The night condition is a single 8-second recording of 19 vehicles, so every night number below has wide uncertainty. We give 95% confidence intervals, resampled over vehicles rather than boxes. All detections, tracks and settings are the ones used in Sections 5.6–5.7 (IoU ≥ 0.3); nothing was re-tuned.

![Day, dusk and night](figures/fig9_day_night_tumtraf.png)
*Figure 9. TUMTraf by lighting condition, full image @1280, IoU ≥ 0.3. (a) Recall by distance. (b) Recall of stopped and moving vehicles. (c) Recall of moving vehicles when the labels are shifted in time: day and dusk peak near 0 s, the night recording near +0.5 s. (d) Speed error of moving vehicles; dashed lines are the oracle. "Night, labels +0.5s" is the night recording with its labels moved 0.5 s later.*

**Finding 1: the night recording's labels are out of sync.** At night, stopped vehicles are detected as well as by day: recall 0.83 vs 0.84 at 1280 px (Figure 9b). Moving vehicles are a different story, at 0.33 vs 0.77. Darkness alone would hurt stopped vehicles too, so something specific to moving vehicles is going on. The night label boxes sit consistently *behind* the moving cars, while the detector's boxes sit on the cars (Appendix A14). We therefore moved the labels in time, as in the TUMTraf latency check of Section 5.5, and re-scored.

**Table 10. Recall of moving vehicles when the labels are moved in time (full image @1280, IoU ≥ 0.3).**

| Label shift | −0.2 s | 0 s | +0.2 s | +0.3 s | +0.5 s | +0.8 s |
|---|---|---|---|---|---|---|
| Day (recordings 0–6) | 0.76 | **0.77** | 0.68 | 0.60 | 0.44 | 0.25 |
| Dusk (7, 8) | 0.64 | **0.77** | 0.72 | 0.69 | 0.50 | 0.27 |
| Night (9) | 0.14 | 0.33 | 0.58 | 0.60 | **0.61** | 0.53 |

Each of recordings 0–8 peaks between −0.3 s and +0.2 s, most of them near 0 s. Only recording 9 needs about +0.3 to +0.6 s. At the stricter IoU 0.5 it peaks clearly at +0.5 s (0.44, vs 0.04 unshifted). Stopped vehicles barely change (0.80–0.83). So the camera timestamps of this one recording are about 0.5 s off from its lidar labels. This is mostly a data error, not a detector failure. Even after the shift, moving vehicles at night are found less often than by day (0.61 vs 0.77). A single shift cannot fit every vehicle if the offset drifts, and the longer night exposure blurs fast cars (Appendix A14). The data cannot separate these two causes, so some real night-time loss on moving vehicles remains possible. Below, "night, labels +0.5 s" is recording 9 re-scored with its labels moved 0.5 s and nothing else changed. This shift was chosen on the same data it is evaluated on, so treat it as a correction of the reference, not as a result. The main TUMTraf tables (Sections 5.5–5.7) still use the labels as provided. Correcting them would raise overall TUMTraf recall by less than 0.01 and moving-vehicle coverage by about 0.03.

**Finding 2: within 80 m, detection does not degrade in low light.**

**Table 11. TUMTraf recall by lighting (IoU ≥ 0.3).** The first four columns cover 0–100 m, with 95% confidence intervals over vehicles. The last column re-weights each condition's per-bin recall at 0–80 m to the night recording's distance mix. This removes the effect of vehicles sitting at different distances in different recordings, and leaves out the 80–100 m bin, which is not comparable (see below).

| Setup | Day | Dusk | Night, as labelled | Night, labels +0.5 s | Same distances, 0–80 m: day / dusk / night (+0.5 s) |
|---|---|---|---|---|---|
| Full image @640 | 0.76 (0.68–0.83) | 0.75 (0.61–0.87) | 0.63 (0.42–0.81) | 0.68 (0.49–0.84) | 0.73 / 0.80 / 0.75 |
| Crop-and-merge | 0.81 (0.75–0.88) | 0.88 (0.80–0.94) | 0.72 (0.54–0.89) | 0.77 (0.60–0.89) | 0.78 / 0.92 / 0.83 |
| Full image @1280 | 0.81 (0.75–0.87) | 0.83 (0.72–0.92) | 0.72 (0.54–0.87) | 0.76 (0.59–0.89) | 0.74 / 0.85 / 0.81 |
| Full image @1920 | 0.81 (0.75–0.88) | 0.81 (0.72–0.91) | 0.73 (0.55–0.87) | 0.77 (0.59–0.89) | 0.75 / 0.84 / 0.82 |

**Table 12. Recall by distance and lighting (IoU ≥ 0.3; night with labels +0.5 s).**

| Distance (m) | 0–20 | 20–40 | 40–60 | 60–80 | 80–100 |
|---|---|---|---|---|---|
| Labelled boxes: day / dusk / night | 203 / 51 / 25 | 1,333 / 319 / 214 | 2,832 / 594 / 506 | 537 / 979 / 359 | 460 / 55 / 135 |
| Vehicles: day / dusk / night | 17 / 6 / 3 | 45 / 8 / 3 | 64 / 12 / 7 | 31 / 15 / 6 | 17 / 6 / 3 |
| Day, full @640 | 0.95 | 0.97 | 0.70 | 0.60 | 0.59 |
| Day, full @1280 | 0.95 | 0.97 | 0.82 | 0.48 | 0.61 |
| Day, crop-and-merge | 0.95 | 0.97 | 0.80 | 0.64 | 0.61 |
| Dusk, full @640 | 0.98 | 1.00 | 0.80 | 0.66 | 0.00 |
| Dusk, full @1280 | 0.94 | 1.00 | 0.79 | 0.84 | 0.04 |
| Dusk, crop-and-merge | 0.98 | 1.00 | 0.93 | 0.86 | 0.04 |
| Night, full @640 | 0.56 | 0.97 | 0.84 | 0.52 | 0.04 |
| Night, full @1280 | 0.56 | 0.97 | 0.86 | 0.67 | 0.30 |
| Night, crop-and-merge | 0.56 | 0.97 | 0.88 | 0.68 | 0.30 |
| *Night, full @1280, labels as provided* | *0.40* | *0.64* | *0.88* | *0.67* | *0.41* |

Each low-light bin holds only 3–15 vehicles (with many boxes each), so a single vehicle can move a bin by 0.1–0.3.

- **Within 80 m, recall at dusk and night is no worse than in daytime.** Compared at the same distances (0–80 m), recall at 1280 px is 0.74 / 0.85 / 0.81 (day / dusk / night), and every setup ranks the same way. The dusk and night values are higher, but the confidence intervals overlap widely and the low-light vehicles stand in other places. So the data rule out a large low-light penalty within 80 m; they do not show that low light helps.
- **Crop-and-merge and larger inputs help at dusk too.** At 60–80 m, dusk recall is 0.66 at 640 px but 0.84–0.86 with crop-and-merge or 1280 px. At night the same comparison is 0.52 vs 0.67–0.68.
- **Low light leaves the detector less certain, but not fooled.** The median confidence of correct detections falls from 0.81 (day) to 0.75 (dusk) and 0.68 (night) at 1280 px. A stricter confidence threshold than our 0.25 would therefore cost more recall at night. False positives do not rise in the dark: 1.6 / 0.9 / 1.2 per frame (day / dusk / night with labels +0.5 s), with precision 0.84 / 0.91 / 0.91. Headlight glare and reflections were not mistaken for vehicles.
- **Beyond 80 m the low-light data cannot answer the question.** Dusk has 6 vehicles and night 3 vehicles there, mostly entering at the right image edge, partly cut off and behind other cars (dusk recall ≈ 0). The daytime far-range vehicles are instead on the left side of the image. These bins compare different places, not different lighting.
- **Very close vehicles (0–20 m)** are worse at night (0.56, 3 vehicles), but these are mostly vehicles cut off by the bottom edge of the image (Appendix A14), as in daytime.

**Finding 3: speed is as accurate at night once the vehicle is tracked.**

**Table 13. Speed of moving vehicles by lighting (full image @1280, IoU ≥ 0.3).**

| | Day | Dusk | Night, as labelled | Night, labels +0.5 s |
|---|---|---|---|---|
| Moving observations | 1,705 | 375 | 258 | 258 |
| Median reference speed | 24 km/h | 25 km/h | 17 km/h | 17 km/h |
| Coverage | 0.58 | 0.66 | 0.33 | 0.58 |
| MAE | 3.5 km/h | 3.0 km/h | 5.3 km/h | 3.5 km/h |
| MAE at 20–40 m | 2.5 km/h | 2.2 km/h | 1.8 km/h | 1.7 km/h |
| Relative error | 14% | 11% | 33% | 22% |
| Oracle MAE (label boxes) | 3.9 km/h | 3.0 km/h | 3.0 km/h | — |

- With the timing fixed, night coverage (0.58) and MAE (3.5 km/h) match daytime. At 20–40 m, where half of the night's moving observations are (3 vehicles), the error is 1.7 km/h. Night *relative* error is higher (22% vs 14%) mainly because night traffic was slower (median 17 vs 24 km/h).
- Beyond 60 m the night error rises to 13–14 km/h (Figure 9d), but this rests on 6 vehicles at 60–80 m and 3 at 80–100 m, with coverage 0.12–0.26. The oracle stays at 3–5 km/h there, so the detector's boxes on these few distant cars at night are the problem. The sample is too small to call it a trend.
- The other speed settings behave the same (crop-and-merge, @640, @1920: MAE 2.9–3.5 km/h at night with labels +0.5 s; file `lighting_tumtraf_summary.csv`).

**Caveats.** The conditions differ in more than light: the date (July vs October), the traffic (night traffic is slower and more of it is queued), and where in the image the vehicles are. One night recording of 19 vehicles cannot represent night in general. The evening scenes are lit by street lights, the night was only 4° past sunset, and deep night, rain at night or highway ranges were not available. The val split has 27 more evening frames, but they are held-out frames from the same recordings (0.1 s from a training frame), so they are not independent evidence. They give the same picture: recall at 1280 px of 0.82 / 0.82 / 0.72 for day / dusk / night, with the night labels as provided.

---

## 6. Questions and answers

These came up while reviewing the results. They explain design choices and how to read the numbers.

### 6.1 Is the system "fantastic" at estimating speed?

Partly. On the highway, error is about 3–5% of the speed for vehicles that are tracked. Five caveats keep that from being a blanket claim:

1. **The reference is not true speed.** It comes from the labelled positions, and the labels were placed using the same camera calibration the estimator uses. A calibration that stretched all distances would affect both alike, and the error would not show it. The numbers measure agreement with the labels, not accuracy against radar or GPS.
2. **Error only counts vehicles that got a speed.** The 640 baseline gives a speed for 75% of scene-3 vehicles and skips the hard, far ones. That is why Table 4 compares setups on the same vehicles.
3. **Speeds are biased low by about 3%,** partly even with perfect boxes (Section 5.4). One correction factor per camera removes most of it.
4. **Error grows with distance:** about 1 km/h at 100–140 m and 3–5 km/h beyond 200 m on I24.
5. **It does not carry over to the intersection:** about 13% relative error on TUMTraf, and 8–18 km/h beyond 80 m.

Also, the detector itself does not estimate speed. Speed comes from the tracker plus the mapping of box positions onto the road. Because the error is nearly identical across all inference setups, the speed step and box quality are the limits, not which detector setup is used.

### 6.2 Why map the box's bottom-centre to the road, and not the box centre?

The calibration (Section 6.3) maps image points onto the **road surface**. It assumes every pixel it receives shows something at height 0. The bottom-centre of a box is roughly where the vehicle touches the road, so it fits that assumption.

The box centre is about half a vehicle height above the road: about 0.75 m for a car and 2 m or more for a truck. A point at height *z* on a vehicle at ground distance *d*, seen from a camera at height *H*, is mapped to distance *d·H/(H − z)* instead of *d*. That error grows in proportion to distance, so the measured position moves faster than the vehicle, and **speed is overestimated by about z/(H − z)**. The size of that overestimate depends on the vehicle's height, which the system does not know.

We tested both choices on the same observations (Appendix A12 shows both points on real boxes).

**Table 9. Speed error (km/h) with the bottom-centre vs the box centre mapped to the road, moving vehicles.**

| Dataset | Setup | Bottom-centre MAE (bias) | Box centre MAE (bias) |
|---|---|---|---|
| I24 scene 3 (test) | Oracle (perfect boxes) | **0.75** (−0.67) | 1.49 (+1.26) |
| | Full image @1280 | 2.72 (−1.32) | 2.75 (+0.64) |
| | Crop-and-merge | 2.73 (−1.35) | 2.61 (+0.55) |
| I24 scene 1 (tuning) | Oracle (perfect boxes) | **1.55** (−1.24) | 2.34 (+2.08) |
| | Full image @1280 | 3.52 (−2.94) | 3.11 (+1.14) |
| TUMTraf (IoU 0.3) | Oracle (label boxes) | **5.16** (+0.16) | 7.40 (+4.80) |
| | Full image @1280 | **3.55** (−0.94) | 4.80 (+1.06) |

- **The predicted effect is real:** the box centre overestimates speed, more for tall vehicles. With perfect boxes on I24 the overestimate is +1.4–1.7% for cars and +4.4–5.0% for trucks and buses; on TUMTraf, where the camera is closer and looks down more steeply, it is +16–21%.
- **With accurate boxes, or a steep view, the bottom-centre is clearly better:** the oracle on I24, and both oracle and detectors on TUMTraf.
- **With real detector boxes on the I24 highway, the two are about equal.** The detector's box bottom has its own underestimate, large for long trucks (−7.5 km/h on scene 1), which offsets its advantage. After fitting one scale factor per method on scene 1, both give 2.46–2.58 km/h on scene 3. With perfect boxes the bottom-centre still wins after calibration (0.71 vs 0.85 km/h; trucks 1.96 vs 3.51).

So the bottom-centre is the principled choice and the better one when boxes are accurate. On this highway, with today's detector boxes, it makes little difference after calibration.

### 6.3 What is the "calibration"?

Calibration is the information that links **pixels in the image** to **positions in the real world**. Without it the system only knows that a car is at pixel (1500, 900); with it, the system knows the car is 180 m from the pole, in lane 3.

```
 world (metres/feet) ──P──►  image (pixels)        "where will this 3D point appear?"
 image (pixels)      ──H──►  road (metres/feet)    "where on the road is this pixel?"
```

- **P, the projection matrix (3×4),** takes any 3D point and gives the pixel it lands on. We use it to draw the labelled 3D boxes into the image, which gives the 2D ground-truth boxes (Appendix A1).
- **H, the homography (3×3),** goes from pixel to road. One pixel could be anything along a ray from the camera, so this only works with an extra assumption: the point lies on the flat road. We use H for speed and distance.

**I24-3D** (calibration supplied with the dataset):

- The authors clicked matching points, such as lane-marking corners, in each camera image and in an overhead aerial image of the road; fitting the best mapping between the two gives H.
- They also marked three **vanishing points** (where lines along the road, across it, and straight up appear to meet). These were used to build P. Mapping the vertical vanishing point through H gives the road point directly below the camera; all our distances are measured from there, and the poles came out 500 ft apart, as expected.
- The road curves slightly, so a small sideways correction is applied depending on position along the road; the two carriageways have separate calibrations. Units are feet, and pixel values are at 1080p (the videos are 4K, so we scale ×2).

**TUMTraf-V2X** (from the dataset's development kit):

- The kit gives P from the lidar's frame to each camera: the lens parameters (focal length, image centre) combined with the camera's position and orientation. For camera south1 the file holds an outdated matrix; the correct one is hard-coded in the kit.
- The kit has no road homography, so we built one. We fitted a plane to the bottoms of all labelled vehicle boxes (a road about 8 m below the lidar, 2% slope, fit to about 0.25 m), then worked out which pixel maps to which point on that plane.

**Where calibration limits the results.** H assumes a perfectly flat road (plus the curvature correction on I24). We measured its error by projecting labelled vehicles into the image and mapping them back: about 0.25 m median along the road on I24; on TUMTraf under 1 m within 60 m, 2.7 m at 80–100 m, and 7 m or more beyond 100 m.

### 6.4 What is the "oracle"?

The oracle replaces the detector with the answers: the **ground-truth boxes** (the labelled 3D boxes drawn into the image) are fed into the same tracker and speed estimator. Every labelled vehicle is "detected" in every frame, in exactly the right place. The name comes from machine learning, where an oracle is a component that knows the right answer.

It splits speed error into two parts. Whatever error the oracle still has belongs to the **speed method** (box bottom vs footprint, flat road, 1 s fit). The extra error of a real setup belongs to the **detector**. On I24 scene 3 the oracle's error is 0.8 km/h and the real setups' about 2.4 km/h, so detection adds about 1.6 km/h.

What it is not:

- **Not a detection result.** Its recall and precision are 1.0 by construction.
- **Not a true floor on TUMTraf.** There the label boxes come from lidar and are only as good as the labels (Section 6.5).

An earlier draft of this report added 2–4 px of random noise to the oracle boxes to mimic real detections. That noise alone added error (I24 scene 3: 1.52 km/h with noise vs 0.75 without; TUMTraf: 3.71 vs 3.52), especially at TUMTraf's 10 frames per second, so all oracle numbers in this version use the exact label boxes.

### 6.5 Why is the TUMTraf oracle worse than the real detectors?

1. **Part of it was the added noise** in the earlier draft (Section 6.4). Without it, the oracle and the detector are close overall.
2. **The rest comes from one recording sequence with noisy labels.** By distance, the oracle is worse at 60–80 m (Table 7: 6.1 vs 5.0–5.3 km/h; 7.1 vs 4.8 km/h when only the oracle and full image @1280 are compared, on the observations both tracked). Six of the eight worst vehicles there come from **sequence 5**. In that sequence the labelled positions jitter from frame to frame: a median of 0.13 m, against 0.00–0.08 m in the other nine sequences. The oracle is built from those labels, so it inherits the jitter: its road point moves 0.4–1.2 m frame to frame on those vehicles, against 0.1–0.3 m for the detector, which reads the image directly. Appendix A13 shows one such vehicle: the oracle's speed swings between about 3 and 44 km/h while the detector follows the reference closely. Why label jitter of 0.13 m becomes road-point jitter of 0.4–1.2 m is not fully explained. Our guess is that the shallow viewing angle at that range amplifies small shifts of the projected label box, but we have not verified it.
3. **Ruled out:** turning vehicles (the oracle is not worse on sharp turns), wobbling label size or heading (both constant frame to frame beyond 40 m), and camera–lidar timing (offsets look the same in sequences 0–8; sequence 5 peaks at 0 to −0.1 s, like the others). The one sequence with a timing problem is sequence 9, the night recording (Section 5.9).

So on TUMTraf, the oracle shows what the *labels* support, not what perfect detection would give. On I24 the hand-made labels are smooth, and the oracle stays a meaningful floor.

---

## 7. Data problems found and fixed

These issues would have distorted the results if left unchecked:

1. **One-frame offset between labels and video (I24).** Matching label frame *f* to video frame *f*+1 increases the box overlap with detections in every 10 s window of scenes 1 and 3: median IoU 0.79–0.85 vs 0.63–0.77. Scene 2 shows no consistent offset. Correcting it raised scene 1 recall from about 0.90 to 0.96 (Appendix A2).
2. **Broken smoothed trajectories (I24 scene 1).** The dataset's smoothed trajectories disagree with the per-frame labels for 46 vehicles after frame ~2700, by hundreds to thousands of feet. Reference speeds were therefore computed from the per-frame labels. On scenes 2 and 3 the two methods agree to within 0.3 km/h (median).
3. **Loose 2D boxes from lidar labels (TUMTraf).** These led to IoU 0.3 for TUMTraf (Section 5.5).
4. **Noisy labels in TUMTraf sequence 5** (Section 6.5).
5. **A 0.5 s label/image offset in TUMTraf sequence 9, the night recording.** Its labels lag the camera image, so moving vehicles that were detected correctly counted as misses (night moving-vehicle recall 0.33 instead of 0.61). Found with a time-shift sweep per recording (Section 5.9, Appendix A14).

## 8. Limitations

- **Reference speeds come from the labels.** The labels were made with the same camera calibration, so a calibration scale error would affect estimate and reference alike and would not show up in our error.
- **Road model.** I24 uses a flat road plus a curvature correction; TUMTraf uses a single flat plane. Both become inaccurate far away (Section 6.3).
- **Label coverage and quality.** Some vehicles inside the labelled region are unlabelled, so precision is a lower bound. Labels end at the edge of the labelled region (about 240–260 m on I24). TUMTraf labels are loose (IoU 0.3) and noisy in one sequence, so its oracle is not a strict floor.
- **Occlusion.** Sign gantries hide vehicles at 140–160 m on I24 and beyond 100 m on TUMTraf.
- **Box position.** The bottom-centre of a 2D box is not exactly where the vehicle touches the road; for long trucks it is far off. This causes most of the 2.5–3.5% speed underestimate and the higher truck error.
- **Scope.** One highway camera and one intersection camera, one detector, and no retraining. The I24 test scene is 60 s long; the TUMTraf data is 100 s.
- **Lighting.** No night data on I24, so long-range night performance is unmeasured. On TUMTraf, "night" is one 8-second evening recording under street lights (19 vehicles), recorded on a different day from the daytime data. Its labels had to be re-timed by an offset estimated from the same data, and it says nothing beyond 80 m.
- **Runtime.** All runtimes in the main comparison were measured on one GPU type (H100), timing the detector only; tracking adds about 1–4 ms per frame on the CPU.

## 9. Conclusions

1. With a pretrained detector at its default input size, a roadside 4K camera **loses most vehicles beyond about 200 m**, even though they are clearly visible to a person.
2. **Giving the detector more pixels solves it.** On a modern GPU, a larger whole-image input does this as well as crop-and-merge for about a third of the cost. Crop-and-merge is the better choice only when the input size cannot be raised, for example on smaller hardware or with fixed-size models, or when the far region needs more magnification than the full frame allows.
3. **Speed estimation is accurate to about 3–5% on the highway** wherever vehicles are tracked, and it hardly depends on how detection was run. Its error is dominated by where the detector's box bottom lands (worst for long trucks) and a systematic underestimate that can be calibrated; at long range at the intersection, by the ground-plane model.
4. **Low light, as far as it could be tested, is not the limit within 80 m.** At a street-lit intersection at dusk and early night, the same detector finds about as many vehicles as by day, and speed is as accurate. Its confidence drops, so thresholds tuned in daylight should be checked at night. The apparent night-time collapse in the raw numbers was a labelling error.
5. **Practical rules:** use class-agnostic duplicate removal for tracking; check label/video synchronisation, per recording, before evaluating; report coverage next to speed error; compare speed on the same vehicles; choose the IoU threshold to match how the labels were made; and do not assume an oracle built from labels is perfect.

---

## Reproducibility

All code is in `scripts/`; `scripts/README.md` explains the pipeline, commands and conventions. The main steps are `build_gt.py` / `build_gt_tumtraf.py` → `detect.py` → `track_speed.py` → `evaluate.py` → `summarize.py` / `analysis.py` / `point_ablation.py`; the day/dusk/night analysis is `lighting.py` (writes `report/lighting_*.csv` and Figure 9); appendix images come from `render_appendix.py`. All tables are in `outputs/results/yolo11l/`: `summary*.csv`, `bins*.csv`, and `report/*.csv`.

## Reused components and references

- Ultralytics YOLO11 and ByteTrack: <https://github.com/ultralytics/ultralytics>
- D. Gloudemans, D. Work, Y. Wang, G. Gumm, W. Barbour. *The Interstate-24 3D Dataset: a new benchmark for 3D multi-camera vehicle tracking.* BMVC 2023. Our projection code follows the dataset's `homography.py`.
- D. Gloudemans et al. *I-24 MOTION: An instrument for freeway traffic science.* Transportation Research Part C, 155, 104311, 2023.
- W. Zimmer et al. *TUMTraf V2X Cooperative Perception Dataset.* CVPR 2024. Box and projection code follows the TUMTraf development kit.

---

## Appendix: example images for each experiment

Colour key used in most images: **green** = labelled vehicle that was detected, **red** = labelled vehicle that was missed, **blue** = detection matched to a label, **magenta** = false positive inside the labelled region, **grey** = ignored detection outside the labelled region. Numbers next to boxes are distances in metres unless stated otherwise.

### A1. Ground truth: labelled 3D boxes drawn into the image

![I24 ground-truth boxes](figures/appendix/A_gt_boxes_i24_scene3.jpg)
*I24 scene 3, far field. Green: 2D ground-truth boxes from the projected 3D labels, with distances; red: labelled vehicles outside the labelled region (ignored); magenta line: edge of the labelled region. The boxes fit the vehicles out to 260 m. Vehicles beyond the line are visible but unlabelled.*

![TUMTraf 3D labels](figures/appendix/A_gt_boxes_tumtraf_3d.jpg)
*TUMTraf camera south2, train frame 400: the lidar 3D labels drawn into the camera image (calibration check). The 3D boxes sit on the vehicles; the 2D ground-truth box is the rectangle around each 3D box, which is why it is looser than the visible vehicle.*

### A2. Label/video synchronisation (Section 7)

![Label offset](figures/appendix/A_label_offset_scene1_f1000.jpg)
*I24 scene 1 (about 116 km/h, so about 1 m per frame), far field. Left: label frame 1000 drawn on video frame 1000; the boxes are slightly offset from the vehicles. Right: the same labels on video frame 1001, where they fit better. Across whole scenes the +1 shift raises the median overlap from 0.63–0.77 to 0.79–0.85.*

### A3. Where crop-and-merge places its tiles (Section 3)

![Tiles](figures/appendix/A_tiles.jpg)
*Top: I24 scene 3, 8 tiles of 960 px over the region beyond 120 m. Bottom: TUMTraf, 4 tiles of 640 px over the region beyond 60 m. Red: the far region (computed from the calibration); magenta: the labelled region. Nearby vehicles are handled by the extra full-frame pass.*

### A4. The four inference setups on the same frame (Sections 5.1–5.2)

![Four setups](figures/appendix/A_setups_scene3_f1442.jpg)
*I24 scene 3, frame 1442, far field. Full image @640 finds 20 of 36 labelled vehicles; crop-and-merge 35; full image @1280 and @1920 34 each. Most of the remaining misses are under the sign gantry.*

### A5. Duplicate boxes from per-class NMS (Section 5.3)

![NMS duplicates](figures/appendix/A_nms_duplicates_scene3_f200.jpg)
*I24 scene 3, frame 200, full image @1280. Left: with Ultralytics' default per-class NMS, the pickup keeps two boxes, "car 0.52" (thick blue) and "truck 0.42" (thin yellow), because they have different classes. The tracker can attach to either one, which causes identity switches. Right: class-agnostic NMS keeps one box.*

### A6. Sign gantry occlusion at 140–160 m (Section 5.1)

![Gantry](figures/appendix/A_gantry_scene3_f1146.jpg)
*I24 scene 3, frame 1146, full image @1920. Vehicles partly behind the gantry's truss are missed (red) or matched poorly, while vehicles just before and after it are found.*

### A7. Heavy snow (Section 5.8)

![Snow](figures/appendix/A_snow_scene2_f861.jpg)
*I24 scene 2, frame 861, full image @1280. Only the nearest truck is found (green); the other labelled vehicles (red) are barely visible in the snow, whatever the input size.*

### A8. Why TUMTraf needs a looser IoU threshold (Section 5.5)

![TUMTraf IoU](figures/appendix/A_tumtraf_iou_f300.jpg)
*TUMTraf frame 300. Each label box (from lidar) is coloured by its best IoU with a detection (blue). Green: IoU ≥ 0.5; yellow: 0.3–0.5, counted as a match only at IoU 0.3; red: below 0.3, here a vehicle mostly hidden behind the white truck. The label boxes are larger than the visible vehicles, so several correct detections score only about 0.4–0.6.*

### A9. TUMTraf labels beyond 100 m (Section 5.6)

![TUMTraf far labels](figures/appendix/A_tumtraf_far_labels_f558.jpg)
*TUMTraf frame 558 (dusk). Red: labelled vehicles 106–166 m away. They sit behind the overhead sign gantry at the right edge and are barely visible to this camera, so labels beyond 100 m are excluded from conclusions.*

### A10. Recall drop with distance, side by side (Section 5.1)

Figure 1 in Section 5.1 shows full image @640 against crop-and-merge on the same frame.

### A11. Tracking and speed on one frame (Section 5.4)

![Speed overlay](figures/appendix/A_speed_scene3_f1442.jpg)
*I24 scene 3, frame 1442, crop-and-merge. Each tracked vehicle shows its track number and estimated / reference speed in km/h; the white dot is the box point mapped to the road. Green: error under 3 km/h; yellow: 3–6 km/h; red: over 6 km/h, no valid speed yet, or not tracked. Congested lanes run at 15–45 km/h, and the far lanes at 100–120 km/h.*

### A12. Bottom-centre vs box centre (Section 6.2)

![Point choice](figures/appendix/A_point_choice_scene3_f1442.jpg)
*I24 scene 3, frame 1442. Green dot: bottom-centre of each detected box (the point used). Red dot: box centre (the ablation). Yellow cross: the labelled footprint centre. For cars, the bottom-centre is close to the footprint. For long trucks it sits at the trailer's rear corner, far from the footprint centre, which is why trucks have the largest speed errors.*

### A13. TUMTraf sequence 5: noisy labels make the oracle noisy (Section 6.5)

![Sequence 5](figures/appendix/A_tumtraf_seq5_vehicle198.png)
*TUMTraf sequence 5, vehicle 198 at 60–80 m. Black: reference speed (1 s fit of the labels). Pink: oracle (label boxes through the speed method), swinging between about 3 and 44 km/h. Green: full image @1280 detector, which follows the reference closely.*

### A14. Day, dusk and night at the TUMTraf intersection (Section 5.9)

![Day, dusk and night](figures/appendix/A_day_dusk_night_tumtraf.jpg)
*TUMTraf camera south2, full image @1280, IoU ≥ 0.3, labels within 100 m. Top: day (recording 3) and dusk (recording 7). Bottom: the same night frame (recording 9) with its labels as provided (left) and moved 0.5 s later (right). On the left, the label of the car at 23 m sits behind the car, so the detection on it counts as a false positive (magenta) and the label as a miss (red). On the right, the label lies on the car and it is matched. The large red boxes at the bottom are labelled vehicles cut off by the bottom edge of the image, missed day and night alike.*
