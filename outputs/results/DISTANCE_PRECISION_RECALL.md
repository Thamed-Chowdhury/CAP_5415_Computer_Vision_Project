# Recall and precision by distance

YOLO11-l (COCO, no retraining), confidence ≥ 0.25. Distance bins are 20 m wide.

- **Recall:** share of labelled vehicles that were detected, binned by the vehicle's true (labelled) distance.
- **Precision:** share of detections that match a labelled vehicle, binned by the detection's *estimated* distance (box bottom-centre mapped to the road). Detections outside the labelled region are ignored, and some real vehicles inside it are unlabelled, so precision is a lower bound.
- **I24** uses IoU ≥ 0.5. The 60–80 m bin is left out because vehicles there are cut off by the bottom of the image.
- **TUMTraf** uses IoU ≥ 0.3 as the main threshold, because its 2D boxes come from loose lidar cuboids (report Section 5.5); IoU 0.5 is shown too. Bins stop at 100 m, beyond which most labels are hidden behind a sign gantry.
- Full-image setups use class-agnostic NMS, as in the report.

Machine-readable version: [`yolo11l/distance_precision_recall.csv`](yolo11l/distance_precision_recall.csv). All metrics per bin (coverage, speed error, ID switches, ...): `yolo11l/bins.csv` and `yolo11l/bins_iou30.csv`.

## I24-3D scene 3 (test scene, clear, dense traffic)

**Recall (by true distance)**

| Setup | 80-100 m | 100-120 m | 120-140 m | 140-160 m | 160-180 m | 180-200 m | 200-220 m | 220-240 m | 240-260 m |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Labelled boxes* | *6,155* | *5,873* | *5,812* | *5,773* | *5,851* | *6,032* | *6,234* | *6,797* | *4,273* |
| Full image @640 | 0.993 | 0.982 | 0.903 | 0.631 | 0.880 | 0.800 | 0.635 | 0.305 | 0.205 |
| Crop-and-merge (960 px tiles > 120 m) | 0.993 | 0.982 | 0.986 | 0.901 | 0.994 | 0.985 | 0.986 | 0.969 | 0.882 |
| Full image @1280 | 0.994 | 0.987 | 0.987 | 0.839 | 0.995 | 0.983 | 0.980 | 0.961 | 0.897 |
| Full image @1920 | 0.993 | 0.987 | 0.990 | 0.888 | 0.996 | 0.985 | 0.987 | 0.975 | 0.941 |

**Precision (by estimated distance)**

| Setup | 80-100 m | 100-120 m | 120-140 m | 140-160 m | 160-180 m | 180-200 m | 200-220 m | 220-240 m | 240-260 m |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Full image @640 | 0.995 | 0.985 | 0.954 | 0.953 | 0.984 | 0.974 | 0.970 | 0.967 | 0.846 |
| Crop-and-merge (960 px tiles > 120 m) | 0.995 | 0.982 | 0.728 | 0.731 | 0.985 | 0.979 | 0.983 | 0.957 | 0.856 |
| Full image @1280 | 0.990 | 0.993 | 0.969 | 0.726 | 0.998 | 0.990 | 0.992 | 0.954 | 0.850 |
| Full image @1920 | 0.980 | 0.988 | 0.852 | 0.730 | 0.994 | 0.992 | 0.995 | 0.960 | 0.866 |

## I24-3D scene 1 (tuning scene, clear, free-flowing)

**Recall (by true distance)**

| Setup | 80-100 m | 100-120 m | 120-140 m | 140-160 m | 160-180 m | 180-200 m | 200-220 m | 220-240 m |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *Labelled boxes* | *5,690* | *5,637* | *5,609* | *5,570* | *5,550* | *5,350* | *4,295* | *270* |
| Full image @640 | 0.979 | 0.974 | 0.894 | 0.544 | 0.826 | 0.814 | 0.751 | 0.533 |
| Crop-and-merge (960 px tiles > 120 m) | 0.979 | 0.975 | 0.972 | 0.860 | 0.995 | 0.994 | 0.985 | 0.967 |
| Full image @1280 | 0.983 | 0.985 | 0.977 | 0.833 | 0.990 | 0.987 | 0.978 | 0.918 |
| Full image @1920 | 0.983 | 0.984 | 0.976 | 0.864 | 0.993 | 0.992 | 0.985 | 0.948 |

**Precision (by estimated distance)**

| Setup | 80-100 m | 100-120 m | 120-140 m | 140-160 m | 160-180 m | 180-200 m | 200-220 m | 220-240 m |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full image @640 | 0.799 | 0.797 | 0.777 | 0.841 | 0.820 | 0.762 | 0.508 | 0.093 |
| Crop-and-merge (960 px tiles > 120 m) | 0.799 | 0.794 | 0.767 | 0.810 | 0.801 | 0.757 | 0.541 | 0.236 |
| Full image @1280 | 0.809 | 0.806 | 0.794 | 0.839 | 0.810 | 0.764 | 0.546 | 0.244 |
| Full image @1920 | 0.806 | 0.805 | 0.780 | 0.818 | 0.813 | 0.765 | 0.546 | 0.209 |

## I24-3D scene 2 (heavy snow, stress test)

**Recall (by true distance)**

| Setup | 80-100 m | 100-120 m | 120-140 m | 140-160 m | 160-180 m | 180-200 m | 200-220 m | 220-240 m | 240-260 m |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Labelled boxes* | *2,933* | *2,895* | *2,861* | *2,921* | *2,989* | *2,673* | *2,221* | *1,084* | *65* |
| Full image @640 | 0.880 | 0.750 | 0.740 | 0.761 | 0.658 | 0.539 | 0.203 | 0.005 | 0.000 |
| Crop-and-merge (960 px tiles > 120 m) | 0.880 | 0.750 | 0.757 | 0.779 | 0.700 | 0.586 | 0.235 | 0.010 | 0.000 |
| Full image @1280 | 0.883 | 0.759 | 0.754 | 0.762 | 0.675 | 0.617 | 0.321 | 0.022 | 0.015 |
| Full image @1920 | 0.833 | 0.663 | 0.663 | 0.692 | 0.624 | 0.550 | 0.275 | 0.016 | 0.000 |

**Precision (by estimated distance)**

| Setup | 80-100 m | 100-120 m | 120-140 m | 140-160 m | 160-180 m | 180-200 m | 200-220 m | 220-240 m | 240-260 m |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Full image @640 | 0.943 | 0.957 | 0.915 | 0.903 | 0.930 | 0.877 | 0.765 | — | — |
| Crop-and-merge (960 px tiles > 120 m) | 0.943 | 0.946 | 0.870 | 0.863 | 0.913 | 0.873 | 0.771 | 1.000 | — |
| Full image @1280 | 0.885 | 0.918 | 0.903 | 0.883 | 0.911 | 0.905 | 0.753 | 0.571 | — |
| Full image @1920 | 0.858 | 0.867 | 0.864 | 0.863 | 0.911 | 0.892 | 0.703 | 0.750 | — |

## TUMTraf-V2X, camera south2 (intersection), IoU ≥ 0.3 (main threshold)

**Recall (by true distance)**

| Setup | 0-20 m | 20-40 m | 40-60 m | 60-80 m | 80-100 m |
|---|---:|---:|---:|---:|---:|
| *Labelled boxes* | *279* | *1,866* | *3,932* | *1,875* | *650* |
| Full image @640 | 0.903 | 0.936 | 0.739 | 0.617 | 0.426 |
| Crop-and-merge (640 px tiles > 60 m) | 0.903 | 0.937 | 0.830 | 0.762 | 0.508 |
| Full image @1280 | 0.900 | 0.938 | 0.825 | 0.706 | 0.520 |
| Full image @1920 | 0.878 | 0.937 | 0.823 | 0.703 | 0.514 |

**Precision (by estimated distance)**

| Setup | 0-20 m | 20-40 m | 40-60 m | 60-80 m | 80-100 m |
|---|---:|---:|---:|---:|---:|
| Full image @640 | 0.703 | 0.914 | 0.961 | 0.895 | 0.586 |
| Crop-and-merge (640 px tiles > 60 m) | 0.703 | 0.894 | 0.889 | 0.872 | 0.578 |
| Full image @1280 | 0.663 | 0.902 | 0.898 | 0.890 | 0.589 |
| Full image @1920 | 0.644 | 0.891 | 0.864 | 0.868 | 0.585 |

## TUMTraf-V2X, camera south2 (intersection), IoU ≥ 0.5

**Recall (by true distance)**

| Setup | 0-20 m | 20-40 m | 40-60 m | 60-80 m | 80-100 m |
|---|---:|---:|---:|---:|---:|
| *Labelled boxes* | *279* | *1,866* | *3,932* | *1,875* | *650* |
| Full image @640 | 0.444 | 0.641 | 0.550 | 0.470 | 0.358 |
| Crop-and-merge (640 px tiles > 60 m) | 0.444 | 0.649 | 0.562 | 0.579 | 0.429 |
| Full image @1280 | 0.459 | 0.647 | 0.575 | 0.518 | 0.417 |
| Full image @1920 | 0.498 | 0.660 | 0.556 | 0.518 | 0.428 |

**Precision (by estimated distance)**

| Setup | 0-20 m | 20-40 m | 40-60 m | 60-80 m | 80-100 m |
|---|---:|---:|---:|---:|---:|
| Full image @640 | 0.433 | 0.710 | 0.728 | 0.670 | 0.510 |
| Crop-and-merge (640 px tiles > 60 m) | 0.433 | 0.699 | 0.614 | 0.648 | 0.501 |
| Full image @1280 | 0.424 | 0.698 | 0.637 | 0.650 | 0.491 |
| Full image @1920 | 0.429 | 0.693 | 0.585 | 0.642 | 0.499 |
