# How Far Can a Roadside Camera See?

This CAP 5415 (Computer Vision) course project studies a practical question:

> **How does distance affect a roadside camera's ability to detect vehicles and estimate their speed?**

The project was completed at the University of Central Florida in Fall 2026 by Md Thamed Bin Zaman Chowdhury.

## Project overview

Vehicles close to a camera occupy many pixels and are usually easy to detect. Farther away, the same vehicles may
occupy only a few pixels and become much harder to find. A single accuracy score for an entire video hides this
difference.

This project therefore measures performance in **20-meter distance ranges**. It evaluates two tasks:

- **Vehicle detection:** Was each vehicle found?
- **Speed estimation:** When a vehicle was tracked, how accurate was its estimated speed?

It also compares two ways of processing each image:

1. **Full-image inference:** Resize the entire camera frame and run the detector once.
2. **Crop-and-merge inference:** Divide the distant part of the image into overlapping tiles, run the detector on
   enlarged tiles, and merge duplicate detections.

The main goal is to determine whether crop-and-merge allows the camera to detect vehicles at greater distances—and
whether that improvement is worth the additional processing time.

## How the system works

The processing pipeline is:

```text
Video frame → YOLO11-l vehicle detection → ByteTrack tracking
            → image-to-road mapping → speed estimation
```

- **Detector:** pretrained YOLO11-l using COCO weights; no model retraining is performed.
- **Tracker:** ByteTrack links detections of the same vehicle across consecutive frames.
- **Position:** the bottom-center point of each vehicle box is projected onto the road using camera calibration.
- **Speed:** a straight line is fitted to one second of vehicle positions, and its slope gives the estimated speed.

## Datasets

The experiments use two public datasets with different road environments:

- [I24-3D](https://github.com/I24-MOTION/I24-3D-dataset): highway footage from camera `p1c1`, with labeled vehicles
  approximately 80–260 m from the camera.
- [TUMTraf-V2X](https://github.com/tum-traffic-dataset/tum-traffic-dataset-dev-kit): urban-intersection footage from
  camera `south2`, covering approximately 0–100 m.

## Main findings

The central result is simple: **image resolution has a large effect on long-distance detection, but the method used
to obtain that resolution matters less than expected.**

On I24 scene 3, the held-out test scene:

- At the default 640-pixel input size, recall drops from 0.98–0.99 at 80–120 m to about 0.2–0.3 beyond 220 m.
- Crop-and-merge keeps recall between 0.88 and 0.99 out to 260 m.
- Processing the full image at 1280 or 1920 pixels achieves similar recall at roughly one-third of the
  crop-and-merge runtime.
- The apparent tracking advantage of crop-and-merge came from **class-agnostic non-maximum suppression (NMS)**,
  not from tiling itself.
- For vehicles successfully tracked by every setup, speed error is about 2.4–2.5 km/h (roughly 5%). The inference
  setup has little effect on this error.
- Weather and road geometry matter more than the inference setup. Snow reduces recall to 0.6–0.7, while the
  flat-road assumption limits speed accuracy beyond 80 m at the intersection.
- In TUMTraf footage, dusk and early-night recall within 80 m is no worse than daytime recall after correcting a
  0.5-second offset between night images and labels. I24-3D does not contain night footage.

### Test-scene results

The table below reports I24 scene 3 results at an intersection-over-union threshold of 0.5. Runtime was measured on
one NVIDIA H100 GPU.

| Setup | Recall | Precision | Speed coverage | ID switches | Time per 4K frame |
|---|---:|---:|---:|---:|---:|
| Full image at 640 px | 0.719 | 0.974 | 0.749 | 101 | 13.5 ms |
| Crop-and-merge: 960 px tiles beyond 120 m | 0.968 | 0.909 | 0.967 | 43 | 43.6 ms |
| Full image at 1280 px | 0.961 | 0.945 | 0.953 | 59 | 15.4 ms |
| Full image at 1920 px | 0.973 | 0.930 | 0.965 | 48 | 16.6 ms |
| Oracle: ground-truth boxes | 1.000 | 1.000 | 0.999 | 0 | — |

In this table:

- **Recall** is the fraction of labeled vehicles that the system detects.
- **Precision** is the fraction of detections that correspond to real labeled vehicles.
- **Speed coverage** is the fraction of labeled vehicle observations for which the system produces a speed estimate.
- **ID switches** count how often the tracker incorrectly changes a vehicle's identity.
- **Oracle** replaces detector output with label boxes, showing the best possible result for the later pipeline stages.

For the complete analysis, see the [project report](report/report.md). The original proposal is available in
[docs/proposal.pdf](docs/proposal.pdf).

## Repository structure

```text
├── README.md               Project overview and reproduction guide (this file)
├── LICENSE                 MIT License
├── requirements.txt        Python dependencies and versions used for the experiments
├── scripts/                Detection, tracking, evaluation, analysis, and figure-generation code
├── slurm/                  SLURM jobs for running the pipeline on a GPU cluster
├── data/                   Dataset location; large dataset files are not tracked by Git
│   ├── calibration_v2x_south_cams.json   Derived TUMTraf projection and road homography
│   └── i24_3d/QUICKSTART.md              I24-3D formats and conventions
├── third_party/            External repositories required by the pipeline
├── outputs/                Generated outputs; final tables and plots are kept in outputs/results/
├── report/                 Full report (report.md); figures are not included, see below
├── docs/                   Project proposal, working notes, and task log
├── logs/                   SLURM logs
└── exp/                    Cluster experiment state
```

More detailed instructions are available in the README files inside `data/`, `scripts/`, and `third_party/`.

## Installation

### 1. Clone the repository and create an environment

Python 3.12 is recommended.

```bash
git clone <this-repository-url>
cd <repository-directory>

python3.12 -m venv venv
source venv/bin/activate
```

### 2. Install the dependencies

The commands below install the same PyTorch and CUDA builds used for the reported results:

```bash
pip install torch==2.14.1 torchvision==0.29.1 \
  --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

### 3. Download data and external code

1. Follow [data/README.md](data/README.md) to obtain the datasets.
2. Follow [third_party/README.md](third_party/README.md) to clone the required upstream repositories.

YOLO11-l weights are downloaded automatically the first time the detector runs. To use a local copy instead, place
the weights at `models/yolo11l.pt`.

## Reproducing the results

Run all commands from the repository root with the virtual environment activated. See
[scripts/README.md](scripts/README.md) for every script option and configuration.

### Step 1: Build the ground truth

```bash
# I24 scenes 1, 2, and 3 use frame offsets +1, 0, and +1, respectively.
python scripts/build_gt.py --scene 1 --frame-offset 1
python scripts/build_gt.py --scene 2 --frame-offset 0
python scripts/build_gt.py --scene 3 --frame-offset 1

# TUMTraf training split, camera south2
python scripts/build_gt_tumtraf.py
```

### Step 2: Run detection, tracking, and evaluation

On a SLURM cluster:

```bash
sbatch slurm/detect.sbatch       # I24 scenes 1–3 as an array job
sbatch slurm/tumtraf.sbatch      # TUMTraf
```

Alternatively, run one dataset and configuration directly:

```bash
python scripts/detect.py --scene 3 --configs full1280
python scripts/track_speed.py --scene 3 --config full1280
python scripts/evaluate.py --scene 3 --config full1280
```

### Step 3: Evaluate class-agnostic NMS variants

These variants produce the main full-image results. After generating them, run tracking and evaluation again:

```bash
for ds in i24:1 i24:2 i24:3 tumtraf:train:south2; do
  python scripts/agnostic_nms.py --ds "$ds"
  bash scripts/run_eval.sh "$ds" 0.25 yolo11l track
done
```

### Step 4: Run the oracle baseline

The oracle sends ground-truth boxes through the same tracker and speed estimator. It measures errors introduced after
the detection stage.

```bash
for ds in i24:1 i24:2 i24:3 tumtraf:train:south2; do
  python scripts/make_oracle.py --ds "$ds"
  python scripts/track_speed.py --ds "$ds" --config gt --model oracle
done
```

### Step 5: Generate analyses, figures, and the report

```bash
# Evaluate all setups and the oracle at IoU thresholds from 0.3 to 0.7.
bash scripts/iou_sweep.sh

# Create summary tables.
python scripts/summarize.py --oracle
python scripts/summarize.py --oracle --suffix _iou30 --keys tumtraf_train_south2

# Run the remaining analyses and generate figures.
python scripts/analysis.py
python scripts/point_ablation.py
python scripts/lighting.py
python scripts/render_appendix.py

# Render report/report.html.
python scripts/render_report.py
```

The point-selection analysis also requires tracks generated with:

```bash
python scripts/track_speed.py --point center --tag _ctr <other-arguments>
```

The lighting analysis uses time-shifted ground truth for the night labels. See [scripts/README.md](scripts/README.md)
for the exact commands.

> **Cluster note:** The files in `slurm/` were written for one specific cluster. Update their `#SBATCH` resource
> settings for your environment, and submit the jobs from the repository root.

## Credits and citations

This project uses:

- [Ultralytics YOLO11 and ByteTrack](https://github.com/ultralytics/ultralytics)
- Projection conventions from the [I24-3D dataset](https://github.com/I24-MOTION/I24-3D-dataset)
- Bounding-box and calibration code from the
  [TUM Traffic dataset development kit](https://github.com/tum-traffic-dataset/tum-traffic-dataset-dev-kit)

If you use the datasets, cite them according to their license and usage terms:

- D. Gloudemans, D. Work, Y. Wang, G. Gumm, and W. Barbour. *The Interstate-24 3D Dataset: A New Benchmark for
  3D Multi-Camera Vehicle Tracking.* BMVC 2023.
- D. Gloudemans et al. *I-24 MOTION: An Instrument for Freeway Traffic Science.* Transportation Research Part C,
  155, 104311, 2023.
- W. Zimmer et al. *TUMTraf V2X Cooperative Perception Dataset.* CVPR 2024.

## Report figures

The report's figures (`report/figures/`) are not included in this repository because many of them contain dataset
frames. They can be regenerated locally once the datasets are downloaded:

- Appendix images: `python scripts/render_appendix.py`
- Figure 9 (day, dusk, and night): `python scripts/lighting.py`
- Figures 1–8: plots produced in `outputs/results/yolo11l/` by `summarize.py`, `analysis.py`, and
  `render_examples.py`, saved under the file names referenced in `report.md`

The result tables and plots in `outputs/results/` are included.

## License

The code in this repository is released under the [MIT License](LICENSE). The datasets are not covered by this
license and remain subject to their own terms: cite the I24-3D and I-24 MOTION papers when using I24-3D, and note that
TUMTraf-V2X is distributed under CC BY-NC-ND 4.0.
