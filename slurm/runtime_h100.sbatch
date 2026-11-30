#!/bin/bash
#SBATCH --job-name=c5415-rt
#SBATCH --gres=gpu:nvidia_h100_pcie:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --requeue
#SBATCH --output=logs/runtime_h100-%j.log
# Runtime on ONE GPU type (H100) for the trade-off figure: I24 scene 3 (test) and TUMTraf, all configs.
# Writes to outputs/dets_h100/ so the evaluated detections in outputs/dets/ are not touched.
# Submit: sbatch [--exclude=$(sort -u exp/bad_gpu_nodes.txt | paste -sd,)] slurm/runtime_h100.sbatch
set -uo pipefail
export PROJ=${PROJ:-$SLURM_SUBMIT_DIR}   # submit from the repository root
cd "$PROJ"; source venv/bin/activate
export PY=python YOLO_CONFIG_DIR=$PROJ/.ultralytics
hostname; date; nvidia-smi --query-gpu=name --format=csv,noheader
source slurm/gpu_guard.sh
python scripts/detect.py --scene 3 --out outputs/dets_h100 \
  --configs full640,full1280,full1920,cm640o25i640f640r120,cm960o25i640f640r120,cm1280o25i640f640
python scripts/detect.py --ds tumtraf:train:south2 --out outputs/dets_h100 \
  --configs full640,full1280,full1920,cm640o25i640f640r60,cm480o25i640f640r60
nvidia-smi --query-gpu=name --format=csv,noheader > outputs/dets_h100/gpu.txt
date
