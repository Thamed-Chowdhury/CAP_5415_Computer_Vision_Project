#!/bin/bash
#SBATCH --job-name=c5415-val
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --requeue
#SBATCH --output=logs/tumtraf_val-%j.log
# TUMTraf-V2X val split (100 sparse frames, 73 day + 27 dusk/night), camera south2: detection only, for the
# day/night analysis (lighting.py). GT: build_gt_tumtraf.py --split val --mask-from train.
# Submit: sbatch [--exclude=$(sort -u exp/bad_gpu_nodes.txt | paste -sd,)] slurm/tumtraf_val.sbatch
set -uo pipefail
export PROJ=${PROJ:-$SLURM_SUBMIT_DIR}   # submit from the repository root
cd "$PROJ"
source venv/bin/activate
export PY=python YOLO_CONFIG_DIR=$PROJ/.ultralytics
DS=tumtraf:val:south2
hostname; date; nvidia-smi --query-gpu=name --format=csv,noheader
source slurm/gpu_guard.sh
python scripts/detect.py --ds $DS --configs full640,full1280,full1920,cm640o25i640f640r60 --model yolo11l.pt || exit 1
python scripts/agnostic_nms.py --ds $DS --configs full640,full1280,full1920
date
