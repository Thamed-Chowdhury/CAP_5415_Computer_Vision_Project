#!/bin/bash
#SBATCH --job-name=c5415-tum
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --output=logs/tumtraf-%j.log
# TUMTraf-V2X (short-range dataset), camera south2, train split (10 sequences x 10 s, 10 Hz):
# detection for all configs, then tracking/speed/evaluation, then the summary.
# Settings are frozen from the I24 tuning (pass CONF=... once chosen); TUMTraf is not used for tuning.
# At 1920x1200, full1920 is native resolution; cm480 tiles are upsampled 1.33x (more detail than native).
# Submit: sbatch [--exclude=$(sort -u exp/bad_gpu_nodes.txt | paste -sd,)] slurm/tumtraf.sbatch
set -uo pipefail
export PROJ=${PROJ:-$SLURM_SUBMIT_DIR}   # submit from the repository root
cd "$PROJ"
source venv/bin/activate
export PY=python YOLO_CONFIG_DIR=$PROJ/.ultralytics
DS=tumtraf:train:south2; KEY=tumtraf_train_south2
hostname; date; nvidia-smi --query-gpu=name --format=csv,noheader
source slurm/gpu_guard.sh
CONFIGS=${CONFIGS:-full640,full1280,full1920,cm640o25i640f640r60,cm480o25i640f640r60}
MODEL=${MODEL:-yolo11l.pt}; M=${MODEL%.pt}
CONF=${CONF:-0.25}
python scripts/detect.py --ds $DS --configs "$CONFIGS" --model "$MODEL" || exit 1
nvidia-smi --query-gpu=name --format=csv,noheader > outputs/dets/$M/${KEY}_gpu.txt
for c in ${CONFIGS//,/ }; do
  ( python scripts/track_speed.py --ds $DS --config "$c" --model "$M" &&
    python scripts/evaluate.py --ds $DS --config "$c" --model "$M" --conf "$CONF" --quiet &&
    echo "evaluated $KEY $c" ) &
done
wait
python scripts/summarize.py --model "$M" --oracle || true
date
