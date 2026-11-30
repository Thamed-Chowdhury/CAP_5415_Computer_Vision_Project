#!/bin/bash
#SBATCH --job-name=c5415-det
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --array=1-3
#SBATCH --output=logs/detect-%A_%a.log
# One scene per array task (camera p1c1): detection for all inference configs (GPU), then tracking,
# speed estimation and evaluation for every config (CPU, same allocation). Scene 1 (tuning) also
# sweeps the detection confidence threshold.
# Submit: sbatch [--exclude=$(sort -u exp/bad_gpu_nodes.txt | paste -sd,)] slurm/detect.sbatch
# Override through the environment: CONFIGS=... MODEL=yolo11l.pt CONF=0.25 sbatch ...
# Runtime numbers are comparable across configs within a task (same GPU); the GPU model is logged.
set -uo pipefail
export PROJ=${PROJ:-$SLURM_SUBMIT_DIR}   # submit from the repository root
cd "$PROJ"
source venv/bin/activate
export PY=python YOLO_CONFIG_DIR=$PROJ/.ultralytics
S=$SLURM_ARRAY_TASK_ID
hostname; date; nvidia-smi --query-gpu=name --format=csv,noheader
source slurm/gpu_guard.sh
CONFIGS=${CONFIGS:-full640,full1280,full1920,cm640o25i640f640r120,cm960o25i640f640r120,cm1280o25i640f640}
MODEL=${MODEL:-yolo11l.pt}; M=${MODEL%.pt}
CONF=${CONF:-0.25}
python scripts/detect.py --scene "$S" --configs "$CONFIGS" --model "$MODEL" || exit 1
nvidia-smi --query-gpu=name --format=csv,noheader > outputs/dets/$M/scene${S}_gpu.txt
date
for c in ${CONFIGS//,/ }; do
  ( python scripts/track_speed.py --scene "$S" --config "$c" --model "$M" &&
    python scripts/evaluate.py --scene "$S" --config "$c" --model "$M" --conf "$CONF" --quiet &&
    echo "evaluated scene $S $c" ) &
done
wait
if [ "$S" = 1 ]; then   # confidence-threshold sweep on the tuning scene (detection only)
  for c in ${CONFIGS//,/ }; do for t in 0.1 0.15 0.2 0.3 0.35 0.4 0.5; do
    python scripts/evaluate.py --scene 1 --config "$c" --model "$M" --conf "$t" --no-speed --tag _tdet --quiet &
  done; wait; done
fi
python scripts/summarize.py --model "$M" --oracle --configs "$CONFIGS" || true
date
