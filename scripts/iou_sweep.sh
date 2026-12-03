#!/bin/bash
# Evaluate every dataset and every setup (and the oracle) at several IoU thresholds.
# The per-observation tables are saved too.
# Usage: bash scripts/iou_sweep.sh [ious] [conf]
set -uo pipefail
cd "$(dirname "$0")/.."
IOUS=${1:-"0.3 0.4 0.5 0.6 0.7"}; CONF=${2:-0.25}
for ds in i24:1 i24:2 i24:3 tumtraf:train:south2; do
  case $ds in i24:*) KEY=scene${ds#i24:}_p1c1 ;; *) KEY=tumtraf_train_south2 ;; esac
  for M in yolo11l oracle; do
    for f in outputs/dets/$M/${KEY}_*.npz; do
      c=$(basename "$f" .npz); c=${c#${KEY}_}
      for i in $IOUS; do
        venv/bin/python scripts/evaluate.py --ds $ds --config $c --model $M --iou $i --conf $CONF --dump-obs --quiet \
          && echo "ok $ds $M $c iou $i" || echo "FAIL $ds $M $c iou $i"
      done
    done
  done
done
