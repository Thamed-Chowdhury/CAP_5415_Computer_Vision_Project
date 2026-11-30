#!/bin/bash
# Re-run tracking (optional) and evaluation for every detection config of one dataset, on CPU.
# Use after rebuilding a ground-truth table (e.g. with --frame-offset): tracks do not depend on the GT,
# so the default mode only re-evaluates.
#
# Usage: bash scripts/run_eval.sh <ds spec> [conf] [model] [mode]
#   ds spec  i24:1 | i24:2 | i24:3 | tumtraf:train:south2
#   conf     detection confidence threshold for the main evaluation (default 0.25)
#   mode     eval (default) | track (re-track, then evaluate) | sweep (eval + confidence sweep)
set -euo pipefail
PROJ=$(cd "$(dirname "$0")/.." && pwd)
cd "$PROJ"
PY=venv/bin/python
DS=$1; CONF=${2:-0.25}; MODEL=${3:-yolo11l}; MODE=${4:-eval}
export YOLO_CONFIG_DIR=$PROJ/.ultralytics
case $DS in
  i24:*) KEY=scene${DS#i24:}_p1c1 ;;
  tumtraf:*) IFS=: read -r _ SPLIT CAM <<<"$DS"; KEY=tumtraf_${SPLIT}_${CAM} ;;
esac
for f in outputs/dets/$MODEL/${KEY}_*.npz; do
  c=$(basename "$f" .npz); c=${c#${KEY}_}
  (
    if [ "$MODE" = track ]; then $PY scripts/track_speed.py --ds "$DS" --config "$c" --model "$MODEL" >/dev/null; fi
    $PY scripts/evaluate.py --ds "$DS" --config "$c" --model "$MODEL" --conf "$CONF" --quiet
    if [ "$MODE" = sweep ]; then
      for t in 0.1 0.15 0.2 0.25 0.3 0.35 0.4 0.5; do
        $PY scripts/evaluate.py --ds "$DS" --config "$c" --model "$MODEL" --conf "$t" --no-speed --tag _tdet --quiet
      done
    fi
    echo "done $KEY $c"
  ) &
done
wait
