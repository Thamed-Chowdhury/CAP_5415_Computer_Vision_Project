#!/bin/bash
# Wait for the allocated GPU to become usable, then continue; requeue once as a last resort.
#
# Symptom this handles: sacct shows gres/gpu=1 allocated, but torch raises
#   RuntimeError: No CUDA GPUs are available
# Seen on evc31 (15 Sep) and evc44/45/27/22 (20 Sep). On 20 Sep every H100 node showed
# AllocTRES gres/gpu=2 of 2 configured, i.e. the H100s were fully booked and the GPU handed to this
# job was still held by another process (exclusive compute mode). The GPU usually frees when that
# process exits, so waiting inside the allocation beats requeueing: a requeue loop re-enters the
# queue behind everyone else and, because "scontrol update ExcNodeList" is refused for a RUNNING
# job, it cannot even avoid the node it just failed on (that attempt produced 9-12 restarts).
#
# Usage, after the environment is set up, with $PY the interpreter to test (default: python):
#   source $PROJ/slurm/gpu_guard.sh
# Needs "#SBATCH --requeue" only for the last-resort requeue.
PY=${PY:-python}
GPU_GUARD_TRIES=${GPU_GUARD_TRIES:-8}        # each torch probe costs minutes (import from Lustre)

# 1. Fast hard-failure check. A GPU whose driver is hung does not answer nvidia-smi at all
#    (evc22, 21 Sep: nvidia-smi timed out inside the job's own allocation). Waiting cannot fix that,
#    so skip straight to the requeue instead of burning the retry budget.
#    A hung GPU is never in real use, so the scheduler keeps finding it free and hands it out again:
#    a requeue landed on evc27 three times in a row (21 Sep). Record the node, so the next submission
#    can exclude it:  sbatch --exclude=$(paste -sd, $PROJ/exp/bad_gpu_nodes.txt) ...
GPU_GUARD_HUNG=0
if ! timeout 45 nvidia-smi -L >/dev/null 2>&1; then
  echo "nvidia-smi does not respond on $(hostname -s): GPU hung at driver level -- not waiting"
  GPU_GUARD_TRIES=0
  GPU_GUARD_HUNG=1
  _bad=${PROJ:-${P:-}}/exp/bad_gpu_nodes.txt
  if [ -n "${PROJ:-${P:-}}" ] && ! grep -qx "$(hostname -s)" "$_bad" 2>/dev/null; then
    hostname -s >> "$_bad"
  fi
fi
GPU_GUARD_SLEEP=${GPU_GUARD_SLEEP:-60}
gpu_guard_ok=0
for i in $(seq "$GPU_GUARD_TRIES"); do
  probe=$($PY -c "import torch; torch.ones(1, device='cuda'); print('GPU OK:', torch.cuda.get_device_name(0))" 2>&1) && {
    echo "$probe"; gpu_guard_ok=1; break
  }
  echo "$probe" | tail -2
  # "CUDA unknown error" means the device is in a bad state, not busy (evc38, 22 Sep: nvidia-smi
  # answered but every attempt failed). Waiting cannot fix it -- record the node and stop early.
  if echo "$probe" | grep -q "CUDA unknown error"; then
    echo "CUDA is in an unrecoverable state on $(hostname -s) -- not waiting"
    GPU_GUARD_HUNG=1
    _bad=${PROJ:-${P:-}}/exp/bad_gpu_nodes.txt
    if [ -n "${PROJ:-${P:-}}" ] && ! grep -qx "$(hostname -s)" "$_bad" 2>/dev/null; then hostname -s >> "$_bad"; fi
    break
  fi
  echo "GPU on $(hostname -s) not usable yet (attempt $i/$GPU_GUARD_TRIES) -- waiting ${GPU_GUARD_SLEEP}s"
  sleep "$GPU_GUARD_SLEEP"
done
if [ "$gpu_guard_ok" != 1 ]; then
  # Requeue at most twice, then fail for real so the job does not thrash the scheduler.
  if [ -n "${SLURM_JOB_ID:-}" ] && [ "${SLURM_RESTART_COUNT:-0}" -lt 2 ]; then
    echo "GPU still unusable after $GPU_GUARD_TRIES attempts -- requeueing (restart ${SLURM_RESTART_COUNT:-0})"
    scontrol requeue "$SLURM_JOB_ID" && sleep 60
  else
    echo "GPU unusable and the requeue budget is spent: giving up so the queue is not thrashed."
    if [ "$GPU_GUARD_HUNG" = 1 ]; then
      echo "The GPU on $(hostname -s) is hung (recorded in exp/bad_gpu_nodes.txt): resubmit excluding it."
    else
      echo "The GPU was busy, not hung: the H100 partition is probably full -- resubmit when nodes free up."
    fi
  fi
  exit 1
fi
