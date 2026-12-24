#!/usr/bin/env bash
# One-shot evaluation for a specific run. Exit if the training process exits early.
set -eu
cd "$(dirname "$0")"
pid="${1:?training PID required}"
model="${2:?final checkpoint path required}"
while [[ ! -s "$model" ]]; do
  if ! kill -0 "$pid" 2>/dev/null; then
    echo "Training exited before $model became available"
    exit 1
  fi
  sleep 30
done
export OMP_NUM_THREADS=2 MJLAB_WARP_QUIET=1 MPLCONFIGDIR="$PWD/.cache/mpl"
exec .venv/bin/python -u evaluate.py --checkpoint "$model"
