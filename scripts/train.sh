#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=4 MPLCONFIGDIR="$PWD/.cache/mpl" MJLAB_WARP_QUIET=1
task=Mjlab-Stand-Switch-Unitree-Go2
args=()
for a in "$@"; do
    case "$a" in
        # --resume loads the newest checkpoint of this task's latest run.
        --resume) args+=(--agent.resume True) ;;
        --him) task=Mjlab-Stand-Switch-HIM-Unitree-Go2 ;;
        *) args+=("$a") ;;
    esac
done
exec .venv/bin/python -u -m mjlab.scripts.train "$task" "${args[@]}"
