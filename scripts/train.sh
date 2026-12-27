#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=4 MPLCONFIGDIR="$PWD/.cache/mpl" MJLAB_WARP_QUIET=1
him=""
noref=""
args=()
for a in "$@"; do
    case "$a" in
        # --resume loads the newest checkpoint of this task's latest run.
        --resume) args+=(--agent.resume True) ;;
        --him) him=-HIM ;;
        --noref) noref=-NoRef ;;
        *) args+=("$a") ;;
    esac
done
exec .venv/bin/python -u -m mjlab.scripts.train "Mjlab-Stand-Switch$noref$him-Unitree-Go2" "${args[@]}"
