#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=4 MPLCONFIGDIR="$PWD/.cache/mpl" MJLAB_WARP_QUIET=1
exec .venv/bin/python -u -m mjlab.scripts.train Mjlab-Walk-These-Ways-Unitree-Go2 "$@"
