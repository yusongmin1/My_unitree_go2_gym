#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export MPLCONFIGDIR="$PWD/.cache/mpl" OMP_NUM_THREADS=1
exec .venv/bin/python -u sim2sim.py "$@"
