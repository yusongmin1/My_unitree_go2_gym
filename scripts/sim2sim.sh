#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1
if [[ -n "${VIRTUAL_ENV:-}" ]]; then
    exec "$VIRTUAL_ENV/bin/python" -u scripts/sim2sim.py "$@"
elif [[ -x .venv/bin/python ]]; then
    exec .venv/bin/python -u scripts/sim2sim.py "$@"
fi
exec python3 -u scripts/sim2sim.py "$@"
