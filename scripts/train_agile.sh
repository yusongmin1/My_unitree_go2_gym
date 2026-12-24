#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
case "${1:-}" in
    RJ|RB|RS) skill="$1"; shift ;;
    *) echo 'Usage: scripts/train_agile.sh RJ|RB|RS [--resume] [mjlab options]' >&2; exit 2 ;;
esac
export OMP_NUM_THREADS=4 MPLCONFIGDIR="$PWD/.cache/mpl" MJLAB_WARP_QUIET=1
args=()
for a in "$@"; do
    # --resume loads the newest checkpoint of this skill's latest run.
    [[ "$a" == --resume ]] && args+=(--agent.resume True) || args+=("$a")
done
exec .venv/bin/python -u -m mjlab.scripts.train "Mjlab-SET-$skill-Unitree-Go2" "${args[@]}"
