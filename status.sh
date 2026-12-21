#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
log=logs/train.log
if [[ -s logs/train.pid ]]; then
    echo "PID $(cat logs/train.pid)"
    ps -p "$(cat logs/train.pid)" -o pid,etime,comm || true
fi
head -n 2 "$log"
tail -n 72 "$log" | awk '
    /Learning iteration/ {last=current; current=""}
    /Learning iteration|Total steps:|Steps per second|Mean reward:|Mean episode length:|support_steps:|hip_abs_deg:|hip_peak_deg:|ETA:/ {current=current $0 "\n"}
    END {printf "%s", (current ~ /ETA:/ ? current : last)}'
run=$(sed -n '2s/.*directory: //p' "$log")
if [[ -d "$run" ]]; then
    find "$run" -maxdepth 1 -name 'model_*.pt' | sort -V | tail -1
fi
