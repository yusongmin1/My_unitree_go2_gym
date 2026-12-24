#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
if [[ -f logs/train.pid ]] && kill -0 "$(cat logs/train.pid)" 2>/dev/null; then
  echo "Running (PID $(cat logs/train.pid))"
else
  echo 'Background training inactive or not visible in this shell'
fi
if [[ -f logs/train.log ]]; then tail -30 logs/train.log; fi
find logs/rsl_rl/go2_wtw -name 'model_*.pt' -printf '%T+ %p\n' | sort | tail -3
