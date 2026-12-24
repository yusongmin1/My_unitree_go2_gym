#!/usr/bin/env bash
# Run a transient job independent of the launching terminal.
set -eu
cd "$(dirname "$0")"
mkdir -p logs
unit=go2-wtw-training
log="logs/train_$(date +%Y%m%d_%H%M%S).log"
systemd-run --user --unit="$unit" --collect --working-directory="$PWD" \
  --property="StandardOutput=append:$PWD/$log" --property=StandardError=inherit \
  "$PWD/train.sh" "$@"
systemctl --user show "$unit" -p MainPID --value > logs/train.pid
ln -sfn "$(basename "$log")" logs/train.log
echo "PID $(cat logs/train.pid)  $log"
