#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source config/runtime.sh
mkdir -p results/value_review
exec 9>results/value_review/finalize.lock
flock -n 9 || exit 1
exec >>logs/value-review.log 2>&1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_WAIT_POLICY=PASSIVE
echo "$(date -Is) waiting for completed expansion"
while ! grep -q '"complete": true' results/expand_cpu/audit.json || ! grep -q '"rebuilt": true' results/expand_cpu/audit.json; do
    if [[ -e PAUSE_CPU ]] || tail -1 logs/expand-pilot.log | grep -q 'exit '; then exit 1; fi
    sleep 45
done
nice -n 15 "$PYTHON" src/value_review.py
echo "$(date -Is) completed"
