#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source config/runtime.sh
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=10 MKL_NUM_THREADS=10 OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=1
exec >>logs/geo-transfer-worker.log 2>&1
trap 'echo "$(date -Is) exit $?"' EXIT
nice -n 17 taskset -c 0-15 "$PYTHON" -u src/frequency_geo_transfer_worker.py Meta-Llama-3.1-8B-Instruct
