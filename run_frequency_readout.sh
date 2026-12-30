#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source config/runtime.sh
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=1
exec 8>results/frequency/calibration.lock
flock 8
exec >>logs/frequency-readout.log 2>&1
trap 'echo "$(date -Is) exit $?"' EXIT
nice -n 18 taskset -c 26,27,54,55 "$PYTHON" -u src/frequency_readout.py --wait
