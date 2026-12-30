#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source config/runtime.sh
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=1
root=results/frequency/attention/geometry/decode
mkdir -p "$root" logs
exec 8>"$root/run.lock"
flock -n 8 || exit 1
exec >>logs/geometry-run.log 2>&1
trap 'echo "$(date -Is) exit $?"' EXIT
paused() { [[ -e "$root/PAUSE" || -e results/frequency/attention/PAUSE || -e results/frequency/PAUSE ]]; }
if paused; then exit 2; fi
nice -n 17 "$PYTHON" -u src/frequency_geo_decode.py freeze
job() {
    local label=$1 model=$2 cores=$3 threads=$4
    OMP_NUM_THREADS=$threads MKL_NUM_THREADS=$threads nice -n 17 taskset -c "$cores" \
        "$PYTHON" -u src/frequency_geo_decode.py "$model" >>"logs/geometry-$label.log" 2>&1
}
job L Meta-Llama-3.1-8B-Instruct 46-48,50-52,54-55 8 & a=$!
job Q Qwen3-8B 16-27 10 & b=$!
status=0
wait "$a" || status=1
wait "$b" || status=1
if ((status==0)) && ! paused; then
    nice -n 17 "$PYTHON" -u src/frequency_geo_report.py
fi
exit "$status"
