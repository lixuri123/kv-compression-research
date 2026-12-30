#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source config/runtime.sh
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=1
root=results/frequency/attention
mkdir -p "$root" logs
exec 8>"$root/run.lock"
flock -n 8 || exit 1
exec >>logs/attention-run.log 2>&1
trap 'echo "$(date -Is) exit $?"' EXIT
test ! -e "$root/PAUSE" && test ! -e results/frequency/PAUSE || exit 2
nice -n 15 "$PYTHON" -u src/frequency_attention.py freeze
job() {
    local label=$1 model=$2 cores=$3
    OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 nice -n 15 taskset -c "$cores" \
        "$PYTHON" -u src/frequency_attention.py "$model" >>"logs/attention-$label.log" 2>&1
}
job L Meta-Llama-3.1-8B-Instruct 28-43 & a=$!
job Q Qwen3-8B 0-15 & b=$!
status=0
wait "$a" || status=1
wait "$b" || status=1
if ((status==0)) && [[ ! -e "$root/PAUSE" && ! -e results/frequency/PAUSE ]]; then
    nice -n 15 "$PYTHON" -u src/frequency_attention_report.py
fi
exit "$status"
