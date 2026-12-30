#!/usr/bin/env bash
# Run this pilot only. Earlier experiment queues and their pause flags stay untouched.
set -euo pipefail
cd "$(dirname "$0")"
source config/runtime.sh
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=1
mkdir -p results/usage
exec 9>results/usage/pilot.lock
flock -n 9 || { echo "An independent usage pilot is running"; exit 1; }
"$PYTHON" src/usage_quality.py
run_case() {
    local model="$1" cpus="$2" stage
    for stage in build serve; do
        if [[ "$stage" == build && -f "results/usage/${model}_build.json" ]] ||
           [[ "$stage" == serve && -f "results/usage/${model}_serving.json" ]]; then
            continue
        fi
        nice -n 12 taskset -c "$cpus" "$PYTHON" -u "src/usage_$stage.py" "$model" \
           >"logs/usage-$stage-$model.log" 2>&1 || return 1
    done
}
run_case Qwen3-8B 8-15 &
qpid=$!
run_case Meta-Llama-3.1-8B-Instruct 36-43 &
lpid=$!
status=0
wait "$qpid" || status=1
wait "$lpid" || status=1
if ((status)); then echo "Check logs/usage-*.log"; exit "$status"; fi
if [[ ! -f results/usage/reload.json ]]; then
    "$PYTHON" src/usage_reload.py
fi
"$PYTHON" src/usage_report.py
