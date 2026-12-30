#!/usr/bin/env bash
# Queue each CPU-only model behind the short-context prefix job using the same cores.
set -euo pipefail
cd "$(dirname "$0")"
source config/runtime.sh
exec 9>results/length_smoke/runner.lock
flock -n 9 || exit 1
exec >>logs/length-pilot.log 2>&1
export CUDA_VISIBLE_DEVICES="" KMP_BLOCKTIME=1 OMP_WAIT_POLICY=PASSIVE
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 HF_HUB_OFFLINE=1
stamp() { echo "$(date -Is) $*"; }
trap 'stamp "exit $?"' EXIT
stamp "waiting for short prefix jobs"
run_long() {
    local name=$1 cores=$2 label=$3
    local folder=".cache/fit_bank/$name"
    local need=13
    if [[ "$label" == Q ]]; then need=26; fi
    while true; do
        test ! -e PAUSE_CPU || return 1
        done_count=$(find "$folder" -name '*-377.safetensors' | wc -l)
        if [[ "$label" == Q ]]; then
            done_count=$((done_count+$(find "$folder" -name '*-071.safetensors' | wc -l)))
        fi
        available=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
        if ((done_count>=need && available>=150)); then break; fi
        sleep 45
    done
    stamp "start $label $available GiB free"
    nice -n 15 taskset -c "$cores" "$PYTHON" -u src/length_smoke.py "$name" >>"logs/length-$label.log" 2>&1
    stamp "done $label"
}
run_long Meta-Llama-3.1-8B-Instruct 28-35 L &
a=$!
run_long Qwen3-8B 0-7 Q &
b=$!
rc=0
wait "$a" || rc=1
wait "$b" || rc=1
if (( rc )); then exit "$rc"; fi
nice -n 15 "$PYTHON" src/length_smoke.py report
stamp "complete"
