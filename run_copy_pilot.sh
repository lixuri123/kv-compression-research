#!/usr/bin/env bash
# CPU-only runner for frozen development panels on this two-socket host.
set -euo pipefail
cd "$(dirname "$0")"
source config/runtime.sh
exec 9>results/copy_cpu/runner.lock
flock -n 9 || { echo "Copy pilot already running"; exit 1; }
exec >>logs/copy-pilot.log 2>&1
export CUDA_VISIBLE_DEVICES="" KMP_BLOCKTIME=1 OMP_WAIT_POLICY=PASSIVE
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1
stamp() { echo "$(date -Is) $*"; }
trap 'stamp "exit $?"' EXIT
stamp "start"
test ! -e PAUSE_CPU
nice -n 15 "$PYTHON" -c 'import copy_trial as t
init=t.freeze()
for m in t.MODELS:
    for row in t.bank.subjects([0,2]):
        if not t.bank.bank.path(m,row).is_file(): raise FileNotFoundError(row["id"])
print(init["version"], init["expected"])'
workers=()
launch_copy() {
    local label=$1 cpus=$2 threads=$3
    shift 3
    stamp "launch $label on $cpus"
    OMP_NUM_THREADS=$threads MKL_NUM_THREADS=$threads nice -n 15 taskset -c "$cpus" \
        "$PYTHON" -u "$@" >>"logs/copy-$label.log" 2>&1 &
    workers+=("$!")
}
launch_copy Q0 0-7 8 src/copy_bank.py Qwen3-8B --blocks 0
launch_copy L0 28-35 8 src/copy_bank.py Meta-Llama-3.1-8B-Instruct --blocks 0
launch_copy Q2 8-15 8 src/copy_bank.py Qwen3-8B --blocks 2
launch_copy L2 36-43 8 src/copy_bank.py Meta-Llama-3.1-8B-Instruct --blocks 2
launch_copy Qdecode 16-25 10 src/copy_trial.py Qwen3-8B --blocks 0 2 --wait 1800
launch_copy Ldecode 44-53 10 src/copy_trial.py Meta-Llama-3.1-8B-Instruct --blocks 0 2 --wait 1800
last=0
failed=0
while (( ${#workers[@]} )); do
    active=()
    for pid in "${workers[@]}"; do
        if kill -0 "$pid" 2>/dev/null; then
            active+=("$pid")
        elif wait "$pid"; then
            stamp "worker $pid finished"
        else
            failed=1
            stamp "worker $pid failed, check logs/copy-*.log"
        fi
    done
    workers=("${active[@]}")
    n=$(find results/copy_cpu/raw -name '*.jsonl' | wc -l)
    if (( n>0 && (last==0 || n>=last+5) )); then
        stamp "checking $n / 52"
        nice -n 15 "$PYTHON" src/copy_report.py || stamp "intermediate audit failed"
        last=$n
    fi
    if (( ${#workers[@]} )); then sleep 30; fi
done
stamp "verifying masks and encoded bytes"
nice -n 15 "$PYTHON" src/copy_report.py --rebuild
nice -n 15 "$PYTHON" src/progress_note.py
"$PYTHON" -c 'import json
a=json.load(open("results/copy_cpu/audit.json"))
if not (a["complete"] and a["rebuilt"] and not a["issues"] and a["records"]==1196):
    raise SystemExit("Incomplete pilot")'
stamp "complete"
exit "$failed"
