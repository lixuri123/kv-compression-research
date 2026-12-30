#!/usr/bin/env bash
# CPU-only runner for frozen development panels on this two-socket host.
set -euo pipefail
cd "$(dirname "$0")"
source config/runtime.sh
exec 9>results/expand_cpu/runner.lock
flock -n 9 || { echo "Expansion already running"; exit 1; }
exec >>logs/expand-pilot.log 2>&1
export CUDA_VISIBLE_DEVICES="" KMP_BLOCKTIME=1 OMP_WAIT_POLICY=PASSIVE
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1
stamp() { echo "$(date -Is) $*"; }
trap 'stamp "exit $?"' EXIT
stamp "start"
test ! -e PAUSE_CPU
nice -n 15 "$PYTHON" -c 'import expand_trial as t
init=t.freeze()
print(init["code"],init["expected"])'
workers=()
launch_expand() {
    local label=$1 cpus=$2 threads=$3
    shift 3
    stamp "launch $label on $cpus"
    OMP_NUM_THREADS=$threads MKL_NUM_THREADS=$threads nice -n 15 taskset -c "$cpus" \
        "$PYTHON" -u "$@" >>"logs/expand-$label.log" 2>&1 &
    workers+=("$!")
}
launch_expand Qbank 0-7 8 src/fit_bank.py Qwen3-8B --blocks 7 8
launch_expand Lbank 28-35 8 src/fit_bank.py Meta-Llama-3.1-8B-Instruct --blocks 8
launch_expand Q57 8-16 9 src/expand_trial.py Qwen3-8B --blocks 5 7 --wait 3600
launch_expand L57 36-44 9 src/expand_trial.py Meta-Llama-3.1-8B-Instruct --blocks 5 7 --wait 3600
launch_expand Q68 17-25 9 src/expand_trial.py Qwen3-8B --blocks 6 8 --wait 3600
launch_expand L68 45-53 9 src/expand_trial.py Meta-Llama-3.1-8B-Instruct --blocks 6 8 --wait 3600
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
            stamp "worker $pid failed, check logs/expand-*.log"
        fi
    done
    workers=("${active[@]}")
    n=$(find results/expand_cpu/raw -name '*.jsonl' | wc -l)
    if (( n>0 && (last==0 || n>=last+12) )); then
        stamp "checking $n / 104"
        nice -n 15 "$PYTHON" src/expand_report.py || stamp "intermediate audit failed"
        last=$n
    fi
    if (( ${#workers[@]} )); then sleep 30; fi
done
stamp "verifying masks and encoded bytes"
nice -n 15 "$PYTHON" src/expand_report.py --rebuild
nice -n 15 "$PYTHON" src/progress_note.py
"$PYTHON" -c 'import json
a=json.load(open("results/expand_cpu/audit.json"))
if not (a["complete"] and a["rebuilt"] and not a["issues"] and a["records"]==4576):
    raise SystemExit("Incomplete expansion")'
stamp "complete"
exit "$failed"
