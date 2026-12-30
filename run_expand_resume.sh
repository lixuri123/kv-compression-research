#!/usr/bin/env bash
# Resume the two exited Qwen groups in sequence with high-RAM LongBench prefills.
set -euo pipefail
cd "$(dirname "$0")"
source config/runtime.sh
exec 9>results/expand_cpu/resume.lock
flock -n 9 || exit 1
exec >>logs/resume-pilot.log 2>&1
export CUDA_VISIBLE_DEVICES="" KMP_BLOCKTIME=1 OMP_WAIT_POLICY=PASSIVE
export OMP_NUM_THREADS=9 MKL_NUM_THREADS=9
stamp() { echo "$(date -Is) $*"; }
trap 'stamp "exit $?"' EXIT
wait_until_ready() {
    local marker=$1 reserve=$2
    while true; do
        test ! -e PAUSE_CPU || return 1
        available=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
        if ((available>=reserve)) && grep -q "$marker" logs/length-L.log; then break; fi
        sleep 30
    done
}
restart_group() {
    local cores=$1 label=$2 b1=$3 b2=$4
    local log=logs/resume-$label.log
    for attempt in 1 2 3; do
        stamp "resuming $label ($b1 $b2), attempt $attempt"
        if nice -n 15 taskset -c "$cores" "$PYTHON" -u src/expand_trial.py Qwen3-8B --blocks "$b1" "$b2" --wait 3600 >>"$log" 2>&1; then
            stamp "finished $label"
            return 0
        fi
        tail -n 2 "$log" | grep -q 'insufficient CPU memory headroom' || return 1
        wait_until_ready "148 replay" 165
    done
    return 1
}
stamp "queued after 16k prefills"
wait_until_ready "189 replay" 188
restart_group 8-16 Q57 5 7 &
a=$!
wait_until_ready "148 replay" 155
restart_group 17-25 Q68 6 8 &
b=$!
rc=0
wait "$a" || rc=1
wait "$b" || rc=1
if ((rc)); then exit "$rc"; fi
stamp "waiting for primary workers"
exec 8>results/expand_cpu/runner.lock
flock 8
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
if ! grep -q '"complete": true' results/expand_cpu/audit.json || ! grep -q '"rebuilt": true' results/expand_cpu/audit.json; then
    test "$(find results/expand_cpu/raw -name '*.jsonl' | wc -l)" -eq 104
    stamp "rebuilding 4576 outputs"
    nice -n 15 "$PYTHON" src/expand_report.py --rebuild
    nice -n 15 "$PYTHON" src/progress_note.py
fi
nice -n 15 "$PYTHON" src/value_review.py
stamp "completed"
