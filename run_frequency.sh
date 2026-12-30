#!/usr/bin/env bash
# Independent CPU pilot. The previous queues and their pause flags are left untouched.
set -euo pipefail
cd "$(dirname "$0")"
source config/runtime.sh
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=1
root=results/frequency
mkdir -p "$root"
phase=${1:-bank}
case "$phase" in
 bank|trial) ;;
 *) echo 'choose bank or trial'; exit 2 ;;
esac
exec 9>"$root/$phase.lock"
flock -n 9 || exit 1
exec >>"logs/frequency-$phase.log" 2>&1
stamp() { echo "$(date -Is) $*"; }
trap 'stamp "exit $?"' EXIT
stamp start
test ! -e "$root/PAUSE"
nice -n 15 "$PYTHON" "src/frequency_$phase.py" freeze
job() {
    local label=$1 name=$2 cores=$3 threads=$4
    stamp "launch $label $name $phase $cores"
    OMP_NUM_THREADS=$threads MKL_NUM_THREADS=$threads nice -n 15 taskset -c "$cores" \
        "$PYTHON" -u "src/frequency_$phase.py" "$name" >>"logs/frequency-$label-$phase.log" 2>&1
    stamp "finished $label"
}
if [[ $phase == bank ]]; then
    job Q Qwen3-8B 0-15 16 & a=$!
    job L Meta-Llama-3.1-8B-Instruct 28-43 16 & b=$!
else
    job Q Qwen3-8B 16-25 10 & a=$!
    job L Meta-Llama-3.1-8B-Instruct 44-53 10 & b=$!
fi
status=0
wait "$a" || status=1
wait "$b" || status=1
if [[ $phase == trial ]] && ((status==0)); then
    nice -n 15 "$PYTHON" src/frequency_report.py
fi
exit "$status"
