#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/config/runtime.sh"
export CUDA_VISIBLE_DEVICES="$1"
shift
exec "$PYTHON" src/worker.py "$@"
