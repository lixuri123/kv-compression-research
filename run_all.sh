#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/config/runtime.sh"
exec "$PYTHON" src/queue_run.py "$@"
