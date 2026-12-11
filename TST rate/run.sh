#!/usr/bin/env bash
# Edit parameters.json for physical parameters, chain lengths and the bias floor.
# The defaults are a measurement starting point, not a validated warm-up optimum.
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3}"
CXX="${CXX:-c++}"
WORKERS="${WORKERS:-4}"  # Maximum five independent single-core processes.
ACTION="${1:-help}"
if [[ $# -gt 0 ]]; then shift; fi
case "$ACTION" in
  build) exec "$PYTHON" "$HERE/run.py" build --cxx "$CXX" "$@" ;;
  run) exec "$PYTHON" "$HERE/run.py" run --cxx "$CXX" --workers "$WORKERS" "$@" ;;
  analyze) exec "$PYTHON" "$HERE/run.py" analyze "$@" ;;
  *) printf '%s\n' \
       'bash run.sh build' \
       'bash run.sh run --out runs/measurement' \
       'bash run.sh run --out runs/measurement --resume' \
       'bash run.sh analyze --out runs/measurement' \
       'Optional: --parameters FILE, --model FILE, --max-seconds SECONDS (per chain invocation).' ;;
esac
