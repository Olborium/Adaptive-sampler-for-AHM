#!/usr/bin/env bash
# Portable entry point; all scripts resolve packaged inputs relative to themselves.
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3}"
ACTION="${1:-help}"
if [[ $# -gt 0 ]]; then shift; fi
case "$ACTION" in
  train) exec "$PYTHON" "$HERE/train.py" "$@" ;;
  validate) exec "$PYTHON" "$HERE/validate.py" "$@" ;;
  *) printf '%s\n' \
       'Usage: bash run.sh train --out NEW_DIRECTORY [--warm-start CHECKPOINT | --resume]' \
       '       bash run.sh validate --partition validation --out RESULT.json' \
       '       bash run.sh validate --partition test --out RESULT.json' \
       'Set PYTHON and CXX for your environment. Training parameters: settings.json.' ;;
esac
