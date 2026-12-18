#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${SVB_PROJECT_ROOT:-$SCRIPT_DIR}"
VENV_PYTHON="${SVB_PYTHON:-$PROJECT_ROOT/.venv/bin/python}"
if [[ ! -x "$VENV_PYTHON" ]]; then
    VENV_PYTHON="$(command -v python3 || command -v python || true)"
fi
EVAL_SCRIPT="$PROJECT_ROOT/tools/eval_live_vs_upload.py"

if [[ -z "$VENV_PYTHON" || ! -x "$VENV_PYTHON" ]]; then
    echo "ERROR: Python interpreter not found (checked $PROJECT_ROOT/.venv/bin/python and PATH)." >&2
    exit 1
fi

exec "$VENV_PYTHON" "$EVAL_SCRIPT" "$@"
