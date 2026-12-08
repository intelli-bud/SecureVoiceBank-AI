#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/home/user3/SecureVoiceBank-AI"
VENV_PYTHON="$PROJECT_ROOT/.venv/bin/python"
EVAL_SCRIPT="$PROJECT_ROOT/tools/eval_live_vs_upload.py"

if [[ ! -x "$VENV_PYTHON" ]]; then
    echo "ERROR: Evaluation venv Python not found at $VENV_PYTHON" >&2
    exit 1
fi

exec "$VENV_PYTHON" "$EVAL_SCRIPT" "$@"
