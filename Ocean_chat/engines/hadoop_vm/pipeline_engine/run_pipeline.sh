#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

set -a
# shellcheck disable=SC1091
source "$SCRIPT_DIR/params.env"
set +a

PY="${PYTHON_BIN:-python3}"
if ! command -v "$PY" >/dev/null 2>&1; then
  echo "ERROR: Python 3 not found: $PY" >&2
  echo "Set PYTHON_BIN to a Python 3.6+ executable." >&2
  exit 127
fi

exec "$PY" "$SCRIPT_DIR/toolbox/pipeline_runner.py" --root "$SCRIPT_DIR" "$@"
