#!/bin/sh
# Explicit entry point for an Apple Silicon training host with dependencies installed.
set -eu
cd "$(dirname "$0")"
if [ -x .venv/bin/python ]; then
    PYTHON=.venv/bin/python
else
    PYTHON=python3
fi
if [ -n "${ARIA_INIT:-}" ]; then
    echo 'Unset ARIA_INIT to run the matched comparison.' >&2
    exit 2
fi
"$PYTHON" -B -m unittest test_planner
"$PYTHON" -B check.py
"$PYTHON" -B check_revision.py
if [ -z "${ARIA_DATA_ROOT:-}" ] && [ ! -e corpus ]; then
    "$PYTHON" -B datasets/aria-100k/unpack.py
fi
exec "$PYTHON" -B compare.py "$@"
