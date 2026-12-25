#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ "$#" -ne 0 ]; then
    echo "Usage: ./run.sh" >&2
    exit 2
fi
if [ -n "${OPENINTERLEAVE_PYTHON:-}" ]; then
    py="$OPENINTERLEAVE_PYTHON"
elif [ -x .venv/bin/python ]; then
    py=.venv/bin/python
else
    py=python3
fi
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$py" examples/runtime_demo.py
