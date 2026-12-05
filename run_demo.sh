#!/usr/bin/env bash
# FOLDS demo: bash run_demo.sh   (first run creates .venv and installs packages)
set -e
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  echo "Creating the Python environment (first run only)..."
  python3 -m venv .venv
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install -r requirements.txt
fi
echo "Starting FOLDS... open http://127.0.0.1:7860 when it says 'Running on local URL'"
.venv/bin/python 07_app.py "$@"
