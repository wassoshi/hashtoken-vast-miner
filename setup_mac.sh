#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if command -v python3.12 >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python3.12)"
elif [ -x /Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12 ]; then
  PYTHON_BIN=/Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12
elif command -v python3 >/dev/null 2>&1 && python3 -c 'import sys; raise SystemExit(sys.version_info[:2] != (3, 12))'; then
  PYTHON_BIN="$(command -v python3)"
else
  echo "Python 3.12 is required. Install the macOS universal2 package from:"
  echo "https://www.python.org/downloads/macos/"
  exit 1
fi

echo "Using $($PYTHON_BIN --version) at $PYTHON_BIN"
"$PYTHON_BIN" -m venv .venv-controller
source .venv-controller/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements-controller.txt

echo
echo "Starting secure setup. Hidden key fields display no characters while you paste."
python3 htk_fleet.py setup
