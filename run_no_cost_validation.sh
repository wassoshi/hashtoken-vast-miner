#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

validation_env=".venv-validation"
if [ ! -x "$validation_env/bin/python" ]; then
  python3 -m venv "$validation_env"
fi

"$validation_env/bin/python" -m pip install --upgrade pip
"$validation_env/bin/python" -m pip install -r requirements-validation.txt
"$validation_env/bin/python" no_cost_full_simulation.py
