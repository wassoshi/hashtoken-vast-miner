#!/usr/bin/env bash
set -euo pipefail
python3 -m unittest discover -s tests -v
python3 -m py_compile *.py tests/*.py
echo "ALL DEPENDENCY-FREE CONTROLLER TESTS PASSED"
