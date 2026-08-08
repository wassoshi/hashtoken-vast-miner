#!/usr/bin/env python3
"""Fail if local runtime files or obvious credentials are in a public tree."""
from __future__ import annotations

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parent
FORBIDDEN_NAMES = {
    ".htk_fleet.env",
    ".env.controller",
    ".env.vast",
    ".env.worker",
    ".DS_Store",
}
FORBIDDEN_DIRS = {
    ".venv",
    ".venv-controller",
    ".venv-validation",
    "__pycache__",
    "logs",
    "state",
}
ALCHEMY_CREDENTIAL = re.compile(r"https://eth-mainnet\.g\.alchemy\.com/v2/[A-Za-z0-9_-]{16,}")


def main() -> int:
    problems: list[str] = []
    for path in ROOT.rglob("*"):
        relative = path.relative_to(ROOT)
        if any(part in FORBIDDEN_DIRS for part in relative.parts):
            problems.append(f"forbidden runtime directory/file: {relative}")
            continue
        if path.name in FORBIDDEN_NAMES:
            problems.append(f"forbidden secret file: {relative}")
            continue
        if not path.is_file() or path.suffix.lower() in {".png", ".jpg", ".jpeg", ".zip", ".gz"}:
            continue
        try:
            text = path.read_text(errors="strict")
        except (UnicodeDecodeError, OSError):
            continue
        if ALCHEMY_CREDENTIAL.search(text):
            problems.append(f"possible live Alchemy credential: {relative}")

    if problems:
        print("FAIL: public release audit found:")
        for problem in sorted(set(problems)):
            print(f"  - {problem}")
        return 1
    print("PASS: no local runtime directories, secret config files, or live Alchemy URL patterns found")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
