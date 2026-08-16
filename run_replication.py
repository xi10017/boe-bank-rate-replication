#!/usr/bin/env python3
"""
Reproduce all empirical results for the EEH paper (data + code deposit).

From the package root:
  python run_replication.py
  python run_replication.py --rebuild-data
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
RUN_ALL = PKG / "code" / "run_all.py"


def main() -> None:
    if not RUN_ALL.exists():
        raise SystemExit(f"Missing {RUN_ALL}. See README.md for setup instructions.")
    cmd = [sys.executable, str(RUN_ALL), *sys.argv[1:]]
    subprocess.run(cmd, cwd=PKG, check=True)


if __name__ == "__main__":
    main()
