#!/usr/bin/env python3
"""
Run the full replication pipeline defined in config/replication.yaml.

Usage (from package root):
  python code/run_all.py
  python code/run_all.py --rebuild-data   # optional: rebuild panels from sources
  python code/run_all.py --from-step 3    # resume at pipeline script index (0-based)
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = PKG_ROOT / "code"
sys.path.insert(0, str(CODE_DIR))

from package_config import load_config, pipeline_scripts  # noqa: E402


def _env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(CODE_DIR), env.get("PYTHONPATH", "")])
    return env


def rebuild_data() -> None:
    build = CODE_DIR / "preprocessing" / "build_uk_panel_from_nber.py"
    verify = CODE_DIR / "preprocessing" / "verify_uk_panel.py"
    for script in (build, verify):
        subprocess.run([sys.executable, str(script)], cwd=PKG_ROOT, env=_env(), check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="EEH replication pipeline")
    parser.add_argument(
        "--rebuild-data",
        action="store_true",
        help="Rebuild analysis CSVs from data/sources/ before running estimators",
    )
    parser.add_argument(
        "--from-step",
        type=int,
        default=0,
        help="Start at this index in pipeline.scripts (0-based)",
    )
    args = parser.parse_args()

    cfg = load_config()
    (PKG_ROOT / cfg["paths"]["results_dir"]).mkdir(parents=True, exist_ok=True)

    if args.rebuild_data:
        print("=== Rebuilding panels from sources ===")
        rebuild_data()

    scripts = pipeline_scripts()
    for i, rel in enumerate(scripts):
        if i < args.from_step:
            continue
        script = PKG_ROOT / rel
        if not script.exists():
            raise FileNotFoundError(f"Pipeline script missing: {script}")
        print(f"\n=== [{i + 1}/{len(scripts)}] {rel} ===")
        subprocess.run([sys.executable, str(script)], cwd=PKG_ROOT, env=_env(), check=True)

    print("\nReplication complete. Outputs under:", PKG_ROOT / cfg["paths"]["results_dir"])



if __name__ == "__main__":
    main()
