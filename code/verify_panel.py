#!/usr/bin/env python3
"""Verify bundled analysis panels against config/replication.yaml sample window."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = PKG_ROOT / "code"
sys.path.insert(0, str(CODE_DIR))

from package_config import differenced_path, levels_path, load_config  # noqa: E402

import pandas as pd  # noqa: E402


def main() -> None:
    cfg = load_config()
    panel = cfg["panel"]
    start = pd.Timestamp(panel["sample_start"])
    end = pd.Timestamp(panel["sample_end"])

    for path in (levels_path(), differenced_path()):
        if not path.exists():
            raise FileNotFoundError(f"Missing panel: {path}")
        df = pd.read_csv(path, parse_dates=["Date"])
        end_month = end.to_period("M")
        if df["Date"].min() > start or df["Date"].max().to_period("M") != end_month:
            if df["Date"].max().to_period("M") > end_month or df["Date"].min().to_period("M") < start.to_period("M"):
                raise ValueError(
                    f"{path.name}: date range {df['Date'].min()}–{df['Date'].max()} outside config window"
                )
        print(f"OK {path.name}: {len(df)} rows, {df['Date'].min().date()} – {df['Date'].max().date()}")

    verify_script = CODE_DIR / "preprocessing" / "verify_uk_panel.py"
    sources = PKG_ROOT / cfg["paths"]["sources_dir"]
    if verify_script.exists() and (sources / "nber_macrohistory" / "data.csv").exists():
        import os

        env = os.environ.copy()
        env["PYTHONPATH"] = str(CODE_DIR) + os.pathsep + env.get("PYTHONPATH", "")
        subprocess.run([sys.executable, str(verify_script)], cwd=PKG_ROOT, env=env, check=True)
    else:
        print("(Skipped NBER source cross-check; bundled panels OK)")


if __name__ == "__main__":
    main()
