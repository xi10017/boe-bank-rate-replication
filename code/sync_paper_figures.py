#!/usr/bin/env python3
"""Copy generated outputs into figures/ for parity with the published paper."""

from __future__ import annotations

import shutil
from pathlib import Path

from package_config import load_config, package_root

PAPER_FIGURES = (
    "composite_pvalues_heatmap.pdf",
    "pvalue_heatmap_raw.pdf",
    "pvalue_heatmap_fdr.pdf",
    "pvalue_heatmap_bonferroni.pdf",
    "Exports_diff.pdf",
    "Industrial_Share_Price_Index_diff.pdf",
    "Gold_Flow_diff.pdf",
    "BoE_Reserve_Notes_Coin_diff.pdf",
    "Market_Rate_6Month_diff.pdf",
    "Market_Rate_3Month_diff.pdf",
    "Wheat_Price_diff.pdf",
    "irf_Market_Rate_3Month_to_Bank_Rate.png",
)


def _copy(src: Path, dst: Path) -> None:
    if not src.exists():
        raise FileNotFoundError(f"Missing expected output: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    print(f"  ✓ {dst.name}")


def main() -> None:
    root = package_root()
    cfg = load_config()
    out = root / cfg["paths"]["results_dir"]
    prefixes = cfg["output_prefixes"]
    resp = cfg["analysis"]["response_var"]
    rw = cfg["rolling_window"]["folder_name"]
    ts = prefixes["time_series"]
    fig_dir = root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    granger_root = out / prefixes["granger_causality"] / resp
    multi = out / cfg["results_subdirs"]["var"]

    print("Syncing paper figures…")
    _copy(
        granger_root / "composite_pvalues_heatmap.pdf",
        fig_dir / "composite_pvalues_heatmap.pdf",
    )
    matrices = granger_root / rw / "matrices"
    for name in ("raw", "fdr", "bonferroni"):
        _copy(matrices / f"pvalue_heatmap_{name}.pdf", fig_dir / f"pvalue_heatmap_{name}.pdf")

    ts_dir = granger_root / ts
    for name in (
        "Exports_diff.pdf",
        "Industrial_Share_Price_Index_diff.pdf",
        "Gold_Flow_diff.pdf",
        "BoE_Reserve_Notes_Coin_diff.pdf",
        "Market_Rate_6Month_diff.pdf",
        "Market_Rate_3Month_diff.pdf",
        "Wheat_Price_diff.pdf",
    ):
        _copy(ts_dir / name, fig_dir / name)

    _copy(multi / "irf_Market_Rate_3Month_to_Bank_Rate.png", fig_dir / "irf_Market_Rate_3Month_to_Bank_Rate.png")
    print(f"Done. {len(PAPER_FIGURES)} figures in {fig_dir}")


if __name__ == "__main__":
    main()
