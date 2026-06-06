#!/usr/bin/env python3
"""
Panel A (1870–1913, no FX): build data, confirmatory HAC blocks, lag sensitivity, rolling windows.

  ./venv/bin/python preprocessing/code/build_uk_panel_no_fx.py
  ./venv/bin/python src/chapter03/run_panel_a_analysis.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from canonical_granger_hac import (  # noqa: E402
    LABELS,
    block_granger,
    coefficient_rows,
)
from granger_causality_pipeline_refactored import AnalysisConfig, GrangerCausalityAnalyzer  # noqa: E402
from mlr_canonical import fit_mlr  # noqa: E402

OUT = REPO / "results" / "panel_a_1870_1913"
DATA_DIFF = REPO / "data" / "financial_panics_1870_1913_no_fx_differenced.csv"
MAX_LAG = 6
HAC_LAGS = 6
HEADLINE = [
    "Market_Rate_3Month_diff",
    "Imports_diff",
    "Gold_Flow_diff",
]
LAG_SET = (1, 4, 6)


def fit_panel_a(max_lag: int, hac_lags: int | None = 6):
    config = AnalysisConfig.from_confs()
    config.data_dir = str(REPO / "data") + "/"
    config.file_name = DATA_DIFF.name
    analyzer = GrangerCausalityAnalyzer(config)
    data, search_terms, response_column = analyzer.load_and_prepare_data()
    filtered = analyzer.perform_data_diagnostics(data, search_terms)
    df_proc, response_lags, all_lags, predictors = analyzer.prepare_merged_data(
        data, filtered, response_column, max_lag
    )
    reg = df_proc.dropna()
    y = reg[response_column]
    X = sm.add_constant(reg[response_lags + all_lags])
    ols = sm.OLS(y, X).fit()
    hac = ols.get_robustcov_results(cov_type="HAC", maxlags=hac_lags) if hac_lags else None
    return reg, response_column, response_lags, predictors, ols, hac


def rolling_summary() -> pd.DataFrame:
    """Count rolling-window significance from saved matrices."""
    mat_dir = (
        OUT
        / "granger_causality_results"
        / "Bank_Rate_diff"
        / "rolling_window_analysis"
        / "matrices"
    )
    raw_path = mat_dir / "pvalue_matrix_raw.csv"
    if not raw_path.exists():
        return pd.DataFrame()
    raw = pd.read_csv(raw_path, index_col=0)
    n_win = len(raw)
    rows = []
    for col in raw.columns:
        s = pd.to_numeric(raw[col], errors="coerce")
        rows.append(
            {
                "predictor": col,
                "uncorrected": int((s < 0.05).sum()),
                "n_windows": n_win,
            }
        )
    return pd.DataFrame(rows)


def run_rolling() -> None:
    import confs

    old_result = confs.result_dir
    old_files = list(confs.data_files_to_analyze)
    try:
        confs.result_dir = str(OUT) + "/"
        confs.data_files_to_analyze = [DATA_DIFF.name]
        from run_rolling_window_analysis import MultiStateRollingAnalysis

        import os

        prev = os.getcwd()
        os.chdir(REPO / "src")
        try:
            runner = MultiStateRollingAnalysis()
            runner.run_analysis_for_all_datasets()
        finally:
            os.chdir(prev)
    finally:
        confs.result_dir = old_result
        confs.data_files_to_analyze = old_files


def main() -> None:
    if not DATA_DIFF.exists():
        subprocess.run(
            [sys.executable, str(REPO / "preprocessing" / "code" / "build_uk_panel_no_fx.py")],
            check=True,
        )

    OUT.mkdir(parents=True, exist_ok=True)
    reg, response_column, response_lags, predictors, ols, hac = fit_panel_a(MAX_LAG, HAC_LAGS)

    blocks_all = pd.DataFrame(
        [block_granger(ols, hac, v, response_lags) for v in predictors]
    ).sort_values("p_hac")
    blocks_all.to_csv(OUT / "canonical_block_granger_all_hac.csv", index=False)

    blocks_head = pd.DataFrame(
        [block_granger(ols, hac, v, response_lags) for v in HEADLINE]
    )
    blocks_head.to_csv(OUT / "canonical_block_granger_headline_hac.csv", index=False)

    meta = {
        "panel": "A",
        "period": "1870-01 to 1913-12",
        "exchange_rate": "omitted",
        "max_lag": MAX_LAG,
        "n_obs": int(ols.nobs),
        "n_predictors": len(predictors),
        "adj_r_squared": float(ols.rsquared_adj),
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))

    # Lag sensitivity
    lag_rows = []
    coef_3m = {}
    for p in LAG_SET:
        _, _, rl, preds, ols_p, hac_p = fit_panel_a(p, HAC_LAGS)
        for var in HEADLINE:
            bg = block_granger(ols_p, hac_p, var, rl)
            lag_rows.append({"p": p, "predictor": var, "block_p_hac": bg.get("p_hac")})
        c1 = f"Market_Rate_3Month_diff_lag1"
        if c1 in ols_p.params.index:
            coef_3m[p] = float(ols_p.params[c1])
    pd.DataFrame(lag_rows).to_csv(OUT / "lag_sensitivity_blocks.csv", index=False)

    print("=" * 60)
    print("PANEL A — Confirmatory MLR (no FX, p=6, HAC)")
    print("=" * 60)
    print(f"N = {meta['n_obs']}, adj. R² = {meta['adj_r_squared']:.4f}, predictors = {meta['n_predictors']}")
    print("\nAll predictors (block p, HAC):")
    print(blocks_all[["label", "p_hac", "sig_hac_5pct"]].to_string(index=False))
    print("\nHeadline trio:")
    print(blocks_head.to_string(index=False))
    print("\nLag sensitivity (block p):")
    print(pd.DataFrame(lag_rows).pivot(index="predictor", columns="p", values="block_p_hac").to_string())
    print("\n3m lag-1 coef by max lag:", coef_3m)

    print("\nRunning rolling windows (37 windows expected)...")
    run_rolling()
    roll = rolling_summary()
    if not roll.empty:
        roll.to_csv(OUT / "rolling_window_freq.csv", index=False)
        print("\nRolling uncorrected significance counts:")
        print(roll.sort_values("uncorrected", ascending=False).to_string(index=False))

    # Compare to Panel B snapshot if present
    pb = REPO / "results" / "chapter03_diagnostics" / "canonical_block_granger_all_hac.csv"
    if pb.exists():
        b = pd.read_csv(pb).sort_values("p_hac")[["label", "p_hac", "sig_hac_5pct"]]
        b = b.rename(columns={"p_hac": "p_hac_panel_b", "sig_hac_5pct": "sig_panel_b"})
        a = blocks_all[["label", "p_hac", "sig_hac_5pct"]].rename(
            columns={"p_hac": "p_hac_panel_a", "sig_hac_5pct": "sig_panel_a"}
        )
        cmp = a.merge(b, on="label", how="outer")
        cmp.to_csv(OUT / "compare_panel_a_vs_b_blocks.csv", index=False)
        print("\nSaved", OUT / "compare_panel_a_vs_b_blocks.csv")

    print(f"\nAll outputs under {OUT}")


if __name__ == "__main__":
    main()
