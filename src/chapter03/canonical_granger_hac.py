#!/usr/bin/env python3
"""
A1 — Canonical full-sample Granger MLR (max lag 6) with OLS and Newey–West HAC inference.

Run from repo root:
  ./venv/bin/python src/chapter03/canonical_granger_hac.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_CH2 = Path(__file__).resolve().parent
sys.path.insert(0, str(_CH2))
sys.path.insert(0, str(_CH2.parent))

from confs import max_lags_to_test  # noqa: E402
from mlr_canonical import REPO, fit_mlr  # noqa: E402
from table_fmt import SIG_NOTE, fmt_p_bold  # noqa: E402

OUT_DIR = REPO / "results" / "chapter03_diagnostics"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MAX_LAG = max_lags_to_test  # 6
HAC_LAGS = 6

# Headline predictors for the main thesis table
HEADLINE = [
    "Market_Rate_3Month_diff",
    "Exchange_Rate_USD_diff",
    "Imports_diff",
]

LABELS = {
    "Market_Rate_3Month_diff": "3-month market rate",
    "Market_Rate_6Month_diff": "6-month market rate",
    "Exchange_Rate_USD_diff": "USD/GBP exchange rate",
    "Gold_Flow_diff": "Gold flow",
    "BoE_Reserve_Notes_Coin_diff": "BoE reserve stock",
    "Imports_diff": "Imports",
    "Exports_diff": "Exports",
    "Industrial_Share_Price_Index_diff": "Industrial share prices",
    "Gilt_Price_Index_diff": "Gilt price index",
    "Wheat_Price_diff": "Wheat price",
}


def fit_canonical():
    reg, response_column, response_lags, all_lags, predictors, ols, hac = fit_mlr(
        MAX_LAG, hac_lags=HAC_LAGS, monthly_seasonals=True
    )
    return reg, response_column, ols, hac, all_lags, predictors


def _hac_series(hac, ols) -> tuple[pd.Series, pd.Series]:
    idx = ols.params.index
    return pd.Series(hac.bse, index=idx), pd.Series(hac.pvalues, index=idx)


def coefficient_rows(ols, hac, predictors: list[str]) -> pd.DataFrame:
    hac_bse, hac_p = _hac_series(hac, ols)
    rows = []
    for var in predictors:
        for lag in range(1, MAX_LAG + 1):
            name = f"{var}_lag{lag}"
            if name not in ols.params.index:
                continue
            rows.append(
                {
                    "variable": var,
                    "lag": lag,
                    "coef": float(ols.params[name]),
                    "se_ols": float(ols.bse[name]),
                    "p_ols": float(ols.pvalues[name]),
                    "se_hac": float(hac_bse[name]),
                    "p_hac": float(hac_p[name]),
                    "sig_hac_5pct": float(hac_p[name]) < 0.05,
                }
            )
    return pd.DataFrame(rows)


def block_granger(ols, hac, var: str, response_lags: list[str]) -> dict:
    """Wald / F-style block: all lags of one predictor jointly zero."""
    lag_cols = [f"{var}_lag{k}" for k in range(1, MAX_LAG + 1)]
    lag_cols = [c for c in lag_cols if c in ols.params.index]
    if not lag_cols:
        return {}
    R = np.zeros((len(lag_cols), len(ols.params)))
    for i, col in enumerate(lag_cols):
        R[i, ols.params.index.get_loc(col)] = 1.0
    f_ols = ols.f_test(R)
    f_hac = hac.f_test(R)

    def _scalar(x):
        x = np.asarray(x)
        return float(x.flat[0])

    return {
        "variable": var,
        "label": LABELS.get(var, var),
        "n_lags": len(lag_cols),
        "f_ols": _scalar(f_ols.fvalue),
        "p_ols": _scalar(f_ols.pvalue),
        "f_hac": _scalar(f_hac.fvalue),
        "p_hac": _scalar(f_hac.pvalue),
        "sig_hac_5pct": float(f_hac.pvalue) < 0.05,
        "sum_coef_lags_1_6": float(ols.params[lag_cols].sum()),
    }


def stars(p: float) -> str:
    if p < 0.01:
        return "***"
    if p < 0.05:
        return "**"
    if p < 0.10:
        return "*"
    return ""


def latex_headline_table(coef_df: pd.DataFrame, blocks: pd.DataFrame) -> str:
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\small",
        r"\caption{Canonical Granger regression ($p=6$) with monthly seasonal dummies: coefficients on selected predictors of $\Delta$Bank Rate (Newey--West HAC, 6 lags)}",
        r"\label{tab:ch2_canonical_hac}",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Predictor & Lag & Coef. & HAC SE & $p$ (HAC) & Block $p$ (HAC) \\",
        r"\midrule",
    ]
    block_p = {r["variable"]: r["p_hac"] for _, r in blocks.iterrows()}
    for var in HEADLINE:
        sub = coef_df[coef_df["variable"] == var].sort_values("lag")
        bp = block_p.get(var, np.nan)
        for j, (_, row) in enumerate(sub.iterrows()):
            bp_cell = f"{bp:.4f}" if j == 0 else ""
            lines.append(
                f"{LABELS.get(var, var)} & {int(row.lag)} & "
                f"{row.coef:.4f} & {row.se_hac:.4f} & {row.p_hac:.4f}{stars(row.p_hac)} & {bp_cell} \\\\"
            )
        lines.append(r"\addlinespace")
    lines.extend(
        [
            r"\bottomrule",
            r"\multicolumn{6}{l}{\footnotesize Stars on $p$ (HAC) per lag: $^{***}p<0.01$, $^{**}p<0.05$, $^{*}p<0.10$. Block $p$ tests all six lags jointly.} \\",
            r"\end{tabular}",
            r"\end{table}",
        ]
    )
    return "\n".join(lines)


def latex_all_blocks_table(blocks: pd.DataFrame) -> str:
    sub = blocks.sort_values("p_hac").copy()
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\small",
        r"\begin{threeparttable}",
        r"\caption{HAC block Granger tests on all ten predictors ($p=6$, canonical MLR with monthly seasonal dummies)}",
        r"\label{tab:ch2_all_blocks}",
        r"\begin{tabular}{lr}",
        r"\toprule",
        r"Predictor & Block $p$ (HAC) \\",
        r"\midrule",
    ]
    for _, r in sub.iterrows():
        lab = r.get("label", LABELS.get(r["variable"], r["variable"]))
        lines.append(f"{lab} & {fmt_p_bold(r['p_hac'])} \\\\")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\begin{tablenotes}[flushleft]",
            r"\footnotesize",
            rf"\item[] {SIG_NOTE}",
            r"\end{tablenotes}",
            r"\end{threeparttable}",
            r"\end{table}",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    reg, response_column, ols, hac, all_lags, predictors = fit_canonical()

    coef_all = coefficient_rows(ols, hac, predictors)
    coef_all.to_csv(OUT_DIR / "canonical_coefficients_all_hac.csv", index=False)

    coef_head = coefficient_rows(ols, hac, HEADLINE)
    coef_head.to_csv(OUT_DIR / "canonical_coefficients_headline_hac.csv", index=False)

    response_lags = [c for c in ols.params.index if c.startswith(response_column) and "_lag" in c]
    blocks_headline = pd.DataFrame(
        [block_granger(ols, hac, v, response_lags) for v in HEADLINE]
    )
    blocks_headline.to_csv(OUT_DIR / "canonical_block_granger_hac.csv", index=False)

    blocks_all = pd.DataFrame(
        [block_granger(ols, hac, v, response_lags) for v in predictors]
    )
    blocks_all.to_csv(OUT_DIR / "canonical_block_granger_all_hac.csv", index=False)

    meta = {
        "response": response_column,
        "max_lag": MAX_LAG,
        "n_obs": int(ols.nobs),
        "n_predictors": len(predictors),
        "r_squared": float(ols.rsquared),
        "adj_r_squared": float(ols.rsquared_adj),
        "hac_maxlags": HAC_LAGS,
    }
    with open(OUT_DIR / "canonical_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    (OUT_DIR / "table_canonical_hac.tex").write_text(
        latex_headline_table(coef_head, blocks_headline)
    )
    (OUT_DIR / "table_all_blocks_hac.tex").write_text(latex_all_blocks_table(blocks_all))

    print("=" * 60)
    print("A1 — Canonical Granger MLR (max lag 6)")
    print("=" * 60)
    print(f"N = {meta['n_obs']}, R² = {meta['r_squared']:.4f}, adj. R² = {meta['adj_r_squared']:.4f}")
    print(f"HAC: Newey–West, maxlags = {HAC_LAGS}")
    print()
    print("Block Granger tests (headline), HAC:")
    print(blocks_headline.to_string(index=False))
    print("\nBlock Granger tests (all predictors), HAC:")
    print(blocks_all.to_string(index=False))
    print()
    print("Headline coefficients (HAC):")
    for var in HEADLINE:
        print(f"\n{LABELS[var]}:")
        sub = coef_head[coef_head["variable"] == var]
        for _, r in sub.iterrows():
            s = stars(r.p_hac)
            print(
                f"  lag {int(r.lag):d}: {r.coef:+.4f}  (HAC SE {r.se_hac:.4f}, p={r.p_hac:.4f}){s}"
            )
    print(f"\nWrote {OUT_DIR}")


if __name__ == "__main__":
    main()
