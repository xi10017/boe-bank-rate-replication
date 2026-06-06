#!/usr/bin/env python3
"""
Phase A steps A2–A4: lag selection, residual diagnostics, VIF.

Run from repo root:
  ./venv/bin/python src/chapter03/phase_a_diagnostics.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.outliers_influence import variance_inflation_factor

_CH2 = Path(__file__).resolve().parent
sys.path.insert(0, str(_CH2))
sys.path.insert(0, str(_CH2.parent))

from mlr_canonical import REPO, fit_mlr  # noqa: E402

OUT_DIR = REPO / "results" / "chapter03_diagnostics"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CANONICAL_LAG = 6
HAC_LAGS = 6
LAG_RANGE = range(1, 7)

RATE_VARS = [
    "Market_Rate_3Month_diff",
    "Market_Rate_6Month_diff",
]


def lag_selection() -> pd.DataFrame:
    rows = []
    for p in LAG_RANGE:
        _, _, _, _, _, ols, _ = fit_mlr(p, hac_lags=None)
        k = int(ols.df_model + 1)
        n = int(ols.nobs)
        hqic = float(-2 * ols.llf + 2 * k * np.log(np.log(n)))
        rows.append(
            {
                "max_lag_p": p,
                "n_obs": n,
                "n_params": k,
                "aic": float(ols.aic),
                "bic": float(ols.bic),
                "hqic": hqic,
                "r_squared": float(ols.rsquared),
                "adj_r_squared": float(ols.rsquared_adj),
            }
        )
    return pd.DataFrame(rows)


def ljung_box_residuals() -> pd.DataFrame:
    _, _, _, _, _, ols, _ = fit_mlr(CANONICAL_LAG, hac_lags=None)
    resid = ols.resid
    rows = []
    for lb_lags in (6, 12, 24):
        lb = acorr_ljungbox(resid, lags=[lb_lags], return_df=True)
        rows.append(
            {
                "lb_lags": lb_lags,
                "q_stat": float(lb["lb_stat"].iloc[0]),
                "p_value": float(lb["lb_pvalue"].iloc[0]),
                "reject_5pct": float(lb["lb_pvalue"].iloc[0]) < 0.05,
            }
        )
    return pd.DataFrame(rows)


def vif_table() -> pd.DataFrame:
    _, _, response_lags, all_lags, _, ols, _ = fit_mlr(CANONICAL_LAG, hac_lags=None)
    # VIF among predictor lags only (exclude own Bank Rate lags and constant)
    pred_cols = [c for c in all_lags]
    X = ols.model.exog
    col_names = list(ols.model.exog_names)
    idx = [col_names.index(c) for c in pred_cols if c in col_names]
    X_pred = X[:, idx]
    names = [col_names[i] for i in idx]

    rows = []
    for j, name in enumerate(names):
        vif = variance_inflation_factor(X_pred, j)
        base = name.rsplit("_lag", 1)[0]
        lag = int(name.rsplit("_lag", 1)[1]) if "_lag" in name else None
        rows.append(
            {
                "regressor": name,
                "base_variable": base,
                "lag": lag,
                "vif": float(vif),
            }
        )
    df = pd.DataFrame(rows).sort_values("vif", ascending=False)

    # Summary: max VIF per base variable (worst collinearity)
    summary = (
        df.groupby("base_variable", as_index=False)["vif"]
        .max()
        .rename(columns={"vif": "max_vif"})
        .sort_values("max_vif", ascending=False)
    )
    summary.to_csv(OUT_DIR / "vif_by_variable.csv", index=False)
    return df


def latex_ic_table(df: pd.DataFrame) -> str:
    best_aic = int(df.loc[df["aic"].idxmin(), "max_lag_p"])
    best_bic = int(df.loc[df["bic"].idxmin(), "max_lag_p"])
    best_hqic = int(df.loc[df["hqic"].idxmin(), "max_lag_p"])
    n_confirm = int(df.loc[df["max_lag_p"] == CANONICAL_LAG, "n_obs"].iloc[0])
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\small",
        r"\caption{Information criteria by maximum lag $p$ (canonical MLR, all ten predictors)}",
        r"\label{tab:ch2_lag_ic}",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"$p$ & $N$ & AIC & BIC & HQIC & Adj.\ $R^2$ \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        p = int(r.max_lag_p)
        mark = ""
        if p == best_aic:
            mark += r"$^\dagger$"
        if p == best_bic:
            mark += r"$^\ddagger$"
        lines.append(
            f"{p}{mark} & {int(r.n_obs)} & {r.aic:.1f} & {r.bic:.1f} & {r.hqic:.1f} & {r.adj_r_squared:.3f} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            rf"\multicolumn{{6}}{{l}}{{\footnotesize $^\dagger$ Lowest AIC ($p={best_aic}$); $^\ddagger$ lowest BIC ($p={best_bic}$); lowest HQIC ($p={best_hqic}$). Main specification uses $p={CANONICAL_LAG}$ ($N={n_confirm}$).}} \\",
            r"\end{tabular}",
            r"\end{table}",
        ]
    )
    return "\n".join(lines)


def latex_lb_table(df: pd.DataFrame) -> str:
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\small",
        r"\caption{Ljung--Box tests on OLS residuals, canonical MLR ($p=6$)}",
        r"\label{tab:ch2_ljungbox}",
        r"\begin{tabular}{lrr}",
        r"\toprule",
        r"Null lags & $Q$ & $p$-value \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        lines.append(f"{int(r.lb_lags)} & {r.q_stat:.2f} & {r.p_value:.4f} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines)


def latex_vif_table(summary: pd.DataFrame, top_n: int = 8) -> str:
    sub = summary.head(top_n)
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\small",
        r"\caption{Maximum VIF by predictor (across its six lags), canonical MLR ($p=6$)}",
        r"\label{tab:ch2_vif}",
        r"\begin{tabular}{lr}",
        r"\toprule",
        r"Variable & Max VIF \\",
        r"\midrule",
    ]
    labels = {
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
    for _, r in sub.iterrows():
        lab = labels.get(r.base_variable, r.base_variable.replace("_diff", "").replace("_", " "))
        lines.append(f"{lab} & {r.max_vif:.1f} \\\\")
    lines.extend(
        [
            r"\bottomrule",
            r"\multicolumn{2}{l}{\footnotesize VIF $>10$ suggests severe collinearity among lag columns.} \\",
            r"\end{tabular}",
            r"\end{table}",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    ic = lag_selection()
    ic.to_csv(OUT_DIR / "mlr_lag_selection_ic.csv", index=False)
    (OUT_DIR / "table_lag_ic.tex").write_text(latex_ic_table(ic))

    lb = ljung_box_residuals()
    lb.to_csv(OUT_DIR / "ljungbox_residuals.csv", index=False)
    (OUT_DIR / "table_ljungbox.tex").write_text(latex_lb_table(lb))

    vif_full = vif_table()
    vif_full.to_csv(OUT_DIR / "vif_all_regressors.csv", index=False)
    vif_summary = pd.read_csv(OUT_DIR / "vif_by_variable.csv")
    (OUT_DIR / "table_vif.tex").write_text(latex_vif_table(vif_summary))

    meta = {
        "best_aic_p": int(ic.loc[ic["aic"].idxmin(), "max_lag_p"]),
        "best_bic_p": int(ic.loc[ic["bic"].idxmin(), "max_lag_p"]),
        "chapter1_p": CANONICAL_LAG,
        "ljungbox": lb.to_dict(orient="records"),
        "rate_vars_max_vif": {
            v: float(vif_summary.loc[vif_summary["base_variable"] == v, "max_vif"].iloc[0])
            for v in RATE_VARS
            if v in vif_summary["base_variable"].values
        },
    }
    with open(OUT_DIR / "phase_a_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print("A2 — Lag selection (IC)")
    print(ic.to_string(index=False))
    print(f"\nBest AIC: p={meta['best_aic_p']}, Best BIC: p={meta['best_bic_p']} (Ch.1 used p={CANONICAL_LAG})")
    print("\nA3 — Ljung–Box on residuals (p=6)")
    print(lb.to_string(index=False))
    print("\nA4 — Max VIF (bill rates)")
    for v in RATE_VARS:
        row = vif_summary[vif_summary["base_variable"] == v]
        if len(row):
            print(f"  {v}: {row['max_vif'].iloc[0]:.1f}")
    print(f"\nWrote {OUT_DIR}")


if __name__ == "__main__":
    main()
