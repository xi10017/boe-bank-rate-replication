#!/usr/bin/env python3
"""
Referee-response extensions for Chapter 6 manuscript.

  ./venv/bin/python src/chapter06/referee_extensions.py

Outputs under results/chapter06_referee/:
  - VAR Granger: Bank Rate -> other variables (feedback)
  - Johansen normalized cointegrating vectors (r=2)
  - HAC block test: reserves vs. reserves/(imports+exports) proxy
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.api import VAR
from statsmodels.tsa.vector_ar.vecm import coint_johansen

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src" / "chapter03"))

from mlr_canonical import fit_mlr  # noqa: E402
from var_cointegration_analysis import (  # noqa: E402
    VAR_LABELS,
    VAR_VARS,
    granger_blocks,
    load_diff,
    load_levels,
    select_var_lag,
)

OUT = REPO / "results" / "chapter06_referee"
OUT.mkdir(parents=True, exist_ok=True)

HAC_LAGS = 6
MAX_LAG = 6


def _block_p(hac, var: str, max_lag: int) -> float:
    names = list(hac.model.exog_names)
    lag_cols = [c for c in names if c.startswith(f"{var}_diff_lag") or c.startswith(f"{var}_lag")]
    if not lag_cols:
        return float("nan")
    R = np.zeros((len(lag_cols), len(names)))
    for i, col in enumerate(lag_cols):
        R[i, names.index(col)] = 1
    return float(np.asarray(hac.f_test(R).pvalue).flat[0])


def var_feedback_table() -> pd.DataFrame:
    diffs = load_diff()
    lag_bic = int(
        select_var_lag(diffs, maxlags=12)
        .loc[lambda d: d["criterion"] == "BIC", "optimal_lag"]
        .iloc[0]
    )
    var_res = VAR(diffs).fit(lag_bic)
    rows = []
    for caused in [c for c in VAR_VARS if c != "Bank_Rate"]:
        g = granger_blocks(var_res, caused=caused, causing=["Bank_Rate"])
        ind = g[g["test"] == "individual"].iloc[0]
        rows.append(
            {
                "caused": caused,
                "chi2": ind["chi2"],
                "p_value": ind["p_value"],
                "significant_5pct": ind["significant_5pct"],
            }
        )
    return pd.DataFrame(rows)


def johansen_vectors() -> pd.DataFrame:
    levels = load_levels()
    joh = coint_johansen(levels.values, det_order=0, k_ar_diff=4)
    # Columns of evec are eigenvectors; normalize first two by Bank_Rate coefficient
    evec = pd.DataFrame(
        joh.evec[:, :2],
        index=VAR_VARS,
        columns=["beta_1", "beta_2"],
    )
    for col in evec.columns:
        scale = evec.loc["Bank_Rate", col]
        if abs(scale) < 1e-8:
            scale = evec.loc["Market_Rate_3Month", col]
        if abs(scale) > 1e-8:
            evec[col] = evec[col] / scale
    evec.index = [VAR_LABELS.get(i, i) for i in evec.index]
    return evec.round(3)


def reserve_proxy_block() -> pd.DataFrame:
    """Replace Bank_Reserves_diff with diff of reserves/(imports+exports)."""
    raw = pd.read_csv(REPO / "data" / "financial_panics_1870_1913.csv", parse_dates=["Date"])
    raw = raw.set_index("Date").sort_index()
    trade = raw["Imports"].astype(float) + raw["Exports"].astype(float)
    cover = raw["Bank_Reserves"].astype(float) / trade.replace(0, np.nan)
    cover_diff = cover.diff().rename("Reserve_trade_cover_diff")

    reg, response_column, response_lags, all_lags, _, ols_base, hac_base = fit_mlr(
        MAX_LAG, hac_lags=HAC_LAGS
    )
    base_p = _block_p(hac_base, "Bank_Reserves_diff", MAX_LAG)

    if "Bank_Reserves_diff" not in reg.columns:
        raise RuntimeError("Bank_Reserves_diff missing from regression frame")
    reg_alt = reg.copy()
    proxy = cover_diff.reindex(reg_alt.index)
    reg_alt["Bank_Reserves_diff"] = proxy.fillna(reg_alt["Bank_Reserves_diff"])
    import statsmodels.api as sm

    y = reg_alt[response_column]
    X = sm.add_constant(reg_alt[response_lags + all_lags])
    ols = sm.OLS(y, X).fit()
    hac = ols.get_robustcov_results(cov_type="HAC", maxlags=HAC_LAGS)
    proxy_p = _block_p(hac, "Bank_Reserves_diff", MAX_LAG)

    return pd.DataFrame(
        [
            {
                "measure": "Bank reserves (first difference)",
                "block_p_hac": base_p,
            },
            {
                "measure": "Reserves / (imports + exports), first difference",
                "block_p_hac": proxy_p,
            },
        ]
    )


def _latex_table(
    caption: str,
    label: str,
    header: str,
    body_lines: list[str],
    col_spec: str = "lrr",
) -> str:
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\small",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        rf"\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        header + r" \\",
        r"\midrule",
    ]
    lines.extend(body_lines)
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def write_tex() -> None:
    fb = var_feedback_table()
    fb.to_csv(OUT / "granger_var_feedback.csv", index=False)
    fb_lines = []
    for _, r in fb.iterrows():
        sig = "Yes" if r["significant_5pct"] else "No"
        name = VAR_LABELS.get(r["caused"], r["caused"])
        fb_lines.append(
            f"{name} & {r['chi2']:.4f} & {r['p_value']:.4f} & {sig} \\\\"
        )
    (OUT / "table_granger_var_feedback.tex").write_text(
        _latex_table(
            "VAR Granger causality ($L=4$ by BIC): does $\\Delta$Bank Rate forecast other variables?",
            "tab:ch2_granger_var_feedback",
            r"Variable forecast & $\chi^2$ & $p$-value & Sig.\ (5\%)",
            fb_lines,
            "lrrr",
        )
    )

    jv = johansen_vectors()
    jv.to_csv(OUT / "johansen_vectors.csv")
    jv_lines = []
    for idx, row in jv.iterrows():
        jv_lines.append(f"{idx} & {row['beta_1']:.3f} & {row['beta_2']:.3f} \\\\")
    (OUT / "table_johansen_vectors.tex").write_text(
        _latex_table(
            "Johansen cointegrating vectors (normalized on Bank Rate = 1, $r=2$)",
            "tab:johansen_vectors",
            r"Variable & Vector 1 & Vector 2",
            jv_lines,
            "lrr",
        )
    )

    # Fix johansen table - need threeparttable for notes - simplify without notes in tex

    rc = reserve_proxy_block()
    rc.to_csv(OUT / "reserve_cover_proxy.csv", index=False)
    rc_lines = [
        f"{r['measure']} & {r['block_p_hac']:.4f} \\\\" for _, r in rc.iterrows()
    ]
    (OUT / "table_reserve_cover_proxy.tex").write_text(
        _latex_table(
            "HAC block $p$-values: reserve levels vs.\\ reserves/trade proxy ($L=6$)",
            "tab:reserve_cover_proxy",
            r"Reserve measure & Block $p$ (HAC)",
            rc_lines,
            "lr",
        )
    )

    # Compact probit for main text (from existing results)
    (OUT / "table_probit_main.tex").write_text(
        r"""% @singlecolumn
\begin{table}[H]
\centering
\small
\caption{Probit and logit: joint significance of six lags for Bank Rate increases}
\label{tab:probit_main}
\begin{tabular}{lrr}
\toprule
Predictor & Probit $p$ & Logit $p$ \\
\midrule
3-month market rate & $<0.001$ & $<0.001$ \\
USD/GBP exchange rate & 0.0039 & 0.0068 \\
Imports & 0.0297 & 0.0401 \\
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]
\footnotesize
\item Outcome: $\mathbb{P}(\Delta\text{Bank Rate}>0)$; 510 observations, 240 increases. Full specification in Table~\ref{tab:probit}.
\end{tablenotes}
\end{table}
"""
    )

    summary = {
        "var_feedback": fb.to_dict(orient="records"),
        "johansen_vectors": jv.to_dict(),
        "reserve_cover": rc.to_dict(orient="records"),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))


def main() -> None:
    write_tex()
    print(f"Wrote referee extension tables to {OUT}")


if __name__ == "__main__":
    main()
