#!/usr/bin/env python3
"""
Chapter 2: VAR, Johansen cointegration, and Granger block tests.

Core four-variable system (monthly, 1870-1913):
  Bank_Rate, Market_Rate_3Month, Exchange_Rate_USD, Bank_Reserves

Run from repo root:
  ./venv/bin/python src/chapter03/var_cointegration_analysis.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.vector_ar.vecm import coint_johansen

REPO = Path(__file__).resolve().parents[2]
DATA_LEVELS = REPO / "data" / "financial_panics_1870_1913.csv"
OUT_DIR = REPO / "results" / "chapter03_var"
OUT_DIR.mkdir(parents=True, exist_ok=True)

VAR_VARS = [
    "Bank_Rate",
    "Market_Rate_3Month",
    "Exchange_Rate_USD",
    "Bank_Reserves",
]
VAR_LABELS = {
    "Bank_Rate": "Bank Rate",
    "Market_Rate_3Month": "3-month market rate",
    "Exchange_Rate_USD": "USD/GBP exchange rate",
    "Bank_Reserves": "Bank reserves",
}


def load_levels() -> pd.DataFrame:
    df = pd.read_csv(DATA_LEVELS, parse_dates=["Date"])
    df = df.set_index("Date").sort_index()
    return df[VAR_VARS].dropna()


def load_diff() -> pd.DataFrame:
    return load_levels().diff().dropna()


def adf_table(levels: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in levels.columns:
        res = adfuller(levels[col], autolag="AIC")
        rows.append(
            {
                "variable": col,
                "adf_stat": res[0],
                "p_value": res[1],
                "stationary_5pct": res[1] < 0.05,
            }
        )
    return pd.DataFrame(rows)


def select_var_lag(data: pd.DataFrame, maxlags: int = 12) -> pd.DataFrame:
    model = VAR(data)
    rows = []
    for ic in ("aic", "bic", "fpe", "hqic"):
        sel = model.select_order(maxlags=maxlags)
        rows.append({"criterion": ic.upper(), "optimal_lag": int(getattr(sel, ic))})
    return pd.DataFrame(rows)


def johansen_test(levels: pd.DataFrame, det_order: int = 0, k_ar_diff: int = 4) -> pd.DataFrame:
    """det_order: 0 constant in cointegration relation; -1 none; 1 trend."""
    joh = coint_johansen(levels.values, det_order=det_order, k_ar_diff=k_ar_diff)
    out = []
    for i, trace in enumerate(joh.lr1):
        out.append(
            {
                "rank_r": i,
                "trace_stat": float(trace),
                "trace_crit_95": float(joh.cvt[i, 1]),
                "reject_rank_at_5pct": bool(trace > joh.cvt[i, 1]),
            }
        )
    return pd.DataFrame(out)


def fit_var(data: pd.DataFrame, lag: int):
    return VAR(data).fit(lag)


def granger_blocks(var_result, caused: str, causing: list[str]) -> pd.DataFrame:
    """Test whether `causing` block Granger-causes `caused`."""
    rows = []
    for cause in causing:
        test = var_result.test_causality(caused, [cause], kind="f")
        rows.append(
            {
                "caused": caused,
                "causing": cause,
                "test": "individual",
                "chi2": float(test.test_statistic),
                "p_value": float(test.pvalue),
                "significant_5pct": float(test.pvalue) < 0.05,
            }
        )
    # joint block: all other variables
    others = [c for c in causing if c != caused]
    if others:
        test = var_result.test_causality(caused, others, kind="f")
        rows.append(
            {
                "caused": caused,
                "causing": "|".join(others),
                "test": "joint_block",
                "chi2": float(test.test_statistic),
                "p_value": float(test.pvalue),
                "significant_5pct": float(test.pvalue) < 0.05,
            }
        )
    return pd.DataFrame(rows)


def plot_irf(var_result, periods: int = 24, shock: str = "Market_Rate_3Month") -> Path:
    irf = var_result.irf(periods)
    fig = irf.plot(orth=True, impulse=shock, response="Bank_Rate")
    path = OUT_DIR / f"irf_{shock}_to_Bank_Rate.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close("all")
    return path


def _tex_escape(s: str) -> str:
    return str(s).replace("_", r"\_")


def _display_name(name: str) -> str:
    return VAR_LABELS.get(name, name.replace("_", " "))


def _format_cell(col: str, v) -> str:
    if isinstance(v, bool):
        return "Yes" if v else "No"
    if isinstance(v, (float, np.floating)):
        if col in ("p_value",):
            return f"{float(v):.4f}"
        return f"{float(v):.4f}"
    if col == "test":
        return {"individual": "Individual", "joint_block": "Joint block"}.get(str(v), str(v))
    if col in ("variable", "caused", "causing"):
        s = str(v)
        if "|" in s:
            return "3m rate, FX, reserves (joint)"
        return _display_name(s)
    return _tex_escape(str(v))


def to_latex_table(
    df: pd.DataFrame,
    caption: str,
    label: str,
    header_map: dict[str, str] | None = None,
    col_format: str | None = None,
) -> str:
    header_map = header_map or {}
    cols = col_format or ("l" + "r" * (len(df.columns) - 1))
    header = " & ".join(header_map.get(c, c.replace("_", " ")) for c in df.columns) + r" \\"
    body = []
    for _, row in df.iterrows():
        body.append(" & ".join(_format_cell(c, row[c]) for c in df.columns) + r" \\")
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\small",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{cols}}}",
        r"\toprule",
        header,
        r"\midrule",
        *body,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def main() -> None:
    levels = load_levels()
    diffs = load_diff()
    summary: dict = {"n_obs_levels": len(levels), "n_obs_diff": len(diffs)}

    # C1 — integration / ADF
    adf = adf_table(levels)
    adf.to_csv(OUT_DIR / "adf_levels.csv", index=False)
    summary["adf"] = adf.to_dict(orient="records")

    # Lag selection on differences
    lag_df = select_var_lag(diffs, maxlags=12)
    lag_df.to_csv(OUT_DIR / "var_lag_selection.csv", index=False)
    lag_aic = int(lag_df.loc[lag_df["criterion"] == "AIC", "optimal_lag"].iloc[0])
    summary["lag_selection"] = lag_df.to_dict(orient="records")
    summary["var_lag_used"] = lag_aic

    # Johansen on levels (constant in cointegrating eq.)
    joh = johansen_test(levels, det_order=0, k_ar_diff=4)
    joh.to_csv(OUT_DIR / "johansen_trace.csv", index=False)
    summary["johansen"] = joh.to_dict(orient="records")
    # First r where trace fails to reject H0: rank <= r → cointegrating rank = r
    fail = joh.loc[~joh["reject_rank_at_5pct"], "rank_r"]
    coint_rank = int(fail.iloc[0]) if len(fail) else len(VAR_VARS) - 1
    summary["johansen_cointegrating_rank_95"] = coint_rank

    lag_bic = int(lag_df.loc[lag_df["criterion"] == "BIC", "optimal_lag"].iloc[0])

    # C2 — VAR in differences (primary: BIC; report AIC as sensitivity)
    var_res = fit_var(diffs, lag_bic)
    var_aic = fit_var(diffs, lag_aic)
    with open(OUT_DIR / "var_summary.txt", "w") as f:
        f.write(str(var_res.summary()))

    # Granger: what helps forecast Bank_Rate (first diff approximated by levels diff)
    # In diff system, caused variable is ΔBank_Rate column name still Bank_Rate after diff()
    granger = granger_blocks(
        var_res,
        caused="Bank_Rate",
        causing=[c for c in VAR_VARS if c != "Bank_Rate"],
    )
    granger.to_csv(OUT_DIR / "granger_var_blocks.csv", index=False)
    summary["granger_var_bic_lag"] = granger.to_dict(orient="records")
    summary["var_lag_bic"] = lag_bic

    granger_aic = granger_blocks(
        var_aic,
        caused="Bank_Rate",
        causing=[c for c in VAR_VARS if c != "Bank_Rate"],
    )
    granger_aic.to_csv(OUT_DIR / "granger_var_blocks_aic12.csv", index=False)
    summary["granger_var_aic_lag"] = granger_aic.to_dict(orient="records")

    roots = np.abs(var_res.roots)
    summary["var_stable"] = bool(np.all(roots < 1))
    summary["max_root_modulus"] = float(roots.max())

    irf_path = plot_irf(var_res, periods=24, shock="Market_Rate_3Month")
    summary["irf_plot"] = str(irf_path)

    # LaTeX snippets for chapter
    adf_headers = {
        "variable": "Variable",
        "adf_stat": "ADF stat.",
        "p_value": "$p$-value",
        "stationary_5pct": "Stationary (5\\%)",
    }
    (OUT_DIR / "table_adf.tex").write_text(
        to_latex_table(
            adf.round(4),
            "ADF tests on levels (four-variable system, 1870--1913)",
            "tab:ch2_adf",
            header_map=adf_headers,
        )
    )
    (OUT_DIR / "table_lag_selection.tex").write_text(
        to_latex_table(lag_df, "VAR lag-order selection on first differences", "tab:ch2_lag")
    )
    (OUT_DIR / "table_johansen.tex").write_text(
        to_latex_table(
            joh.round(3),
            "Johansen trace test for cointegration (levels)",
            "tab:ch2_johansen",
        )
    )
    granger_show = granger.round(4).drop(columns=["caused"])
    granger_headers = {
        "causing": "Block",
        "test": "Test",
        "chi2": "$\\chi^2$",
        "p_value": "$p$-value",
        "significant_5pct": "Sig.\\ (5\\%)",
    }
    (OUT_DIR / "table_granger_var.tex").write_text(
        to_latex_table(
            granger_show,
            f"VAR Granger causality ($p={lag_bic}$ by BIC): forecasting $\\Delta$Bank Rate",
            "tab:ch2_granger_var",
            header_map=granger_headers,
            col_format="p{3.6cm}lrrr",
        )
    )

    with open(OUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Wrote results to {OUT_DIR}")
    print(f"VAR lag (BIC): {lag_bic}, (AIC): {lag_aic}")
    print(f"Johansen cointegrating rank (5%): {coint_rank}")
    print(f"VAR stable (BIC spec): {summary['var_stable']}")
    print(granger.to_string(index=False))


if __name__ == "__main__":
    main()
