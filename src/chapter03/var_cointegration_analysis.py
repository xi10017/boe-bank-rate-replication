#!/usr/bin/env python3
"""
Chapter 3: VAR (policy block, differences) and Johansen/VECM (external I(1) block).

Policy differenced VAR (monthly, 1870--1913):
  Bank_Rate, Market_Rate_3Month, Exchange_Rate_USD, Gold_Flow

External VECM levels system (all I(1) by ADF/KPSS):
  Exchange_Rate_USD, Imports, Exports, BoE_Reserve_Notes_Coin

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
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.tsa.vector_ar.vecm import coint_johansen

from table_fmt import SIG_NOTE, fmt_p_bold  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DATA_LEVELS = REPO / "data" / "financial_panics_1870_1913.csv"
OUT_DIR = REPO / "results" / "chapter03_var"
OUT_DIR.mkdir(parents=True, exist_ok=True)

POLICY_VARS = [
    "Bank_Rate",
    "Market_Rate_3Month",
    "Exchange_Rate_USD",
    "Gold_Flow",
]
VECM_VARS = [
    "Exchange_Rate_USD",
    "Imports",
    "Exports",
    "BoE_Reserve_Notes_Coin",
]
# Backward-compatible alias for differenced policy VAR
VAR_VARS = POLICY_VARS

VAR_LABELS = {
    "Bank_Rate": "Bank Rate",
    "Market_Rate_3Month": "3-month market rate",
    "Exchange_Rate_USD": "USD/GBP exchange rate",
    "Gold_Flow": "Gold flow",
    "Imports": "Imports",
    "Exports": "Exports",
    "BoE_Reserve_Notes_Coin": "BoE reserve stock",
}


def _read_panel() -> pd.DataFrame:
    df = pd.read_csv(DATA_LEVELS, parse_dates=["Date"])
    return df.set_index("Date").sort_index()


def load_policy_levels() -> pd.DataFrame:
    return _read_panel()[POLICY_VARS].dropna()


def load_vecm_levels() -> pd.DataFrame:
    return _read_panel()[VECM_VARS].dropna()


def load_levels() -> pd.DataFrame:
    return load_policy_levels()


def load_diff() -> pd.DataFrame:
    return load_policy_levels().diff().dropna()


def adf_table(levels: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in levels.columns:
        res = adfuller(levels[col], autolag="AIC")
        rows.append(
            {
                "variable": col,
                "adf_stat": res[0],
                "adf_p_value": res[1],
                "adf_stationary_5pct": res[1] < 0.05,
            }
        )
    return pd.DataFrame(rows)


def kpss_table(levels: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in levels.columns:
        stat, p, _lags, _crit = kpss(levels[col].dropna(), regression="c", nlags="auto")
        rows.append(
            {
                "variable": col,
                "kpss_stat": float(stat),
                "kpss_p_value": float(p),
                "kpss_stationary_5pct": float(p) >= 0.05,
            }
        )
    return pd.DataFrame(rows)


def classify_integration_order(adf_stationary: bool, kpss_stationary: bool) -> str:
    if adf_stationary and kpss_stationary:
        return "I(0)"
    if (not adf_stationary) and (not kpss_stationary):
        return "I(1)"
    return "Ambiguous"


def integration_table(levels: pd.DataFrame) -> pd.DataFrame:
    adf = adf_table(levels)
    kpss_df = kpss_table(levels)
    merged = adf.merge(kpss_df, on="variable")
    merged["order"] = merged.apply(
        lambda r: classify_integration_order(r["adf_stationary_5pct"], r["kpss_stationary_5pct"]),
        axis=1,
    )
    return merged


def trace_johansen_rank(
    levels: pd.DataFrame,
    det_order: int = 0,
    k_ar_diff: int = 4,
) -> int:
    joh = johansen_test(levels, det_order=det_order, k_ar_diff=k_ar_diff)
    fail = joh.loc[~joh["reject_rank_at_5pct"], "rank_r"]
    n = len(levels.columns)
    return int(fail.iloc[0]) if len(fail) else n - 1


def select_var_lag(data: pd.DataFrame, maxlags: int = 12) -> pd.DataFrame:
    model = VAR(data)
    rows = []
    for ic in ("aic", "bic", "fpe", "hqic"):
        sel = model.select_order(maxlags=maxlags)
        rows.append({"criterion": ic.upper(), "optimal_lag": int(getattr(sel, ic))})
    return pd.DataFrame(rows)


def johansen_test(levels: pd.DataFrame, det_order: int = 0, k_ar_diff: int = 4) -> pd.DataFrame:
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
        if col in ("p_value", "adf_p_value", "kpss_p_value"):
            return f"{float(v):.4f}"
        return f"{float(v):.4f}"
    if col == "test":
        return {"individual": "Individual", "joint_block": "Joint block"}.get(str(v), str(v))
    if col in ("variable", "caused", "causing"):
        s = str(v)
        if "|" in s:
            return "3m rate, FX, gold (joint)"
        return _display_name(s)
    return _tex_escape(str(v))


def to_latex_table(
    df: pd.DataFrame,
    caption: str,
    label: str,
    header_map: dict[str, str] | None = None,
    col_format: str | None = None,
    *,
    singlecolumn: bool = False,
    float_pos: str = "H",
) -> str:
    header_map = header_map or {}
    cols = col_format or ("l" + "r" * (len(df.columns) - 1))
    header = " & ".join(header_map.get(c, c.replace("_", " ")) for c in df.columns) + r" \\"
    body = []
    for _, row in df.iterrows():
        body.append(" & ".join(_format_cell(c, row[c]) for c in df.columns) + r" \\")
    prefix = "% @singlecolumn\n" if singlecolumn else ""
    lines = [
        prefix + rf"\begin{{table}}[{float_pos}]",
        r"\centering",
        r"\small",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        rf"\setlength{{\tabcolsep}}{{3pt}}",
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


def integration_latex_table(
    integ: pd.DataFrame,
    *,
    caption: str,
    label: str,
) -> str:
    show = integ.copy()
    show["variable"] = show["variable"].map(_display_name)
    rows = []
    for _, r in show.iterrows():
        rows.append(
            " & ".join(
                [
                    str(r["variable"]),
                    f"{r['adf_stat']:.4f}",
                    f"{r['adf_p_value']:.4f}",
                    f"{r['kpss_stat']:.4f}",
                    f"{r['kpss_p_value']:.4f}",
                    str(r["order"]),
                ]
            )
            + r" \\"
        )
    return "\n".join(
        [
            r"\begin{table}[H]",
            r"\centering",
            r"\small",
            f"\\caption{{{caption}}}",
            f"\\label{{{label}}}",
            r"\setlength{\tabcolsep}{3pt}",
            r"\begin{tabular}{lrrrrl}",
            r"\toprule",
            r"Variable & ADF stat. & ADF $p$ & KPSS stat. & KPSS $p$ & Order \\",
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ]
    )


def johansen_latex_table(joh: pd.DataFrame, trace_rank: int) -> str:
    body = []
    for _, row in joh.iterrows():
        trace = f"{row['trace_stat']:.3f}"
        if row["reject_rank_at_5pct"]:
            trace = f"\\textbf{{{trace}}}"
        body.append(
            f"{int(row['rank_r'])} & {trace} & {row['trace_crit_95']:.3f} \\\\"
        )
    note = (
        "All four series are I(1) by ADF and KPSS (Table~\\ref{tab:ch2_adf_vecm}). "
        f"Trace tests select $r={trace_rank}$ at the 5\\% level. "
        "Bold trace statistics reject $H_0$: rank $\\leq r$ at 5\\%."
    )
    return "\n".join(
        [
            r"\begin{table}[H]",
            r"\centering",
            r"\small",
            r"\begin{threeparttable}",
            r"\caption{Johansen trace test: external-adjustment block (levels, 1870--1913)}",
            r"\label{tab:ch2_johansen}",
            r"\setlength{\tabcolsep}{3pt}",
            r"\begin{tabular}{lrr}",
            r"\toprule",
            r"$r$ & Trace stat. & 95\% crit. \\",
            r"\midrule",
            *body,
            r"\bottomrule",
            r"\end{tabular}",
            r"\begin{tablenotes}[flushleft]",
            r"\footnotesize",
            f"\\item {note}",
            r"\end{tablenotes}",
            r"\end{threeparttable}",
            r"\end{table}",
        ]
    )


def granger_var_latex_table(granger: pd.DataFrame, lag_bic: int) -> str:
    body = []
    for _, row in granger.iterrows():
        block = GRANGER_BLOCK_LABELS.get(row["causing"], str(row["causing"]).replace("_", " "))
        test = {"individual": "Individual", "joint_block": "Joint block"}.get(
            str(row["test"]), str(row["test"])
        )
        body.append(
            f"{block} & {test} & {row['chi2']:.4f} & {fmt_p_bold(row['p_value'])} \\\\"
        )
    return "\n".join(
        [
            "% @singlecolumn",
            r"\begin{table}[!tb]",
            r"\centering",
            r"\small",
            r"\begin{threeparttable}",
            rf"\caption{{VAR Granger causality ($p={lag_bic}$ by BIC): forecasting $\Delta$Bank Rate}}",
            r"\label{tab:ch2_granger_var}",
            r"\setlength{\tabcolsep}{3pt}",
            r"\begin{tabular}{@{}llrr@{}}",
            r"\toprule",
            r"Block & Test & $\chi^2$ & $p$ \\",
            r"\midrule",
            *body,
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


GRANGER_BLOCK_LABELS = {
    "Market_Rate_3Month": "Open-market 3m",
    "Exchange_Rate_USD": "USD/GBP",
    "Gold_Flow": "Gold flow",
    "Market_Rate_3Month|Exchange_Rate_USD|Gold_Flow": "3m, FX, gold",
}


def main() -> None:
    policy_levels = load_policy_levels()
    vecm_levels = load_vecm_levels()
    diffs = load_diff()
    summary: dict = {
        "n_obs_policy": len(policy_levels),
        "n_obs_vecm": len(vecm_levels),
        "n_obs_diff": len(diffs),
        "policy_vars": POLICY_VARS,
        "vecm_vars": VECM_VARS,
    }

    integ_policy = integration_table(policy_levels)
    integ_vecm = integration_table(vecm_levels)
    integ_policy.to_csv(OUT_DIR / "integration_orders_policy.csv", index=False)
    integ_vecm.to_csv(OUT_DIR / "integration_orders_vecm.csv", index=False)
    summary["integration_policy"] = integ_policy.to_dict(orient="records")
    summary["integration_vecm"] = integ_vecm.to_dict(orient="records")

    lag_df = select_var_lag(diffs, maxlags=12)
    lag_df.to_csv(OUT_DIR / "var_lag_selection.csv", index=False)
    lag_aic = int(lag_df.loc[lag_df["criterion"] == "AIC", "optimal_lag"].iloc[0])
    lag_bic = int(lag_df.loc[lag_df["criterion"] == "BIC", "optimal_lag"].iloc[0])
    summary["lag_selection"] = lag_df.to_dict(orient="records")
    summary["var_lag_bic"] = lag_bic
    summary["var_lag_aic"] = lag_aic

    joh = johansen_test(vecm_levels, det_order=0, k_ar_diff=4)
    joh.to_csv(OUT_DIR / "johansen_trace.csv", index=False)
    trace_rank = trace_johansen_rank(vecm_levels)
    summary["johansen"] = joh.to_dict(orient="records")
    summary["johansen_trace_rank_95"] = trace_rank

    var_res = fit_var(diffs, lag_bic)
    var_aic = fit_var(diffs, lag_aic)
    with open(OUT_DIR / "var_summary.txt", "w") as f:
        f.write(str(var_res.summary()))

    granger = granger_blocks(
        var_res,
        caused="Bank_Rate",
        causing=[c for c in POLICY_VARS if c != "Bank_Rate"],
    )
    granger.to_csv(OUT_DIR / "granger_var_blocks.csv", index=False)
    summary["granger_var_bic_lag"] = granger.to_dict(orient="records")

    granger_aic = granger_blocks(
        var_aic,
        caused="Bank_Rate",
        causing=[c for c in POLICY_VARS if c != "Bank_Rate"],
    )
    granger_aic.to_csv(OUT_DIR / "granger_var_blocks_aic12.csv", index=False)

    roots = np.abs(var_res.roots)
    summary["var_stable"] = bool(np.all(roots < 1))
    summary["max_root_modulus"] = float(roots.max())
    summary["irf_plot"] = str(plot_irf(var_res, periods=24, shock="Market_Rate_3Month"))

    (OUT_DIR / "table_adf.tex").write_text(
        integration_latex_table(
            integ_policy,
            caption="Unit-root tests: policy VAR block (1870--1913)",
            label="tab:ch2_adf",
        )
    )
    (OUT_DIR / "table_adf_vecm.tex").write_text(
        integration_latex_table(
            integ_vecm,
            caption="Unit-root tests: external VECM block (1870--1913)",
            label="tab:ch2_adf_vecm",
        )
    )
    (OUT_DIR / "table_lag_selection.tex").write_text(
        to_latex_table(lag_df, "VAR lag-order selection on first differences (policy block)", "tab:ch2_lag")
    )
    (OUT_DIR / "table_johansen.tex").write_text(johansen_latex_table(joh.round(3), trace_rank))

    (OUT_DIR / "table_granger_var.tex").write_text(granger_var_latex_table(granger, lag_bic))

    with open(OUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Wrote results to {OUT_DIR}")
    print(f"Policy block integration:\n{integ_policy[['variable','order']].to_string(index=False)}")
    print(f"VECM block integration:\n{integ_vecm[['variable','order']].to_string(index=False)}")
    print(f"VAR lag (BIC): {lag_bic}, (AIC): {lag_aic}")
    print(f"Johansen trace rank (external block): {trace_rank}")
    print(granger.to_string(index=False))


if __name__ == "__main__":
    main()
