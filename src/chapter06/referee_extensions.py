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

import statsmodels.api as sm  # noqa: E402

from canonical_granger_hac import (  # noqa: E402
    LABELS,
    block_granger,
)
from mlr_canonical import fit_mlr, monthly_dummies  # noqa: E402
from table_fmt import SIG_NOTE, fmt_p_bold  # noqa: E402
from var_cointegration_analysis import (  # noqa: E402
    VAR_LABELS,
    VAR_VARS,
    VECM_VARS,
    granger_blocks,
    load_diff,
    load_vecm_levels,
    select_var_lag,
    trace_johansen_rank,
)

OUT = REPO / "results" / "chapter06_referee"
OUT.mkdir(parents=True, exist_ok=True)

HAC_LAGS = 6
MAX_LAG = 6
RATE_3M = "Market_Rate_3Month_diff"
RATE_6M = "Market_Rate_6Month_diff"


def _fit_mlr_exclude(
    exclude: list[str],
    max_lag: int = MAX_LAG,
    hac_lags: int = HAC_LAGS,
    *,
    monthly_seasonals: bool = True,
):
    reg, response_column, response_lags, all_lags, predictors, _, _ = fit_mlr(
        max_lag, hac_lags=None, monthly_seasonals=monthly_seasonals
    )
    predictors = [p for p in predictors if p not in exclude]
    pred_lags = [
        c
        for c in all_lags
        if any(c.startswith(f"{p}_lag") for p in predictors)
    ]
    y = reg[response_column]
    x_parts = [reg[response_lags + pred_lags].astype(float)]
    if monthly_seasonals:
        x_parts.append(monthly_dummies(reg))
    X = sm.add_constant(pd.concat(x_parts, axis=1), has_constant="add")
    ols = sm.OLS(y, X).fit()
    hac = ols.get_robustcov_results(cov_type="HAC", maxlags=hac_lags)
    return reg, response_column, response_lags, predictors, ols, hac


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


def johansen_vectors() -> tuple[pd.DataFrame, int]:
    levels = load_vecm_levels()
    rank = trace_johansen_rank(levels)
    joh = coint_johansen(levels.values, det_order=0, k_ar_diff=4)
    cols = [f"beta_{i}" for i in range(1, rank + 1)]
    evec = pd.DataFrame(joh.evec[:, :rank], index=VECM_VARS, columns=cols)
    normalize_on = "Exchange_Rate_USD"
    for col in evec.columns:
        scale = evec.loc[normalize_on, col]
        if abs(scale) > 1e-8:
            evec[col] = evec[col] / scale
    evec.index = [VAR_LABELS.get(i, i) for i in evec.index]
    return evec.round(3), rank


def bill_rate_robustness() -> pd.DataFrame:
    """HAC block p-values for 3m-only, 6m-only, and both bill rates in the MLR."""
    specs = [
        ("Both bill rates (baseline)", []),
        ("3-month rate only", [RATE_6M]),
        ("6-month rate only", [RATE_3M]),
    ]
    rows = []
    for label, exclude in specs:
        _, _, response_lags, predictors, ols, hac = _fit_mlr_exclude(exclude)
        for var in (RATE_3M, RATE_6M):
            if var not in predictors:
                continue
            bg = block_granger(ols, hac, var, response_lags)
            rows.append(
                {
                    "specification": label,
                    "predictor": var,
                    "label": LABELS.get(var, var),
                    "block_p_hac": bg.get("p_hac"),
                    "sig_hac_5pct": bg.get("sig_hac_5pct"),
                    "sum_coef_lags_1_6": bg.get("sum_coef_lags_1_6"),
                }
            )
    return pd.DataFrame(rows)


def effect_sizes() -> pd.DataFrame:
    """Distributed-lag sums and one-SD-scaled effects for block-significant predictors."""
    reg, response_column, response_lags, predictors, ols, hac = _fit_mlr_exclude([])
    rows = []
    for var in predictors:
        bg = block_granger(ols, hac, var, response_lags)
        if not bg or bg.get("p_hac", 1.0) >= 0.05:
            continue
        lag_cols = [f"{var}_lag{k}" for k in range(1, MAX_LAG + 1) if f"{var}_lag{k}" in ols.params.index]
        lag1 = float(ols.params[lag_cols[0]]) if lag_cols else np.nan
        std_x = float(reg[var].std())
        rows.append(
            {
                "variable": var,
                "label": LABELS.get(var, var),
                "block_p_hac": bg["p_hac"],
                "sum_coef_lags_1_6": bg["sum_coef_lags_1_6"],
                "coef_lag1": lag1,
                "sd_predictor": std_x,
                "effect_1sd_sum_lags": bg["sum_coef_lags_1_6"] * std_x,
            }
        )
    return pd.DataFrame(rows).sort_values("block_p_hac")


def reserve_proxy_block() -> pd.DataFrame:
    """Replace BoE_Reserve_Notes_Coin_diff with diff of reserves/(imports+exports)."""
    reserve_col = "BoE_Reserve_Notes_Coin"
    reserve_diff = f"{reserve_col}_diff"
    raw = pd.read_csv(REPO / "data" / "financial_panics_1870_1913.csv", parse_dates=["Date"])
    raw = raw.set_index("Date").sort_index()
    trade = raw["Imports"].astype(float) + raw["Exports"].astype(float)
    cover = raw[reserve_col].astype(float) / trade.replace(0, np.nan)
    cover_diff = cover.diff().rename("Reserve_trade_cover_diff")

    reg, response_column, response_lags, all_lags, _, ols_base, hac_base = fit_mlr(
        MAX_LAG, hac_lags=HAC_LAGS, monthly_seasonals=True
    )
    base_p = _block_p(hac_base, reserve_diff, MAX_LAG)

    if reserve_diff not in reg.columns:
        raise RuntimeError(f"{reserve_diff} missing from regression frame")
    reg_alt = reg.copy()
    proxy = cover_diff.reindex(reg_alt.index)
    reg_alt[reserve_diff] = proxy.fillna(reg_alt[reserve_diff])
    import statsmodels.api as sm

    y = reg_alt[response_column]
    x_parts = [reg_alt[response_lags + all_lags].astype(float), monthly_dummies(reg_alt)]
    X = sm.add_constant(pd.concat(x_parts, axis=1), has_constant="add")
    ols = sm.OLS(y, X).fit()
    hac = ols.get_robustcov_results(cov_type="HAC", maxlags=HAC_LAGS)
    proxy_p = _block_p(hac, reserve_diff, MAX_LAG)

    return pd.DataFrame(
        [
            {
                "measure": "BoE reserve stock (first difference)",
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
    *,
    fontsize: str = "small",
    tabcolsep: int | None = None,
    notes: list[str] | None = None,
) -> str:
    lines = [r"\begin{table}[H]", r"\centering", rf"\{fontsize}"]
    if notes:
        lines.append(r"\begin{threeparttable}")
    lines.extend(
        [
            rf"\caption{{{caption}}}",
            rf"\label{{{label}}}",
        ]
    )
    if tabcolsep is not None:
        lines.append(rf"\setlength{{\tabcolsep}}{{{tabcolsep}pt}}")
    lines.extend(
        [
            rf"\begin{{tabular}}{{{col_spec}}}",
            r"\toprule",
            header + r" \\",
            r"\midrule",
        ]
    )
    lines.extend(body_lines)
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    if notes:
        lines.append(r"\begin{tablenotes}[flushleft]")
        lines.append(rf"\{fontsize}")
        for note in notes:
            lines.append(rf"\item[] {note}")
        lines.append(r"\end{tablenotes}")
        lines.append(r"\end{threeparttable}")
    lines.append(r"\end{table}")
    return "\n".join(lines) + "\n"


def write_tex() -> None:
    diffs = load_diff()
    lag_bic = int(
        select_var_lag(diffs, maxlags=12)
        .loc[lambda d: d["criterion"] == "BIC", "optimal_lag"]
        .iloc[0]
    )

    fb = var_feedback_table()
    fb.to_csv(OUT / "granger_var_feedback.csv", index=False)
    fb_lines = []
    for _, r in fb.iterrows():
        name = VAR_LABELS.get(r["caused"], r["caused"])
        fb_lines.append(
            f"{name} & {r['chi2']:.4f} & {fmt_p_bold(r['p_value'])} \\\\"
        )
    (OUT / "table_granger_var_feedback.tex").write_text(
        _latex_table(
            f"VAR Granger causality ($p={lag_bic}$ by BIC): does $\\Delta$Bank Rate forecast other variables?",
            "tab:ch2_granger_var_feedback",
            r"Variable forecast & $\chi^2$ & $p$-value",
            fb_lines,
            "lrr",
            notes=[SIG_NOTE],
        )
    )

    jv, rank = johansen_vectors()
    jv.to_csv(OUT / "johansen_vectors.csv")
    vec_headers = " & ".join(f"Vector {i}" for i in range(1, rank + 1))
    jv_lines = []
    for idx, row in jv.iterrows():
        cells = " & ".join(f"{row[c]:.3f}" for c in jv.columns)
        jv_lines.append(f"{idx} & {cells} \\\\")
    (OUT / "table_johansen_vectors.tex").write_text(
        _latex_table(
            f"Johansen cointegrating vector, external block ($r={rank}$, USD/GBP = 1)",
            "tab:johansen_vectors",
            f"Variable & {vec_headers}",
            jv_lines,
            "l" + "r" * rank,
        )
    )

    # Fix johansen table - need threeparttable for notes - simplify without notes in tex

    rc = reserve_proxy_block()
    rc.to_csv(OUT / "reserve_cover_proxy.csv", index=False)
    rc_lines = [
        f"{r['measure']} & {fmt_p_bold(r['block_p_hac'])} \\\\"
        for _, r in rc.iterrows()
    ]
    (OUT / "table_reserve_cover_proxy.tex").write_text(
        _latex_table(
            "HAC block $p$-values: reserve levels vs.\\ reserves/trade proxy ($L=6$)",
            "tab:reserve_cover_proxy",
            r"Reserve measure & Block $p$ (HAC)",
            rc_lines,
            "lr",
            notes=[SIG_NOTE],
        )
    )

    probit_main = REPO / "results" / "chapter03_robustness" / "table_probit_main.tex"
    if probit_main.exists():
        (OUT / "table_probit_main.tex").write_text(probit_main.read_text(encoding="utf-8"))

    br = bill_rate_robustness()
    br.to_csv(OUT / "bill_rate_robustness.csv", index=False)
    rate_short = {RATE_3M: "3-month", RATE_6M: "6-month"}
    br_lines = []
    for spec, sub in br.groupby("specification", sort=False):
        for _, r in sub.iterrows():
            if spec == "Both bill rates (baseline)":
                setting = f"Both: {rate_short[r['predictor']]}"
            elif spec == "3-month rate only":
                setting = "3-month only"
            else:
                setting = "6-month only"
            br_lines.append(f"{setting} & {fmt_p_bold(r['block_p_hac'])} \\\\")
    (OUT / "table_bill_rate_robustness.tex").write_text(
        _latex_table(
            "HAC block $p$-values: bill-rate specifications ($L=6$, other predictors unchanged)",
            "tab:bill_rate_robustness",
            r"Setting & Block $p$",
            br_lines,
            "lr",
            fontsize="footnotesize",
            tabcolsep=4,
            notes=[SIG_NOTE],
        )
    )

    fx = effect_sizes()
    fx.to_csv(OUT / "effect_sizes.csv", index=False)
    fx_lines = []
    for _, r in fx.iterrows():
        fx_lines.append(
            f"{r['label']} & {r['coef_lag1']:+.3f} & {r['sum_coef_lags_1_6']:+.3f} & "
            f"{r['effect_1sd_sum_lags']:+.3f} \\\\"
        )
    (OUT / "table_effect_sizes.tex").write_text(
        _latex_table(
            "HAC coefficient magnitudes for block-significant predictors ($L=6$, seasonal canonical MLR)",
            "tab:effect_sizes",
            r"Predictor & $\beta_1$ & $\sum_{j=1}^{6}\beta_j$ & 1-SD impact",
            fx_lines,
            "lrrr",
            fontsize="footnotesize",
            tabcolsep=3,
            notes=[
                r"1-SD impact is one within-sample standard deviation of the predictor "
                r"times $\sum_{j=1}^{6}\beta_j$ (percentage points on $\Delta$Bank Rate).",
            ],
        )
    )

    summary = {
        "var_lag_bic": lag_bic,
        "johansen_rank": rank,
        "var_feedback": fb.to_dict(orient="records"),
        "johansen_vectors": jv.to_dict(),
        "reserve_cover": rc.to_dict(orient="records"),
        "bill_rate_robustness": br.to_dict(orient="records"),
        "effect_sizes": fx.to_dict(orient="records"),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))


def main() -> None:
    write_tex()
    print(f"Wrote referee extension tables to {OUT}")


if __name__ == "__main__":
    main()
