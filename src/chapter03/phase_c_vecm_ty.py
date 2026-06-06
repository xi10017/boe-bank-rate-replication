#!/usr/bin/env python3
"""
Phase C3–C4: VECM (external I(1) block), Toda–Yamamoto (policy block), MLR vs VAR.

  ./venv/bin/python src/chapter03/phase_c_vecm_ty.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.api import VAR
from statsmodels.tsa.vector_ar.vecm import VECM

_CH2 = Path(__file__).resolve().parent
sys.path.insert(0, str(_CH2))
sys.path.insert(0, str(_CH2.parent))

from mlr_canonical import REPO, fit_mlr  # noqa: E402
from var_cointegration_analysis import (  # noqa: E402
    POLICY_VARS,
    VAR_LABELS,
    VECM_VARS,
    granger_blocks,
    load_diff,
    load_policy_levels,
    load_vecm_levels,
    select_var_lag,
    trace_johansen_rank,
)

OUT = REPO / "results" / "chapter03_var"
OUT.mkdir(parents=True, exist_ok=True)

HEADLINE_MLR = [
    ("Market_Rate_3Month_diff", "Market_Rate_3Month", "3-month market rate"),
    ("Exchange_Rate_USD_diff", "Exchange_Rate_USD", "USD/GBP exchange rate"),
    ("Imports_diff", None, "Imports"),
]

K_AR_DIFF = 4
DMAX_TY = 1
VECM_CAUSED = "BoE_Reserve_Notes_Coin"


def vecm_granger_table(levels: pd.DataFrame, coint_rank: int, caused: str = VECM_CAUSED) -> pd.DataFrame:
    model = VECM(levels, k_ar_diff=K_AR_DIFF, coint_rank=coint_rank, deterministic="ci")
    res = model.fit()
    rows = []
    for cause in VECM_VARS:
        if cause == caused:
            continue
        test = res.test_granger_causality(caused=caused, causing=cause)
        rows.append(
            {
                "coint_rank": coint_rank,
                "caused": caused,
                "causing": cause,
                "test_stat": float(test.test_statistic),
                "p_value": float(test.pvalue),
                "significant_5pct": float(test.pvalue) < 0.05,
            }
        )
    return pd.DataFrame(rows)


def ty_block_p(levels: pd.DataFrame, caused: str, causing: str, p: int, dmax: int = DMAX_TY) -> float:
    from scipy import stats

    var_res = VAR(levels).fit(p + dmax)
    eq_i = list(var_res.params.columns).index(caused)
    n_reg = len(var_res.params.index)
    valid = [f"L{lag}.{causing}" for lag in range(1, p + 1) if f"L{lag}.{causing}" in var_res.params.index]
    if not valid:
        return np.nan
    pos = [eq_i * n_reg + var_res.params.index.get_loc(v) for v in valid]
    b = var_res.params.loc[valid, caused].values
    cov = np.asarray(var_res.cov_params())[np.ix_(pos, pos)]
    wald = float(b @ np.linalg.inv(cov) @ b)
    return float(1 - stats.chi2.cdf(wald, len(b)))


def ty_granger_table(levels: pd.DataFrame, p: int) -> pd.DataFrame:
    rows = []
    for cause in POLICY_VARS:
        if cause == "Bank_Rate":
            continue
        pval = ty_block_p(levels, "Bank_Rate", cause, p)
        rows.append(
            {
                "causing": cause,
                "p_lags": p,
                "dmax": DMAX_TY,
                "total_lags": p + DMAX_TY,
                "ty_block_p": pval,
                "significant_5pct": float(pval) < 0.05 if not np.isnan(pval) else False,
            }
        )
    return pd.DataFrame(rows)


def comparison_mlr_var() -> pd.DataFrame:
    mlr = pd.read_csv(REPO / "results" / "chapter03_diagnostics" / "canonical_block_granger_hac.csv")
    var = pd.read_csv(OUT / "granger_var_blocks.csv")

    rows = []
    for mlr_var, var_var, label in HEADLINE_MLR:
        mlr_row = mlr.loc[mlr["variable"] == mlr_var]
        p_mlr = float(mlr_row["p_hac"].iloc[0]) if len(mlr_row) else np.nan

        if var_var:
            vrow = var.loc[(var["causing"] == var_var) & (var["test"] == "individual")]
            p_var = float(vrow["p_value"].iloc[0]) if len(vrow) else np.nan
        else:
            p_var = np.nan

        rows.append(
            {
                "predictor": label,
                "mlr_granger_block_p_hac": p_mlr,
                "var_diff_block_p": p_var,
                "in_var_system": var_var is not None,
            }
        )
    return pd.DataFrame(rows)


def _tex_escape(s: str) -> str:
    return s.replace("_", r"\_")


def vecm_latex_table(df: pd.DataFrame, vecm_rank: int) -> str:
    caused_label = VAR_LABELS.get(VECM_CAUSED, VECM_CAUSED)
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\small",
        r"\begin{threeparttable}",
        f"\\caption{{VECM Granger causality (external block, $r={vecm_rank}$): forecasting {caused_label}}}",
        r"\label{tab:vecm_granger}",
        r"\begin{tabular}{lrr}",
        r"\toprule",
        r"Cause & Stat. & $p$-value \\",
        r"\midrule",
    ]
    from table_fmt import SIG_NOTE, fmt_p_bold  # noqa: E402

    for _, row in df.iterrows():
        lines.append(
            f"{row['causing']} & {row['test_stat']:.4f} & {fmt_p_bold(row['p_value'])} \\\\"
        )
    note = (
        "Four-variable I(1) system: USD/GBP, imports, exports, and BoE reserve stock in levels. "
        f"Johansen trace selects $r={vecm_rank}$ (Table~\\ref{{tab:ch2_johansen}}). "
        + SIG_NOTE
    )
    lines.extend(
        [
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
    return "\n".join(lines)


def latex_table(
    df: pd.DataFrame,
    caption: str,
    label: str,
    col_format: str,
    headers: list[str],
    *,
    p_cols: frozenset[str] | None = None,
    sig_note: bool = False,
) -> str:
    from table_fmt import SIG_NOTE, fmt_p_bold  # noqa: E402

    p_cols = p_cols or frozenset()
    cols = list(df.columns)
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\small",
    ]
    if sig_note:
        lines.append(r"\begin{threeparttable}")
    lines.extend(
        [
            f"\\caption{{{caption}}}",
            f"\\label{{{label}}}",
            f"\\begin{{tabular}}{{{col_format}}}",
            r"\toprule",
            " & ".join(headers) + r" \\",
            r"\midrule",
        ]
    )
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                if c in p_cols:
                    cells.append(fmt_p_bold(v))
                else:
                    cells.append(f"{v:.4f}" if abs(v) >= 1e-4 or v == 0 else f"{v:.2e}")
            elif isinstance(v, bool):
                cells.append("Yes" if v else "No")
            else:
                cells.append(_tex_escape(str(v)))
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    if sig_note:
        lines.extend(
            [
                r"\begin{tablenotes}[flushleft]",
                r"\footnotesize",
                rf"\item[] {SIG_NOTE}",
                r"\end{tablenotes}",
                r"\end{threeparttable}",
            ]
        )
    lines.append(r"\end{table}")
    return "\n".join(lines)


def main() -> None:
    policy_levels = load_policy_levels()
    vecm_levels = load_vecm_levels()
    diffs = load_diff()
    trace_rank = trace_johansen_rank(vecm_levels)
    lag_bic = int(
        select_var_lag(diffs, maxlags=12).loc[lambda d: d["criterion"] == "BIC", "optimal_lag"].iloc[0]
    )

    vecm_r = vecm_granger_table(vecm_levels, trace_rank)
    vecm_r.to_csv(OUT / "vecm_granger_rank.csv", index=False)

    ty = ty_granger_table(policy_levels, lag_bic)
    ty.to_csv(OUT / "ty_granger_blocks.csv", index=False)

    comp = comparison_mlr_var()
    comp.to_csv(OUT / "mlr_vs_var_comparison.csv", index=False)

    vecm_show = vecm_r.copy()
    vecm_show["causing"] = vecm_show["causing"].map(lambda x: VAR_LABELS.get(x, x))
    vecm_tex = vecm_show[["causing", "test_stat", "p_value"]].round(4)
    (OUT / "table_vecm_granger.tex").write_text(vecm_latex_table(vecm_tex, trace_rank))

    ty_show = ty.copy()
    ty_show["causing"] = ty_show["causing"].map(lambda x: VAR_LABELS.get(x, x))
    (OUT / "table_ty_granger.tex").write_text(
        latex_table(
            ty_show[["causing", "p_lags", "total_lags", "ty_block_p"]].round(4),
            f"Toda--Yamamoto Granger tests, policy block ($p={lag_bic}$, $d_{{max}}={DMAX_TY}$)",
            "tab:ty_granger",
            "lrrr",
            ["Cause", "$p$", "Total lags", "$p$-value"],
            p_cols=frozenset({"ty_block_p"}),
            sig_note=True,
        )
    )

    comp_show = comp[["predictor", "mlr_granger_block_p_hac", "var_diff_block_p"]].round(4)
    (OUT / "table_mlr_vs_var.tex").write_text(
        latex_table(
            comp_show,
            f"Forecasting $\\Delta$Bank Rate: single-equation MLR ($p=6$, HAC) vs.\\ VAR in differences ($p={lag_bic}$, BIC)",
            "tab:mlr_vs_var",
            "lrr",
            ["Predictor", "MLR block $p$", "VAR block $p$"],
            p_cols=frozenset({"mlr_granger_block_p_hac", "var_diff_block_p"}),
            sig_note=True,
        )
    )

    meta = {
        "vecm_rank": trace_rank,
        "vecm_vars": VECM_VARS,
        "vecm_caused": VECM_CAUSED,
        "vecm_granger": vecm_r.to_dict(orient="records"),
        "ty_granger": ty.to_dict(orient="records"),
        "ty_p": lag_bic,
        "comparison": comp.to_dict(orient="records"),
    }
    (OUT / "phase_c_summary.json").write_text(json.dumps(meta, indent=2))

    print(f"External VECM rank: {trace_rank}")
    print("\nVECM Granger (forecast reserve stock):")
    print(vecm_r)
    print(f"\nToda–Yamamoto policy block (p={lag_bic}, dmax={DMAX_TY}):")
    print(ty)
    print("\nMLR vs VAR:")
    print(comp)
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
