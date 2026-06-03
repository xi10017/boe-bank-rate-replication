#!/usr/bin/env python3
"""
Lag-length robustness: HAC block tests and lag-1 3m coefficient at p=1, 4, 6.

  ./venv/bin/python src/chapter03/lag_sensitivity.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

_CH3 = Path(__file__).resolve().parent
sys.path.insert(0, str(_CH3))
sys.path.insert(0, str(_CH3.parent))

from canonical_granger_hac import (  # noqa: E402
    HEADLINE,
    LABELS,
    block_granger,
    fit_mlr,
)
from phase_b_robustness import latex_table  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "results" / "chapter03_diagnostics"
OUT.mkdir(parents=True, exist_ok=True)

HAC_LAGS = 6
LAG_SET = (1, 4, 6)


def main() -> None:
    rows = []
    for p in LAG_SET:
        reg, response, response_lags, _, predictors, ols, hac = fit_mlr(p, hac_lags=HAC_LAGS)
        rl = [c for c in ols.params.index if c.startswith(response) and "_lag" in c]
        for var in HEADLINE:
            bg = block_granger(ols, hac, var, rl)
            rows.append(
                {
                    "p": p,
                    "predictor": var,
                    "label": LABELS.get(var, var),
                    "block_p_hac": bg.get("p_hac"),
                    "n_obs": int(ols.nobs),
                    "adj_r2": float(ols.rsquared_adj),
                }
            )
        lag1 = f"Market_Rate_3Month_diff_lag1"
        if lag1 in ols.params.index:
            rows.append(
                {
                    "p": p,
                    "predictor": "_lag1_3m_coef",
                    "label": "Lag-1 coef. on 3m rate",
                    "block_p_hac": float(ols.params[lag1]),
                    "n_obs": int(ols.nobs),
                    "adj_r2": float(ols.rsquared_adj),
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "lag_sensitivity_blocks.csv", index=False)

    blocks = df[df["predictor"] != "_lag1_3m_coef"].copy()
    pivot = blocks.pivot(index="label", columns="p", values="block_p_hac").round(4)
    pivot.columns = [f"$p={c}$" for c in pivot.columns]
    pivot = pivot.reset_index().rename(columns={"label": "Predictor"})

    coef_row = df[df["predictor"] == "_lag1_3m_coef"].set_index("p")["block_p_hac"]
    meta = df[df["predictor"] == HEADLINE[0]].drop_duplicates("p")[["p", "n_obs", "adj_r2"]]

    lines_extra = [
        r"\addlinespace",
        r"\multicolumn{4}{l}{\textit{Lag-1 coefficient on $\Delta$(3m rate):}} \\",
    ]
    for p in LAG_SET:
        c = coef_row.get(p, float("nan"))
        lines_extra.append(f" & \\multicolumn{{3}}{{l}}{{$p={p}$: {c:+.3f}}} \\\\")

    n510 = int(meta.loc[meta["p"] == 6, "n_obs"].iloc[0]) if 6 in meta["p"].values else 510
    foot = (
        r"\multicolumn{4}{l}{\footnotesize $N=515$ at $p=1$, $N=512$ at $p=4$, "
        f"$N={n510}$ at $p=6$. BIC selects $p=1$; AIC/HQIC select $p=4$. "
        r"Main text uses $p=6$ to match heatmap max-lag search.} \\"
    )

    tex = latex_table(
        pivot,
        "HAC block $p$-values by maximum lag length (canonical ten-predictor MLR)",
        "tab:lag_sensitivity",
        "lrrr",
        col_labels=["Predictor", "$p=1$", "$p=4$", "$p=6$"],
    )
    # Inject lag-1 row before bottomrule
    tex = tex.replace(r"\bottomrule", "\n".join(lines_extra) + "\n" + foot + "\n\\bottomrule")

    (OUT / "table_lag_sensitivity.tex").write_text(tex)

    print("Lag sensitivity (block p, HAC):")
    print(pivot.to_string())
    print("\nLag-1 3m coefficients:", dict(coef_row))
    print(f"\nWrote {OUT / 'table_lag_sensitivity.tex'}")


if __name__ == "__main__":
    main()
