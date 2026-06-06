#!/usr/bin/env python3
"""
Lag-length robustness: HAC block tests for all ten predictors at p=1, 4, 6.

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
    LABELS,
    block_granger,
    fit_mlr,
)
from table_fmt import SIG_NOTE, fmt_p_bold  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "results" / "chapter03_diagnostics"
OUT.mkdir(parents=True, exist_ok=True)

HAC_LAGS = 6
LAG_SET = (1, 4, 6)


LAG_NOTE = (
    r"We report $p=1$ (BIC/HQIC), $p=6$ (confirmatory maximum), and $p=4$ as a midpoint; "
    r"orders $2,3,5$ are omitted to keep the table readable (full IC path in Table~\ref{tab:ch2_lag_ic})."
)


def main() -> None:
    rows = []
    for p in LAG_SET:
        _, response, response_lags, _, predictors, ols, hac = fit_mlr(
            p, hac_lags=HAC_LAGS, monthly_seasonals=True
        )
        rl = [c for c in ols.params.index if c.startswith(response) and "_lag" in c]
        for var in predictors:
            bg = block_granger(ols, hac, var, rl)
            rows.append(
                {
                    "p": p,
                    "predictor": var,
                    "label": LABELS.get(var, var),
                    "block_p_hac": bg.get("p_hac"),
                    "sig_hac_5pct": bg.get("sig_hac_5pct"),
                    "n_obs": int(ols.nobs),
                    "adj_r2": float(ols.rsquared_adj),
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "lag_sensitivity_blocks.csv", index=False)

    pivot = df.pivot(index="label", columns="p", values="block_p_hac")
    meta = df.drop_duplicates("p")[["p", "n_obs"]].set_index("p")
    ic = pd.read_csv(OUT / "mlr_lag_selection_ic.csv")
    best_aic = int(ic.loc[ic["aic"].idxmin(), "max_lag_p"])
    best_bic = int(ic.loc[ic["bic"].idxmin(), "max_lag_p"])
    best_hqic = int(ic.loc[ic["hqic"].idxmin(), "max_lag_p"])

    # Sort by block p at p=6 (same ordering spirit as tab:ch2_all_blocks).
    order = pivot[6].sort_values().index.tolist()
    pivot = pivot.loc[order]

    def _n(p: int) -> int:
        return int(meta.loc[p, "n_obs"])

    body = []
    for label in pivot.index:
        vals = [fmt_p_bold(pivot.loc[label, c]) for c in LAG_SET]
        body.append(f"{label} & {' & '.join(vals)} \\\\")

    tex = rf"""% @singlecolumn
\begin{{table}}[!tb]
\centering
\footnotesize
\begin{{threeparttable}}
\caption{{HAC block $p$-values by maximum lag length (canonical ten-predictor MLR with monthly seasonal dummies)}}
\label{{tab:lag_sensitivity}}
\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular}}{{@{{}}lrrr@{{}}}}
\toprule
Predictor & $p=1$ & $p=4$ & $p=6$ \\
\midrule
{chr(10).join(body)}
\bottomrule
\end{{tabular}}
\begin{{tablenotes}}[flushleft]
\footnotesize
\item[] $N={_n(1)}/{_n(4)}/{_n(6)}$ at $p=1/4/6$. Joint Wald tests on all lags $1,\ldots,p$ with Newey--West HAC (6 lags).
\item[] {SIG_NOTE}
\item[] {LAG_NOTE}
\item[] BIC: $p={best_bic}$; AIC: $p={best_aic}$; HQIC: $p={best_hqic}$; confirmatory text: $p=6$ (heatmap max lag).
\end{{tablenotes}}
\end{{threeparttable}}
\end{{table}}
"""

    (OUT / "table_lag_sensitivity.tex").write_text(tex)

    sig = pivot.apply(lambda row: (row < 0.05).all(), axis=1)
    print("Lag sensitivity (block p, HAC):")
    print(pivot.round(4).to_string())
    print("\nSignificant at all three depths (p<0.05):", sig[sig].index.tolist())
    print(f"\nWrote {OUT / 'table_lag_sensitivity.tex'}")


if __name__ == "__main__":
    main()
