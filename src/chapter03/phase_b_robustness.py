#!/usr/bin/env python3
"""
Phase B robustness: seasonality, gold-parity FX pressure, probit, lighter rolling windows.

  ./venv/bin/python src/chapter03/phase_b_robustness.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.discrete.discrete_model import Logit, Probit

_CH2 = Path(__file__).resolve().parent
sys.path.insert(0, str(_CH2))
sys.path.insert(0, str(_CH2.parent))

from confs import (  # noqa: E402
    rolling_window_end_month,
    rolling_window_end_year,
    rolling_window_start_month,
    rolling_window_start_year,
    rolling_window_step_years,
    rolling_window_years,
)
from granger_causality_pipeline_refactored import (  # noqa: E402
    AnalysisConfig,
    GrangerCausalityAnalyzer,
)
from mlr_canonical import REPO, fit_mlr, load_prepared  # noqa: E402

OUT = REPO / "results" / "chapter03_robustness"
OUT.mkdir(parents=True, exist_ok=True)

MAX_LAG_CANONICAL = 6
HAC_LAGS = 6
HEADLINE = ["Market_Rate_3Month_diff", "Exchange_Rate_USD_diff", "Imports_diff"]
CORE_PREDICTORS = [
    "Market_Rate_3Month_diff",
    "Market_Rate_6Month_diff",
    "Exchange_Rate_USD_diff",
    "Gold_Flow_diff",
    "Imports_diff",
]

PREDICTOR_LABEL = {
    "Market_Rate_3Month_diff": "3-month market rate",
    "Market_Rate_6Month_diff": "6-month market rate",
    "Exchange_Rate_USD_diff": "USD/GBP exchange rate",
    "Gold_Flow_diff": "Gold flow",
    "Imports_diff": "Imports",
    "Exports_diff": "Exports",
    "Industrial_Share_Price_Index_diff": "Industrial share prices",
    "Gilt_Price_Index_diff": "Gilt price index",
    "Wheat_Price_diff": "Wheat price",
}

FX_MEASURE_LABEL = {
    "delta_usd_per_gbp": r"$\Delta$\$/\pounds{} (monthly)",
    "outside_gold_points_diff": "Outside gold points",
    "abs_deviation_from_parity_diff": r"Abs.\ deviation from \$4.866/\pounds{}",
    "london_ny_3m_spread_diff": r"$\Delta$(London 3m $-$ NY call)",
}

NBER_M13001 = REPO / "data" / "nber_m13001_us_call_money.csv"

SPEC_LABEL = {
    "baseline_p3_all10": r"Baseline ($p=3$, 10 predictors)",
    "p2_all10": r"$p=2$, 10 predictors",
    "p3_core6": r"$p=3$, 6 core predictors",
    "p2_core6": r"$p=2$, 6 core predictors",
}

OUTCOME_LABEL = {
    "rate_increase": "Rate increase",
}

# Mint parity in same units as NBER series ($/£); gold points ≈ ±1% (Bordo–MacDonald)
MINT_PARITY_USD_PER_GBP = 4.866
GOLD_POINT_PCT = 0.01


def _hac(ols, maxlags=HAC_LAGS):
    return ols.get_robustcov_results(cov_type="HAC", maxlags=maxlags)


def _block_p(hac, var: str, max_lag: int, param_index=None) -> float:
    idx = param_index if param_index is not None else hac.model.exog_names
    lag_cols = [f"{var}_lag{k}" for k in range(1, max_lag + 1) if f"{var}_lag{k}" in idx]
    if not lag_cols:
        return np.nan
    R = np.zeros((len(lag_cols), len(idx)))
    for i, col in enumerate(lag_cols):
        R[i, list(idx).index(col)] = 1.0
    return float(np.asarray(hac.f_test(R).pvalue).flat[0])


def build_parity_series(levels: pd.DataFrame) -> pd.DataFrame:
    """Deviation from mint parity and gold-point pressure (levels → first difference)."""
    fx = levels["Exchange_Rate_USD"].astype(float)
    # Panel uses m14105 ($/£). Legacy misbuild used m14081 (circulation ~40+).
    scale = 10.0 if fx.median() > 10 else 1.0
    if scale > 1:
        raise ValueError(
            "Exchange_Rate_USD looks like circulation (m14081); rebuild panel with m14105."
        )
    fx_usd = fx / scale
    parity = MINT_PARITY_USD_PER_GBP
    band = GOLD_POINT_PCT * parity
    dev = fx_usd - parity
    out = pd.DataFrame(
        {
            "FX_deviation_from_parity": dev,
            "FX_abs_deviation": np.abs(dev),
            "FX_outside_gold_points": np.maximum(np.abs(dev) - band, 0.0),
        },
        index=levels.index,
    )
    return out.diff().add_suffix("_diff")


def b1_seasonality() -> pd.DataFrame:
    _, _, _, _, preds, ols_season, hac_season = fit_mlr(
        MAX_LAG_CANONICAL, hac_lags=HAC_LAGS, monthly_seasonals=True
    )
    _, _, _, _, _, ols_base, hac_base = fit_mlr(
        MAX_LAG_CANONICAL, hac_lags=HAC_LAGS, monthly_seasonals=False
    )

    rows = []
    for spec, model, h in [
        ("monthly_seasonality", ols_season, hac_season),
        ("baseline_no_season", ols_base, hac_base),
    ]:
        for var in preds:
            rows.append(
                {
                    "specification": spec,
                    "predictor": var,
                    "block_p_hac": _block_p(h, var, MAX_LAG_CANONICAL),
                    "adj_r2": float(model.rsquared_adj),
                }
            )
    return pd.DataFrame(rows)


def b2_parity_exchange() -> pd.DataFrame:
    levels = pd.read_csv(REPO / "data" / "financial_panics_1870_1913.csv", parse_dates=["Date"])
    parity_diff = build_parity_series(levels.set_index("Date"))

    diff = pd.read_csv(REPO / "data" / "financial_panics_1870_1913_differenced.csv", parse_dates=["Date"])
    merged = diff.merge(parity_diff.reset_index(), on="Date", how="left")

    # Save augmented CSV for replication
    merged.to_csv(REPO / "data" / "financial_panics_1870_1913_differenced_parity.csv", index=False)

    config = AnalysisConfig.from_confs()
    config.data_dir = str(REPO / "data") + "/"
    config.file_name = "financial_panics_1870_1913_differenced_parity.csv"
    analyzer = GrangerCausalityAnalyzer(config)

    data, search_terms, resp_col = analyzer.load_and_prepare_data()
    # Replace FX diff with parity-pressure diff in tests
    parity_var = "FX_outside_gold_points_diff"
    search_terms = [c for c in search_terms if c != "Exchange_Rate_USD_diff"]
    if parity_var not in search_terms:
        search_terms.append(parity_var)

    filtered = analyzer.perform_data_diagnostics(data, search_terms)
    df_proc, resp_lags, all_lags, _ = analyzer.prepare_merged_data(
        data, filtered, resp_col, MAX_LAG_CANONICAL
    )
    reg = df_proc.dropna()
    y = reg[resp_col]
    X = sm.add_constant(reg[resp_lags + all_lags])
    ols = sm.OLS(y, X).fit()
    hac = _hac(ols)

    _, _, _, _, _, ols_std, hac_std = fit_mlr(MAX_LAG_CANONICAL)

    hac_abs = _hac(ols)
    rows = []
    for label, var, h in [
        ("delta_usd_per_gbp", "Exchange_Rate_USD_diff", hac_std),
        ("outside_gold_points_diff", parity_var, hac),
        ("abs_deviation_from_parity_diff", "FX_abs_deviation_diff", hac_abs),
    ]:
        bp = _block_p(h, var, MAX_LAG_CANONICAL)
        if not np.isnan(bp):
            rows.append({"fx_measure": label, "block_p_hac": bp})
    return pd.DataFrame(rows)


def b4_probit_logit() -> pd.DataFrame:
    reg, resp, resp_lags, all_lags, _, _, _ = fit_mlr(MAX_LAG_CANONICAL)
    X = sm.add_constant(reg[resp_lags + all_lags])

    rows = []
    for outcome, label in [
        (reg[resp] > 0, "rate_increase"),
        (reg[resp] != 0, "any_change"),
    ]:
        y = outcome.astype(int)
        try:
            probit = Probit(y, X).fit(disp=0, maxiter=200)
            logit = Logit(y, X).fit(disp=0, maxiter=200)
            for var in HEADLINE:
                lag_cols = [f"{var}_lag{k}" for k in range(1, MAX_LAG_CANONICAL + 1)]
                idx = [probit.params.index.get_loc(c) for c in lag_cols if c in probit.params.index]
                if idx:
                    R = np.zeros((len(idx), len(probit.params)))
                    for i, j in enumerate(idx):
                        R[i, j] = 1.0
                    rows.append(
                        {
                            "outcome": label,
                            "predictor": var,
                            "n": int(len(y)),
                            "n_success": int(y.sum()),
                            "probit_block_p": float(np.asarray(probit.f_test(R).pvalue).flat[0]),
                            "logit_block_p": float(np.asarray(logit.f_test(R).pvalue).flat[0]),
                        }
                    )
        except Exception as e:
            rows.append({"outcome": label, "predictor": "_error_", "error": str(e)})
    return pd.DataFrame(rows)


def _window_masks(dates: pd.Series):
    """Match rolling_window_analysis.py: stop when window end year exceeds panel end."""
    step = rolling_window_step_years
    win_years = rolling_window_years
    d = pd.to_datetime(dates)
    cur_year = rolling_window_start_year
    cur_month = rolling_window_start_month
    while True:
        end_year = cur_year + win_years
        if end_year > rolling_window_end_year:
            break
        cur = pd.Timestamp(year=cur_year, month=cur_month, day=1)
        end_date = pd.Timestamp(year=end_year, month=cur_month, day=1) + pd.DateOffset(
            months=1
        ) - pd.DateOffset(days=1)
        mask = (d >= cur) & (d <= end_date)
        yield cur_year, end_year, mask
        cur_year += step


def _load_us_call_money() -> pd.DataFrame:
    """NBER Macrohistory m13001 — NY call money rate (%), monthly."""
    if not NBER_M13001.exists():
        import urllib.request

        raw = urllib.request.urlopen(
            "https://data.nber.org/databases/macrohistory/rectdata/13/m13001.dat",
            timeout=60,
        ).read().decode()
        rows = []
        for line in raw.strip().splitlines():
            parts = line.split()
            if len(parts) < 3:
                continue
            rate_s = parts[2]
            if rate_s in (".", "NA", "nan"):
                continue
            rows.append(
                {
                    "Date": pd.Timestamp(int(parts[0]), int(parts[1]), 1),
                    "US_Call_Money_Rate": float(rate_s),
                }
            )
        pd.DataFrame(rows).to_csv(NBER_M13001, index=False)
    return pd.read_csv(NBER_M13001, parse_dates=["Date"])


def b5_interest_differential() -> pd.DataFrame:
    """London 3m bill rate minus US call money (levels), then first-difference."""
    levels = pd.read_csv(REPO / "data" / "financial_panics_1870_1913.csv", parse_dates=["Date"])
    us = _load_us_call_money()
    levels = levels.merge(us, on="Date", how="inner")
    levels["Interest_Differential_3m"] = (
        levels["Market_Rate_3Month"] - levels["US_Call_Money_Rate"]
    )

    diff = pd.read_csv(
        REPO / "data" / "financial_panics_1870_1913_differenced.csv", parse_dates=["Date"]
    )
    spread = levels[["Date", "Interest_Differential_3m"]].copy()
    spread["Interest_Differential_3m_diff"] = spread["Interest_Differential_3m"].diff()
    merged = diff.merge(spread[["Date", "Interest_Differential_3m_diff"]], on="Date", how="left")
    out_path = REPO / "data" / "financial_panics_1870_1913_differenced_intdiff.csv"
    merged.to_csv(out_path, index=False)

    int_var = "Interest_Differential_3m_diff"

    config = AnalysisConfig.from_confs()
    config.data_dir = str(REPO / "data") + "/"
    config.file_name = "financial_panics_1870_1913_differenced_intdiff.csv"
    analyzer = GrangerCausalityAnalyzer(config)
    data, search_terms, resp_col = analyzer.load_and_prepare_data()
    search_terms = [c for c in search_terms if c != "Exchange_Rate_USD_diff"]
    if int_var not in search_terms:
        search_terms.append(int_var)

    filtered = analyzer.perform_data_diagnostics(data, search_terms)
    df_proc, resp_lags, all_lags, _ = analyzer.prepare_merged_data(
        data, filtered, resp_col, MAX_LAG_CANONICAL
    )
    reg = df_proc.dropna()
    y = reg[resp_col]
    X = sm.add_constant(reg[resp_lags + all_lags])
    ols = sm.OLS(y, X).fit()
    hac_int = _hac(ols)

    _, _, _, _, _, _, hac_std = fit_mlr(MAX_LAG_CANONICAL)

    rows = []
    for label, var, h in [
        ("delta_usd_per_gbp", "Exchange_Rate_USD_diff", hac_std),
        ("london_ny_3m_spread_diff", int_var, hac_int),
    ]:
        bp = _block_p(h, var, MAX_LAG_CANONICAL)
        if not np.isnan(bp):
            rows.append({"fx_measure": label, "block_p_hac": bp})
    return pd.DataFrame(rows)


def b3_rolling_lighter() -> pd.DataFrame:
    config = AnalysisConfig.from_confs()
    config.data_dir = str(REPO / "data") + "/"
    analyzer = GrangerCausalityAnalyzer(config)
    data, all_terms, resp_col = analyzer.load_and_prepare_data()
    data["Date"] = pd.to_datetime(data["Date"])

    specs = [
        ("baseline_p3_all10", 3, all_terms),
        ("p2_all10", 2, all_terms),
        ("p3_core6", 3, [t for t in CORE_PREDICTORS if t in all_terms]),
        ("p2_core6", 2, [t for t in CORE_PREDICTORS if t in all_terms]),
    ]

    summary = {s[0]: {"windows": 0, "sig_3m": 0} for s in specs}
    target = "Market_Rate_3Month_diff"

    for spec_name, max_lag, terms in specs:
        filtered = analyzer.perform_data_diagnostics(data, terms)
        for _y0, _y1, mask in _window_masks(data["Date"]):
            sub = data.loc[mask].copy()
            if len(sub) < 48:
                continue
            df_proc, resp_lags, all_lags, _ = analyzer.prepare_merged_data(
                sub, filtered, resp_col, max_lag
            )
            if df_proc is None:
                continue
            reg = df_proc.dropna()
            if len(reg) < 36:
                continue
            y = reg[resp_col]
            X = sm.add_constant(reg[resp_lags + all_lags])
            if len(y) <= X.shape[1] + 5:
                continue
            try:
                ols = sm.OLS(y, X).fit()
            except Exception:
                continue
            pvals = []
            for k in range(1, max_lag + 1):
                col = f"{target}_lag{k}"
                if col in ols.pvalues.index:
                    pvals.append(float(ols.pvalues[col]))
            if not pvals:
                continue
            summary[spec_name]["windows"] += 1
            if min(pvals) < 0.05:
                summary[spec_name]["sig_3m"] += 1

    rows = []
    for name, d in summary.items():
        w = d["windows"]
        s = d["sig_3m"]
        rows.append(
            {
                "specification": name,
                "windows_tested": w,
                "sig_3m_count": s,
                "sig_3m_pct": round(100 * s / w, 1) if w else np.nan,
            }
        )
    return pd.DataFrame(rows)


def _tex_cell(v) -> str:
    if pd.isna(v):
        return "---"
    s = str(v)
    return (
        PREDICTOR_LABEL.get(s)
        or FX_MEASURE_LABEL.get(s)
        or SPEC_LABEL.get(s)
        or OUTCOME_LABEL.get(s)
        or s.replace("_", " ")
    )


def latex_table(
    df: pd.DataFrame,
    caption: str,
    label: str,
    col_format: str,
    col_labels: list[str] | None = None,
    *,
    p_cols: frozenset[str] | None = None,
    sig_note: bool = False,
) -> str:
    from table_fmt import SIG_NOTE, fmt_p_bold  # noqa: E402

    p_cols = p_cols or frozenset()
    cols = list(df.columns)
    headers = col_labels if col_labels else [_tex_cell(c) for c in cols]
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
                elif c in ("sig_3m_pct",):
                    cells.append(f"{v:.1f}")
                elif abs(v) >= 0.0001 or v == 0:
                    cells.append(f"{v:.4f}")
                else:
                    cells.append(f"{v:.2e}")
            else:
                cells.append(_tex_cell(v))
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
    s1 = b1_seasonality()
    s1.to_csv(OUT / "seasonality_comparison.csv", index=False)

    s2 = b2_parity_exchange()
    s2.to_csv(OUT / "parity_fx_comparison.csv", index=False)

    s5 = b5_interest_differential()
    s5.to_csv(OUT / "interest_differential_comparison.csv", index=False)

    s4 = b4_probit_logit()
    s4.to_csv(OUT / "probit_logit_blocks.csv", index=False)

    s3 = b3_rolling_lighter()
    s3.to_csv(OUT / "rolling_lighter_comparison.csv", index=False)

    # LaTeX tables
    s1_show = s1[s1["predictor"] != "_model_"].pivot(
        index="predictor", columns="specification", values="block_p_hac"
    ).round(4)
    s1_show = s1_show[["monthly_seasonality", "baseline_no_season"]]
    s1_show.to_csv(OUT / "seasonality_pivot.csv")
    s1_tex = s1_show.reset_index().rename(columns={"predictor": "Predictor"})
    s1_tex["Predictor"] = s1_tex["Predictor"].map(
        lambda x: PREDICTOR_LABEL.get(x, _tex_cell(x))
    )
    (OUT / "table_seasonality.tex").write_text(
        latex_table(
            s1_tex,
            "HAC block $p$-values: canonical MLR with monthly seasonal dummies vs.\\ no-seasonal robustness ($p=6$)",
            "tab:seasonality",
            "lrr",
            col_labels=["Predictor", "With season", "No season"],
            p_cols=frozenset({"baseline_no_season", "monthly_seasonality"}),
            sig_note=True,
        )
    )

    s2_tex = s2.copy()
    s2_tex["fx_measure"] = s2_tex["fx_measure"].map(
        lambda x: FX_MEASURE_LABEL.get(x, _tex_cell(x))
    )
    (OUT / "table_parity_fx.tex").write_text(
        latex_table(
            s2_tex,
            "HAC block $p$-values for exchange-rate measures ($p=6$, full predictor set)",
            "tab:parity_fx",
            "lr",
            col_labels=["FX measure", "Block $p$ (HAC)"],
            p_cols=frozenset({"block_p_hac"}),
            sig_note=True,
        )
    )

    s5_tex = s5.copy()
    s5_tex["fx_measure"] = s5_tex["fx_measure"].map(
        lambda x: FX_MEASURE_LABEL.get(x, _tex_cell(x))
    )
    (OUT / "table_interest_differential.tex").write_text(
        latex_table(
            s5_tex,
            "HAC block $p$-values: $\\Delta\\$/\\pounds{}$ vs.\\ London--NY 3m spread ($p=6$)",
            "tab:intdiff",
            "lr",
            col_labels=["External measure", "Block $p$ (HAC)"],
            p_cols=frozenset({"block_p_hac"}),
            sig_note=True,
        )
    )

    prob = s4[s4["predictor"] != "_error_"][["outcome", "predictor", "probit_block_p", "logit_block_p"]].copy()
    prob["outcome"] = prob["outcome"].map(lambda x: OUTCOME_LABEL.get(x, _tex_cell(x)))
    prob["predictor"] = prob["predictor"].map(lambda x: PREDICTOR_LABEL.get(x, _tex_cell(x)))
    (OUT / "table_probit.tex").write_text(
        latex_table(
            prob,
            "Probit and logit: joint significance of six lags ($\\mathbb{P}(\\Delta\\text{Bank Rate}>0)$)",
            "tab:probit",
            "llrr",
            col_labels=["Outcome", "Predictor", "Probit $p$", "Logit $p$"],
        )
    )

    inc = s4[(s4["predictor"] != "_error_") & (s4["outcome"] == "rate_increase")].copy()
    n_obs = int(inc["n"].iloc[0]) if len(inc) else 0
    n_inc = int(inc["n_success"].iloc[0]) if len(inc) else 0

    from table_fmt import SIG_NOTE, fmt_p_bold  # noqa: E402

    prob_main_lines = []
    for _, r in inc.iterrows():
        label = PREDICTOR_LABEL.get(r["predictor"], _tex_cell(r["predictor"]))
        prob_main_lines.append(
            f"{label} & {fmt_p_bold(r['probit_block_p'])} & {fmt_p_bold(r['logit_block_p'])} \\\\"
        )
    (OUT / "table_probit_main.tex").write_text(
        "\n".join(
            [
                r"% @singlecolumn",
                r"\begin{table}[H]",
                r"\centering",
                r"\small",
                r"\begin{threeparttable}",
                r"\caption{Probit and logit: joint significance of six lags for Bank Rate increases}",
                r"\label{tab:probit_main}",
                r"\begin{tabular}{lrr}",
                r"\toprule",
                r"Predictor & Probit $p$ & Logit $p$ \\",
                r"\midrule",
                *prob_main_lines,
                r"\bottomrule",
                r"\end{tabular}",
                r"\begin{tablenotes}[flushleft]",
                r"\footnotesize",
                rf"\item Outcome: $\mathbb{{P}}(\Delta\text{{Bank Rate}}>0)$; {n_obs} observations, {n_inc} increases. Full specification in Table~\ref{{tab:probit}}.",
                rf"\item[] {SIG_NOTE}",
                r"\end{tablenotes}",
                r"\end{threeparttable}",
                r"\end{table}",
            ]
        )
        + "\n"
    )

    s3_tex = s3.copy()
    s3_tex["specification"] = s3_tex["specification"].map(
        lambda x: SPEC_LABEL.get(x, _tex_cell(x))
    )
    (OUT / "table_rolling_lighter.tex").write_text(
        latex_table(
            s3_tex,
            "Rolling windows: \\% with uncorrected significance for $\\Delta$(3m rate)",
            "tab:rolling_lighter",
            "lrrr",
            col_labels=["Specification", "Windows", "Sig.\\ count", "\\% sig."],
        )
    )

    meta = {
        "seasonality": s1.to_dict(orient="records"),
        "parity_fx": s2.to_dict(orient="records"),
        "probit": s4.to_dict(orient="records"),
        "rolling": s3.to_dict(orient="records"),
    }
    (OUT / "phase_b_summary.json").write_text(json.dumps(meta, indent=2))

    print("B1 seasonality (3m block p HAC):")
    print(s1_show)
    print("\nB2 parity FX blocks:")
    print(s2)
    print("\nB4 probit/logit:")
    print(s4)
    print("\nB3 rolling:")
    print(s3)
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
