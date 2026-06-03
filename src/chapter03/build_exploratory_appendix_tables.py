#!/usr/bin/env python3
"""Build appendix LaTeX tables for exploratory Granger lag detail and rolling-window frequencies."""

from __future__ import annotations

import csv
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
GRANGER = REPO / "results/granger_causality_results/Bank_Rate_diff"
OUT = REPO / "results/chapter03_diagnostics"

PRED_LABEL = {
    "Market_Rate_3Month_diff": "3-month market rate",
    "Market_Rate_6Month_diff": "6-month market rate",
    "Exchange_Rate_USD_diff": "USD/GBP exchange rate",
    "Bank_Reserves_diff": "Bank reserves",
    "Imports_diff": "Imports",
    "Exports_diff": "Exports",
    "Wholesale_Price_Index_diff": "Wholesale price index",
    "Call_Money_Rate_diff": "Call money rate",
    "Stock_Price_Index_diff": "Stock price index",
    "Industrial_Production_diff": "Industrial production",
}


def fmt_p(p: float) -> str:
    if p < 0.0001:
        return r"\textless{}0.0001"
    return f"{p:.4f}"


def read_significant_lags() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for maxlag in range(1, 7):
        path = GRANGER / f"granger_significant_terms_data_Bank_Rate_diff_lag{maxlag}.csv"
        if not path.exists():
            continue
        with path.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                term = r["Term"]
                rows.append(
                    {
                        "maxlag": str(maxlag),
                        "predictor": PRED_LABEL.get(term, term),
                        "lag": r["Lag"],
                        "p": fmt_p(float(r["P_Value"])),
                        "sig": r["Significance"],
                    }
                )
    rows.sort(key=lambda x: (x["predictor"], int(x["maxlag"]), int(x["lag"])))
    return rows


def count_rolling(matrix_name: str, threshold: float = 0.05) -> dict[str, int]:
    path = GRANGER / "rolling_window_analysis/matrices" / matrix_name
    counts: dict[str, int] = {k: 0 for k in PRED_LABEL}
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            window = row.get("") or ""
            if not window or "to" not in window:
                continue
            for col, val in row.items():
                if col == "" or col not in counts or not val:
                    continue
                try:
                    p = float(val)
                except ValueError:
                    continue
                if p < threshold:
                    counts[col] += 1
    return counts


def write_exploratory_lag_table(rows: list[dict[str, str]]) -> None:
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Exploratory full-sample Granger screen: significant predictor--lag pairs by maximum lag depth ($L$)}",
        r"\label{tab:exploratory_lag_detail}",
        r"\begin{tabular}{clclr}",
        r"\toprule",
        r"Max lag $L$ & Predictor & Lag & $p$-value & Level \\",
        r"\midrule",
    ]
    for r in rows:
        lines.append(
            f"{r['maxlag']} & {r['predictor']} & {r['lag']} & {r['p']} & {r['sig']} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\multicolumn{5}{l}{\footnotesize Each row is a term--lag pair significant at the stated level in the MLR with all ten predictors and lags $1,\ldots,L$.} \\",
        r"\multicolumn{5}{l}{\footnotesize Bonferroni and FDR corrections are applied to the predictor-level screening summaries at each lag depth.} \\",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    (OUT / "table_exploratory_lag_detail.tex").write_text("\n".join(lines), encoding="utf-8")


def write_comprehensive_counts() -> None:
    path = GRANGER / "comprehensive_analysis/comprehensive_analysis_summary.csv"
    by_term: dict[str, dict[str, int]] = {}
    with path.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = r["Term"]
            if key not in PRED_LABEL and f"{key}_diff" in PRED_LABEL:
                key = f"{key}_diff"
            label = PRED_LABEL.get(key, key)
            by_term.setdefault(label, {"Bonferroni": 0, "FDR": 0, "Uncorrected": 0})
            by_term[label][r["Category"]] = int(r["Count"])

    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\small",
        r"\caption{Exploratory screen: count of significant term--lag instances by correction (across max lags $L=1,\ldots,6$)}",
        r"\label{tab:exploratory_comprehensive}",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Predictor & Bonferroni & FDR & Uncorrected \\",
        r"\midrule",
    ]
    order = [
        "3-month market rate",
        "6-month market rate",
        "USD/GBP exchange rate",
        "Bank reserves",
        "Imports",
        "Wholesale price index",
    ]
    for label in order:
        c = by_term.get(label, {})
        lines.append(
            f"{label} & {c.get('Bonferroni', 0)} & {c.get('FDR', 0)} & {c.get('Uncorrected', 0)} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\multicolumn{4}{l}{\footnotesize Counts sum term--lag hits across maximum-lag specifications $L=1,\ldots,6$.} \\",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    (OUT / "table_exploratory_comprehensive.tex").write_text("\n".join(lines), encoding="utf-8")


def write_rolling_freq() -> None:
    raw = count_rolling("pvalue_matrix_raw.csv")
    fdr = count_rolling("pvalue_matrix_fdr.csv")
    bonf = count_rolling("pvalue_matrix_bonferroni.csv")
    n_win = 37

    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\small",
        r"\caption{Rolling-window Granger screen: share of 37 seven-year windows with significant predictor-level screening summaries ($L=3$, ten predictors)}",
        r"\label{tab:rolling_window_freq}",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Predictor & Uncorrected & FDR & Bonferroni \\",
        r"\midrule",
    ]
    order_keys = list(PRED_LABEL.keys())
    for key in order_keys:
        label = PRED_LABEL[key]
        lines.append(
            f"{label} & {raw[key]}/{n_win} & {fdr[key]}/{n_win} & {bonf[key]}/{n_win} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\multicolumn{4}{l}{\footnotesize Window length 84 months, step 1 year, 1870--1913. Heatmaps: Figures~\ref{fig:rolling_raw}--\ref{fig:rolling_bonf}.} \\",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    (OUT / "table_rolling_window_freq.tex").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = read_significant_lags()
    write_exploratory_lag_table(rows)
    write_comprehensive_counts()
    write_rolling_freq()
    print(f"Wrote appendix tables to {OUT} ({len(rows)} lag-detail rows)")


if __name__ == "__main__":
    main()
