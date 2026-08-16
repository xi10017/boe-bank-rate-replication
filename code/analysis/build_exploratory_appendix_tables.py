#!/usr/bin/env python3
"""Build appendix LaTeX tables for exploratory Granger lag detail and rolling-window frequencies."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]  # package root
GRANGER = REPO / "outputs" / "granger_causality_results" / "Bank_Rate_diff"
OUT = REPO / "outputs" / "diagnostics"
COMP_DIR = GRANGER / "comprehensive_analysis"

PRED_LABEL = {
    "Market_Rate_3Month_diff": "3-month market rate",
    "Market_Rate_6Month_diff": "6-month market rate",
    "Exchange_Rate_USD_diff": "USD/GBP exchange rate",
    "Gold_Flow_diff": "Gold flow",
    "BoE_Reserve_Notes_Coin_diff": "BoE reserve stock",
    "Imports_diff": "Imports",
    "Exports_diff": "Exports",
    "Wheat_Price_diff": "Wheat price",
    "Gilt_Price_Index_diff": "Gilt price index",
    "Industrial_Share_Price_Index_diff": "Industrial share prices",
}

COMPREHENSIVE_ORDER = list(PRED_LABEL.keys())

# Shorter row labels for single-column rolling-frequency table
ROLL_LABEL = {
    "Market_Rate_3Month_diff": "3m market rate",
    "Market_Rate_6Month_diff": "6m market rate",
    "Exchange_Rate_USD_diff": "USD/GBP",
    "Gold_Flow_diff": "Gold flow",
    "BoE_Reserve_Notes_Coin_diff": "BoE reserves",
    "Imports_diff": "Imports",
    "Exports_diff": "Exports",
    "Wheat_Price_diff": "Wheat price",
    "Gilt_Price_Index_diff": "Gilt prices",
    "Industrial_Share_Price_Index_diff": "Industrial shares",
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


def count_exploratory_from_lag_files() -> dict[str, dict[str, int]]:
    """Term--lag instance counts across L=1..6 from granger_significant_terms lag CSVs."""
    counts: dict[str, dict[str, int]] = {
        term: {"Bonferroni": 0, "FDR": 0, "Uncorrected": 0} for term in PRED_LABEL
    }
    for maxlag in range(1, 7):
        path = GRANGER / f"granger_significant_terms_data_Bank_Rate_diff_lag{maxlag}.csv"
        if not path.exists():
            continue
        with path.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                term = r["Term"]
                if term not in counts:
                    continue
                cat = r["Significance"]
                if cat in counts[term]:
                    counts[term][cat] += 1
    return counts


def write_comprehensive_summary_csv(counts: dict[str, dict[str, int]]) -> None:
    COMP_DIR.mkdir(parents=True, exist_ok=True)
    out = COMP_DIR / "comprehensive_analysis_summary.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            ["Term", "Category", "Count", "Mean_Pvalue", "Median_Pvalue", "Min_Pvalue", "Max_Pvalue"]
        )
        for term in COMPREHENSIVE_ORDER:
            for cat in ("Bonferroni", "FDR", "Uncorrected"):
                n = counts[term][cat]
                if n:
                    w.writerow([term, cat, n, "", "", "", ""])


def write_comprehensive_counts(counts: dict[str, dict[str, int]]) -> None:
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
    for term in COMPREHENSIVE_ORDER:
        c = counts[term]
        lines.append(
            f"{PRED_LABEL[term]} & {c['Bonferroni']} & {c['FDR']} & {c['Uncorrected']} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\multicolumn{4}{l}{\footnotesize Counts sum term--lag hits across maximum-lag specifications $L=1,\ldots,6$.} \\",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    (OUT / "table_exploratory_comprehensive.tex").write_text("\n".join(lines), encoding="utf-8")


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


def _rolling_window_count() -> int:
    path = GRANGER / "rolling_window_analysis/matrices/pvalue_matrix_raw.csv"
    n = 0
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            window = row.get("") or ""
            if window and "to" in window:
                n += 1
    return n


def write_rolling_freq() -> None:
    raw = count_rolling("pvalue_matrix_raw.csv")
    fdr = count_rolling("pvalue_matrix_fdr.csv")
    bonf = count_rolling("pvalue_matrix_bonferroni.csv")
    n_win = _rolling_window_count() or 37

    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\footnotesize",
        r"\begin{threeparttable}",
        rf"\caption{{Rolling-window screen: share of {n_win} seven-year windows with significant predictor ($L=3$)}}",
        r"\label{tab:rolling_window_freq}",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{@{}lrrr@{}}",
        r"\toprule",
        r"Predictor & Uncorr. & FDR & Bonf. \\",
        r"\midrule",
    ]
    for key in COMPREHENSIVE_ORDER:
        label = ROLL_LABEL[key]
        lines.append(
            f"{label} & {raw[key]}/{n_win} & {fdr[key]}/{n_win} & {bonf[key]}/{n_win} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{tablenotes}[flushleft]",
        r"\footnotesize",
        rf"\item[] {n_win} windows of 84 months, stepped one year (Jan 1870--Dec 1913; ten predictors). Heatmaps: Figures~\ref{{fig:rolling_raw}}--\ref{{fig:rolling_bonf}}.",
        r"\end{tablenotes}",
        r"\end{threeparttable}",
        r"\end{table}",
        "",
    ]
    (OUT / "table_rolling_window_freq.tex").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = read_significant_lags()
    counts = count_exploratory_from_lag_files()
    write_exploratory_lag_table(rows)
    write_comprehensive_summary_csv(counts)
    write_comprehensive_counts(counts)
    write_rolling_freq()
    print(f"Wrote appendix tables to {OUT} ({len(rows)} lag-detail rows)")


if __name__ == "__main__":
    main()
