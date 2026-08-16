"""Shared canonical Granger MLR fitting for confirmatory diagnostics."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import statsmodels.api as sm

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src"
sys.path.insert(0, str(SRC))

from granger_causality_pipeline_refactored import AnalysisConfig, GrangerCausalityAnalyzer  # noqa: E402


def monthly_dummies(reg: pd.DataFrame) -> pd.DataFrame:
    """Eleven month indicators (February--December); January omitted."""
    date_col = "Date" if "Date" in reg.columns else "date"
    months = pd.to_datetime(reg[date_col]).dt.month
    return pd.get_dummies(months, prefix="m", drop_first=True).astype(float)


def load_prepared(max_lag: int):
    config = AnalysisConfig.from_confs()
    config.data_dir = str(REPO / "data") + "/"
    config.result_dir = str(REPO / "outputs") + "/"
    analyzer = GrangerCausalityAnalyzer(config)

    data, search_terms, response_column = analyzer.load_and_prepare_data()
    filtered = analyzer.perform_data_diagnostics(data, search_terms)
    df_proc, response_lags, all_lags, predictors = analyzer.prepare_merged_data(
        data, filtered, response_column, max_lag
    )
    reg = df_proc.dropna()
    return reg, response_column, response_lags, all_lags, predictors


def fit_mlr(max_lag: int, hac_lags: int | None = 6, *, monthly_seasonals: bool = True):
    reg, response_column, response_lags, all_lags, predictors = load_prepared(max_lag)
    y = reg[response_column]
    x_cols = reg[response_lags + all_lags].astype(float)
    if monthly_seasonals:
        x_cols = pd.concat([x_cols, monthly_dummies(reg)], axis=1)
    X = sm.add_constant(x_cols, has_constant="add")
    ols = sm.OLS(y, X).fit()
    hac = None
    if hac_lags is not None:
        hac = ols.get_robustcov_results(cov_type="HAC", maxlags=hac_lags)
    return reg, response_column, response_lags, all_lags, predictors, ols, hac
