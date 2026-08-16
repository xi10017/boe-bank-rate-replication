"""
Configuration for the EEH replication package.

All values are read from config/replication.yaml at import time.
"""

from __future__ import annotations

from package_config import data_dir as _data_dir_path
from package_config import load_config
from package_config import results_dir as _results_dir_path

_cfg = load_config()
_panel = _cfg["panel"]
_analysis = _cfg["analysis"]
_gold = _cfg["gold_points"]
_rw = _cfg["rolling_window"]
_oos = _cfg["oos"]
_prefix = _cfg["output_prefixes"]

data_dir = str(_data_dir_path()) + "/"
result_dir = str(_results_dir_path()) + "/"

file_name = _panel["differenced_file"]
levels_file = _panel["levels_file"]

response_var = _analysis["response_var"]
max_lags_to_test = int(_analysis["max_lags_to_test"])
hac_lags = int(_analysis["hac_lags"])
canonical_lag = int(_analysis["canonical_lag"])
monthly_seasonals = bool(_analysis["monthly_seasonals"])

low_variance_threshold = float(_analysis["low_variance_threshold"])
zero_ratio_threshold = float(_analysis["zero_ratio_threshold"])
alpha_level = float(_analysis["alpha_level"])
bonferroni_alpha = float(_analysis["bonferroni_alpha"])
fdr_alpha = float(_analysis["fdr_alpha"])
figure_dpi = int(_analysis["figure_dpi"])
figure_bbox_inches = str(_analysis["figure_bbox_inches"])

mint_parity_usd_per_gbp = float(_gold["mint_parity_usd_per_gbp"])
gold_point_pct = float(_gold["band_pct"])

max_terms = None

results_prefix = _prefix["results"]
visualization_prefix = _prefix["visualization"]
summary_prefix = _prefix["summary"]
time_series_prefix = _prefix["time_series"]
granger_causality_prefix = _prefix["granger_causality"]
comprehensive_analysis_prefix = _prefix["comprehensive_analysis"]

rolling_window_years = int(_rw["years"])
rolling_window_step_years = int(_rw["step_years"])
rolling_window_start_year = int(_rw["start_year"])
rolling_window_start_month = int(_rw["start_month"])
rolling_window_end_year = int(_rw["end_year"])
rolling_window_end_month = int(_rw["end_month"])
rolling_window_min_data_points = int(_rw["min_data_points"])
rolling_window_max_lags = int(_rw["max_lags"])
rolling_window_folder_name = _rw["folder_name"]

oos_lag_depths = tuple(int(x) for x in _oos["lag_depths"])
oos_min_train_months = int(_oos["min_train_months"])
oos_trim_frac = float(_oos["trim_frac"])
oos_max_breaks = int(_oos["max_breaks"])

data_files_to_analyze = [file_name]
