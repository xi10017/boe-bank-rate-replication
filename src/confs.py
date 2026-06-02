"""
Configuration Module for Granger Causality Analysis

Central configuration file containing all parameters for data paths, statistical
thresholds, visualization settings, and rolling window analysis options.

Author: Xi Chen
Date: September 2025
"""

# Data configuration (paths relative to src/ directory)
data_dir = "../data/"
result_dir = "../results/"

# Analysis configuration
max_terms = None  # Maximum number of search terms to use (None = use all)
response_var = "Bank_Rate_diff"  # Response variable column name (Bank Rate for Financial Panics analysis) - USING DIFFERENCED DATA
max_lags_to_test = 6  # Maximum number of lags to test (6 months lag for monthly data - with 10 variables and 517 observations, we have plenty of degrees of freedom)

# Data filtering thresholds
low_variance_threshold = 0.0  # Standard deviation threshold for filtering low variance columns (0.0 = only filter truly constant columns, includes all variables with any variation)
zero_ratio_threshold = 0.8  # Threshold for filtering columns with too many zeros

# Statistical significance thresholds
alpha_level = 0.05  # Significance level for hypothesis testing
bonferroni_alpha = 0.05  # Alpha level for Bonferroni correction
fdr_alpha = 0.05  # Alpha level for FDR correction

# Visualization settings
figure_dpi = 300
figure_bbox_inches = 'tight'

# Data file to analyze
file_name = "financial_panics_1870_1913_differenced.csv"  # Financial Panics analysis (1870-1913, monthly data) - USING DIFFERENCED DATA

# Output file naming
results_prefix = "granger_significant_terms_data"
visualization_prefix = "granger_pvalues_data"
summary_prefix = "summary_data"
time_series_prefix = "time_series_plots"
granger_causality_prefix = "granger_causality_results"  # Per-state results folder
comprehensive_analysis_prefix = "comprehensive_analysis"

# Rolling window analysis configuration - Financial Panics (1870-1913, monthly data)
rolling_window_years = 7  # Length of each rolling window in years (7-year windows = 84 months for monthly data - increased for differenced data to ensure sufficient degrees of freedom)
rolling_window_step_years = 1  # Step size between windows in years (1-year steps = 12 months for smooth visualization)
rolling_window_start_year = 1870  # Start year for rolling windows (financial panics data begins)
rolling_window_start_month = 1  # Start month for rolling windows (January)
rolling_window_end_year = 1913  # End year for rolling windows (financial panics data ends)
rolling_window_end_month = 12  # End month for rolling windows (December)
rolling_window_min_data_points = 36  # Minimum data points required per window (3 years = 36 months for monthly data)
rolling_window_max_lags = 3  # Maximum lags for rolling window analysis (reduced from 6 due to smaller sample sizes per window)
rolling_window_folder_name = "rolling_window_analysis"  # Main folder name for rolling window results

# Multiple data files to analyze (for Financial Panics analysis)
data_files_to_analyze = [
    "financial_panics_1870_1913_differenced.csv",
]