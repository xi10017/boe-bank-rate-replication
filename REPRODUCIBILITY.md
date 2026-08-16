# Paper ↔ replication mapping

Run `python run_replication.py` from the package root.

Reproduces all tables (`.tex` and `.csv` under `outputs/`) and all paper figures (synced to `figures/` by the final pipeline step).

## Main-text tables

| Paper table | Generator | Output path |
|-------------|-----------|-------------|
| All blocks HAC | `analysis/canonical_granger_hac.py` | `outputs/diagnostics/table_all_blocks_hac.tex` |
| Lag sensitivity | `analysis/lag_sensitivity.py` | `outputs/diagnostics/table_lag_sensitivity.tex` |
| Bill-rate robustness | `extensions/paper_extensions.py` | `outputs/extensions/table_bill_rate_robustness.tex` |
| Effect sizes | `extensions/paper_extensions.py` | `outputs/extensions/table_effect_sizes.tex` |
| Granger VAR | `analysis/var_cointegration_analysis.py` | `outputs/multivariate/table_granger_var.tex` |
| Johansen vectors | `extensions/paper_extensions.py` | `outputs/extensions/table_johansen_vectors.tex` |
| VECM Granger | `analysis/phase_c_vecm_ty.py` | `outputs/multivariate/table_vecm_granger.tex` |
| Toda–Yamamoto | `analysis/phase_c_vecm_ty.py` | `outputs/multivariate/table_ty_granger.tex` |
| MLR vs VAR | `analysis/phase_c_vecm_ty.py` | `outputs/multivariate/table_mlr_vs_var.tex` |
| VAR feedback | `extensions/paper_extensions.py` | `outputs/extensions/table_granger_var_feedback.tex` |
| Seasonality | `analysis/phase_b_robustness.py` | `outputs/robustness/table_seasonality.tex` |
| Parity / FX | `analysis/phase_b_robustness.py` | `outputs/robustness/table_parity_fx.tex` |
| Probit main | `analysis/phase_b_robustness.py` → copied by extensions | `outputs/robustness/table_probit_main.tex` |
| OOS by lag | `analysis/phase_d_breaks_oos.py` | `outputs/robustness/table_oos_by_lag.tex` |
| Rolling window freq | `analysis/build_exploratory_appendix_tables.py` | `outputs/diagnostics/table_rolling_window_freq.tex` |

## Appendix tables

| Paper table | Generator |
|-------------|-----------|
| Exploratory lag detail / comprehensive | `analysis/build_exploratory_appendix_tables.py` |
| Canonical HAC, lag IC, Ljung–Box, VIF | `analysis/canonical_granger_hac.py`, `phase_a_diagnostics.py` |
| ADF, Johansen, VAR lag selection | `analysis/var_cointegration_analysis.py` |
| Reserve cover, interest differential, probit full, rolling lighter, breaks, Chow, OOS AUC/forecast | `extensions/paper_extensions.py`, `phase_b_robustness.py`, `phase_d_breaks_oos.py` |

## Figures

| Paper figure | Generator | Synced from |
|--------------|-----------|-------------|
| Composite heatmap | `create_composite_heatmap_all_pvalues.py` | `outputs/granger_causality_results/.../composite_pvalues_heatmap.pdf` |
| Rolling heatmaps (3) | `regenerate_heatmaps_pdf.py` | `.../rolling_window_analysis/matrices/` |
| Time-series plots (7) | `time_series_analysis.py` | `.../time_series_plots/` |
| VAR IRF | `analysis/var_cointegration_analysis.py` | `outputs/multivariate/irf_*.png` |

Final step: `code/sync_paper_figures.py` → `figures/`.

## Manuscript-only tables

| Item | Source |
|------|--------|
| Summary counts table (`tab:summary`) | Compiled in the published paper from pipeline outputs |
| Data sources table (`tab:nber_mapping`) | `data/panel_variable_sources.csv` |
