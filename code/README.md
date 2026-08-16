# Replication code

All parameters live in `config/replication.yaml` (loaded via `package_config.py` / `confs.py`).

## Entry point

From the **package root** (parent of this folder):

```bash
python run_replication.py
```

Or directly:

```bash
python code/run_all.py
```

## Layout

```
code/
  run_all.py                 # pipeline orchestrator
  verify_panel.py            # panel integrity checks
  package_config.py          # reads config/replication.yaml
  confs.py                   # analysis constants from config
  preprocessing/             # optional panel rebuild from sources
  analysis/                  # confirmatory MLR, VAR/VECM, diagnostics
  extensions/                # bill-rate robustness, effect sizes
  granger_causality_pipeline_refactored.py   # exploratory full-sample
  rolling_window_analysis.py                 # 37 rolling subsamples
  create_composite_heatmap_all_pvalues.py    # Figure: composite heatmap
  regenerate_heatmaps_pdf.py                 # rolling-window heatmaps
  time_series_analysis.py                    # dual-axis time-series plots
```

## Pipeline order

| Step | Script | Output folder |
|------|--------|---------------|
| 1 | `verify_panel.py` | — |
| 2 | `analysis/canonical_granger_hac.py` | `outputs/diagnostics/` |
| 3 | `analysis/phase_a_diagnostics.py` | `outputs/diagnostics/` |
| 4 | `analysis/lag_sensitivity.py` | `outputs/diagnostics/` |
| 5 | `analysis/var_cointegration_analysis.py` | `outputs/multivariate/` |
| 6 | `analysis/phase_c_vecm_ty.py` | `outputs/multivariate/` |
| 7 | `analysis/phase_b_robustness.py` | `outputs/robustness/` |
| 8 | `analysis/phase_d_breaks_oos.py` | `outputs/robustness/` |
| 9 | `extensions/paper_extensions.py` | `outputs/extensions/` |
| 10 | `granger_causality_pipeline_refactored.py` | `outputs/exploratory/` |
| 11 | `rolling_window_analysis.py` | `outputs/exploratory/` |
| 12 | `analysis/build_exploratory_appendix_tables.py` | `outputs/diagnostics/` |
| 13–15 | figure scripts | `outputs/figures/`, `figures/` |

Requires Python 3.10+.
