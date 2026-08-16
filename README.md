# Bank of England policy reaction function — replication package

This repository is the public code-and-data release for the **frozen Chapter 8
empirical baseline** of the project. The later Chapter 9–12 folders in the
working thesis repository are manuscript and submission forks; they do not
change the empirical package released here.

The repository preserves the relevant code/data development history rather
than presenting only a one-commit snapshot. See [`HISTORY.md`](HISTORY.md) for
the source-to-release commit mapping.

Replication materials for *Systematic Discretion: A Quantitative Analysis of the Bank of England's Policy Reaction Function (1870–1913)*.

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_replication.py
```

Optional: rebuild analysis panels from raw sources first:

```bash
python run_replication.py --rebuild-data
```

Outputs land in `outputs/`; figures in `figures/`.

The package is intentionally limited to replication resources: source data,
derived analysis panels, Python code, configuration, and provenance notes. It
does not include private working files, reviewer notes, manuscript drafts, or
pre-built results dumps. The submission manuscript and its publisher-specific
archives are maintained separately.

## Package layout (data deposit)

```
boe_bank_rate_replication/
  README.md
  requirements.txt
  run_replication.py          # start here
  config/
    replication.yaml          # sample dates, lags, paths
  data/
    README.md
    financial_panics_1870_1913.csv
    financial_panics_1870_1913_differenced.csv
    panel_variable_sources.csv
    sources/                  # NBER, FRED, BoE, Millennium inputs
  code/
    README.md                 # module map and pipeline order
    run_all.py
    verify_panel.py
    preprocessing/
    analysis/                 # confirmatory MLR, VAR/VECM, diagnostics
    extensions/               # bill-rate robustness, effect sizes
    granger_causality_pipeline_refactored.py
    rolling_window_analysis.py
    create_composite_heatmap_all_pvalues.py
    regenerate_heatmaps_pdf.py
    time_series_analysis.py
  outputs/                    # tables and diagnostics
    diagnostics/
    multivariate/
    robustness/
    extensions/
    exploratory/
    figures/
  figures/                    # key PDFs/PNGs for the paper
```

See `REPRODUCIBILITY.md` for the table- and figure-to-script map.

## Data

528 monthly observations, January 1870–December 1913. See `data/README.md` and `data/DATA_PROVENANCE.md`.

## Citation

Xi Chen (2026). *Systematic Discretion: A Quantitative Analysis of the Bank of England's Policy Reaction Function (1870–1913)*. Replication deposit, Explorations in Economic History.

## License

Suggest CC-BY 4.0 for the deposit (code + derived panels). Third-party raw sources retain their original terms (NBER Macrohistory, FRED, BoE Millennium data).
