# Data

Monthly UK panel for the classical gold standard analysis (January 1870–December 1913).

## Analysis files (use these)

| File | Description |
|------|-------------|
| `financial_panics_1870_1913.csv` | Eleven series in levels (528 months) |
| `financial_panics_1870_1913_differenced.csv` | First differences used in Granger/MLR models |
| `panel_variable_sources.csv` | One row per column: source ID, units, aggregation |
| `nber_uk_series_mapping.csv` | Compact column → NBER/source ID map |
| `DATA_PROVENANCE.md` | Build notes and geographic coverage |

## Raw sources (`sources/`)

| Path | Role |
|------|------|
| `sources/nber_macrohistory/data.csv` | NBER Macrohistory long file |
| `sources/nber_macrohistory/documentation.csv` | Series metadata |
| `sources/USUKFXUKM.csv` | FRED sterling–dollar cable rate |
| `sources/boe_weekly_balance_sheet.xlsx` | BoE Banking Department reserves |
| `sources/millennium_uk_macro.xlsx` | Six-month bill rate (Millennium/Nishimura) |

Rebuild panels from sources (optional):

```bash
python run_replication.py --rebuild-data
```
