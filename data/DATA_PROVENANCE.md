# Data provenance: UK monthly panel (1870–1913)

## Canonical provenance table

**`data/panel_variable_sources.csv`** — one row per panel column: source database, file path, **geographic coverage**, native frequency, aggregation rule, units, and citation. Regenerated on every panel build.

**`data/nber_uk_series_mapping.csv`** — compact audit table (column → source ID).

## Build and verify

From the replication package root:

```bash
python run_replication.py --rebuild-data
```

This runs `code/preprocessing/build_uk_panel_from_nber.py` and `code/preprocessing/verify_uk_panel.py`.

## Series map (current column names)

| Column | Source ID | Description |
|--------|-----------|-------------|
| Bank_Rate | m13013 | BoE official Bank Rate (% p.a.) |
| Market_Rate_3Month | m13016 | London open-market 3m discount (% p.a.) |
| Market_Rate_6Month | MILLENNIUM_M9_COL8 | Prime 6-month bank bill rate (Nishimura 1971) |
| Gilt_Price_Index | m11019 | Fixed-interest (gilt) security prices |
| Exchange_Rate_USD | USUKFXUKM | US/UK $ per £ (FRED) |
| Imports | m07029 | Total imports (£ millions) |
| Exports | m07024 | Total exports (£ millions) |
| Wheat_Price | m04002 | Wheat prices (shillings per quarter) |
| Industrial_Share_Price_Index | m11012a | Industrial ordinary share prices |
| Gold_Flow | m14108 | Net gold bullion/specie trade (£ thousands) |
| BoE_Reserve_Notes_Coin | BoE_WEEKLY_BD_COL5 | Banking Dept. reserve stock (£m) |

## Great Britain vs United Kingdom

**Short answer: no issue for this study, provided the sample is described as in the paper.**

| Label in sources | Typical meaning in 1870–1913 data | Our series |
|------------------|-----------------------------------|------------|
| **Great Britain** (NBER `AREA COVERED`) | England, Wales, Scotland; many City/finance and trade series | Most NBER macro series (rates, trade, prices, gilts, shares) |
| **United Kingdom** | GB **plus Ireland** (until 1922); official UK trade accounts | Gold flow (m14108), FRED $/£, BoE balance sheet |

**Why this is acceptable**

- The paper studies **Bank of England policy** and the **London money market** — inherently a UK/sterling-centre question.
- NBER “Great Britain” trade and price series are the standard long-run UK macro history convention; they are not mixed with, say, French or US series.
- Gold flow is explicitly **UK** trade accounts; that is **consistent** with sterling external adjustment, not a geographic clash with GB-labelled imports.

**Sample description (as in the paper)**

> Sample described as the **United Kingdom under the classical gold standard (1870–1913)**. Most NBER Macrohistory series are labelled *Great Britain*; official gold-trade flows and BoE balance-sheet data are *United Kingdom*. For this period Ireland was part of the UK; historical *Great Britain* trade statistics may not align perfectly with modern UK national accounts but are standard in the literature (NBER Macrohistory; Capie & Webber).

**Not a problem unless** one claims strict modern ONS geographic consistency across every series — we do not.

## Retired column names

| Old name | New name |
|----------|----------|
| Call_Money_Rate / BoE_Other_Deposits | *(dropped from panel)* |
| Stock_Price_Index | Gilt_Price_Index |
| Wholesale_Price_Index | Wheat_Price |
| Industrial_Production | Industrial_Share_Price_Index |
| Bank_Reserves | Gold_Flow (split; reserve stock = BoE_Reserve_Notes_Coin) |
