#!/usr/bin/env python3
"""
Build a UK-correct monthly panel from the NBER Macrohistory long CSV (Kaggle / Sohier Dane).

Reads: data/archive (2)/data.csv  (or data/nber_macrohistory_long.csv)
Writes: data/financial_panics_1870_1913.csv
        data/financial_panics_1870_1913_differenced.csv
        data/nber_uk_series_mapping.csv
        data/panel_variable_sources.csv

Run from repo root:
  ./venv/bin/python preprocessing/code/build_uk_panel_from_nber.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
DATA_DIR = REPO / "data"

# Primary long-file locations (first match wins)
LONG_CSV_CANDIDATES = [
    DATA_DIR / "archive (2)" / "data.csv",
    DATA_DIR / "nber_macrohistory_long.csv",
    REPO / "other" / "new.csv",
]

# Verified against documentation.csv (Kaggle NBER Macrohistory Database)
NBER_SERIES_MAP: dict[str, tuple[str, str]] = {
    "Bank_Rate": (
        "m13013",
        "GB: Bank of England minimum discount rate (official Bank Rate), % p.a.",
    ),
    "Market_Rate_3Month": (
        "m13016",
        "GB: London open market rate of discount, % p.a.",
    ),
    "Gilt_Price_Index": (
        "m11019",
        "GB: London index of prices of fixed-interest (gilt) securities.",
    ),
    "Imports": (
        "m07029",
        "GB: Total imports, value (£ millions).",
    ),
    "Exports": (
        "m07024",
        "GB: Total exports of produce and manufactures (£ millions).",
    ),
    "Wheat_Price": (
        "m04002",
        "GB: Wheat prices, shillings per quarter (commodity-pressure proxy).",
    ),
    "Industrial_Share_Price_Index": (
        "m11012a",
        "GB: Index of industrial ordinary share prices (activity proxy; not factory IP).",
    ),
    "Gold_Flow": (
        "m14108",
        "GB: Net gold bullion and specie trade from UK trade accounts (£ thousands).",
    ),
}

START = "1870-01-01"
END = "1913-12-31"
FRED_FX_CSV = DATA_DIR / "USUKFXUKM.csv"
FRED_FX_ID = "USUKFXUKM"
BOE_WEEKLY_XLSX = REPO / "other" / "Weekly data on the BoEs balance sheet 1844 to 2006.xlsx"
BOE_RESERVE_COL = "BoE_Reserve_Notes_Coin"
BOE_RESERVE_SOURCE_ID = "BoE_WEEKLY_BD_COL5"
MILLENNIUM_XLSX = REPO / "other" / "a-millennium-of-macroeconomic-data-for-the-uk.xlsx"
MILLENNIUM_M9_SHEET = "M9. Mthly short-term rates"
MILLENNIUM_6M_COL = 8  # Prime Bank Bill Rate for 6 month bills 1858-1914 (Nishimura 1971)
MILLENNIUM_6M_SOURCE_ID = "MILLENNIUM_M9_COL8"


def resolve_long_csv() -> Path:
    for path in LONG_CSV_CANDIDATES:
        if path.is_file():
            return path
    raise FileNotFoundError(
        "NBER long CSV not found. Expected one of:\n"
        + "\n".join(f"  - {p}" for p in LONG_CSV_CANDIDATES)
    )


def load_documentation() -> pd.DataFrame:
    doc_path = DATA_DIR / "archive (2)" / "documentation.csv"
    if doc_path.is_file():
        return pd.read_csv(doc_path)
    return pd.DataFrame()


def load_boe_reserve_notes_coin() -> pd.DataFrame:
    """Banking Department 'Reserve of notes and coin' (£m); last weekly obs per month."""
    if not BOE_WEEKLY_XLSX.is_file():
        raise FileNotFoundError(f"BoE weekly balance sheet not found: {BOE_WEEKLY_XLSX}")
    from openpyxl import load_workbook

    wb = load_workbook(BOE_WEEKLY_XLSX, read_only=True, data_only=True)
    ws = wb["2. Banking Department"]
    rows: list[dict] = []
    for row in ws.iter_rows(min_row=8, values_only=True):
        if not row[0]:
            continue
        dt = pd.to_datetime(row[0], dayfirst=True, errors="coerce")
        if pd.isna(dt) or dt < pd.Timestamp(START) or dt > pd.Timestamp(END):
            continue
        val = row[5]
        if val is None or (isinstance(val, float) and pd.isna(val)):
            continue
        rows.append({"Date": dt, BOE_RESERVE_COL: float(val)})
    wb.close()
    if not rows:
        raise ValueError("No BoE reserve-of-notes-and-coin observations in sample window")
    weekly = pd.DataFrame(rows).sort_values("Date")
    weekly["ym"] = weekly["Date"].dt.to_period("M")
    monthly = (
        weekly.groupby("ym", as_index=False)
        .agg({BOE_RESERVE_COL: "last", "Date": "last"})
        .rename(columns={"Date": "week_ending"})
    )
    monthly["Date"] = monthly["ym"].dt.to_timestamp()
    return monthly[["Date", BOE_RESERVE_COL]]


def load_millennium_6month_rate() -> pd.DataFrame:
    """Prime 6-month bank bill rate (% p.a.), monthly average; Nishimura (1971) via Millennium M9."""
    if not MILLENNIUM_XLSX.is_file():
        raise FileNotFoundError(f"Millennium workbook not found: {MILLENNIUM_XLSX}")
    raw = pd.read_excel(MILLENNIUM_XLSX, sheet_name=MILLENNIUM_M9_SHEET, header=None)
    body = raw.iloc[7:].copy()
    body["year"] = pd.to_numeric(body.iloc[:, 0], errors="coerce")
    body = body[body["year"].between(1870, 1913)].copy()
    month_map = {m: i + 1 for i, m in enumerate(
        ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    )}
    body["month"] = body.iloc[:, 1].astype(str).str.strip().map(month_map)
    body = body.dropna(subset=["year", "month"])
    body["Date"] = pd.to_datetime(
        dict(year=body["year"].astype(int), month=body["month"].astype(int), day=1)
    )
    body["Market_Rate_6Month"] = pd.to_numeric(body.iloc[:, MILLENNIUM_6M_COL], errors="coerce")
    out = body[["Date", "Market_Rate_6Month"]].dropna().sort_values("Date")
    if out.empty:
        raise ValueError("No Millennium M9 6-month bill rates in 1870–1913 window")
    med = float(out["Market_Rate_6Month"].median())
    if med < 0.5 or med > 8.0:
        raise ValueError(f"Market_Rate_6Month median={med:.2f}% looks wrong; expected ~1–5.")
    return out


def load_fred_fx() -> pd.DataFrame:
    if not FRED_FX_CSV.is_file():
        raise FileNotFoundError(f"FRED FX file not found: {FRED_FX_CSV}")
    fx = pd.read_csv(FRED_FX_CSV, parse_dates=["observation_date"])
    fx = fx.rename(columns={"observation_date": "Date", "USUKFXUKM": "Exchange_Rate_USD"})
    fx = fx[(fx["Date"] >= START) & (fx["Date"] <= END)].sort_values("Date")
    return fx[["Date", "Exchange_Rate_USD"]]


def build_levels(long_csv: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.read_csv(long_csv, parse_dates=["Date"])
    period = raw[(raw["Date"] >= START) & (raw["Date"] <= END)].copy()

    dates = pd.DataFrame({"Date": sorted(period["Date"].unique())})
    dates["Year"] = dates["Date"].dt.year
    dates["Month"] = dates["Date"].dt.month

    mapping_rows = []
    for col, (series_id, note) in NBER_SERIES_MAP.items():
        sub = period[period["Variable"] == series_id][["Date", "Value"]].sort_values("Date")
        if sub.empty:
            raise ValueError(f"Series {series_id} ({col}) not found in {long_csv}")
        merged = dates.merge(sub, on="Date", how="left")
        dates[col] = merged["Value"].values
        n_na = int(dates[col].isna().sum())
        mapping_rows.append(
            {
                "column": col,
                "source_id": series_id,
                "description": note,
                "obs_1870_1913": int(sub.shape[0]),
                "missing_in_panel": n_na,
            }
        )

    rate6m = load_millennium_6month_rate()
    dates = dates.merge(rate6m, on="Date", how="left")
    r6_miss = int(dates["Market_Rate_6Month"].isna().sum())
    mapping_rows.append(
        {
            "column": "Market_Rate_6Month",
            "source_id": MILLENNIUM_6M_SOURCE_ID,
            "description": (
                "GB: Prime bank bill rate on 6-month bills, % p.a.; monthly average "
                "(Nishimura 1971, Millennium M9 col 8)."
            ),
            "obs_1870_1913": int(rate6m.shape[0]),
            "missing_in_panel": r6_miss,
        }
    )

    fx = load_fred_fx()
    dates = dates.merge(fx, on="Date", how="left")
    fx_miss = int(dates["Exchange_Rate_USD"].isna().sum())
    mapping_rows.append(
        {
            "column": "Exchange_Rate_USD",
            "source_id": FRED_FX_ID,
            "description": "US/UK $ per £, monthly (FRED USUKFXUKM / BoE Millennium).",
            "obs_1870_1913": int(fx.shape[0]),
            "missing_in_panel": fx_miss,
        }
    )

    reserve = load_boe_reserve_notes_coin()
    dates = dates.merge(reserve, on="Date", how="left")
    res_miss = int(dates[BOE_RESERVE_COL].isna().sum())
    mapping_rows.append(
        {
            "column": BOE_RESERVE_COL,
            "source_id": BOE_RESERVE_SOURCE_ID,
            "description": (
                "GB: Banking Department reserve of notes and coin (£ millions); "
                "last weekly observation each month (BoE weekly balance sheet)."
            ),
            "obs_1870_1913": int(reserve.shape[0]),
            "missing_in_panel": res_miss,
        }
    )

    mapping = pd.DataFrame(mapping_rows)
    data_cols = list(NBER_SERIES_MAP.keys()) + [
        "Market_Rate_6Month",
        "Exchange_Rate_USD",
        BOE_RESERVE_COL,
    ]
    complete = dates.dropna(subset=data_cols).copy()

    res_med = float(complete[BOE_RESERVE_COL].median())
    if res_med < 5 or res_med > 50:
        raise ValueError(
            f"{BOE_RESERVE_COL} median={res_med:.2f} £m looks wrong; expected ~8–40."
        )

    fx_med = float(complete["Exchange_Rate_USD"].median())
    if fx_med > 10 or fx_med < 3:
        raise ValueError(
            f"Exchange_Rate_USD median={fx_med:.2f} looks wrong (circulation?); expected plausible $/£."
        )

    return complete, mapping


def build_provenance_table(mapping: pd.DataFrame) -> pd.DataFrame:
    """Canonical multi-source provenance (written to data/panel_variable_sources.csv)."""
    rows = [
        {
            "column": "Bank_Rate",
            "source_database": "NBER Macrohistory",
            "source_id": "m13013",
            "source_file": "data/archive (2)/data.csv",
            "native_frequency": "monthly",
            "aggregation_rule": "none (monthly as published)",
            "units": "% p.a.",
            "primary_citation": "NBER Macrohistory; BoE official rate",
            "geographic_coverage": "Great Britain (NBER area code); BoE policy for sterling centre",
        },
        {
            "column": "Market_Rate_3Month",
            "source_database": "NBER Macrohistory",
            "source_id": "m13016",
            "source_file": "data/archive (2)/data.csv",
            "native_frequency": "monthly",
            "aggregation_rule": "none (monthly average of weekly quotes in source)",
            "units": "% p.a.",
            "primary_citation": "NBER Macrohistory; London open-market discount",
            "geographic_coverage": "Great Britain (NBER area code); London City",
        },
        {
            "column": "Market_Rate_6Month",
            "source_database": "Bank of England Millennium",
            "source_id": MILLENNIUM_6M_SOURCE_ID,
            "source_file": str(MILLENNIUM_XLSX.relative_to(REPO)),
            "native_frequency": "monthly",
            "aggregation_rule": f"sheet {MILLENNIUM_M9_SHEET}, col {MILLENNIUM_6M_COL}; monthly average",
            "units": "% p.a.",
            "primary_citation": "Nishimura (1971); Capie & Webber (1985) via Millennium M9",
            "geographic_coverage": "United Kingdom",
        },
        {
            "column": "Gilt_Price_Index",
            "source_database": "NBER Macrohistory",
            "source_id": "m11019",
            "source_file": "data/archive (2)/data.csv",
            "native_frequency": "monthly",
            "aggregation_rule": "none",
            "units": "index (June 1890=100)",
            "primary_citation": "NBER Macrohistory; London & Cambridge Economic Service",
            "geographic_coverage": "Great Britain (NBER area code)",
        },
        {
            "column": "Exchange_Rate_USD",
            "source_database": "FRED",
            "source_id": FRED_FX_ID,
            "source_file": "data/USUKFXUKM.csv",
            "native_frequency": "monthly",
            "aggregation_rule": "none (month-end $/£)",
            "units": "US dollars per pound sterling",
            "primary_citation": "FRED USUKFXUKM; BoE Millennium monthly cable rate",
            "geographic_coverage": "United Kingdom (sterling per US dollar)",
        },
        {
            "column": "Imports",
            "source_database": "NBER Macrohistory",
            "source_id": "m07029",
            "source_file": "data/archive (2)/data.csv",
            "native_frequency": "monthly",
            "aggregation_rule": "none",
            "units": "£ millions",
            "primary_citation": "NBER Macrohistory",
            "geographic_coverage": "Great Britain (NBER area code)",
        },
        {
            "column": "Exports",
            "source_database": "NBER Macrohistory",
            "source_id": "m07024",
            "source_file": "data/archive (2)/data.csv",
            "native_frequency": "monthly",
            "aggregation_rule": "none",
            "units": "£ millions",
            "primary_citation": "NBER Macrohistory",
            "geographic_coverage": "Great Britain (NBER area code)",
        },
        {
            "column": "Wheat_Price",
            "source_database": "NBER Macrohistory",
            "source_id": "m04002",
            "source_file": "data/archive (2)/data.csv",
            "native_frequency": "monthly",
            "aggregation_rule": "none",
            "units": "shillings per quarter",
            "primary_citation": "NBER Macrohistory",
            "geographic_coverage": "Great Britain (NBER area code)",
        },
        {
            "column": "Industrial_Share_Price_Index",
            "source_database": "NBER Macrohistory",
            "source_id": "m11012a",
            "source_file": "data/archive (2)/data.csv",
            "native_frequency": "monthly",
            "aggregation_rule": "none",
            "units": "index (June 1890=100)",
            "primary_citation": "NBER Macrohistory; Smith & Horne / RES memo",
            "geographic_coverage": "Great Britain (NBER area code); London equities",
        },
        {
            "column": "Gold_Flow",
            "source_database": "NBER Macrohistory",
            "source_id": "m14108",
            "source_file": "data/archive (2)/data.csv",
            "native_frequency": "monthly",
            "aggregation_rule": "none",
            "units": "£ thousands (net gold trade flow)",
            "primary_citation": "NBER Macrohistory; UK trade accounts",
            "geographic_coverage": "United Kingdom (official trade accounts)",
        },
        {
            "column": BOE_RESERVE_COL,
            "source_database": "Bank of England weekly balance sheet",
            "source_id": BOE_RESERVE_SOURCE_ID,
            "source_file": str(BOE_WEEKLY_XLSX.relative_to(REPO)),
            "native_frequency": "weekly",
            "aggregation_rule": "sheet 2. Banking Department, col 5; last weekly obs per calendar month",
            "units": "£ millions",
            "primary_citation": "BoE weekly balance sheet 1844–2006",
            "geographic_coverage": "United Kingdom (Bank of England Banking Department)",
        },
    ]
    prov = pd.DataFrame(rows)
    prov = prov.merge(
        mapping[["column", "description", "obs_1870_1913", "missing_in_panel"]],
        on="column",
        how="left",
    )
    cols = [
        "column",
        "source_database",
        "source_id",
        "source_file",
        "geographic_coverage",
        "native_frequency",
        "aggregation_rule",
        "units",
        "primary_citation",
        "description",
        "obs_1870_1913",
        "missing_in_panel",
    ]
    return prov[cols]


def build_differenced(levels: pd.DataFrame) -> pd.DataFrame:
    diff = levels.copy()
    level_cols = [c for c in levels.columns if c not in ("Date", "Year", "Month")]
    for col in level_cols:
        diff[f"{col}_diff"] = levels[col].diff()
    return diff


def main() -> None:
    long_csv = resolve_long_csv()
    print(f"Loading {long_csv}")

    levels, mapping = build_levels(long_csv)
    diff = build_differenced(levels)

    out_levels = DATA_DIR / "financial_panics_1870_1913.csv"
    out_diff = DATA_DIR / "financial_panics_1870_1913_differenced.csv"
    out_map = DATA_DIR / "nber_uk_series_mapping.csv"
    out_prov = DATA_DIR / "panel_variable_sources.csv"
    provenance = build_provenance_table(mapping)

    # Backward-compatible alias for scripts expecting nber_id
    mapping_out = mapping.rename(columns={"source_id": "nber_id"})

    levels.to_csv(out_levels, index=False)
    diff.to_csv(out_diff, index=False)
    mapping_out.to_csv(out_map, index=False)
    provenance.to_csv(out_prov, index=False)

    print(f"\nWrote {out_levels}  ({len(levels)} months, {levels.Date.min().date()} – {levels.Date.max().date()})")
    print(f"  6-month rate: Millennium M9 col 8 (Nishimura 1971 prime 6m bill rate).")
    print(f"  Exchange rate: FRED {FRED_FX_ID} ($/£).")
    print(f"  Reserve stock: {BOE_RESERVE_COL} from BoE weekly Banking Department (month-end).")
    print(f"  Gold flow: Gold_Flow (NBER m14108).")
    print(f"Wrote {out_diff}")
    print(f"Wrote {out_map}")
    print(f"Wrote {out_prov} (multi-source provenance)")
    print("\nSeries mapping:")
    print(mapping.to_string(index=False))

    # Legacy comparison if old mislabeled file exists
    legacy = DATA_DIR / "financial_panics_1870_1913_legacy_mislabeled.csv"
    if not legacy.exists() and (DATA_DIR / "financial_panics_1870_1913.csv").exists():
        pass
    old_path = REPO / "data" / "financial_panics_1870_1913_old.csv"
    if old_path.exists():
        old = pd.read_csv(old_path, parse_dates=["Date"])
        print(f"\nCompared to backup {old_path.name}: {len(old)} rows -> {len(levels)} rows")


if __name__ == "__main__":
    main()
    verify = Path(__file__).resolve().parent / "verify_uk_panel.py"
    print("\nRunning verify_uk_panel.py ...")
    subprocess.run([sys.executable, str(verify)], cwd=REPO, check=True)
