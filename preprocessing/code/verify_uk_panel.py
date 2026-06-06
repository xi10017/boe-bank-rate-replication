#!/usr/bin/env python3
"""
Verify UK panel columns against NBER documentation.csv and plausibility ranges.

Run from repo root after build_uk_panel_from_nber.py:
  ./venv/bin/python preprocessing/code/verify_uk_panel.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
DATA_DIR = REPO / "data"
DOC = DATA_DIR / "archive (2)" / "documentation.csv"
LEVELS = DATA_DIR / "financial_panics_1870_1913.csv"
MAPPING = DATA_DIR / "nber_uk_series_mapping.csv"
LONG_CSV = DATA_DIR / "archive (2)" / "data.csv"

# NBER IDs that must never appear in specific columns (legacy mislabels)
FORBIDDEN_BY_COLUMN: dict[str, set[str]] = {
    "Bank_Rate": {"m13016", "m13014", "m13017"},
    "Exchange_Rate_USD": {"m14081", "m14082"},
    "Imports": {"m07023"},
    "Gold_Flow": {"m14100", "m14081"},
    "Market_Rate_6Month": {"m13014", "m14084"},
}

NON_NBER_SOURCE_IDS = {
    "USUKFXUKM",
    "BoE_WEEKLY_BD_COL5",
    "MILLENNIUM_M9_COL8",
}

# Plausible monthly ranges for 1870–1913 (loose guards)
RANGE_CHECKS: dict[str, tuple[float, float]] = {
    "Bank_Rate": (1.0, 12.0),
    "Market_Rate_3Month": (0.5, 12.0),
    "Market_Rate_6Month": (0.5, 12.0),  # Nishimura 1971 prime 6m bill rate (% p.a.)
    "Gilt_Price_Index": (50.0, 200.0),
    "Exchange_Rate_USD": (4.5, 6.2),  # FRED USUKFXUKM: peg era ~4.8; 1870s levels ~5–5.9
    "Imports": (0.0, 400.0),
    "Exports": (0.0, 400.0),
    "Wheat_Price": (15.0, 80.0),
    "Industrial_Share_Price_Index": (50.0, 200.0),
    "Gold_Flow": (-8000.0, 8000.0),  # gold flow £000, can be negative
    "BoE_Reserve_Notes_Coin": (5.0, 50.0),  # £m, Banking Dept reserve stock
}

UK_PATTERN = re.compile(
    r"great britain|united kingd[o]{2}n|u\.k\.|uk nber|britain",
    re.IGNORECASE,
)

# NBER UK exchange series documented with typo "Kingdon"
UK_EXCHANGE_IDS = {"m14105", "m14106", "m14107"}


def load_doc() -> dict[str, str]:
    if not DOC.is_file():
        raise FileNotFoundError(f"Missing {DOC}")
    df = pd.read_csv(DOC)
    key_col = "file_name" if "file_name" in df.columns else "seriesID"
    return dict(zip(df[key_col], df["description"], strict=False))


def main() -> int:
    errors: list[str] = []
    warnings: list[str] = []

    if not LEVELS.is_file():
        errors.append(f"Panel not found: {LEVELS}")
        print("\n".join(errors))
        return 1

    if not MAPPING.is_file():
        errors.append(f"Mapping not found: {MAPPING}")
        print("\n".join(errors))
        return 1

    panel = pd.read_csv(LEVELS, parse_dates=["Date"])
    mapping = pd.read_csv(MAPPING)
    doc = load_doc()
    raw = pd.read_csv(LONG_CSV, parse_dates=["Date"])

    print(f"Panel: {len(panel)} rows, {panel.Date.min().date()} – {panel.Date.max().date()}")

    for _, row in mapping.iterrows():
        col = row["column"]
        sid = row["nber_id"]
        desc = doc.get(sid, "")

        if sid in FORBIDDEN_BY_COLUMN.get(col, set()):
            errors.append(f"{col}: forbidden series {sid} for this column")

        if col == "Exchange_Rate_USD" and sid not in ("m14105", "USUKFXUKM"):
            errors.append(f"{col}: expected m14105 or FRED USUKFXUKM, not {sid}")

        if (
            desc
            and sid not in UK_EXCHANGE_IDS
            and sid not in NON_NBER_SOURCE_IDS
            and not UK_PATTERN.search(desc)
        ):
            errors.append(f"{col} ({sid}): documentation not UK — {desc[:80]}...")

        if col == "Market_Rate_6Month" and sid != "MILLENNIUM_M9_COL8":
            errors.append(f"{col}: expected MILLENNIUM_M9_COL8 (Nishimura 6m bill rate), not {sid}")

        if col not in panel.columns:
            errors.append(f"Column missing from panel: {col}")
            continue

        s = panel[col].dropna()
        if s.empty:
            errors.append(f"{col}: all missing in panel")
            continue

        lo, hi = RANGE_CHECKS.get(col, (-1e18, 1e18))
        if s.min() < lo or s.max() > hi:
            errors.append(
                f"{col} ({sid}): values [{s.min():.4g}, {s.max():.4g}] "
                f"outside expected [{lo}, {hi}] — check series definition"
            )

        # Spot-check against source file
        if sid == "MILLENNIUM_M9_COL8":
            xlsx = REPO / "other" / "a-millennium-of-macroeconomic-data-for-the-uk.xlsx"
            raw = pd.read_excel(xlsx, sheet_name="M9. Mthly short-term rates", header=None)
            body = raw.iloc[7:].copy()
            body["year"] = pd.to_numeric(body.iloc[:, 0], errors="coerce")
            body = body[body["year"].between(1870, 1913)]
            month_map = {
                m: i + 1
                for i, m in enumerate(
                    ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
                )
            }
            body["month"] = body.iloc[:, 1].astype(str).str.strip().map(month_map)
            body["Date"] = pd.to_datetime(
                dict(year=body["year"].astype(int), month=body["month"].astype(int), day=1)
            )
            body["src"] = pd.to_numeric(body.iloc[:, 8], errors="coerce")
            src = body[["Date", "src"]].dropna()
            merged = panel[["Date", col]].merge(src, on="Date", how="inner")
            if merged.empty:
                errors.append(f"{col}: no overlap with Millennium M9 col 8")
            else:
                diff = (merged[col] - merged["src"]).abs()
                if diff.max() > 1e-6:
                    errors.append(
                        f"{col}: panel differs from Millennium M9 col 8 (max {diff.max()})"
                    )
        elif sid == "BoE_WEEKLY_BD_COL5":
            from openpyxl import load_workbook

            xlsx = REPO / "other" / "Weekly data on the BoEs balance sheet 1844 to 2006.xlsx"
            wb = load_workbook(xlsx, read_only=True, data_only=True)
            ws = wb["2. Banking Department"]
            wrows = []
            for r in ws.iter_rows(min_row=8, values_only=True):
                if not r[0]:
                    continue
                dt = pd.to_datetime(r[0], dayfirst=True, errors="coerce")
                if pd.isna(dt):
                    continue
                if r[5] is None:
                    continue
                wrows.append({"Date": dt, "src": float(r[5])})
            wb.close()
            wdf = pd.DataFrame(wrows).sort_values("Date")
            wdf["ym"] = wdf["Date"].dt.to_period("M")
            src_m = wdf.groupby("ym")["src"].last().reset_index()
            src_m["Date"] = src_m["ym"].dt.to_timestamp()
            merged = panel[["Date", col]].merge(src_m[["Date", "src"]], on="Date", how="inner")
            if merged.empty:
                errors.append(f"{col}: no overlap with BoE weekly xlsx")
            else:
                diff = (merged[col] - merged["src"]).abs()
                if diff.max() > 1e-6:
                    errors.append(f"{col}: panel differs from BoE weekly month-end (max {diff.max()})")
        elif sid != "USUKFXUKM":
            direct = raw[raw["Variable"] == sid][["Date", "Value"]].sort_values("Date")
            merged = panel[["Date", col]].merge(direct, on="Date", how="inner")
            if merged.empty:
                errors.append(f"{col} ({sid}): no overlapping dates with long CSV")
            else:
                diff = (merged[col] - merged["Value"]).abs()
                if diff.max() > 1e-9:
                    errors.append(
                        f"{col} ({sid}): panel values differ from long CSV (max diff {diff.max()})"
                    )
        else:
            fred = pd.read_csv(DATA_DIR / "USUKFXUKM.csv", parse_dates=["observation_date"])
            fred = fred.rename(
                columns={"observation_date": "Date", "USUKFXUKM": "fred_val"}
            )
            merged = panel[["Date", col]].merge(fred, on="Date", how="inner")
            if merged.empty:
                errors.append(f"{col}: no overlap with USUKFXUKM.csv")
            else:
                diff = (merged[col] - merged["fred_val"]).abs()
                if diff.max() > 1e-6:
                    errors.append(f"{col}: panel differs from USUKFXUKM.csv (max diff {diff.max()})")

        miss = int(panel[col].isna().sum())
        if miss:
            warnings.append(f"{col} ({sid}): {miss} missing months in panel (may shorten MLR sample)")

    # Exchange must be cable rate, not circulation
    fx = panel["Exchange_Rate_USD"].dropna()
    if len(fx) and fx.median() > 10:
        errors.append(
            "Exchange_Rate_USD median > 10: likely circulation (m14081), not $/£ (use m14105)"
        )

    if errors:
        print("\nFAILED — fix before using panel in analysis:\n")
        for e in errors:
            print(f"  ✗ {e}")
    else:
        print("\nPASSED — all series IDs, UK labels, ranges, and long-CSV matches OK.")

    if warnings:
        print("\nWarnings:")
        for w in warnings:
            print(f"  ! {w}")

    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
