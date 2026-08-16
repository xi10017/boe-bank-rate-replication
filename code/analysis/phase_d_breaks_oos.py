#!/usr/bin/env python3
"""
Phase D — Structural breaks (Bai–Perron-style) and pseudo-real-time out-of-sample forecasts.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

_CH3 = Path(__file__).resolve().parent
sys.path.insert(0, str(_CH3))
sys.path.insert(0, str(_CH3.parent))

from mlr_canonical import REPO, load_prepared  # noqa: E402

from confs import oos_lag_depths as OOS_LAGS  # noqa: E402  # BIC, AIC/HQIC, heatmap upper bound

OUT = REPO / "outputs" / "robustness"
OUT.mkdir(parents=True, exist_ok=True)

from confs import canonical_lag as MAX_LAG  # noqa: E402
from confs import hac_lags as HAC_LAGS  # noqa: E402
from confs import oos_min_train_months as MIN_TRAIN_MONTHS  # noqa: E402  # 10 years pseudo-real-time start
from confs import oos_trim_frac as TRIM_FRAC  # noqa: E402
from confs import oos_max_breaks as MAX_BREAKS  # noqa: E402

CORE_PREDICTORS = [
    "Market_Rate_3Month_diff",
    "Market_Rate_6Month_diff",
    "Exchange_Rate_USD_diff",
    "Gold_Flow_diff",
    "Imports_diff",
]

CRISIS_CHOW = [
    ("Panic of 1873", pd.Timestamp(1873, 9, 1)),
    ("Baring crisis 1890", pd.Timestamp(1890, 11, 1)),
    ("Panic of 1907", pd.Timestamp(1907, 10, 1)),
]

MODEL_LABEL = {
    "ar6": "AR(6) on $\\Delta$Bank Rate",
    "core6": "Core MLR ($p=6$, six predictors)",
    "full10": "Full MLR ($p=6$, ten predictors)",
}

MODEL_LABEL_PLAIN = {
    "ar6": "AR(6) on Delta Bank Rate",
    "core6": "Core MLR (p=6, six predictors)",
    "full10": "Full MLR (p=6, ten predictors)",
}

SPEC_PLAIN = {
    "ar": "AR on Delta Bank Rate",
    "core": "Core MLR (six predictors)",
    "full": "Full MLR (ten predictors)",
}


def _tex_cell(s: str) -> str:
    return (
        str(s)
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("$", r"\$")
    )


def latex_table(
    df: pd.DataFrame,
    caption: str,
    label: str,
    col_format: str,
    col_labels: list[str] | None = None,
) -> str:
    cols = list(df.columns)
    headers = col_labels if col_labels else [_tex_cell(c) for c in cols]
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\small",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{col_format}}}",
        r"\toprule",
        " & ".join(headers) + r" \\",
        r"\midrule",
    ]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                if c in ("sign_hit_pct", "Sign hit pct"):
                    cells.append(f"{v:.1f}")
                elif c in ("auc_increase", "AUC increase"):
                    cells.append(f"{v:.3f}")
                elif abs(v) < 0.0001 and v != 0:
                    cells.append(f"{v:.2e}")
                else:
                    cells.append(f"{v:.4f}")
            else:
                cells.append(_tex_cell(v))
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines)


def lag_columns(var: str, max_lag: int) -> list[str]:
    return [f"{var}_lag{k}" for k in range(1, max_lag + 1)]


def design_columns(response: str, predictors: list[str], max_lag: int) -> list[str]:
    return lag_columns(response, max_lag) + [
        c for p in predictors for c in lag_columns(p, max_lag)
    ]


def fit_ols_frame(y: pd.Series, X: pd.DataFrame):
    Xc = sm.add_constant(X, has_constant="add")
    return sm.OLS(y, Xc).fit()


def roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Rank-based AUC; returns nan if only one class."""
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    mask = np.isfinite(s)
    y, s = y[mask], s[mask]
    pos = y == 1
    n_pos, n_neg = pos.sum(), (~pos).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = stats.rankdata(s)
    auc = (ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return float(auc)


def ssr_with_breaks(
    y: np.ndarray,
    X: np.ndarray,
    break_idx: list[int],
) -> tuple[float, int]:
    """Pooled design with regime-specific coefficients (breaks after index k)."""
    n, k = X.shape
    breaks = sorted(set(break_idx))
    segments = [0] + breaks + [n]
    total_ssr = 0.0
    n_params = 0
    for i in range(len(segments) - 1):
        a, b = segments[i], segments[i + 1]
        if b - a <= k + 5:
            return np.inf, 0
        ya, Xa = y[a:b], X[a:b]
        try:
            res = sm.OLS(ya, sm.add_constant(Xa)).fit()
        except Exception:
            return np.inf, 0
        total_ssr += float(res.ssr)
        n_params += int(res.df_model) + 1
    return total_ssr, n_params


def bai_perron_search(
    y: np.ndarray,
    X: np.ndarray,
    max_breaks: int = MAX_BREAKS,
    trim_frac: float = TRIM_FRAC,
) -> dict:
    """Greedy SSR minimization with BIC over 0..max_breaks interior breaks."""
    n = len(y)
    lo = int(n * trim_frac)
    hi = int(n * (1 - trim_frac))
    candidates = list(range(lo, hi))

    def bic(ssr: float, npar: int) -> float:
        return n * np.log(ssr / n) + npar * np.log(n)

    # 0 breaks
    res0 = sm.OLS(y, sm.add_constant(X)).fit()
    best = {
        "n_breaks": 0,
        "break_indices": [],
        "break_dates": [],
        "bic": bic(float(res0.ssr), int(res0.df_model) + 1),
        "ssr": float(res0.ssr),
    }

    # 1 break
    best1 = None
    for tau in candidates:
        ssr, npar = ssr_with_breaks(y, X, [tau])
        if not np.isfinite(ssr):
            continue
        b = bic(ssr, npar)
        if best1 is None or b < best1["bic"]:
            best1 = {"n_breaks": 1, "break_indices": [tau], "bic": b, "ssr": ssr}

    if best1 and best1["bic"] < best["bic"]:
        best = best1

    # 2 breaks (grid; n~500 manageable)
    if max_breaks >= 2 and best["n_breaks"] >= 1:
        best2 = None
        for i, t1 in enumerate(candidates):
            for t2 in candidates[i + 1 :]:
                ssr, npar = ssr_with_breaks(y, X, [t1, t2])
                if not np.isfinite(ssr):
                    continue
                b = bic(ssr, npar)
                if best2 is None or b < best2["bic"]:
                    best2 = {
                        "n_breaks": 2,
                        "break_indices": [t1, t2],
                        "bic": b,
                        "ssr": ssr,
                    }
        if best2 and best2["bic"] < best["bic"]:
            best = best2

    # 3 breaks (refine around best2 if present)
    if max_breaks >= 3 and best["n_breaks"] >= 2:
        best3 = None
        t1, t2 = best["break_indices"][:2]
        span1 = [t for t in candidates if max(lo, t1 - 36) <= t <= min(hi, t1 + 36)]
        span2 = [t for t in candidates if max(lo, t2 - 36) <= t <= min(hi, t2 + 36)]
        for a in span1:
            for b in span2:
                if a >= b:
                    continue
                for c in candidates:
                    if c <= b:
                        continue
                    ssr, npar = ssr_with_breaks(y, X, [a, b, c])
                    if not np.isfinite(ssr):
                        continue
                    bv = bic(ssr, npar)
                    if best3 is None or bv < best3["bic"]:
                        best3 = {
                            "n_breaks": 3,
                            "break_indices": [a, b, c],
                            "bic": bv,
                            "ssr": ssr,
                        }
        if best3 and best3["bic"] < best["bic"]:
            best = best3

    return best


def quandt_andrews_f(y: np.ndarray, X: np.ndarray, trim_frac: float = TRIM_FRAC) -> dict:
    """Supremum Chow F over one candidate break (exploratory)."""
    n = len(y)
    lo, hi = int(n * trim_frac), int(n * (1 - trim_frac))
    res_pooled = sm.OLS(y, sm.add_constant(X)).fit()
    ssr_u = float(res_pooled.ssr)
    k = int(res_pooled.df_model) + 1
    best_f, best_tau = -1.0, None
    for tau in range(lo, hi):
        ssr, _ = ssr_with_breaks(y, X, [tau])
        if not np.isfinite(ssr):
            continue
        f = ((ssr_u - ssr) / k) / (ssr / (n - 2 * k))
        if f > best_f:
            best_f, best_tau = f, tau
    return {"sup_f": best_f, "break_index": best_tau}


def chow_at_date(
    reg: pd.DataFrame,
    dates: pd.Series,
    response: str,
    cols: list[str],
    break_ts: pd.Timestamp,
) -> dict:
    """Chow F for coefficient stability at a fixed break date."""
    y = reg[response].values
    X = reg[cols].values
    mask = dates <= break_ts
    n1, n2 = mask.sum(), (~mask).sum()
    k = X.shape[1] + 1
    if n1 < k + 10 or n2 < k + 10:
        return {"f_stat": np.nan, "p_value": np.nan, "n_pre": n1, "n_post": n2}
    r1 = sm.OLS(y[mask], sm.add_constant(X[mask])).fit()
    r2 = sm.OLS(y[~mask], sm.add_constant(X[~mask])).fit()
    rp = sm.OLS(y, sm.add_constant(X)).fit()
    ssr1, ssr2, ssrp = float(r1.ssr), float(r2.ssr), float(rp.ssr)
    f = ((ssrp - (ssr1 + ssr2)) / k) / ((ssr1 + ssr2) / (n1 + n2 - 2 * k))
    p = float(1 - stats.f.cdf(f, k, n1 + n2 - 2 * k))
    return {"f_stat": float(f), "p_value": p, "n_pre": int(n1), "n_post": int(n2)}


def pseudo_realtime_forecasts(
    reg: pd.DataFrame,
    response: str,
    predictors: list[str],
    max_lag: int,
    min_train: int,
) -> pd.DataFrame:
    """Expanding-window one-step-ahead forecasts."""
    cols = design_columns(response, predictors, max_lag)
    dates = reg["Date"] if "Date" in reg.columns else pd.Series(range(len(reg)))
    y_all = reg[response].values
    rows = []

    for t in range(min_train, len(reg) - 1):
        train = reg.iloc[: t + 1]
        test_row = reg.iloc[t + 1]
        y_train = train[response]
        X_train = train[cols]
        y_true = float(test_row[response])
        x_test = test_row[cols].values.reshape(1, -1)

        specs = [
            ("ar", lag_columns(response, max_lag)),
            ("core", design_columns(response, CORE_PREDICTORS, max_lag)),
            ("full", cols),
        ]
        for name, use_cols in specs:
            try:
                res = fit_ols_frame(y_train, X_train[use_cols])
                x_use = test_row[use_cols].values.reshape(1, -1)
                y_hat = float(res.predict(sm.add_constant(x_use, has_constant="add"))[0])
            except Exception:
                y_hat = np.nan
            rows.append(
                {
                    "t": t + 1,
                    "date": dates.iloc[t + 1] if hasattr(dates, "iloc") else t + 1,
                    "max_lag": max_lag,
                    "model": name,
                    "y_true": y_true,
                    "y_hat": y_hat,
                    "increase_true": int(y_true > 0),
                    "increase_pred": int(y_hat > 0) if np.isfinite(y_hat) else 0,
                }
            )
    return pd.DataFrame(rows)


def run_oos_for_lags(
    predictors: list[str],
    min_train: int = MIN_TRAIN_MONTHS,
) -> pd.DataFrame:
    """Pseudo-real-time forecasts at each max lag in OOS_LAGS."""
    parts = []
    for p in OOS_LAGS:
        reg, response, _, _, _ = load_prepared(p)
        if "Date" not in reg.columns:
            reg = reg.copy()
            reg["Date"] = pd.read_csv(
                REPO / "data" / "financial_panics_1870_1913_differenced.csv",
                parse_dates=["Date"],
            )["Date"].iloc[: len(reg)]
        parts.append(
            pseudo_realtime_forecasts(reg, response, predictors, p, min_train)
        )
    return pd.concat(parts, ignore_index=True)


def summarize_oos_by_lag(fc: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (p, model), g in fc.groupby(["max_lag", "model"]):
        sub = summarize_oos(g.assign(model=model))
        if sub.empty:
            continue
        r = sub.iloc[0].to_dict()
        r["max_lag"] = p
        r["spec"] = model
        rows.append(r)
    return pd.DataFrame(rows)


def summarize_oos(fc: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, g in fc.groupby("model"):
        err = g["y_true"] - g["y_hat"]
        err = err[np.isfinite(err) & np.isfinite(g["y_hat"])]
        g2 = g.loc[err.index]
        nonzero = g2["y_true"] != 0
        sign_hit = (np.sign(g2.loc[nonzero, "y_true"]) == np.sign(g2.loc[nonzero, "y_hat"])).mean()
        inc = g2["increase_true"].values
        auc = roc_auc(inc, g2["y_hat"].values)
        label = MODEL_LABEL.get(model) or SPEC_PLAIN.get(model, model)
        rows.append(
            {
                "model": model,
                "model_label": label,
                "n_forecasts": len(err),
                "rmse": float(np.sqrt((err**2).mean())),
                "mae": float(np.abs(err).mean()),
                "sign_hit_pct": float(sign_hit * 100) if len(g2.loc[nonzero]) else np.nan,
                "auc_increase": auc,
            }
        )
    return pd.DataFrame(rows)


def diebold_mariano(e1: np.ndarray, e2: np.ndarray) -> tuple[float, float]:
    """DM test for equal forecast accuracy (squared error loss)."""
    d = e1**2 - e2**2
    d = d[np.isfinite(d)]
    if len(d) < 10:
        return np.nan, np.nan
    mean_d = d.mean()
    # HAC variance with lag 1 (Newey-West lite)
    gamma0 = np.var(d, ddof=1)
    gamma1 = np.cov(d[1:], d[:-1], ddof=1)[0, 1] if len(d) > 2 else 0.0
    var_d = (gamma0 + 2 * gamma1) / len(d)
    if var_d <= 0:
        return np.nan, np.nan
    dm = mean_d / np.sqrt(var_d)
    p = 2 * (1 - stats.norm.cdf(abs(dm)))
    return float(dm), float(p)


def run_breaks(reg: pd.DataFrame, response: str, dates: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    cols = design_columns(response, CORE_PREDICTORS, MAX_LAG)
    y = reg[response].values
    X = reg[cols].values

    bp = bai_perron_search(y, X, max_breaks=MAX_BREAKS)
    qa = quandt_andrews_f(y, X)

    break_dates = []
    for idx in bp.get("break_indices", []):
        break_dates.append(str(dates.iloc[idx])[:10])

    meta = {
        "bai_perron": {**bp, "break_dates": break_dates, "bic": float(bp["bic"])},
        "quandt_andrews": {
            "sup_f": float(qa["sup_f"]),
            "break_index": int(qa["break_index"]) if qa["break_index"] is not None else None,
            "break_date": str(dates.iloc[qa["break_index"]])[:10]
            if qa["break_index"] is not None
            else None,
        },
    }

    # Table: estimated breaks
    qa_date = (
        str(dates.iloc[qa["break_index"]])[:10] if qa["break_index"] is not None else "---"
    )
    est_rows = [
        {
            "method": "Bai--Perron (BIC, 0--3 breaks)",
            "result": f"{bp['n_breaks']} break(s) selected",
            "date": "; ".join(break_dates) if break_dates else "---",
        },
        {
            "method": "Quandt--Andrews sup-Chow (1 break)",
            "result": f"sup-F = {qa['sup_f']:.2f}",
            "date": qa_date,
        },
    ]
    est_df = pd.DataFrame(est_rows)

    # Chow at crisis dates
    chow_rows = []
    min_chow_n = X.shape[1] + 15
    for label, bts in CRISIS_CHOW:
        c = chow_at_date(reg, dates, response, cols, bts)
        f_out, p_out = c["f_stat"], c["p_value"]
        if c["n_pre"] < min_chow_n or c["n_post"] < min_chow_n:
            f_out, p_out = np.nan, np.nan
        chow_rows.append(
            {
                "episode": label,
                "break_date": str(bts.date()),
                "chow_f": f_out,
                "chow_p": p_out,
                "n_pre": c["n_pre"],
                "n_post": c["n_post"],
            }
        )
    chow_df = pd.DataFrame(chow_rows)
    return est_df, chow_df, meta


def main() -> None:
    reg, response, _rl, _al, predictors = load_prepared(MAX_LAG)
    if "Date" not in reg.columns:
        reg = reg.copy()
        reg["Date"] = pd.read_csv(
            REPO / "data" / "financial_panics_1870_1913_differenced.csv",
            parse_dates=["Date"],
        )["Date"].iloc[: len(reg)]
    dates = pd.to_datetime(reg["Date"])

    print("=" * 60)
    print("Phase D — Structural breaks")
    print("=" * 60)
    est_df, chow_df, break_meta = run_breaks(reg, response, dates)
    est_df.to_csv(OUT / "structural_breaks_estimated.csv", index=False)
    chow_df.to_csv(OUT / "structural_breaks_chow_crisis.csv", index=False)

    est_show = est_df.copy()
    (OUT / "table_structural_breaks.tex").write_text(
        latex_table(
            est_show,
            "Structural break tests on the core MLR ($p=6$; six predictors plus $\\Delta$Bank Rate lags)",
            "tab:structural_breaks",
            "lll",
            col_labels=["Method", "Result", "Break date"],
        )
    )

    chow_show = chow_df.copy()
    chow_show["chow_f"] = chow_show["chow_f"].round(3)
    chow_show["chow_p"] = chow_show["chow_p"].round(4)
    (OUT / "table_chow_crisis.tex").write_text(
        latex_table(
            chow_show,
            "Chow tests for coefficient stability at pre-specified crisis months (core MLR, $p=6$)",
            "tab:chow_crisis",
            "llrrrr",
            col_labels=["Episode", "Break date", "Chow $F$", "$p$-value", "$N$ pre", "$N$ post"],
        )
    )

    print("Bai--Perron (core MLR):")
    print(json.dumps(break_meta["bai_perron"], indent=2, default=str))
    print("\nQuandt--Andrews sup-F:", break_meta["quandt_andrews"])
    print("\nChow at crises:")
    print(chow_df)

    print("\n" + "=" * 60)
    print("Phase D — Out-of-sample forecasts")
    print("=" * 60)
    fc_all = run_oos_for_lags(predictors)
    fc_all.to_csv(OUT / "oos_forecasts_by_lag.csv", index=False)

    summ_all = summarize_oos_by_lag(fc_all)
    summ_all.to_csv(OUT / "oos_summary_by_lag.csv", index=False)

    # Legacy p=6-only export (backward compatible)
    fc = fc_all[fc_all["max_lag"] == MAX_LAG].copy()
    fc["model"] = fc["model"].replace({"ar": "ar6", "core": "core6", "full": "full10"})
    fc.to_csv(OUT / "oos_forecasts.csv", index=False)
    summ = summarize_oos(fc)
    summ.to_csv(OUT / "oos_summary.csv", index=False)

    dm_rows = []
    for p in OOS_LAGS:
        ar = fc_all[(fc_all["max_lag"] == p) & (fc_all["model"] == "ar")].set_index("t")
        core = fc_all[(fc_all["max_lag"] == p) & (fc_all["model"] == "core")].set_index("t")
        common = ar.index.intersection(core.index)
        e_ar = (ar.loc[common, "y_true"] - ar.loc[common, "y_hat"]).values
        e_core = (core.loc[common, "y_true"] - core.loc[common, "y_hat"]).values
        dm_stat, dm_p = diebold_mariano(e_ar, e_core)
        dm_rows.append(
            {
                "max_lag": p,
                "comparison": f"Core MLR vs. AR at max lag {p}",
                "dm_stat": dm_stat,
                "dm_p_value": dm_p,
            }
        )
    dm_row = pd.DataFrame(dm_rows)
    dm_row.to_csv(OUT / "oos_diebold_mariano.csv", index=False)

    summ_show = summ[
        ["model", "n_forecasts", "rmse", "mae", "sign_hit_pct", "auc_increase"]
    ].copy()
    summ_show["model"] = summ_show["model"].map(
        {"ar6": MODEL_LABEL_PLAIN["ar6"], "core6": MODEL_LABEL_PLAIN["core6"], "full10": MODEL_LABEL_PLAIN["full10"]}
    )
    summ_show["rmse"] = summ_show["rmse"].round(4)
    summ_show["mae"] = summ_show["mae"].round(4)
    summ_show["sign_hit_pct"] = summ_show["sign_hit_pct"].round(1)
    summ_show["auc_increase"] = summ_show["auc_increase"].round(3)
    summ_show = summ_show.rename(
        columns={
            "model": "Model",
            "n_forecasts": "N",
            "rmse": "RMSE",
            "mae": "MAE",
            "sign_hit_pct": "Sign hit pct",
            "auc_increase": "AUC increase",
        }
    )
    (OUT / "table_oos_forecast.tex").write_text(
        latex_table(
            summ_show,
            f"Pseudo-real-time one-step-ahead forecasts at $p=6$ (expanding window from {MIN_TRAIN_MONTHS} months)",
            "tab:oos_forecast",
            "lrrrrr",
            col_labels=["Model", "$N$", "RMSE", "MAE", "Sign hit (\\%)", "AUC (increase)"],
        )
    )

    # RMSE by lag (core vs AR highlight parsimony)
    rmse_tbl = summ_all.pivot(index="spec", columns="max_lag", values="rmse").round(4)
    rmse_tbl = rmse_tbl.reindex(["ar", "core", "full"])
    rmse_show = rmse_tbl.reset_index()
    rmse_show["spec"] = rmse_show["spec"].map(SPEC_PLAIN)
    rmse_show = rmse_show.rename(columns={"spec": "Model", 1: "$p=1$", 4: "$p=4$", 6: "$p=6$"})
    (OUT / "table_oos_by_lag.tex").write_text(
        latex_table(
            rmse_show,
            "Out-of-sample RMSE by maximum lag (BIC favors $p=1$; confirmatory MLR uses $p=6$)",
            "tab:oos_by_lag",
            "lrrr",
            col_labels=["Model", "$p=1$", "$p=4$", "$p=6$"],
        )
    )

    auc_tbl = summ_all.pivot(index="spec", columns="max_lag", values="auc_increase").round(3)
    auc_tbl = auc_tbl.reindex(["ar", "core", "full"])
    auc_show = auc_tbl.reset_index()
    auc_show["spec"] = auc_show["spec"].map(SPEC_PLAIN)
    auc_show = auc_show.rename(columns={"spec": "Model", 1: "$p=1$", 4: "$p=4$", 6: "$p=6$"})
    (OUT / "table_oos_auc_by_lag.tex").write_text(
        latex_table(
            auc_show,
            "Out-of-sample AUC for Bank Rate increases by maximum lag",
            "tab:oos_auc_by_lag",
            "lrrr",
            col_labels=["Model", "$p=1$", "$p=4$", "$p=6$"],
        )
    )

    oos_meta = {
        "min_train_months": MIN_TRAIN_MONTHS,
        "lags": list(OOS_LAGS),
        "summary_p6": summ.to_dict(orient="records"),
        "summary_by_lag": summ_all.to_dict(orient="records"),
        "diebold_mariano": dm_row.to_dict(orient="records"),
        "breaks": break_meta,
    }
    (OUT / "phase_d_summary.json").write_text(json.dumps(oos_meta, indent=2, default=str))

    print("OOS at p=6:")
    print(summ)
    print("\nOOS by lag (RMSE):")
    print(rmse_tbl)
    print("\nDiebold--Mariano (core vs AR):")
    print(dm_row)
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
