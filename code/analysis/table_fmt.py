"""LaTeX helpers for tabular p-values (bold = significant at 5%)."""

from __future__ import annotations

import math
from typing import Any

SIG_NOTE = r"Bold entries: $p<0.05$ (two-sided)."

# Text mode so \textbf{...} renders correctly (math mode inside \textbf does not bold).
LT_P001 = r"\textless{}0.001"


def fmt_p(p: Any, *, decimals: int = 4) -> str:
    if p is None:
        return "---"
    try:
        pv = float(p)
    except (TypeError, ValueError):
        return str(p)
    if math.isnan(pv) or math.isinf(pv):
        return "---"
    if pv < 0.001:
        return LT_P001
    return f"{pv:.{decimals}f}"


def fmt_p_bold(p: Any, *, alpha: float = 0.05, decimals: int = 4) -> str:
    if p is None:
        return "---"
    try:
        pv = float(p)
    except (TypeError, ValueError):
        return str(p)
    if math.isnan(pv) or math.isinf(pv):
        return "---"
    s = fmt_p(pv, decimals=decimals)
    if pv < alpha:
        return f"\\textbf{{{s}}}"
    return s
