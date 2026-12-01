"""Means and 95% confidence intervals across seeds (Student t; seeds are the independent unit)."""
from __future__ import annotations

import numpy as np
from scipy import stats as st


def mean_ci(values, level: float = 0.95) -> tuple[float, float]:
    """(mean, half-width of the two-sided t interval). Half-width is nan for one value."""
    v = np.asarray(values, dtype=np.float64)
    if len(v) < 2:
        return float(v.mean()), float("nan")
    half = st.t.ppf(0.5 + level / 2, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return float(v.mean()), float(half)


def paired_diff(a, b, level: float = 0.95) -> dict:
    """b - a per seed: mean, CI half-width, two-sided paired t-test p, and how many seeds b wins."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    m, h = mean_ci(d, level)
    p = float(st.ttest_rel(b, a).pvalue) if len(d) > 1 and d.std() > 0 else float("nan")
    return {"mean": m, "ci": h, "p": p, "wins": int((d > 0).sum()), "n": int(len(d))}


def fmt(m: float, h: float, scale: float = 100.0, digits: int = 1) -> str:
    return f"{m * scale:.{digits}f} +/- {h * scale:.{digits}f}"
