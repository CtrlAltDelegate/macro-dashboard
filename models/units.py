"""
Unit check: is each FRED series on the scale we expect (config.SERIES_LIMITS)?

A series that arrives in the wrong units looks like data, not like an error: federal debt in millions of dollars was
once shown as a percentage of GDP. Limits are wide enough for every value on record, so only a wrong scale or a
corrupt value should trip them. They can't catch small mix-ups such as 0.045 for 4.5%.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

import config

# load_all() key -> {column: series ID}. Recession dates, Yahoo ratios and index histories are not FRED levels.
_FRAMES = {
    "val_full": config.FRED_VALUATION, "risk_full": config.FRED_MACRO_RISK, "yield": config.FRED_YIELD_CURVE,
    "liquidity_full": config.FRED_LIQUIDITY, "fiscal": config.FRED_FISCAL, "oil": {config.FRED_OIL: config.FRED_OIL},
}
_SERIES = {"btc": config.FRED_BTC, "real_yield": config.FRED_REAL_YIELD}

# (usual days between readings up to, days without a new one that count as stale)
STALE_DAYS = ((4, 10), (10, 21), (35, 100), (100, 230), (float("inf"), 800))


def range_problem(series_id: str, series: pd.Series | None) -> str | None:
    """What is wrong with the series' scale, in words; None if every value is within its limits."""
    if series is None or series_id not in config.SERIES_LIMITS:
        return None
    unit, low, high = config.SERIES_LIMITS[series_id]
    s = series.dropna()
    bad = s[(s < low) | (s > high)]
    if bad.empty:
        return None
    return f"{series_id} was {bad.iloc[-1]:,.6g} on {bad.index[-1]:%Y-%m-%d} (expected {low:,g} to {high:,g}, {unit})"


def is_stale(dates: pd.DatetimeIndex, today: pd.Timestamp) -> bool:
    """True if a series has gone quiet for longer than its usual gap between readings plus a normal release delay allows. FRED dates
    monthly, quarterly and yearly readings at the start of the period. dates: its recent reading dates, oldest first."""
    if not len(dates):
        return True
    gap = pd.Series(dates).diff().dt.days.median() if len(dates) > 1 else 1
    limit = next(days for usual, days in STALE_DAYS if not gap > usual)
    return (today - dates[-1]).days > limit


def screen(data: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """(data with any out-of-range series blanked, one line per problem). Blanked series then count as missing
    everywhere: charts, scores, changes and the AI prompt. The input is left as it was."""
    out, problems = dict(data), {}

    def failed(series_id: str, series: pd.Series | None) -> bool:
        problem = range_problem(series_id, series)
        if problem:
            problems[series_id] = problem
        return bool(problem)

    for key, ids in _FRAMES.items():
        df = data.get(key)
        if df is None or df.empty:
            continue
        # The fiscal frame shows deficits as positive; FRED's series, and its limits, have them negative
        bad = {col for col, sid in ids.items()
               if col in df.columns and failed(sid, -df[col] if col == "DEFICIT_PCT_GDP" else df[col])}
        if key == "fiscal" and bad & {"INTEREST", "GDP"} and "INTEREST_PCT_GDP" in df.columns:
            bad.add("INTEREST_PCT_GDP")  # computed from the other two
        if bad:
            out[key] = df.assign(**{col: np.nan for col in bad})
    for key, sid in _SERIES.items():
        if failed(sid, data.get(key)):
            out[key] = data[key].iloc[:0]
    inputs = data.get("model_inputs")
    if inputs:
        out["model_inputs"] = {sid: s.iloc[:0] if failed(sid, s) else s for sid, s in inputs.items()}
    return out, list(problems.values())
