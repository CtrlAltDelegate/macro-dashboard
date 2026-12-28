"""
Macro state: what kind of economy this is (growth and inflation, each above or below its long-run norm). The 0-100
Market Risk Level answers a different question: how stressed markets are.

Every row uses only what had been published by that month's end, so later data can't change it. Its z-scores (z_long)
compare with all history up to then, unlike the Economic Risk Index's 3-year ones.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

import config

STATES = ("Expansion", "Overheating", "Slowdown", "Stagflation")
INPUTS = ("UNRATE", "PERMIT", "ICSA", "CPILFESL", "CPIAUCSL", "FEDFUNDS", "GS10", "TB3MS", "BAA", "WTISPLC")
FEATURES = ("growth", "inflation", "real_rate", "fed_funds_6m", "curve", "credit", "oil_yoy", "unemployment")


# Monthly data is held as plain arrays, one slot per calendar month from 1900 to the month in question, NaN where there is
# no reading. Pandas' date handling is too slow to repeat for every month of history.
def _month_number(dates: np.ndarray) -> np.ndarray:
    return dates.astype("datetime64[M]").astype(int) + 70 * 12


def monthly(dates: np.ndarray, values: np.ndarray, date: pd.Timestamp) -> np.ndarray:
    """One value per month up to `date`'s month; months with no reading stay missing."""
    out = np.full((date.year - 1900) * 12 + date.month, np.nan)
    out[_month_number(dates)] = values
    return out


def monthly_claims(week_ends: np.ndarray, values: np.ndarray, date: pd.Timestamp) -> np.ndarray:
    """Average weekly claims, for months whose weeks (ending on Saturdays) are all in."""
    out = monthly(week_ends[:0], values[:0], date)
    if not len(values):
        return out
    month = _month_number(week_ends)
    count = np.bincount(month, minlength=len(out))
    out[count > 0] = np.bincount(month, weights=values, minlength=len(out))[count > 0] / count[count > 0]
    if _month_number(week_ends[-1:] + np.timedelta64(7, "D"))[0] == month[-1]:
        out[month[-1]] = np.nan  # another week of this month is still to come
    return out


def change(a: np.ndarray, months: int, pct: bool = False) -> np.ndarray:
    """Change over `months`, missing if either end is."""
    before = np.r_[np.full(months, np.nan), a[:-months]]
    return 100 * (a / before - 1) if pct else a - before


def latest(a: np.ndarray) -> float:
    """The last reading, or NaN if it's too old to use."""
    recent = a[-1 - config.STATE_MAX_AGE_MONTHS:]
    recent = recent[~np.isnan(recent)]
    return float(recent[-1]) if len(recent) else np.nan


def z_long(a: np.ndarray) -> float:
    """How unusual the latest reading is against all history up to it, limited to +/-3. NaN before enough history."""
    known = a[~np.isnan(a)]
    if len(known) < config.Z_LONG_MIN_MONTHS or np.isnan(latest(a)) or not known.std(ddof=1) > 0:
        return np.nan
    return float(np.clip((known[-1] - known.mean()) / known.std(ddof=1), -3, 3))


def sahm(unemployment: np.ndarray) -> float:
    """3-month average unemployment above its low of the previous 12 months, in points. One missing month is allowed."""
    if np.isnan(latest(unemployment)):
        return np.nan
    u = unemployment[:np.flatnonzero(~np.isnan(unemployment))[-1] + 1][-15:]
    known = ~np.isnan(u)
    total, count = np.convolve(np.where(known, u, 0), np.ones(3), "valid"), np.convolve(known, np.ones(3), "valid")
    average = total[count >= 2] / count[count >= 2]
    return float(average[-1] - average[:-1].min()) if len(average) >= 12 else np.nan


def classify(growth: float, inflation: float) -> str | None:
    if np.isnan(growth) or np.isnan(inflation):
        return None
    if growth >= 0:
        return "Overheating" if inflation >= 0 else "Expansion"
    return "Stagflation" if inflation >= 0 else "Slowdown"


def state_as_of(arrays: Callable[[str, pd.Timestamp], tuple[np.ndarray, np.ndarray]], date: pd.Timestamp) -> dict:
    """Every measure as known on `date`. arrays: PointInTime.arrays. A series whose latest reading is too old counts as missing."""
    m = {sid: (monthly_claims if sid == "ICSA" else monthly)(*arrays(sid, date), date) for sid in INPUTS}
    growth = np.mean([-z_long(change(m["UNRATE"], 12)), z_long(change(m["PERMIT"], 12, pct=True)),
                      -z_long(change(m["ICSA"], 12, pct=True))])
    inflation = z_long(change(m["CPILFESL"], 12, pct=True))
    credit, sahm_gap = z_long(m["BAA"] - m["GS10"]), sahm(m["UNRATE"])
    return {
        "growth": float(growth), "inflation": inflation,
        "real_rate": latest(m["FEDFUNDS"]) - latest(change(m["CPIAUCSL"], 12, pct=True)), "fed_funds_6m": latest(change(m["FEDFUNDS"], 6)),
        "curve": latest(m["GS10"] - m["TB3MS"]), "credit": credit, "oil_yoy": latest(change(m["WTISPLC"], 12, pct=True)),
        "unemployment": latest(m["UNRATE"]),
        "sahm": sahm_gap, "ten_year": latest(m["GS10"]), "oil": latest(m["WTISPLC"]),
        "state": classify(growth, inflation),
        "stress": bool(credit >= config.STRESS_CREDIT_Z or sahm_gap >= config.STRESS_SAHM),
        "borderline": bool(abs(growth) < config.STATE_BORDERLINE or abs(inflation) < config.STATE_BORDERLINE),
    }


def state_history(source, end: pd.Timestamp, start: str = "1968-01-31") -> pd.DataFrame:
    """One row per month end (plus `end` itself), from the first month with every measure. source: a PointInTime.
    `approximate` marks rows that rest on any series before its first vintage."""
    dates = pd.date_range(start, end, freq="ME")
    if not len(dates) or dates[-1] != end:
        dates = dates.append(pd.DatetimeIndex([end]))
    rows = pd.DataFrame([state_as_of(source.arrays, d) for d in dates], index=dates)
    rows["approximate"] = [any(source.is_approximate(sid, d) for sid in INPUTS) for d in dates]
    complete = rows[list(FEATURES)].notna().all(axis=1)
    return rows.loc[complete.idxmax():] if complete.any() else rows.iloc[:0]
