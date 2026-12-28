"""
Historical analogs: the past months most like today, and what followed. Pure functions on models.macro_state's table,
whose rows each hold only what was known then. A result for month t uses rows up to t and nothing later.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

import config

from .macro_state import FEATURES, STATES

HORIZONS = (3, 6, 12)
ANALOGS, STEADY, FREQUENCY, TRANSITION = "Analogs", "State stays the same", "Long-run frequencies", "Usual next state"
METHODS = (ANALOGS, STEADY, FREQUENCY, TRANSITION)


@dataclass
class Analogs:
    picks: pd.DataFrame        # index: month; columns: distance, weight, state
    odds: pd.DataFrame         # index: months ahead; columns: STATES
    effective_sample: float
    nearest: float
    limit: float               # 95th percentile of past months' own nearest distances

    @property
    def no_precedent(self) -> bool:
        return self.nearest > self.limit


def _standardized(history: pd.DataFrame) -> np.ndarray:
    x = history[list(FEATURES)].to_numpy(dtype=float)
    return (x - np.nanmean(x, axis=0)) / np.nanstd(x, axis=0)


def _pick(distance: np.ndarray) -> list[int]:
    """The nearest months, at least the minimum gap apart. Missing distances are skipped."""
    chosen: list[int] = []
    for i in np.argsort(distance, kind="stable"):
        if np.isnan(distance[i]) or len(chosen) == config.ANALOG_COUNT:
            break
        if all(abs(i - j) >= config.ANALOG_MIN_GAP for j in chosen):
            chosen.append(int(i))
    return chosen


def _shares(codes: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Share of each state, ignoring months without one (code -1)."""
    known = codes >= 0
    count = np.bincount(codes[known], weights=None if weights is None else weights[known], minlength=len(STATES))
    return count / count.sum() if count.sum() > 0 else np.full(len(STATES), np.nan)


def _codes(history: pd.DataFrame) -> np.ndarray:
    return pd.Categorical(history["state"], categories=STATES).codes.astype(int)


def _odds_at(x: np.ndarray, codes: np.ndarray) -> tuple[list[int], np.ndarray, np.ndarray, dict[int, np.ndarray]] | None:
    """(picks, their distances, weights, {horizon: state odds}) for the last row, or None without enough past months."""
    last = len(x) - 1
    pool = last - config.ANALOG_EXCLUDE + 1
    if pool <= 0 or np.isnan(x[last]).any():
        return None
    distance = np.sqrt(((x[:pool] - x[last]) ** 2).sum(axis=1))
    picks = _pick(distance)
    if len(picks) < config.ANALOG_COUNT:
        return None
    weights = 1 / (1 + distance[picks])
    weights /= weights.sum()
    return picks, distance[picks], weights, {h: _shares(codes[np.array(picks) + h], weights) for h in HORIZONS}


def find_analogs(history: pd.DataFrame) -> Analogs | None:
    """Analogs for the table's last row."""
    x, codes = _standardized(history), _codes(history)
    result = _odds_at(x, codes)
    if result is None:
        return None
    picks, distance, weights, odds = result
    # Each past month's own nearest match, from either side but not within the excluded span, so it is measured the same way
    gaps = np.sqrt(((x[:, None, :] - x[None, :, :]) ** 2).sum(axis=2))
    n = np.arange(len(x))
    gaps[np.abs(n[:, None] - n[None, :]) < config.ANALOG_EXCLUDE] = np.nan
    own = np.nanmin(gaps[:-1][~np.isnan(gaps[:-1]).all(axis=1)], axis=1)
    table = pd.DataFrame({"distance": distance, "weight": weights, "state": history["state"].to_numpy()[picks]}, index=history.index[picks])
    return Analogs(picks=table, odds=pd.DataFrame(odds, index=list(STATES)).T, effective_sample=float(1 / (weights ** 2).sum()),
                   nearest=float(distance.min()), limit=float(np.percentile(own, 95)))


def later_outcomes(history: pd.DataFrame, picks: pd.DatetimeIndex, stocks: pd.Series | None) -> pd.DataFrame:
    """What followed each pick. Columns: (measure, months ahead). Percent for stocks and oil, points for the others.
    stocks: daily S&P 500 closes."""
    table = history[["ten_year", "unemployment", "oil"]].copy()
    if stocks is not None and not stocks.empty:
        table["stocks"] = stocks.sort_index().asof(table.index) if stocks.index[0] <= table.index[0] else np.nan
    at = history.index.get_indexer(picks)
    out = {}
    for name in ("stocks", "ten_year", "unemployment", "oil"):
        if name not in table:
            continue
        v = table[name].to_numpy(dtype=float)
        for h in HORIZONS:
            now, later = v[at], v[at + h]
            out[name, h] = 100 * (later / now - 1) if name in ("stocks", "oil") else later - now
    return pd.DataFrame(out, index=picks)


def backtest(history: pd.DataFrame) -> pd.DataFrame:
    """Walk forward a month at a time. One row per forecast month, horizon and method, with its Brier score and log loss.
    For each month, everything is recalculated from the rows up to it."""
    codes, rows = _codes(history), []
    for t in range(config.ANALOG_EXCLUDE, len(history)):
        if codes[t] < 0:
            continue
        past = codes[:t + 1]
        result = _odds_at(_standardized(history.iloc[:t + 1]), past)
        if result is None:
            continue
        frequency = _shares(past)
        for h in HORIZONS:
            if t + h >= len(history) or codes[t + h] < 0:
                continue
            same = np.flatnonzero(past[:t + 1 - h] == past[t])
            usual = _shares(past[same + h]) if len(same) else frequency
            actual = np.eye(len(STATES))[codes[t + h]]
            forecasts = {ANALOGS: result[3][h], STEADY: np.eye(len(STATES))[codes[t]], FREQUENCY: frequency,
                         TRANSITION: frequency if np.isnan(usual).any() else usual}
            for method, p in forecasts.items():
                rows.append({"month": history.index[t], "horizon": h, "method": method, "approximate": bool(history["approximate"].iloc[t]),
                             "brier": float(((p - actual) ** 2).sum()), "log_loss": float(-np.log(max(0.01, p @ actual)))})
    return pd.DataFrame(rows, columns=["month", "horizon", "method", "approximate", "brier", "log_loss"])


def score_table(scores: pd.DataFrame) -> pd.DataFrame:
    """Average scores by data type, horizon and method, with the number of months forecast."""
    if scores.empty:
        return pd.DataFrame(columns=["approximate", "horizon", "method", "brier", "log_loss", "months"])
    out = scores.groupby(["approximate", "horizon", "method"], sort=False)[["brier", "log_loss"]].mean()
    out["months"] = scores.groupby(["approximate", "horizon", "method"], sort=False).size()
    return out.reset_index()


def beats_baselines(table: pd.DataFrame) -> dict[int, bool]:
    """{horizon: analogs scored better than both of the plan's baselines, on every kind of data}."""
    brier = table.pivot(index=["horizon", "approximate"], columns="method", values="brier")
    if brier.empty:
        return {}
    wins = (brier[ANALOGS] < brier[STEADY]) & (brier[ANALOGS] < brier[FREQUENCY])
    return wins.groupby(level="horizon").all().to_dict()
