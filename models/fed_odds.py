"""
Odds of each Fed decision, from Fed funds futures and from Kalshi's prediction markets. Pure functions, no fetching.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

import config

OUTCOMES = ("cut 50+", "cut 25", "hold", "hike 25", "hike 50+")
STEP = 0.25  # percentage points


# ---------- futures

def solve_rate_path(month_avg: pd.Series, actual: pd.Series, decisions: pd.DatetimeIndex) -> pd.DataFrame:
    """The rate before and after each decision that futures imply, solving every month together by least squares.

    month_avg: {first of month: implied average rate, %} (100 - price). actual: daily effective rate so far.
    A new rate applies from the day after the decision, so days up to the last actual rate are known, and a decision
    on or after that day is not. Index: decision date. Columns: before, after, error (how much a price error grows in
    the size of the move). A decision the contracts can't pin down is left out."""
    actual, month_avg = actual.dropna().sort_index(), month_avg.dropna().sort_index()
    empty = pd.DataFrame(columns=["before", "after", "error"], index=pd.DatetimeIndex([]), dtype=float)
    if actual.empty or month_avg.empty:
        return empty
    known_to, base = actual.index[-1], float(actual.iloc[-1])
    end = month_avg.index[-1] + pd.offsets.MonthEnd(0)
    unknown = decisions[(decisions >= known_to) & (decisions <= end)].sort_values()
    if unknown.empty:
        return empty

    # One entry per calendar day: the contract it counts toward, and either a known rate or the decision that sets it
    days = pd.date_range(month_avg.index[0], end)
    row = month_avg.index.get_indexer(days.to_period("M").to_timestamp())
    in_force = unknown.searchsorted(days, side="left") - 1  # last undecided meeting before each day; -1 = none yet
    known = actual.iloc[np.clip(actual.index.searchsorted(days, side="right") - 1, 0, None)].to_numpy()
    covered, solve_for = row >= 0, in_force >= 0
    length = np.bincount(row[covered], minlength=len(month_avg))
    A = np.zeros((len(month_avg), len(unknown)))
    np.add.at(A, (row[covered & solve_for], in_force[covered & solve_for]), 1.0)
    A /= length[:, None]
    fixed = covered & ~solve_for
    b = month_avg.to_numpy() - np.bincount(row[fixed], weights=known[fixed], minlength=len(month_avg)) / length

    inverse = np.linalg.pinv(A)
    after = inverse @ b
    before = np.r_[base, after[:-1]]
    size = np.eye(len(unknown)) - np.eye(len(unknown), k=-1)  # turns rates into moves
    pinned = np.abs(size @ inverse @ A - size).max(axis=1) < 1e-6
    out = pd.DataFrame({"before": before, "after": after, "error": np.linalg.norm(size @ inverse, axis=1)}, index=unknown)
    return out[pinned]


def split_move(move: float) -> dict[str, float]:
    """Odds of each outcome for an expected move (percentage points), split between the two nearest 25 bp steps."""
    steps = round(move / STEP, 9)
    low = math.floor(steps)
    odds = dict.fromkeys(OUTCOMES, 0.0)
    for step, p in ((low, 1 - (steps - low)), (low + 1, steps - low)):
        odds[OUTCOMES[min(max(step, -2), 2) + 2]] += p
    return odds


def futures_odds(closes: pd.DataFrame, actual: pd.Series, decisions: pd.DatetimeIndex, day: pd.Timestamp) -> pd.DataFrame:
    """Odds per decision from `day` on, using prices and rates known that day.
    closes: one column per contract, named by the first of its month. Index: decision date; columns: OUTCOMES."""
    recent = closes[(closes.index <= day) & (closes.index > day - config.FUTURES_MAX_AGE)]
    if recent.empty:
        return pd.DataFrame(columns=list(OUTCOMES), index=pd.DatetimeIndex([]), dtype=float)
    prices = recent.ffill().iloc[-1].dropna()
    month_avg = 100 - prices[prices.index >= day.to_period("M").to_timestamp()]
    path = solve_rate_path(month_avg, actual[actual.index <= day], decisions)
    path = path[(path.index >= day) & (path["error"] <= config.FUTURES_MAX_ERROR)]
    moves = path["after"] - path["before"]
    return pd.DataFrame([split_move(m) for m in moves], index=path.index, columns=list(OUTCOMES))


# ---------- Kalshi

def midpoint(bid: float | None, ask: float | None) -> float | None:
    """Middle of the quote, or None if it's unusable: a side missing, crossed, or more than the allowed spread.
    A bid of 0 with a low ask is a real quote (nothing trades below 1 cent); an empty market shows 0 / 1."""
    if bid is None or ask is None or pd.isna(bid) or pd.isna(ask) or not 0 <= bid <= ask <= 1:
        return None
    return (bid + ask) / 2 if round(ask - bid, 6) <= config.KALSHI_MAX_SPREAD else None


def _scaled(raw: dict[str, float]) -> dict[str, float]:
    total = sum(raw.values())
    return {**{o: raw[o] / total for o in OUTCOMES}, "raw_sum": total}


def kalshi_odds(quotes: pd.DataFrame) -> tuple[pd.DataFrame, dict[pd.Timestamp, str]]:
    """(odds per decision, {decision: why it has none}) from one capture of the five-outcome markets.
    Columns: OUTCOMES, then raw_sum (the midpoints' total before scaling to 1). All five outcomes must be usable:
    scaling up the rest would quietly fill the gap."""
    odds, problems = {}, {}
    markets = _mapped(quotes, "outcome")
    for day, group in markets.groupby("decision"):
        mids = {r.outcome: midpoint(r.bid, r.ask) for r in group.itertuples()}
        bad = [o for o in OUTCOMES if mids.get(o) is None]
        if bad or len(group) != len(OUTCOMES):
            problems[day] = f"no usable quote for {', '.join(bad)}" if bad else "duplicate markets"
        elif sum(mids.values()) > 0:
            odds[day] = _scaled(mids)
    return pd.DataFrame(odds.values(), index=pd.DatetimeIndex(list(odds)), columns=[*OUTCOMES, "raw_sum"]), problems


def decision_quotes(quotes: pd.DataFrame) -> pd.DataFrame:
    """The five-outcome markets, with each one's decision and outcome."""
    return _mapped(quotes, "outcome")


def ladder_odds(quotes: pd.DataFrame, decision: pd.Timestamp, upper: float) -> dict[str, float] | None:
    """The same odds from the "rate above X%" markets, for the next decision only: later ones also depend on the
    decisions before them. upper: today's target upper bound. None if a needed level has no usable quote."""
    ladder = _mapped(quotes, "above")
    ladder = ladder[ladder["decision"] == decision]
    mids = {round(r.above, 2): midpoint(r.bid, r.ask) for r in ladder.itertuples()}
    above = [mids.get(round(upper + k * STEP, 2)) for k in (-2, -1, 0, 1)]
    if any(p is None for p in above):
        return None
    edges = [1.0, *above, 0.0]
    # Quotes can be a cent out of order, which would make a bucket slightly negative
    return _scaled({o: max(0.0, edges[i] - edges[i + 1]) for i, o in enumerate(OUTCOMES)})


def _mapped(quotes: pd.DataFrame, field: str) -> pd.DataFrame:
    """The quotes whose saved mapping has `field`, with it and the decision date as columns."""
    if quotes.empty:
        return pd.DataFrame(columns=["bid", "ask", "decision", field])
    raw = [json.loads(r) for r in quotes["raw_json"]]
    keep = [field in r for r in raw]
    out = quotes[keep].copy()
    out[field] = [r[field] for r in raw if field in r]
    out["decision"] = pd.to_datetime(out["event_key"].str.removeprefix("FOMC-"))
    return out


# ---------- comparison

def sources_disagree(a: pd.Series | dict, b: pd.Series | dict) -> bool:
    """True if any outcome's odds differ by more than the allowed gap."""
    return any(round(abs(a[o] - b[o]), 9) > config.FED_ODDS_MAX_GAP for o in OUTCOMES)
