"""
Which parts of the stock market are unusually strong or weak: each area's three-month return against the S&P 500, ranked
against its own past. It describes where things stand. It is not a forecast: from 1999 to 2026 the three strongest sectors
beat the average sector over the next quarter only 45% of the time.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

import config

WINDOW = 63           # trading days, about three months
HISTORY = 2520        # readings ranked against, about ten years
MIN_HISTORY = 500
UNUSUAL = 80          # stronger than this % of its past, or weaker than this %
SHOWN = 3
BROAD_GAP = 2.0       # points between the average stock and the index before it is worth a remark
MAX_AGE_DAYS = 5      # covers a long weekend
INDEX, AVERAGE_STOCK = "SPY", "RSP"
DEFENSIVE = {"Utilities", "Consumer staples", "Health care"}


@dataclass
class Area:
    name: str
    versus_index: float   # % over the window
    rank: float           # % of its past readings that were lower
    history: str          # "10 years", or "8 years" for a younger fund


@dataclass
class MarketAreas:
    as_of: pd.Timestamp
    index_change: float
    average_change: float | None
    strong: list[Area]
    weak: list[Area]
    not_loaded: list[str] = field(default_factory=list)


def last_close(now: pd.Timestamp) -> pd.Timestamp:
    """The latest day whose close is final. Yahoo shows a half-finished day while the market is open."""
    now = now.tz_convert("America/New_York").tz_localize(None)
    return now.normalize() - pd.Timedelta(days=0 if now.hour >= 17 else 1)


def _change(s: pd.Series) -> pd.Series:
    return (s / s.shift(WINDOW) - 1).dropna() * 100


def find_areas(closes: dict[str, pd.Series], through: pd.Timestamp, day: pd.Timestamp) -> MarketAreas | None:
    """None if the S&P 500 fund is missing or its last price is old. An area without a price for the same day is left out and named."""
    index = closes.get(INDEX)
    index = index[index.index <= through].dropna() if index is not None else pd.Series(dtype=float)
    if len(index) <= WINDOW or (day - index.index[-1]).days > MAX_AGE_DAYS:
        return None

    def aligned(ticker: str) -> pd.Series | None:
        s = closes.get(ticker)
        s = s.reindex(index.index) if s is not None else None
        return s.ffill(limit=3) if s is not None and pd.notna(s.iloc[-1]) else None

    areas, not_loaded = [], []
    for ticker, name in config.MARKET_AREAS.items():
        s = aligned(ticker)
        past = _change(s / index).tail(HISTORY) if s is not None else pd.Series(dtype=float)
        if len(past) < MIN_HISTORY or past.index[-1] != index.index[-1]:
            not_loaded.append(name)
            continue
        areas.append(Area(name, float(past.iloc[-1]), float((past.iloc[:-1] < past.iloc[-1]).mean() * 100), f"{round(len(past) / 252)} years"))
    average = aligned(AVERAGE_STOCK)
    average = _change(average) if average is not None else pd.Series(dtype=float)
    strong = sorted((a for a in areas if a.rank >= UNUSUAL and a.versus_index > 0), key=lambda a: (-a.rank, -a.versus_index))
    weak = sorted((a for a in areas if a.rank <= 100 - UNUSUAL and a.versus_index < 0), key=lambda a: (a.rank, a.versus_index))
    return MarketAreas(index.index[-1], float(_change(index).iloc[-1]), float(average.iloc[-1]) if len(average) else None,
                       strong[:SHOWN], weak[:SHOWN], not_loaded)


def _describe(a: Area, strong: bool) -> str:
    share = a.rank if strong else 100 - a.rank
    word = "strong" if strong else "weak"
    how = f"{word}est in {a.history}" if share >= 99.95 else f"{word}er than {min(99, int(share))}% of the past {a.history}"
    return f"{a.name} {a.versus_index:+.1f}% ({how})"


def _direction(change: float) -> str:
    return "flat" if abs(change) < 0.05 else f"{'up' if change > 0 else 'down'} {abs(change):.1f}%"


def areas_text(m: MarketAreas) -> str:
    """The section as plain lines, written by rule."""
    lines = [f"Three-month moves compared with the S&P 500, through {m.as_of:%b} {m.as_of.day}."]
    if m.strong or m.weak:
        for label, areas, strong in (("Strong", m.strong, True), ("Weak", m.weak, False)):
            lines.append(f"{label}: " + ("; ".join(_describe(a, strong) for a in areas) or "nothing unusual") + ".")
    else:
        lines.append("Nothing stands out: every area is within its normal range.")
    says = f"The S&P 500 is {_direction(m.index_change)}"
    if m.average_change is not None:
        gap = m.average_change - m.index_change
        says += f" and the average stock in it is {_direction(m.average_change)}, so " + (
            "the biggest companies are doing worse than the rest" if gap >= BROAD_GAP else
            "the index is leaning on its biggest companies" if gap <= -BROAD_GAP else "big and small names are moving together")
    says += "."
    for areas, meaning in ((m.strong, "lead, which often goes with caution"), (m.weak, "lag, which often goes with confidence")):
        names = [a.name for a in areas if a.name in DEFENSIVE]
        if len(names) >= 2:
            says += f" Defensive areas ({', '.join(names)}) {meaning}."
    lines.append(says)
    if m.not_loaded:
        lines.append(f"Could not load: {', '.join(m.not_loaded)}.")
    lines.append("This shows where things stand, not what comes next.")
    return "\n".join(lines)
