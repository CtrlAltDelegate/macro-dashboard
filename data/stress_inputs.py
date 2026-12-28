"""
Inputs for the stress tests: the private holdings file, the editable scenarios, and the factor history.

Holdings are personal. They are read here, shown in the stress-test section, and go nowhere else: not to logs, the AI, the
PDF, chart exports or the brief. Error messages name the row, never what is in it.
"""
from __future__ import annotations

import csv
import sqlite3
from pathlib import Path

import pandas as pd
import yaml

import config
from models.stress import COLUMNS, FACTORS, Position

from . import store

HOLDINGS = "holdings.csv"
SCENARIOS = config.PROJECT_ROOT / "scenarios.yaml"
FIELDS = ("ticker", "type", "quantity", "multiplier", "right", "strike", "expiry", "implied_vol")
KINDS = ("stock", "etf", "crypto", "option", "cash")
_FACTOR_SERIES = {"us2y": "DGS2", "us10y": "DGS10", "baa_spread": "BAA10Y", "wti": "DCOILWTICO", "dollar": "DTWEXBGS",
                  "bitcoin": "CBBTCUSD", "vix": "VIXCLS"}
REFERENCE_BASKET = {"SPY": "etf", "RSP": "etf", "TLT": "etf", "HYG": "etf", "XLE": "etf", "GLD": "etf", "BTC-USD": "crypto"}
REFERENCE_VALUE = 100_000


def _number(row: dict, field: str, default: float | None = None) -> float:
    text = (row.get(field) or "").strip().replace(",", "").replace("$", "")
    if not text and default is not None:
        return default
    try:
        number = float(text)
    except ValueError:
        raise ValueError(f"{field} must be a number") from None
    if number != number or abs(number) == float("inf"):
        raise ValueError(f"{field} must be a number")
    return number


def _position(row: dict, today: pd.Timestamp) -> Position:
    ticker, kind = (row.get("ticker") or "").strip().upper(), (row.get("type") or "").strip().lower()
    if kind not in KINDS:
        raise ValueError(f"type must be one of {', '.join(KINDS)}")
    if not ticker:
        if kind != "cash":
            raise ValueError("ticker is missing")
        ticker = "CASH"
    if kind == "crypto" and "-" not in ticker:
        ticker += "-USD"  # Yahoo's name: plain BTC is a fund
    quantity = _number(row, "quantity")
    if kind != "option":
        return Position("Cash" if kind == "cash" else ticker, ticker, kind, quantity, 1.0 if kind == "cash" else _number(row, "multiplier", 1.0))
    right = {"c": "call", "p": "put"}.get((row.get("right") or "").strip().lower()[:1])
    if right is None:
        raise ValueError("right must be call or put")
    strike, vol = _number(row, "strike"), _number(row, "implied_vol")
    if strike <= 0:
        raise ValueError("strike must be above 0")
    if not 0.01 <= vol <= 5:
        raise ValueError("implied_vol must be a decimal, such as 0.25 for 25%")
    expiry = pd.to_datetime((row.get("expiry") or "").strip(), format="%Y-%m-%d", errors="coerce")
    if pd.isna(expiry):
        raise ValueError("expiry must look like 2027-06-18")
    if expiry <= today:
        raise ValueError("this option has expired; remove the row")
    return Position(f"{ticker} {strike:g} {right} {expiry:%b %d, %Y}", ticker, kind, quantity, _number(row, "multiplier", 100.0),
                    right, strike, expiry, vol)


def load_holdings(folder: Path, today: pd.Timestamp) -> tuple[list[Position], list[str]] | None:
    """(positions, one message per unusable row), or None if there is no holdings file."""
    path = folder / HOLDINGS
    if not path.is_file():
        return None
    positions, problems, used = [], [], {}
    with path.open(encoding="utf-8-sig", newline="") as f:  # utf-8-sig: Excel starts its files with a marker
        reader = csv.DictReader(f)
        reader.fieldnames = [(name or "").strip().lower() for name in reader.fieldnames or []]
        missing = [field for field in ("ticker", "type", "quantity") if field not in reader.fieldnames]
        if missing:
            return [], [f"The first line must name the columns: {', '.join(FIELDS)}. Missing: {', '.join(missing)}."]
        for row in reader:
            if not any(v.strip() for v in row.values() if isinstance(v, str)):
                continue
            try:
                p = _position(row, today)
            except ValueError as e:
                problems.append(f"Row {reader.line_num}: {e}.")
                continue
            used[p.label] = used.get(p.label, 0) + 1
            if used[p.label] > 1:  # two lots of the same thing stay separate
                p = Position(**{**p.__dict__, "label": f"{p.label} ({used[p.label]})"})
            positions.append(p)
    return positions, problems


def reference_basket(closes: dict[str, pd.Series]) -> list[Position]:
    """The stand-in when there is no holdings file: equal dollars in seven broad funds and Bitcoin."""
    each = REFERENCE_VALUE / len(REFERENCE_BASKET)
    return [Position(t, t, kind, each / float(closes[t].iloc[-1])) for t, kind in REFERENCE_BASKET.items() if t in closes]


def load_scenarios(path: Path = SCENARIOS) -> tuple[dict[str, dict[str, float]], dict[str, tuple[pd.Timestamp, pd.Timestamp]]]:
    """({scenario: stated moves}, {replay: (start, end)}) from scenarios.yaml. Raises ValueError naming what is wrong."""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError:
        raise ValueError(f"{path.name} isn't valid YAML") from None
    scenarios, replays = {}, {}
    for name, moves in (raw.get("scenarios") or {}).items():
        unknown = set(moves) - set(FACTORS)
        if unknown:
            raise ValueError(f"{path.name}, {name}: unknown factor {', '.join(sorted(unknown))}")
        stated = {k: v for k, v in moves.items() if v != "auto"}
        if not stated or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in stated.values()):
            raise ValueError(f"{path.name}, {name}: each move must be a number or auto, with at least one number")
        scenarios[str(name)] = {k: float(v) for k, v in stated.items()}
    for name, dates in (raw.get("replays") or {}).items():
        start, end = (pd.to_datetime(dates.get(k), errors="coerce") for k in ("start", "end"))
        if pd.isna(start) or pd.isna(end) or start >= end:
            raise ValueError(f"{path.name}, {name}: needs a start date and a later end date")
        replays[str(name)] = (start, end)
    return scenarios, replays


def fresh_prices(closes: dict[str, pd.Series], today: pd.Timestamp) -> dict[str, pd.Series]:
    """Only the tickers that traded in the past week: an old price would quietly misstate what a position is worth."""
    return {t: s for t, s in closes.items() if today - s.index[-1] <= pd.Timedelta(days=7)}


def load_factor_levels(conn: sqlite3.Connection, stocks: pd.Series) -> pd.DataFrame:
    """Daily levels of the seven factors and the VIX, gaps left as gaps. stocks: S&P 500 closes."""
    levels = {name: store.read_series(conn, sid) for name, sid in _FACTOR_SERIES.items()}
    return pd.DataFrame({"sp500": stocks, **levels}).sort_index()[list(COLUMNS)]
