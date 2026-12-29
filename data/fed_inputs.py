"""Reads the private archive for the Fed odds, the Fed model and the forecast log. Shared by the dashboard and the collector."""
from __future__ import annotations

import sqlite3

import pandas as pd

import config
from models.fed_model import INPUTS
from models.fed_view import FedOdds, build_fed_view

from . import point_in_time, store
from .fomc import decision_table, scheduled_decisions
from .market_data import fed_futures_month


def fed_day(now: pd.Timestamp) -> pd.Timestamp:
    """The date in Washington."""
    return now.tz_convert("America/New_York").tz_localize(None).normalize()


def load_view(conn: sqlite3.Connection, now: pd.Timestamp, history_days: int = 90) -> FedOdds:
    """Odds from futures and Kalshi. now: UTC."""
    tickers = [t for t, in conn.execute("SELECT DISTINCT series_id FROM observations WHERE source = 'yahoo'") if t.startswith("ZQ")]
    closes = pd.DataFrame({fed_futures_month(t): store.read_series(conn, t) for t in tickers}).sort_index()
    captures = store.read_daily_quotes(conn, "kalshi", (now - pd.Timedelta(days=history_days)).isoformat())
    return build_fed_view(closes, store.read_series(conn, "DFF"), store.read_series(conn, "DFEDTARU"), captures, scheduled_decisions(), now,
                          history_days)


def load_decisions(conn: sqlite3.Connection) -> pd.DataFrame:
    return decision_table(store.read_series(conn, "DFEDTARL"), store.read_series(conn, "DFEDTARU"))


def load_model_source(conn: sqlite3.Connection) -> point_in_time.PointInTime | None:
    """The model's inputs as they were known at the time, or None until the collector has saved them all."""
    source = point_in_time.load(conn, list(INPUTS))
    ready = all(sid in source.first_vintage for sid in ("PCEPILFE", "UNRATE", "NROU")) and all(source.has(sid) for sid in INPUTS)
    return source if ready else None
