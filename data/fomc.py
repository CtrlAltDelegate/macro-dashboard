"""
Fed decision dates (data/fomc_calendar.csv), 1994 on. Dates and projections are from federalreserve.gov; targets are
FRED's DFEDTAR, then DFEDTARL / DFEDTARU.

decision_date is the day the decision was announced. Unscheduled rows are only the moves made between meetings; calls
that changed nothing are left out. Future dates are the Fed's tentative ones, with targets blank until known.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

CALENDAR = Path(__file__).with_name("fomc_calendar.csv")


def load_fomc_calendar() -> pd.DataFrame:
    return pd.read_csv(CALENDAR, parse_dates=["decision_date"])


def scheduled_decisions() -> pd.DatetimeIndex:
    cal = load_fomc_calendar()
    return pd.DatetimeIndex(cal.loc[cal["scheduled"], "decision_date"])
