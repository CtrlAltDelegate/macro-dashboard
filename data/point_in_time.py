"""
What was known on a given date: `PointInTime.as_of(series_id, date)` returns only values published by then.

Revised series use FRED's vintages. Before a series' first vintage, today's values are used with a realistic publication
delay, and the result is marked approximate. Market rates and prices aren't revised, so they only need a delay.
"""
from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd

import config

from . import store

# Days from the end of the period to the usual release, rounded up. Used only where there is no vintage.
RELEASE_DELAY = {"UNRATE": 10, "CPIAUCSL": 20, "CPILFESL": 20, "PCEPILFE": 35, "GDPC1": 35, "PERMIT": 25, "ICSA": 6,
                 "NROU": 60}
# FRED dates monthly averages on the 1st, but the average isn't known until the month is over
MONTHLY_AVERAGES = ("FEDFUNDS", "GS10", "TB3MS", "BAA", "WTISPLC")
_PERIOD_END = {"GDPC1": pd.offsets.QuarterEnd(0), "NROU": pd.offsets.QuarterEnd(0), "ICSA": pd.Timedelta(0)}  # claims are dated by the week's last day


class PointInTime:
    def __init__(self, values: dict[str, pd.Series], vintages: dict[str, pd.DataFrame]):
        """values: today's version of each series. vintages: {series: obs_date, value, realtime_start, realtime_end}."""
        self._vintages, self._known, self.first_vintage = {}, {}, {}
        for sid, df in vintages.items():
            if df.empty:
                continue
            df = df.sort_values(["obs_date", "realtime_start"], ignore_index=True)
            self._vintages[sid] = tuple(df[c].to_numpy() for c in ("obs_date", "value", "realtime_start", "realtime_end"))
            self.first_vintage[sid] = df["realtime_start"].min()
        for sid, s in values.items():
            s = s.dropna()
            if sid in RELEASE_DELAY:
                known = s.index + _PERIOD_END.get(sid, pd.offsets.MonthEnd(0)) + pd.Timedelta(days=RELEASE_DELAY[sid])
            elif sid in MONTHLY_AVERAGES:
                known = s.index + pd.offsets.MonthEnd(0) + pd.offsets.BDay(1)
            else:
                known = s.index + pd.offsets.BDay(1)
            self._known[sid] = (s.index.to_numpy(), s.to_numpy(dtype=float), known.to_numpy())

    def has(self, series_id: str) -> bool:
        return series_id in self._known and len(self._known[series_id][0]) > 0

    def is_approximate(self, series_id: str, date: pd.Timestamp) -> bool:
        """True if a revised series has no vintage yet on that date."""
        return series_id in RELEASE_DELAY and not (series_id in self.first_vintage and date >= self.first_vintage[series_id])

    def as_of(self, series_id: str, date: pd.Timestamp) -> pd.Series:
        """The series as published by the end of `date`."""
        dates, values = self.arrays(series_id, date)
        return pd.Series(values, index=pd.DatetimeIndex(dates), dtype=float)

    def arrays(self, series_id: str, date: pd.Timestamp) -> tuple[np.ndarray, np.ndarray]:
        """as_of() as plain (dates, values), for callers that ask thousands of times."""
        if series_id in config.REWRITTEN_SERIES:
            raise ValueError(f"{series_id}'s publisher rewrites its history, so its past values weren't known at the time")
        if series_id in self.first_vintage and not self.is_approximate(series_id, date):
            obs, value, start, end = self._vintages[series_id]
            day = np.datetime64(date)
            live = (start <= day) & (end >= day) & ~np.isnan(value)
            return obs[live], value[live]
        if series_id not in self._known:
            return np.array([], dtype="datetime64[ns]"), np.array([], dtype=float)
        dates, values, known = self._known[series_id]
        live = known <= np.datetime64(date)
        return dates[live], values[live]


def load(conn: sqlite3.Connection, series_ids: list[str]) -> PointInTime:
    return PointInTime({sid: store.read_series(conn, sid) for sid in series_ids},
                       {sid: store.read_vintages(conn, sid) for sid in series_ids if sid in RELEASE_DELAY})
