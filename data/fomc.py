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


def decision_table(lower: pd.Series, upper: pd.Series) -> pd.DataFrame:
    """Every decision so far with its targets before and after, oldest first. The calendar's blanks are filled from FRED's target
    range (lower, upper: DFEDTARL and DFEDTARU), where a new target starts the day after the decision. A change FRED shows that
    the calendar has no decision for is added as an unscheduled move."""
    cal, day = load_fomc_calendar(), pd.Timedelta(days=1)
    lower, upper = lower.dropna(), upper.dropna()
    if not lower.empty and not upper.empty:
        for i, decided in cal.loc[cal["target_upper_after"].isna(), "decision_date"].items():
            for name, s in (("lower", lower), ("upper", upper)):
                before, after = s[s.index < decided], s[s.index > decided]
                if len(before) and len(after):
                    cal.loc[i, [f"target_{name}_before", f"target_{name}_after"]] = before.iloc[-1], after.iloc[0]
        last_checked = load_fomc_calendar().dropna(subset="target_upper_after")["decision_date"].max()
        moved = upper.index[(upper.diff().fillna(0) != 0) & (upper.index > last_checked + day)]
        extra = [{"decision_date": d - day, "scheduled": False, "has_projections": False,
                  "target_lower_before": lower[lower.index < d].iloc[-1], "target_upper_before": upper[upper.index < d].iloc[-1],
                  "target_lower_after": lower[lower.index >= d].iloc[0], "target_upper_after": upper[d]}
                 for d in moved if not cal["decision_date"].isin([d - day, d]).any()]
        if extra:
            cal = pd.concat([cal, pd.DataFrame(extra)])
    known = cal.dropna(subset=["target_lower_before", "target_upper_before", "target_lower_after", "target_upper_after"])
    return known.sort_values("decision_date", ignore_index=True)
