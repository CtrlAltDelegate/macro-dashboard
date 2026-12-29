"""What the Scenarios tab's Fed odds section shows, built from the archive's contents. Pure functions."""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

import config

from .fed_odds import OUTCOMES, decision_quotes, futures_odds, kalshi_odds, ladder_odds, sources_disagree

FUTURES, KALSHI, LADDER = "Futures", "Kalshi", "Kalshi rate levels"


@dataclass
class FedOdds:
    odds: dict[pd.Timestamp, dict[str, dict]] = field(default_factory=dict)   # {decision: {source: odds}}
    history: dict[str, dict[pd.Timestamp, pd.DataFrame]] = field(default_factory=dict)  # {source: {day: odds}}
    notes: list[str] = field(default_factory=list)                            # what is missing, and why
    quotes: dict[pd.Timestamp, dict[str, tuple]] = field(default_factory=dict)  # {decision: {outcome: Kalshi (yes bid, yes ask)}}
    futures_date: pd.Timestamp | None = None
    kalshi_time: pd.Timestamp | None = None

    def disagree(self, decision: pd.Timestamp) -> bool:
        row = self.odds.get(decision, {})
        return FUTURES in row and KALSHI in row and sources_disagree(row[FUTURES], row[KALSHI])


def build_fed_view(closes: pd.DataFrame, actual: pd.Series, upper: pd.Series, captures: dict[pd.Timestamp, pd.DataFrame],
                   decisions: pd.DatetimeIndex, now: pd.Timestamp, history_days: int = 90) -> FedOdds:
    """closes: Fed funds futures, one column per contract month. actual: DFF. upper: DFEDTARU. captures: {UTC time:
    Kalshi quotes}, one per day. now: UTC. A source that is missing or stale is left out and explained in `notes`."""
    view = FedOdds(history={FUTURES: {}, KALSHI: {}})
    today = now.tz_convert("America/New_York").tz_localize(None).normalize()  # the Fed's date

    if closes.empty or actual.empty:
        view.notes.append("Futures: no saved prices yet.")
    else:
        view.futures_date = closes.index[-1]
        for day in closes.index[closes.index >= today - pd.Timedelta(days=history_days)]:
            # The rate for a day is published the next working day, so that day's traders only had earlier ones
            view.history[FUTURES][day] = futures_odds(closes, actual[actual.index < day], decisions, day)
        if today - view.futures_date > config.FUTURES_MAX_AGE:
            view.notes.append(f"Futures: the last saved price is from {view.futures_date:%b %d, %Y}, too old to use.")
        else:
            current = futures_odds(closes, actual, decisions, view.futures_date)
            _add(view, FUTURES, current[current.index >= today])
            if current.empty:
                view.notes.append("Futures: not enough contracts to work out any decision.")

    if not captures:
        view.notes.append("Kalshi: no saved quotes yet.")
        return view
    problems: dict[pd.Timestamp, str] = {}
    for time, quotes in captures.items():
        day = time.tz_convert("America/New_York").tz_localize(None).normalize()
        view.history[KALSHI][day], problems = kalshi_odds(quotes)
    view.kalshi_time = max(captures)
    latest = captures[view.kalshi_time]
    if now - view.kalshi_time > config.KALSHI_MAX_AGE:
        view.notes.append(f"Kalshi: the last saved quotes are from {view.kalshi_time.tz_convert('America/New_York'):%b %d, %I:%M %p} ET, "
                          "over 24 hours old.")
        return view
    current = view.history[KALSHI][day]
    _add(view, KALSHI, current[current.index.isin(decisions) & (current.index >= today)])
    for r in decision_quotes(latest).itertuples():
        if r.decision in view.odds and KALSHI in view.odds[r.decision]:
            view.quotes.setdefault(r.decision, {})[r.outcome] = (r.bid, r.ask)
    for decision, reason in problems.items():
        if decision in decisions:
            view.notes.append(f"Kalshi: {decision:%b %d, %Y} left out ({reason}).")
    last_known = decisions.max()
    unlisted = [d for d in current.index if d not in decisions and d <= pd.Timestamp(last_known.year, 12, 31)]
    for decision in unlisted:
        view.notes.append(f"Kalshi: its {decision:%b %d, %Y} market is left out, because the Fed's calendar has no decision that day.")
    upcoming = decisions[decisions >= today]
    past = decisions[decisions < today]
    # The ladder needs today's target, so skip it until the last decision shows up there
    if len(upcoming) and not upper.empty and (past.empty or upper.index[-1] > past[-1]):
        ladder = ladder_odds(latest, upcoming[0], float(upper.iloc[-1]))
        if ladder:
            view.odds.setdefault(upcoming[0], {})[LADDER] = ladder
    view.odds = dict(sorted(view.odds.items()))
    return view


def _add(view: FedOdds, source: str, odds: pd.DataFrame) -> None:
    for decision, row in odds.iterrows():
        view.odds.setdefault(decision, {})[source] = row.to_dict()


def odds_table(view: FedOdds) -> pd.DataFrame:
    """One row per decision and source, odds in percent, with the change in the hold odds over a week (points)."""
    rows = []
    for decision, sources in view.odds.items():
        for source, odds in sources.items():
            rows.append({"Decision": f"{decision:%b %d, %Y}", "Source": source, **{o: 100 * odds[o] for o in OUTCOMES},
                         "Hold, 1-week change": _week_change(view.history.get(source, {}), decision),
                         "Raw sum": odds.get("raw_sum")})
    return pd.DataFrame(rows)


def odds_history(view: FedOdds, source: str, decision: pd.Timestamp, outcome: str) -> pd.Series:
    """One outcome's odds (0-1) by day; days without a usable quote are absent."""
    days = {day: odds.at[decision, outcome] for day, odds in view.history.get(source, {}).items() if decision in odds.index}
    return pd.Series(days, dtype=float).sort_index()


def _week_change(history: dict[pd.Timestamp, pd.DataFrame], decision: pd.Timestamp) -> float | None:
    hold = pd.Series({d: o.at[decision, "hold"] for d, o in history.items() if decision in o.index}, dtype=float).sort_index()
    if hold.empty:
        return None
    before = hold[hold.index <= hold.index[-1] - pd.Timedelta(days=7)]
    if before.empty or hold.index[-1] - before.index[-1] > pd.Timedelta(days=12):
        return None
    return 100 * (hold.iloc[-1] - before.iloc[-1])
