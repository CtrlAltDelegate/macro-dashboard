"""
"What changed" — the dashboard's key signals compared with a reference date.

Changes are computed from the data itself (value now vs. value as of the reference date), so they work
anywhere — no stored snapshots. Each move is also scored against that series' typical move over the
same horizon, so the strip can lead with what is genuinely unusual.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .liquidity import compute_net_liquidity
from .timeseries import change_over


@dataclass
class Signal:
    label: str
    series: pd.Series
    unit: str                      # "%" level in percent (moves in bp), "pct" (moves in %), "pts" (moves in points), "k" (thousands), "score" (whole points)
    higher_is_worse: bool | None   # None = direction is neither good nor bad
    fmt: str = "{:.2f}"            # format for the current value
    lag_days: int = 0              # typical days from observation date to publication (see PUBLICATION_LAG)


@dataclass
class SignalChange:
    label: str
    now: float
    then: float
    delta: float          # bp for unit "%", % for "pct", points for "pts"
    unit: str
    zscore: float | None  # delta / typical move over the same horizon
    worse: bool | None    # True = moved in the risk-increasing direction
    as_of: pd.Timestamp
    fmt: str
    then_as_of: pd.Timestamp | None = None

    @property
    def delta_text(self) -> str:
        return format_delta(self.delta, self.unit)

    @property
    def now_text(self) -> str:
        return self.fmt.format(self.now)


# FRED dates an observation by the period it describes, not the day it came out: November CPI is dated Nov 1 and
# released mid-December. Comparing raw dates with the last issue would therefore never show monthly data as new, and
# would drop weekly data and Friday's closes. These are typical calendar-day delays; unlisted signals use 1 (next day).
PUBLICATION_LAG = {
    "Net Liquidity": 1,       # Wednesday level, out Thursday
    "NFCI": 5,                # week ending Friday, out the next Wednesday
    "Jobless Claims": 5,      # week ending Saturday, out the next Thursday
    "30Y Mortgage": 0,
    "Broad Dollar": 3,
    "10Y Term Premium": 5,
    "CPI YoY": 42,
    "Unemployment": 35,
    "Sahm Rule": 35,
    "Building Permits": 48,
    "Lending Standards": 35,
}


def compute_delta(now: float, then: float, unit: str) -> float:
    """Change in display units; moves smaller than the display precision count as 0 (no "-0bp" with a color)."""
    if unit == "pct":
        delta = (now - then) / abs(then) * 100
    else:
        delta = (now - then) * (100 if unit == "%" else 1)
    return 0.0 if abs(delta) < {"%": 0.5, "pct": 0.05, "k": 0.5, "score": 0.5}.get(unit, 0.005) else float(delta)


def format_delta(delta: float, unit: str) -> str:
    if delta == 0:
        return "unch"
    if unit == "%":
        return f"{delta:+.0f}bp"
    if unit == "pct":
        return f"{delta:+.1f}%"
    if unit == "score":
        return f"{delta:+.0f}"
    if unit == "k":
        return f"{delta:+.0f}K"
    return f"{delta:+.2f}"


def last_issue_date(today: pd.Timestamp | None = None) -> pd.Timestamp:
    """Most recent Tuesday or Friday strictly before today (the newsletter schedule)."""
    d = (today or pd.Timestamp.today()).normalize() - pd.Timedelta(days=1)
    while d.weekday() not in (1, 4):
        d -= pd.Timedelta(days=1)
    return d


def _col(df: pd.DataFrame | None, col: str) -> pd.Series | None:
    if df is None or df.empty or col not in df.columns:
        return None
    s = df[col].dropna()
    return s if not s.empty else None


def collect_signals(
    *,
    val_df: pd.DataFrame | None = None,
    risk_full: pd.DataFrame | None = None,
    yield_df: pd.DataFrame | None = None,
    liquidity_full: pd.DataFrame | None = None,
    model_inputs: dict[str, pd.Series] | None = None,
    thermo: pd.Series | None = None,
    btc: pd.Series | None = None,
    oil_df: pd.DataFrame | None = None,
    market_ratios: pd.DataFrame | None = None,
) -> list[Signal]:
    """The dashboard's headline signals, from whatever data is available."""
    mi = model_inputs or {}
    out: list[tuple] = []
    spread = None
    d10, d3 = _col(yield_df, "DGS10"), _col(yield_df, "DGS3MO")
    if d10 is not None and d3 is not None:
        spread = (d10 - d3).dropna()
    net_liq = compute_net_liquidity(liquidity_full) if liquidity_full is not None else None
    cpi = _col(risk_full, "INFLATION")
    out += [
        ("Market Risk Level", thermo, "score", True, "{:.0f}/100"),
        ("Net Liquidity", net_liq / 1e6 if net_liq is not None and not net_liq.empty else None, "pct", False, "${:.2f}T"),
        ("10Y – 3M", spread, "%", False, "{:.2f}%"),
        ("10Y – 2Y", _col(yield_df, "T10Y2Y"), "%", False, "{:.2f}%"),
        ("10Y Treasury", d10, "%", None, "{:.2f}%"),
        ("10Y Breakeven", mi.get("T10YIE"), "%", True, "{:.2f}%"),
        ("10Y Term Premium", mi.get("THREEFYTP10"), "%", True, "{:.2f}%"),
        ("30Y Mortgage", mi.get("MORTGAGE30US"), "%", True, "{:.2f}%"),
        ("CPI YoY", change_over(cpi) if cpi is not None else None, "%", True, "{:.1f}%"),
        ("Unemployment", _col(risk_full, "UNEMPLOYMENT"), "%", True, "{:.1f}%"),
        ("Sahm Rule", mi.get("SAHMREALTIME"), "pts", True, "{:.2f}"),
        ("Jobless Claims", mi["ICSA"] / 1000 if mi.get("ICSA") is not None else None, "k", True, "{:,.0f}K"),
        ("HY OAS", _col(risk_full, "CREDIT_STRESS"), "%", True, "{:.2f}%"),
        ("IG OAS", mi.get("BAMLC0A0CM"), "%", True, "{:.2f}%"),
        ("NFCI", _col(risk_full, "CREDIT_TIGHTENING"), "pts", True, "{:.3f}"),
        ("Lending Standards", mi.get("DRTSCILM"), "pts", True, "{:+.1f}%"),
        ("Building Permits", mi.get("PERMIT"), "pct", False, "{:,.0f}K"),
        ("VIX", mi.get("VIXCLS"), "pts", True, "{:.1f}"),
        ("Broad Dollar", mi.get("DTWEXBGS"), "pct", True, "{:.1f}"),
        ("S&P 500", _col(val_df, "SP500"), "pct", False, "{:,.0f}"),
        ("Copper/Gold ×1000", _col(market_ratios, "Copper/Gold") * 1000 if _col(market_ratios, "Copper/Gold") is not None else None, "pct", False, "{:.2f}"),
        ("Equal/Cap S&P", _col(market_ratios, "Equal/Cap S&P"), "pct", False, "{:.3f}"),
        ("Bitcoin", btc, "pct", None, "${:,.0f}"),
        ("WTI Oil", _col(oil_df, "DCOILWTICO"), "pct", None, "${:.2f}"),
    ]
    return [
        Signal(label, s.dropna(), unit, worse, fmt, PUBLICATION_LAG.get(label, 1))
        for label, s, unit, worse, fmt in out
        if s is not None and not s.dropna().empty
    ]


def _move(series: pd.Series, horizon: pd.Timedelta, unit: str) -> pd.Series:
    """Historical changes over `horizon`, in the signal's display units."""
    if unit == "pct":
        return change_over(series, horizon)
    moves = change_over(series, horizon, pct=False)
    return moves * 100 if unit == "%" else moves


def typical_move(series: pd.Series, horizon: pd.Timedelta, unit: str) -> float | None:
    """Root-mean-square of past moves over the same horizon. Unlike the standard deviation it includes drift, so
    steady-trending series don't get a near-zero yardstick (and huge scores)."""
    if horizon < pd.Timedelta(days=1):
        return None
    hist = _move(series, horizon, unit)
    if len(hist) < 20:
        return None
    typical = float(np.sqrt(np.mean(np.square(hist.to_numpy()))))
    return typical if np.isfinite(typical) and typical > 0 else None


def signal_changes(
    signals: list[Signal],
    since: pd.Timestamp,
    seen: dict[str, dict] | None = None,
) -> list[SignalChange]:
    """Each signal's change since `since`, largest unusual moves first. Signals with nothing new are skipped.

    `seen` is what the previous issue actually reported, {label: {"as_of": date, "value": float}}. Where it has a
    signal, that is the comparison; otherwise what was public at `since` is estimated from the publication lag.
    """
    since = pd.Timestamp(since)
    changes = []
    for sig in signals:
        s = sig.series
        prev = (seen or {}).get(sig.label)
        if prev:
            then_date, then = pd.Timestamp(prev["as_of"]), float(prev["value"])
        else:
            known = s[:since - pd.Timedelta(days=sig.lag_days)]
            if known.empty:
                continue
            then_date, then = known.index[-1], float(known.iloc[-1])
        if s.index[-1] <= then_date:
            continue  # nothing published since the reference date
        now = float(s.iloc[-1])
        if sig.unit == "pct" and then == 0:
            continue
        delta = compute_delta(now, then, sig.unit)
        typical = typical_move(s, s.index[-1] - then_date, sig.unit)
        z = delta / typical if typical else None
        worse = None if sig.higher_is_worse is None or delta == 0 else bool((delta > 0) == sig.higher_is_worse)
        changes.append(SignalChange(sig.label, now, then, delta, sig.unit, z, worse, s.index[-1], sig.fmt, then_date))
    return sorted(changes, key=lambda c: -abs(c.zscore) if c.zscore is not None else 0.0)
