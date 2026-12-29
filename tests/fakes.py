"""Synthetic data shaped like the real FRED / Yahoo responses (frequencies and units), for offline tests."""
from __future__ import annotations

import numpy as np
import pandas as pd

# Data runs through today. Ending yesterday made "since last issue" empty whenever yesterday *was* the
# last issue (Tue/Fri), so the "What changed" tests failed on Wednesdays and Saturdays.
END = pd.Timestamp.today().normalize()


def _recession_flags(n: int) -> np.ndarray:
    months = pd.date_range("2012-01-01", periods=n, freq="MS")
    return ((months >= "2023-03-01") & (months <= "2023-06-01")).astype(float)


# FRED series ID → (frequency, generator(n) → values)
FRED_SERIES = {
    "SP500": ("B", lambda n: np.linspace(3000, 6600, n)),
    "UNRATE": ("MS", lambda n: 4 + 0.3 * np.sin(np.arange(n) / 8)),
    "CPIAUCSL": ("MS", lambda n: 250 * 1.03 ** (np.arange(n) / 12)),  # exactly 3.0% YoY
    "CPILFESL": ("MS", lambda n: 260 * 1.028 ** (np.arange(n) / 12)),  # 2.8% YoY
    "FEDFUNDS": ("MS", lambda n: np.clip(np.linspace(0.1, 5.3, n), 0, None)),
    "M2SL": ("MS", lambda n: np.linspace(15000, 22000, n)),
    "GDPC1": ("QS", lambda n: 18000 * 1.02 ** (np.arange(n) / 4) * (1 + 0.004 * np.sin(np.arange(n)))),
    "NFCI": ("W-FRI", lambda n: 0.3 * np.sin(np.arange(n) / 15) - 0.4),
    "WALCL": ("W-WED", lambda n: np.linspace(7.5e6, 6.6e6, n)),        # millions USD
    "WTREGEN": ("W-WED", lambda n: 700000 + 150000 * np.sin(np.arange(n) / 9)),  # millions USD
    "RRPONTSYD": ("B", lambda n: np.clip(2200 * np.sin(np.arange(n) / 900), 0, None)),  # billions USD
    "BAMLH0A0HYM2": ("B", lambda n: 3.5 + np.cos(np.arange(n) / 120)),
    "BAA10Y": ("B", lambda n: 2.0 + 0.6 * np.cos(np.arange(n) / 120)),
    "DPRIME": ("B", lambda n: np.full(n, 7.25)),
    "DFF": ("D", lambda n: np.full(n, 4.14)),
    "PCEPILFE": ("MS", lambda n: 90 * 1.025 ** (np.arange(n) / 12)),
    "NROU": ("QS", lambda n: np.full(n, 4.3)),
    "FEDTARMDLR": ("QS", lambda n: np.full(n, 3.4)),
    "GS10": ("MS", lambda n: 3 + np.sin(np.arange(n) / 30)),
    "TB3MS": ("MS", lambda n: 2 + 1.5 * np.sin(np.arange(n) / 35)),
    "BAA": ("MS", lambda n: 5 + np.sin(np.arange(n) / 25)),
    "WTISPLC": ("MS", lambda n: 70 + 15 * np.sin(np.arange(n) / 11)),
    "DFEDTARL": ("D", lambda n: np.full(n, 4.0)),
    "DFEDTARU": ("D", lambda n: np.full(n, 4.25)),
    "BAMLC0A0CM": ("B", lambda n: 1.1 + 0.2 * np.cos(np.arange(n) / 120)),
    "DGS10": ("B", lambda n: np.full(n, 4.1)),
    "DGS3MO": ("B", lambda n: np.linspace(5.4, 3.9, n)),
    "DGS2": ("B", lambda n: np.linspace(4.8, 3.6, n)),
    "T10Y2Y": ("B", lambda n: np.linspace(-0.8, 0.6, n)),
    "T10YIE": ("B", lambda n: np.full(n, 2.3)),
    "ICSA": ("W-SAT", lambda n: 220000 + 10000 * np.sin(np.arange(n) / 10)),
    "SAHMREALTIME": ("MS", lambda n: np.full(n, 0.27)),
    "DTWEXBGS": ("B", lambda n: np.linspace(110, 122, n)),
    "VIXCLS": ("B", lambda n: 16 + 3 * np.sin(np.arange(n) / 30)),
    "DRTSCILM": ("QS", lambda n: 10 * np.sin(np.arange(n) / 3)),             # net % tightening
    "THREEFYTP10": ("B", lambda n: 0.4 + 0.3 * np.sin(np.arange(n) / 250)),
    "PERMIT": ("MS", lambda n: 1400 + 100 * np.sin(np.arange(n) / 6)),        # thousands, SAAR
    "MORTGAGE30US": ("W-THU", lambda n: np.linspace(3.5, 6.4, n)),
    "DCOILWTICO": ("B", lambda n: 70 + 8 * np.sin(np.arange(n) / 60)),
    "DFII10": ("B", lambda n: np.full(n, 1.8)),
    "FYFSGDA188S": ("YS", lambda n: np.linspace(-3, -6.2, n)),
    "FYGFGDQ188S": ("QS", lambda n: np.linspace(70, 98, n)),                 # % of GDP
    "FYGFDPUN": ("QS", lambda n: np.linspace(1.1e7, 3.2e7, n)),              # millions USD, not a % of GDP
    "A091RC1Q027SBEA": ("QS", lambda n: np.linspace(500, 1100, n)),
    "GDP": ("QS", lambda n: np.linspace(21000, 30000, n)),
    "USREC": ("MS", _recession_flags),  # synthetic recession Mar–Jun 2023
}


def fred_series(series_id: str, observation_start: str | None = None) -> pd.Series:
    freq, gen = FRED_SERIES[series_id]
    idx = pd.date_range("2012-01-01", END, freq=freq)
    s = pd.Series(gen(len(idx)), index=idx, dtype=float)
    return s[s.index >= pd.Timestamp(observation_start)] if observation_start else s


class FakeFred:
    """Stands in for fredapi.Fred. CBBTCUSD is missing, like a FRED outage, to exercise the Yahoo fallback."""

    def get_series(self, series_id, observation_start=None):
        if series_id not in FRED_SERIES:
            raise KeyError(f"no such fake series {series_id}")
        return fred_series(series_id, observation_start)


def btc_prices(start: str | None = None) -> pd.Series:
    idx = pd.date_range("2014-09-17", END, freq="D")
    s = pd.Series(np.exp(np.linspace(6, 11.3, len(idx))) * (1 + 0.2 * np.sin(np.arange(len(idx)) / 200)), index=idx)
    return s[s.index >= pd.Timestamp(start)] if start else s


def market_ratios(start: str | None = None) -> pd.DataFrame:
    idx = pd.bdate_range("2016-01-01", END)
    n = len(idx)
    df = pd.DataFrame({
        "Copper/Gold": 0.0016 + 0.0002 * np.sin(np.arange(n) / 100),
        "Equal/Cap S&P": 0.3 - 0.00002 * np.arange(n) / 10,
    }, index=idx)
    return df[df.index >= pd.Timestamp(start)] if start else df


def fed_projections() -> dict[str, pd.DataFrame]:
    """Fed officials' median projections, published long ago and never changed."""
    def table(value: float) -> pd.DataFrame:
        return pd.DataFrame([{"obs_date": f"{END.year + i}-01-01", "value": value, "realtime_start": "2020-01-01",
                              "realtime_end": "9999-12-31"} for i in range(3)])
    return {"RATE": table(4.6), "CORE_INFLATION": table(2.7), "UNEMPLOYMENT": table(4.2)}


def index_history(ticker: str, period: str = "max", interval: str = "1d") -> pd.Series:
    """Long daily index history with two >=20% bear markets (for the equity bear-market reference)."""
    idx = pd.bdate_range("1990-01-02", END)
    t = np.arange(len(idx))
    trend = np.exp(t * 0.0003)
    dips = 1 - 0.30 * np.exp(-((t - 2500) / 150.0) ** 2) - 0.25 * np.exp(-((t - 6000) / 120.0) ** 2)
    return pd.Series(300 * trend * dips, index=idx, name=ticker)


def ladder_ratios(start: str | None = None) -> pd.DataFrame:
    idx = pd.bdate_range("2016-01-01", END)
    n = len(idx)
    df = pd.DataFrame({
        "ETH/BTC": 0.05 + 0.01 * np.sin(np.arange(n) / 80),
        "BTC/SPY": 50 + 20 * np.sin(np.arange(n) / 150),
        "SPY/GLD": 2 + 0.3 * np.cos(np.arange(n) / 120),
        "GLD/TLT": 1.5 + 0.2 * np.sin(np.arange(n) / 90),
    }, index=idx)
    return df[df.index >= pd.Timestamp(start)] if start else df


def fed_futures(today: pd.Timestamp) -> dict[str, pd.Series]:
    """13 monthly Fed funds contracts, all priced at 4.14%."""
    from data.market_data import _fed_futures_ticker
    days = pd.bdate_range(today - pd.Timedelta(days=60), today)
    months = [(today.to_period("M") + i).to_timestamp() for i in range(13)]
    return {_fed_futures_ticker(m): pd.Series(95.86, index=days) for m in months}


KALSHI_PRICES = {  # outcome code: (rule wording, yes bid, best no bid)
    "H26": ("Hike of more than 25", 0.01, 0.98), "H25": ("Hike of 25", 0.10, 0.88), "H0": ("Hike of 0", 0.80, 0.18),
    "C26": ("Cut of more than 25", 0.00, 0.99), "C25": ("Cut of 25", 0.05, 0.93),
}


def kalshi_markets(series: str, upper: float = 4.25) -> list[dict]:
    """Open markets for every upcoming decision in the calendar's 2027, worded like the real ones."""
    from data.fomc import scheduled_decisions
    decisions = [d for d in scheduled_decisions() if d.year == 2027]
    base = {"status": "active", "last_price_dollars": "0.5000", "volume_fp": "100.00"}
    if series == "KXFEDDECISION":
        return [{**base, "ticker": f"KXFEDDECISION-{d:%y%b}-{code}".upper(), "yes_bid_dollars": f"{bid:.4f}", "no_bid_dollars": f"{no_bid:.4f}",
                 "rules_primary": f"If the Federal Reserve does a {words}bps on {d:%B %d, %Y}, then the market resolves to Yes."}
                for d in decisions for code, (words, bid, no_bid) in KALSHI_PRICES.items()]
    above = {upper - 0.75: 0.98, upper - 0.5: 0.97, upper - 0.25: 0.92, upper: 0.12, upper + 0.25: 0.02}
    return [{**base, "ticker": f"KXFED-{d:%y%b}-T{level:.2f}".upper(), "yes_bid_dollars": f"{p - 0.01:.4f}", "no_bid_dollars": f"{1 - p - 0.01:.4f}",
             "rules_primary": "If the upper bound of the target federal funds rate published on the Federal Reserve's official website is "
                              f"greater than {level:.2f}% following the Federal Reserve's {d:%b} {d.day}, {d.year} meeting, then the market resolves to Yes."}
            for d in decisions for level, p in above.items()]


def fake_vintages(series_id: str) -> pd.DataFrame:
    """Two published versions of three months: February was revised in April."""
    return pd.DataFrame([("2026-01-01", 1.0, "2026-02-10", "9999-12-31"), ("2026-02-01", 2.0, "2026-03-10", "2026-04-09"),
                         ("2026-02-01", 2.5, "2026-04-10", "9999-12-31"), ("2026-03-01", 3.0, "2026-04-10", "9999-12-31")],
                        columns=["obs_date", "value", "realtime_start", "realtime_end"])


def macro_inputs(end: pd.Timestamp, seed: int = 0) -> dict[str, pd.Series]:
    """Every macro state input since 1967, with slow swings and noise."""
    rng, months = np.random.default_rng(seed), pd.date_range("1967-01-01", end, freq="MS")
    weeks = pd.date_range("1967-01-07", end, freq="W-SAT")
    n, w = np.arange(len(months)), np.arange(len(weeks)) / 4.345

    def wave(t, period, size, shift=0.0):
        return size * np.sin(2 * np.pi * (t + shift) / period) + rng.normal(0, size / 20, len(t))

    def level(growth):
        return 100 * np.exp(np.cumsum(growth) / 1200)

    values = {
        "UNRATE": 6 + wave(n, 95, 2), "PERMIT": 1400 + wave(n, 95, 400, 48), "CPILFESL": level(4 + wave(n, 130, 3)),
        "CPIAUCSL": level(4 + wave(n, 130, 3.5)), "FEDFUNDS": 5 + wave(n, 130, 3, -10), "GS10": 6 + wave(n, 200, 2),
        "TB3MS": 4.5 + wave(n, 130, 2.5, -10), "BAA": 8.2 + wave(n, 200, 2) + wave(n, 95, 0.5), "WTISPLC": 50 + wave(n, 60, 20),
    }
    return {**{sid: pd.Series(v, index=months) for sid, v in values.items()}, "ICSA": pd.Series(350_000 + wave(w, 95, 80_000), index=weeks)}
