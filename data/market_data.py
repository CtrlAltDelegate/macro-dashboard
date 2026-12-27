"""
Market/ETF/crypto data (Rotation Ladder, BTC fallback). Uses Yahoo Finance.
"""
from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import pandas as pd
import yfinance as yf

import config

log = logging.getLogger(__name__)

RETRY_DELAY = 3  # seconds before asking Yahoo again for tickers that came back empty


def _download(tickers: list[str], start: str | None) -> pd.DataFrame:
    """Daily, adjusted Yahoo download from `start` (YYYY-MM-DD; None = full history).

    Uses start= rather than period= because Yahoo only accepts fixed periods (1y, 2y, 5y, 10y, max),
    so lookbacks like 3y would silently return nothing. Retries once on rate limiting.
    """
    kwargs = dict(interval="1d", group_by="ticker", auto_adjust=True, progress=False, threads=False)
    if start:
        kwargs["start"] = start
    else:
        kwargs["period"] = "max"
    for attempt in range(2):
        try:
            return yf.download(tickers, **kwargs)
        except Exception as e:
            rate_limited = "ratelimit" in type(e).__name__.lower() or "rate" in str(e).lower() or "429" in str(e)
            if attempt == 0 and rate_limited:
                time.sleep(3)
                continue
            log.warning("Yahoo download failed for %s: %s", tickers, e)
            return pd.DataFrame()
    return pd.DataFrame()


def _extract_closes(data: pd.DataFrame, tickers: list[str], *, fill: bool = True) -> pd.DataFrame:
    """Return a DataFrame of Close prices with one column per ticker (only tickers that came back).
    fill=False leaves gaps: with crypto in the mix, filling would invent weekend and holiday prices for stocks."""
    if data is None or data.empty:
        return pd.DataFrame()
    if isinstance(data.columns, pd.MultiIndex):
        # group_by="ticker" → (Ticker, Price); older yfinance versions may use (Price, Ticker)
        for level in (1, 0):
            if "Close" in data.columns.get_level_values(level):
                close_df = data.xs("Close", axis=1, level=level)
                break
        else:
            return pd.DataFrame()
    elif "Close" in data.columns:
        close_df = data[["Close"]].rename(columns={"Close": tickers[0]})
    else:
        return pd.DataFrame()
    if isinstance(close_df, pd.Series):
        close_df = close_df.to_frame(tickers[0])
    available = [t for t in tickers if t in close_df.columns]
    if not available:
        return pd.DataFrame()
    close_df = close_df[available]
    return (close_df.ffill() if fill else close_df).dropna(how="all")


def fetch_bitcoin_yfinance(start: str | None = None) -> pd.Series:
    """Fetch BTC-USD close from Yahoo Finance (fallback when FRED CBBTCUSD unavailable)."""
    closes = _extract_closes(_download(["BTC-USD"], start), ["BTC-USD"])
    if closes.empty:
        return pd.Series(dtype=float)
    return closes["BTC-USD"].dropna()


def fetch_bitcoin_data(observation_start: str | None = None) -> pd.Series:
    """FRED-first Bitcoin price. Tries CBBTCUSD, then falls back to yfinance BTC-USD."""
    from .fred_data import fetch_bitcoin_fred

    btc = fetch_bitcoin_fred(observation_start=observation_start)
    if btc is not None and len(btc) >= 10:
        return btc
    return fetch_bitcoin_yfinance(start=observation_start)


@contextmanager
def _quiet(private: bool):
    """Keep ticker names out of the logs: GitHub Actions logs are readable by anyone on a public repo."""
    yf_log = logging.getLogger("yfinance")
    level, own_disabled = yf_log.level, log.disabled
    if private:
        yf_log.setLevel(logging.CRITICAL + 1)
        log.disabled = True
    try:
        yield
    finally:
        yf_log.setLevel(level)
        log.disabled = own_disabled


def fetch_closes(tickers: list[str], start: str | None = None, *, private: bool = False) -> dict[str, pd.Series]:
    """{ticker: closes on the days it actually traded} for the tickers that came back. One failing ticker doesn't
    affect the others, and is tried twice. private=True keeps names out of the logs."""
    out: dict[str, pd.Series] = {}
    with _quiet(private):
        for attempt in range(2):
            wanted = [t for t in tickers if t not in out]
            if not wanted:
                break
            if attempt:
                time.sleep(RETRY_DELAY)
            data = _download(wanted, start)
            for t in wanted:
                one = _extract_closes(data, [t], fill=False)
                if t in one.columns and not one[t].dropna().empty:
                    s = one[t].dropna()
                    s.index = pd.DatetimeIndex(s.index).tz_localize(None).normalize()
                    out[t] = s
    return out


def fetch_profiles(tickers: list[str]) -> dict[str, dict[str, str]]:
    """{ticker: {"type": "ETF" | "MUTUALFUND" | "EQUITY" | "CRYPTOCURRENCY", "sector": ...}}; {} for any that fail.
    Always private: used for the watchlist."""
    def one(ticker: str) -> dict[str, str]:
        try:
            info = yf.Ticker(ticker).info or {}
            return {"type": info.get("quoteType") or "", "sector": info.get("sector") or ""}
        except Exception:
            return {}

    if not tickers:
        return {}
    with _quiet(True), ThreadPoolExecutor(max_workers=6) as pool:
        return dict(zip(tickers, pool.map(one, tickers)))


_FUTURES_MONTHS = "FGHJKMNQUVXZ"


def _fed_futures_ticker(month: pd.Timestamp) -> str:
    return f"ZQ{_FUTURES_MONTHS[month.month - 1]}{month:%y}.CBT"


def fetch_fed_futures(today: pd.Timestamp, months_ahead: int = 12) -> dict[str, pd.Series]:
    """{ticker: a year of daily closes} for this month's Fed funds contract and the next `months_ahead`.
    Contracts that didn't come back are missing."""
    tickers = [_fed_futures_ticker((today.to_period("M") + i).to_timestamp()) for i in range(months_ahead + 1)]
    return fetch_closes(tickers, (today - pd.DateOffset(years=1)).date().isoformat())


def fed_futures_month(ticker: str) -> pd.Timestamp:
    """First day of the month a contract covers: "ZQF27.CBT" -> 2027-01-01."""
    return pd.Timestamp(2000 + int(ticker[3:5]), _FUTURES_MONTHS.index(ticker[2]) + 1, 1)


def fetch_fed_path(today: pd.Timestamp, months_ahead: int = 12) -> tuple[str, pd.Series]:
    """Fed funds rate priced by futures about a year out: ("Dec 2027", rate in %). Empty Series if unavailable.
    A 30-day Fed funds contract settles at 100 minus that month's average rate."""
    month = (today.to_period("M") + months_ahead).to_timestamp()
    ticker = _fed_futures_ticker(month)
    closes = fetch_closes([ticker], (today - pd.DateOffset(years=1)).date().isoformat())
    return f"{month:%b %Y}", 100 - closes.get(ticker, pd.Series(dtype=float, index=pd.DatetimeIndex([])))


def fetch_index_history(ticker: str, period: str = "max", interval: str = "1d") -> pd.Series:
    """Long-history daily close for an index ticker (e.g. ^GSPC, ^IXIC) via Yahoo Finance.
    Used for algorithmic bear-market detection, which needs full history rather than the
    lookback-limited FRED SP500 series."""
    try:
        data = yf.download(
            ticker,
            period=period,
            interval=interval,
            auto_adjust=True,
            progress=False,
            threads=False,
        )
    except Exception:
        return pd.Series(dtype=float)
    if data.empty or "Close" not in data.columns:
        return pd.Series(dtype=float)
    close = data["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    return close.ffill().dropna()


def fetch_ratio_data(pairs: list[tuple[str, str, str]], start: str | None = None) -> pd.DataFrame:
    """Price ratios from Yahoo: one column per (numerator, denominator, label) whose tickers both came back."""
    tickers = sorted({t for a, b, _ in pairs for t in (a, b)})
    closes = _extract_closes(_download(tickers, start), tickers)
    ratios = pd.DataFrame(index=closes.index)
    for a, b, label in pairs:
        if a in closes.columns and b in closes.columns:
            ratios[label] = closes[a] / closes[b]
    return ratios.ffill().dropna(how="all") if len(ratios.columns) else pd.DataFrame()


# Display labels for ladder pairs (falls back to "A/B")
_LADDER_LABELS = {
    ("ETH-USD", "BTC-USD"): "ETH/BTC",
    ("BTC-USD", "SPY"): "BTC/SPY",
    ("SPY", "GLD"): "SPY/GLD",
    ("GLD", "TLT"): "GLD/TLT",
}


def fetch_rotation_ladder_data(start: str | None = None) -> pd.DataFrame:
    """Fetch close prices for rotation ladder pairs (ETH/BTC, BTC/SPY, SPY/GLD, GLD/TLT). Returns ratio columns."""
    pairs = [(a, b, _LADDER_LABELS.get((a, b), f"{a}/{b}")) for a, b in config.ROTATION_LADDER_PAIRS]
    return fetch_ratio_data(pairs, start)


def fetch_market_ratios(start: str | None = None) -> pd.DataFrame:
    """Copper/Gold and equal-weight/cap-weight S&P 500 ratios (config.MARKET_RATIO_PAIRS)."""
    return fetch_ratio_data(config.MARKET_RATIO_PAIRS, start)
