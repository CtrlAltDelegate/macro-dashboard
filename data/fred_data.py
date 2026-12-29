"""
FRED data fetching. Requires FRED_API_KEY in environment (free key from FRED).
"""
from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests
from fredapi import Fred

import config

log = logging.getLogger(__name__)

# Seconds to wait before each retry of a failed series. Short, because the dashboard waits on it; the emailed brief,
# which nobody is watching load, sets a more patient one.
RETRY_DELAYS: tuple[float, ...] = (1,)


def _empty() -> pd.Series:
    """Placeholder for a missing series. Date-indexed, so merging it doesn't turn a frame's index into objects."""
    return pd.Series(dtype=float, index=pd.DatetimeIndex([]))


def _get_fred_client() -> Fred:
    if not config.FRED_API_KEY:
        raise ValueError(
            "FRED_API_KEY not set. Get a free key at "
            "https://fred.stlouisfed.org/docs/api/api_key.html and set it in .env"
        )
    return Fred(api_key=config.FRED_API_KEY)


def fetch_fred_series(series_id: str, **kwargs) -> pd.Series:
    """Fetch a single FRED series. kwargs passed to fred.get_series (e.g. observation_start)."""
    client = _get_fred_client()
    return client.get_series(series_id, **kwargs)


def fetch_vintages(series_id: str) -> pd.DataFrame:
    """Every value FRED has published for a series, and the dates each one stood. Columns: obs_date, value,
    realtime_start, realtime_end (ISO dates; 9999-12-31 = still current). Errors can contain the API key: don't log them raw."""
    response = requests.get("https://api.stlouisfed.org/fred/series/observations", timeout=60, params={
        "series_id": series_id, "api_key": config.FRED_API_KEY, "file_type": "json",
        "realtime_start": "1776-07-04", "realtime_end": "9999-12-31", "limit": 100_000})
    response.raise_for_status()
    body = response.json()
    rows = body.get("observations") or []
    if not rows or len(rows) < int(body.get("count", 0)):
        raise ValueError(f"FRED returned {len(rows)} of {body.get('count')} vintage rows")
    df = pd.DataFrame(rows).rename(columns={"date": "obs_date"})
    df["value"] = pd.to_numeric(df["value"], errors="coerce")  # "." = no value
    return df[["obs_date", "value", "realtime_start", "realtime_end"]]


def _fetch_or_empty(client: Fred, series_id: str, observation_start: str | None) -> pd.Series:
    """Fetch one series (forward-filled, NaNs dropped). Retries, then logs and returns an empty Series."""
    for delay in (*RETRY_DELAYS, None):
        try:
            return client.get_series(series_id, observation_start=observation_start).ffill().dropna()
        except Exception as e:
            if delay is None:
                log.warning("FRED series %s failed: %s", series_id, e)
                return _empty()
            time.sleep(delay)


def _fetch_frame(ids: dict[str, str], observation_start: str | None) -> pd.DataFrame:
    """Fetch {column: series_id} on the union of their dates.

    Not forward-filled, so df[col].dropna() is each series at its native frequency (monthly CPI stays
    monthly) and year-over-year changes line up with real observations. Consumers that combine
    columns forward-fill themselves (e.g. compute_macro_risk_composite, the valuation index).
    """
    client = _get_fred_client()
    # A few requests at a time: faster cold loads while staying well under FRED's rate limit
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {name: pool.submit(_fetch_or_empty, client, sid, observation_start) for name, sid in ids.items()}
    return pd.DataFrame({name: f.result() for name, f in futures.items()}).dropna(how="all")


def _fetch_single(series_id: str, observation_start: str | None) -> pd.Series:
    if not config.FRED_API_KEY:
        return _empty()
    return _fetch_or_empty(_get_fred_client(), series_id, observation_start)


def fetch_valuation_data(observation_start: str | None = None) -> pd.DataFrame:
    """Fetch all series needed for Chart 1 — Valuation Pressure Index."""
    return _fetch_frame(config.FRED_VALUATION, observation_start)


def fetch_macro_risk_data(observation_start: str | None = None) -> pd.DataFrame:
    """Fetch all series needed for Chart 2 — Macro Risk Dashboard."""
    return _fetch_frame(config.FRED_MACRO_RISK, observation_start)


def fetch_yield_curve_data(observation_start: str | None = None) -> pd.DataFrame:
    """Fetch 10Y and 3M Treasury yields for Chart 3 — Yield curve spread (10Y – 3M)."""
    return _fetch_frame(config.FRED_YIELD_CURVE, observation_start)


def fetch_liquidity_data(observation_start: str | None = None) -> pd.DataFrame:
    """Fetch WALCL (Fed total assets, millions USD) for Chart 4 — Global Liquidity YoY."""
    df = _fetch_frame(config.FRED_LIQUIDITY, observation_start)
    if "WALCL" not in df.columns or df["WALCL"].dropna().empty:
        return pd.DataFrame()
    return df


def fetch_brief_series(observation_start: str | None = None) -> dict[str, pd.Series]:
    """Extra series for the emailed brief (config.FRED_BRIEF); empty Series for any that fail."""
    df = _fetch_frame(config.FRED_BRIEF, observation_start)
    return {sid: df[sid].dropna() if sid in df.columns else _empty() for sid in config.FRED_BRIEF}


def fetch_fed_projections() -> dict[str, pd.DataFrame]:
    """Every published version of the Fed officials' median projections (config.FED_PROJECTIONS), one row per year projected and
    version. Any that fail are left out."""
    out = {}
    for name, series_id in config.FED_PROJECTIONS.items():
        for delay in (*RETRY_DELAYS, None):
            try:
                out[name] = fetch_vintages(series_id)
                break
            except Exception as e:
                if delay is None:
                    log.warning("FRED series %s failed: %s", series_id, type(e).__name__)  # the message can hold the API key
                else:
                    time.sleep(delay)
    return out


def fetch_oil_data(observation_start: str | None = None) -> pd.DataFrame:
    """Fetch WTI spot oil (DCOILWTICO) for Markets tab."""
    s = _fetch_single(config.FRED_OIL, observation_start)
    return pd.DataFrame({"DCOILWTICO": s}) if not s.empty else pd.DataFrame()


def fetch_bitcoin_fred(observation_start: str | None = None) -> pd.Series:
    """Fetch Bitcoin price from FRED (CBBTCUSD). Returns empty Series if unavailable."""
    return _fetch_single(config.FRED_BTC, observation_start)


def fetch_real_yield_data(observation_start: str | None = None) -> pd.Series:
    """Fetch 10-Year TIPS yield (DFII10) for BTC overlay."""
    return _fetch_single(config.FRED_REAL_YIELD, observation_start)


def fetch_recession_periods(observation_start: str | None = None) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """NBER recessions (USREC) as [(start, end)] — end is the last day of the final recession month.
    Note NBER dates are announced with a lag, so a recession in progress may not show yet."""
    s = _fetch_single(config.FRED_RECESSION, observation_start)
    if s.empty:
        return []
    flag = s.astype(bool)
    run_id = (flag != flag.shift()).cumsum()
    periods = []
    for _, months in s[flag].groupby(run_id[flag]):
        periods.append((months.index[0], months.index[-1] + pd.offsets.MonthEnd(0)))
    return periods


def fetch_fiscal_data(observation_start: str | None = None) -> pd.DataFrame:
    """Fetch fiscal series for Fiscal tab: Deficit % GDP, Debt % GDP, Interest payments, GDP.
    Returns DataFrame with columns: DEFICIT_PCT_GDP (positive = deficit), DEBT_PCT_GDP,
    INTEREST, GDP, INTEREST_PCT_GDP (computed).
    """
    if not config.FRED_API_KEY:
        return pd.DataFrame()
    df = _fetch_frame(config.FRED_FISCAL, observation_start)
    if "DEFICIT_PCT_GDP" not in df.columns or df["DEFICIT_PCT_GDP"].dropna().empty:
        return pd.DataFrame()
    # Deficit as positive % of GDP (FRED series: surplus positive, deficit negative)
    df["DEFICIT_PCT_GDP"] = -df["DEFICIT_PCT_GDP"]
    # Interest as % of GDP (quarterly)
    if df["INTEREST"].notna().sum() >= 2 and df["GDP"].notna().sum() >= 2:
        df["INTEREST_PCT_GDP"] = (df["INTEREST"] / df["GDP"]) * 100
    return df


def fetch_model_input_series(observation_start: str | None = None) -> dict[str, pd.Series]:
    """Fetch the extra Model Inputs series (config.FRED_MODEL_INPUTS).
    Returns {FRED series ID: Series}, empty Series for any that fail or when there is no key."""
    if not config.FRED_API_KEY:
        return {sid: _empty() for sid in config.FRED_MODEL_INPUTS}
    df = _fetch_frame({sid: sid for sid in config.FRED_MODEL_INPUTS}, observation_start)
    return {sid: df[sid].dropna() if sid in df.columns else _empty() for sid in config.FRED_MODEL_INPUTS}
