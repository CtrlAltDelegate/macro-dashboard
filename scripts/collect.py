"""
Daily collector: save every FRED series in config.py, every published version of the revised ones, Fed funds futures prices, the S&P 500 and Kalshi's Fed quotes to the private
archive (data/store.py). Then save the day's Fed forecasts, if any are due, and score past ones.

FRED keeps only about three years of the ICE spreads and overwrites revised numbers, and market quotes disappear, so what isn't
saved is lost. Safe to run twice: only new dates and changed values are added, plus one more set of Kalshi quotes. Needs FRED_API_KEY and MACRO_DATA_DIR (.env);
MACRO_BACKUP_DIR is optional. The archive is for personal use on this machine: ICE's terms don't allow republishing.

    python scripts/collect.py
"""
from __future__ import annotations

import socket
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv  # noqa: E402

load_dotenv()

import pandas as pd  # noqa: E402

import config  # noqa: E402
from data import fed_inputs, kalshi, store  # noqa: E402
from data.fomc import scheduled_decisions  # noqa: E402
from data.fred_data import fetch_fred_series, fetch_vintages  # noqa: E402
from data.market_data import fetch_fed_futures, fetch_index_history  # noqa: E402
from models import fed_model  # noqa: E402
from models.fed_odds import OUTCOMES  # noqa: E402
from models.fed_view import FUTURES, KALSHI  # noqa: E402

RETRY_DELAYS = (2, 8)  # seconds


def _retry(fetch, *args):
    for delay in (*RETRY_DELAYS, None):
        try:
            return fetch(*args)
        except Exception:
            if delay is None:
                raise
            time.sleep(delay)


def _full_history(series_id: str) -> pd.Series:
    """The series exactly as FRED serves it, gaps left as gaps."""
    series = fetch_fred_series(series_id)
    if series.dropna().empty:
        raise ValueError("FRED returned no data")
    return series


def _reason(error: Exception) -> str:
    text = f"{type(error).__name__}: {error}"
    return text.replace(config.FRED_API_KEY, "[key]") if config.FRED_API_KEY else text


def collect(conn) -> tuple[int, list[str]]:
    """(rows added, ["SERIES: reason", ...] for the ones that failed)."""
    added, failed = 0, []
    for series_id in config.fred_series_ids():
        try:
            added += store.add_observations(conn, series_id, _retry(_full_history, series_id), "fred")
        except Exception as e:  # one bad series doesn't stop the rest
            failed.append(f"{series_id}: {_reason(e)}")
    return added, failed


def collect_vintages(conn) -> tuple[int, list[str]]:
    """Every published version of the series that get revised, so the past can be seen as it looked then."""
    added, failed = 0, []
    for series_id in config.VINTAGE_SERIES:
        try:
            added += store.replace_vintages(conn, series_id, _retry(fetch_vintages, series_id))
        except Exception as e:
            failed.append(f"{series_id}: {_reason(e)}")
    return added, failed


def collect_futures(conn) -> tuple[int, list[str]]:
    """Daily closes of the Fed funds contracts, stored like any other series. A year is asked for each time, so days
    the PC was off are caught up while Yahoo still lists the contract."""
    low, high = config.FUTURES_PRICE_LIMITS
    closes = fetch_fed_futures(pd.Timestamp.today().normalize())
    if not closes:
        raise ValueError("Yahoo returned no Fed funds contracts")
    added, failed = 0, []
    for ticker, series in closes.items():
        if series.between(low, high).all():
            added += store.add_observations(conn, ticker, series, "yahoo")
        else:
            failed.append(f"{ticker}: price outside {low:g} to {high:g}")
    if len(closes) < 13:
        failed.append(f"only {len(closes)} of 13 contracts came back")
    return added, failed


def collect_kalshi(conn) -> tuple[int, list[str]]:
    """One capture of every open Fed market. A market whose rule we can't read is reported, not guessed at."""
    captured_at, quotes, failed = store.utc_now(), [], []
    for series in (kalshi.DECISION_SERIES, kalshi.LADDER_SERIES):
        try:
            markets = kalshi.fetch_markets(series)
            if not markets:
                raise ValueError("no open markets")
        except Exception as e:
            failed.append(f"{series}: {_reason(e)}")
            continue
        for market in markets:
            try:
                quotes.append(kalshi.to_quote(market))
            except Exception as e:
                failed.append(f"{market.get('ticker')}: {_reason(e)}")
    return store.add_quotes(conn, "kalshi", quotes, captured_at), failed


def collect_stocks(conn) -> tuple[int, list[str]]:
    """S&P 500 daily closes for the Fed model. Today's is left for tomorrow, since the market may still be open."""
    s = fetch_index_history(config.STOCKS).dropna()
    s = s[(s.index >= config.STOCKS_START) & (s.index < pd.Timestamp.today().normalize())].round(2)
    if s.empty or not s.between(100, 100_000).all():
        raise ValueError("Yahoo returned no usable S&P 500 history")
    return store.add_observations(conn, config.STOCKS, s, "yahoo"), []


def _code_version() -> str:
    """The commit this code is from, marked if files were changed since."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=config.PROJECT_ROOT, capture_output=True, text=True, timeout=30, check=True,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout.strip()

    try:
        return git("rev-parse", "HEAD") + ("-modified" if git("status", "--porcelain", "--untracked-files=no") else "")
    except Exception:
        return "unknown"


FORECASTERS = (fed_model.MODEL, fed_model.BENCHMARK, FUTURES, KALSHI)


def _todays_odds(conn, decision: pd.Timestamp, now: pd.Timestamp) -> dict[str, dict]:
    """{forecaster: odds and a fingerprint of what they came from}. A source with nothing usable is left out."""
    out, source = {}, fed_inputs.load_model_source(conn)
    if source is not None:
        out.update(fed_model.forecast(source, fed_inputs.load_decisions(conn), decision, fed_inputs.fed_day(now)))
    view = fed_inputs.load_view(conn, now, history_days=7)
    used = {FUTURES: f"close of {view.futures_date}", KALSHI: f"captured {view.kalshi_time}"}
    for name, when in used.items():
        if name in view.odds.get(decision, {}):
            odds = view.odds[decision][name]
            out[name] = {"odds": {o: float(odds[o]) for o in OUTCOMES}, "input_hash": fed_model.fingerprint(when, odds, view.quotes.get(decision))}
    return out


def log_forecasts(conn, now: pd.Timestamp | None = None) -> tuple[int, list[str]]:
    """Save the forecasts due today (30, 7 and 1 days before a decision). One whose day has passed is recorded as missed, never
    made up afterwards. Days before this job first ran don't count as missed."""
    now = now or pd.Timestamp.now(tz="UTC")
    today, began = fed_inputs.fed_day(now), fed_inputs.fed_day(pd.Timestamp(store.first_run(conn, "forecasts") or now))
    saved = set(store.read_forecasts(conn)[["event_key", "horizon", "model_name"]].itertuples(index=False, name=None))
    added, failed = 0, []
    for decision in scheduled_decisions():
        for horizon in config.FORECAST_HORIZONS:
            due, key = decision - pd.Timedelta(days=horizon), kalshi.event_key(decision)
            waiting = [name for name in FORECASTERS if (key, str(horizon), name) not in saved]
            if not waiting or not began <= due <= today:
                continue
            made, version = (_todays_odds(conn, decision, now), _code_version()) if due == today else ({}, "")
            for name in waiting:
                if name in made:
                    store.save_forecast(conn, key, horizon, name, odds=made[name]["odds"], model_version=version, input_hash=made[name]["input_hash"])
                    added += 1
                elif due < today:
                    store.save_forecast(conn, key, horizon, name, odds=None)
                    added += 1
                else:
                    failed.append(f"{name}: no usable odds for {key}, {horizon} days ahead")
    return added, failed


def record_outcomes(conn) -> tuple[int, list[str]]:
    """What the Fed did at each decision we have forecasts for, once FRED shows the target for the day after."""
    wanted = set(store.read_forecasts(conn)["event_key"]) - set(store.read_outcomes(conn))
    added = 0
    for d in fed_inputs.load_decisions(conn).itertuples():
        key = kalshi.event_key(d.decision_date)
        if d.scheduled and key in wanted:
            store.save_outcome(conn, key, OUTCOMES[fed_model.outcome_index(d.target_upper_before, d.target_upper_after)], "FRED DFEDTARU")
            added += 1
    return added, []


def run_job(conn, job: str, collect_rows) -> bool:
    """Run one source as its own job, so a failure doesn't touch the others. True if all went well."""
    run = store.start_job(conn, job)
    try:
        added, failed = collect_rows(conn)
        status = "partial" if failed else "ok"
        message = "; ".join([f"{added} rows added", *failed[:5]])
    except Exception as e:
        status, message = "failed", _reason(e)
    store.finish_job(conn, run, status, message)
    print(f"{job} {status}: {message}")
    return status == "ok"


def main() -> int:
    socket.setdefaulttimeout(60)  # fredapi sets none, so a stalled connection would hang the job
    try:
        data_dir, backup_dir = store.private_dir("MACRO_DATA_DIR"), store.private_dir("MACRO_BACKUP_DIR")
    except ValueError as e:
        print(e, file=sys.stderr)
        return 1
    if data_dir is None or not config.FRED_API_KEY:
        print("Set FRED_API_KEY and MACRO_DATA_DIR in .env first.", file=sys.stderr)
        return 1

    conn = store.connect(data_dir)
    try:
        run = store.start_job(conn, "collect")
        added, failed = collect(conn)
        total = len(config.fred_series_ids())
        status = "ok" if not failed else "failed" if len(failed) == total else "partial"
        message = "; ".join([f"{added} rows added, {total - len(failed)} of {total} series read", *failed])
        store.finish_job(conn, run, status, message)
        print(f"{status}: {message}")
        others_ok = [run_job(conn, "futures", collect_futures), run_job(conn, "kalshi", collect_kalshi),
                     run_job(conn, "vintages", collect_vintages), run_job(conn, "stocks", collect_stocks),
                     run_job(conn, "outcomes", record_outcomes), run_job(conn, "forecasts", log_forecasts)]

        if backup_dir is not None:
            run = store.start_job(conn, "backup")
            try:
                copied = store.backup_if_due(conn, backup_dir)
                store.finish_job(conn, run, "ok", f"copied to {copied.name}" if copied else "not due")
            except Exception as e:
                store.finish_job(conn, run, "failed", _reason(e))
                print(f"Backup failed: {_reason(e)}", file=sys.stderr)
                return 1
        return 0 if not failed and all(others_ok) else 1
    finally:
        conn.close()


if __name__ == "__main__":
    sys.exit(main())
