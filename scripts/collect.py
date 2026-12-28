"""
Daily collector: save every FRED series in config.py, every published version of the revised ones, Fed funds futures prices and Kalshi's Fed quotes to the private
archive (data/store.py).

FRED keeps only about three years of the ICE spreads and overwrites revised numbers, and market quotes disappear, so what isn't
saved is lost. Safe to run twice: only new dates and changed values are added, plus one more set of Kalshi quotes. Needs FRED_API_KEY and MACRO_DATA_DIR (.env);
MACRO_BACKUP_DIR is optional. The archive is for personal use on this machine: ICE's terms don't allow republishing.

    python scripts/collect.py
"""
from __future__ import annotations

import socket
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv  # noqa: E402

load_dotenv()

import pandas as pd  # noqa: E402

import config  # noqa: E402
from data import kalshi, store  # noqa: E402
from data.fred_data import fetch_fred_series, fetch_vintages  # noqa: E402
from data.market_data import fetch_fed_futures  # noqa: E402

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
                     run_job(conn, "vintages", collect_vintages)]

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
