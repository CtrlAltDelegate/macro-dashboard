import re
import sqlite3
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

import config
import data.fred_data as fred_data
from data import store
from fakes import FRED_SERIES, FakeFred, fake_vintages, fed_futures, index_history, kalshi_markets
from scripts import collect


def series(values: dict[str, float]) -> pd.Series:
    return pd.Series(values.values(), index=pd.DatetimeIndex(list(values)), dtype=float)


@pytest.fixture
def conn(tmp_path):
    c = store.connect(tmp_path)
    yield c
    c.close()


@pytest.fixture
def job(fake_fred, monkeypatch, tmp_path):
    """The collector with fake FRED data and private folders outside the repo."""
    monkeypatch.setenv("MACRO_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MACRO_BACKUP_DIR", str(tmp_path / "backup"))
    monkeypatch.setattr(collect, "RETRY_DELAYS", ())
    monkeypatch.setattr(collect, "fetch_fed_futures", lambda today: fed_futures(today))
    monkeypatch.setattr(collect.kalshi, "fetch_markets", kalshi_markets)
    monkeypatch.setattr(collect, "fetch_vintages", fake_vintages)
    monkeypatch.setattr(collect, "fetch_index_history", index_history)
    monkeypatch.setattr(collect, "scheduled_decisions", lambda: pd.DatetimeIndex([]))  # so no forecast is ever due on the day the tests run
    monkeypatch.setitem(FRED_SERIES, "CBBTCUSD", ("D", lambda n: np.linspace(300, 90000, n)))
    return tmp_path


def rows(folder, sql):
    c = sqlite3.connect(folder / "data" / store.DB_NAME)
    try:
        return c.execute(sql).fetchall()
    finally:
        c.close()


# ---------- archive

def test_only_new_dates_and_changed_values_are_added(conn):
    first = series({"2026-12-01": 3.1, "2026-12-02": 3.2})
    assert store.add_observations(conn, "X", first, "fred", "t1") == 2
    assert store.add_observations(conn, "X", first, "fred", "t2") == 0
    assert store.add_observations(conn, "X", series({"2026-12-02": 3.25, "2026-12-03": 3.3}), "fred", "t3") == 2
    stored = conn.execute("SELECT value, first_seen FROM observations WHERE obs_date = '2026-12-02' ORDER BY first_seen")
    assert stored.fetchall() == [(3.2, "t1"), (3.25, "t3")]


def test_value_revised_back_is_recorded_and_then_stable(conn):
    for seen, value, added in [("t1", 1.0, 1), ("t2", 2.0, 1), ("t3", 1.0, 1), ("t4", 1.0, 0)]:
        assert store.add_observations(conn, "X", series({"2026-12-01": value}), "fred", seen) == added


def test_gaps_are_skipped_not_filled(conn):
    store.add_observations(conn, "X", series({"2026-12-24": 3.5, "2026-12-25": np.nan, "2026-12-28": 3.6}), "fred")
    assert [d for d, in conn.execute("SELECT obs_date FROM observations")] == ["2026-12-24", "2026-12-28"]


def test_observations_cannot_be_changed_or_deleted(conn):
    store.add_observations(conn, "X", series({"2026-12-01": 1.0}), "fred")
    for sql in ("UPDATE observations SET value = 2", "DELETE FROM observations"):
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute(sql)


def test_schema_version_and_wal(conn, tmp_path):
    assert conn.execute("PRAGMA user_version").fetchone()[0] == store.SCHEMA_VERSION
    assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    tables = {t for t, in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert {"observations", "vintages", "market_quotes", "forecasts", "outcomes", "job_runs"} <= tables
    store.connect(tmp_path).close()  # opening an existing archive is fine
    conn.execute(f"PRAGMA user_version={store.SCHEMA_VERSION + 1}")
    with pytest.raises(RuntimeError, match="Update the code"):
        store.connect(tmp_path)


# ---------- where it may live

@pytest.mark.parametrize("inside", ["", "cache", "a/new/folder", "tests/../data"])
def test_folder_inside_the_repo_is_rejected(monkeypatch, inside):
    monkeypatch.setenv("MACRO_DATA_DIR", str(config.PROJECT_ROOT / inside))
    with pytest.raises(ValueError, match="inside the repo"):
        store.private_dir("MACRO_DATA_DIR")


def test_unset_is_none_and_relative_is_rejected(monkeypatch):
    monkeypatch.setenv("MACRO_DATA_DIR", "")
    assert store.private_dir("MACRO_DATA_DIR") is None
    monkeypatch.setenv("MACRO_DATA_DIR", "somewhere")
    with pytest.raises(ValueError, match="full path"):
        store.private_dir("MACRO_DATA_DIR")


# ---------- collector

def test_every_fred_series_in_config_is_collected():
    ids = set(config.fred_series_ids())
    for name, value in vars(config).items():
        if name.startswith("FRED_") and name != "FRED_API_KEY":
            wanted = {value} if isinstance(value, str) else set(value) if name == "FRED_MODEL_INPUTS" else set(value.values())
            assert wanted <= ids, name
    assert all(re.fullmatch(r"[A-Z0-9]+", sid) for sid in ids)


JOBS = ("futures", "kalshi", "vintages", "stocks", "outcomes", "forecasts")


def test_second_run_adds_nothing(job):
    assert collect.main() == 0
    count = rows(job, "SELECT COUNT(*) FROM observations")
    assert {s for s, in rows(job, "SELECT DISTINCT series_id FROM observations WHERE source = 'fred'")} == set(config.fred_series_ids())
    assert collect.main() == 0
    assert rows(job, "SELECT COUNT(*) FROM observations") == count
    runs = rows(job, "SELECT job, status, message FROM job_runs ORDER BY rowid")
    assert [r[:2] for r in runs] == [(j, "ok") for j in ("collect", *JOBS, "backup")] * 2
    second = {name: message for name, _status, message in runs[8:]}
    assert second["collect"].startswith("0 rows added") and second["backup"] == "not due"
    assert all(second[name] == "0 rows added" for name in JOBS if name != "kalshi")
    assert len(list((job / "backup").iterdir())) == 1


def test_one_failed_series_does_not_stop_the_rest_or_leak_the_key(job, monkeypatch):
    class Flaky(FakeFred):
        def get_series(self, series_id, **kwargs):
            if series_id == "UNRATE":
                raise OSError("could not open https://example.test/?api_key=s3cret")
            return super().get_series(series_id, **kwargs)

    monkeypatch.setattr(config, "FRED_API_KEY", "s3cret")
    monkeypatch.setattr(fred_data, "_get_fred_client", Flaky)
    assert collect.main() == 1
    (status, message), = rows(job, "SELECT status, message FROM job_runs WHERE job = 'collect'")
    assert status == "partial" and "UNRATE" in message and "s3cret" not in message
    assert len(rows(job, "SELECT DISTINCT series_id FROM observations WHERE source = 'fred'")) == len(config.fred_series_ids()) - 1


def test_each_quote_source_survives_the_other_failing(job, monkeypatch):
    def down(*args):
        raise OSError("down")

    monkeypatch.setattr(collect, "fetch_fed_futures", down)
    assert collect.main() == 1
    assert rows(job, "SELECT COUNT(*) FROM market_quotes") == [(80,)]
    monkeypatch.setattr(collect, "fetch_fed_futures", lambda today: fed_futures(today))
    monkeypatch.setattr(collect.kalshi, "fetch_markets", down)
    assert collect.main() == 1
    assert rows(job, "SELECT COUNT(*) FROM market_quotes") == [(80,)]
    assert len(rows(job, "SELECT DISTINCT series_id FROM observations WHERE series_id LIKE 'ZQ%'")) == 13
    assert [s for s, in rows(job, "SELECT status FROM job_runs WHERE job IN ('futures', 'kalshi') ORDER BY rowid")] == [
        "failed", "ok", "ok", "partial"]


def test_failed_vintage_download_keeps_the_old_copy_and_hides_the_key(job, monkeypatch):
    assert collect.main() == 0
    monkeypatch.setattr(config, "FRED_API_KEY", "s3cret")

    def flaky(series_id):
        if series_id == "UNRATE":
            raise OSError("400 for https://example.test/?api_key=s3cret")
        return fake_vintages(series_id).iloc[:2] if series_id == "PERMIT" else fake_vintages(series_id)

    monkeypatch.setattr(collect, "fetch_vintages", flaky)
    assert collect.main() == 1
    (message,), = rows(job, "SELECT message FROM job_runs WHERE job = 'vintages' AND status = 'partial'")
    assert "UNRATE" in message and "PERMIT: ValueError: only 2 vintage rows, down from 4" in message and "s3cret" not in message
    assert rows(job, "SELECT COUNT(*), COUNT(DISTINCT series_id) FROM vintages") == [(32, 8)]


def test_unreadable_rule_or_price_is_reported_not_saved(job, monkeypatch):
    odd = kalshi_markets("KXFEDDECISION")[0] | {"ticker": "ODD", "rules_primary": "If the Fed does something else"}
    monkeypatch.setattr(collect.kalshi, "fetch_markets", lambda s: [*kalshi_markets(s), odd] if s == "KXFEDDECISION" else kalshi_markets(s))
    prices = fed_futures(pd.Timestamp.today().normalize())
    prices[next(iter(prices))] *= 100
    monkeypatch.setattr(collect, "fetch_fed_futures", lambda today: prices)
    assert collect.main() == 1
    assert rows(job, "SELECT COUNT(*) FROM market_quotes") == [(80,)]
    messages = " ".join(m for m, in rows(job, "SELECT message FROM job_runs WHERE status = 'partial'"))
    assert "ODD" in messages and "outside 75 to 101" in messages


def test_collector_refuses_a_folder_in_the_repo(job, monkeypatch):
    target = config.PROJECT_ROOT / "should-not-exist"
    monkeypatch.setenv("MACRO_DATA_DIR", str(target))
    assert collect.main() == 1 and not target.exists()


# ---------- backups

def test_weekly_backups_keep_eight_and_leave_other_files_alone(conn, tmp_path):
    store.add_observations(conn, "X", series({"2026-12-01": 1.0}), "fred")
    folder = tmp_path / "backup"
    folder.mkdir()
    (folder / "macro-notes.db").write_text("mine")
    start = date(2026, 1, 1)
    made = [store.backup_if_due(conn, folder, start + timedelta(days=d)) for d in range(70)]
    assert sum(p is not None for p in made) == 10
    kept = sorted(p.name for p in folder.glob("macro-2*.db"))
    assert len(kept) == 8 and kept[-1] == "macro-2026-03-05.db"
    assert (folder / "macro-notes.db").read_text() == "mine"
    copy = sqlite3.connect(folder / kept[-1])
    assert copy.execute("SELECT COUNT(*) FROM observations").fetchone() == (1,)
    copy.close()
