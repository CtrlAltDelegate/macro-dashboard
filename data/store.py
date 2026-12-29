"""
Private SQLite archive: what each source said, and when we first saw it.

Lives outside the repo at MACRO_DATA_DIR/macro.db, because the repo is public and some of this data (ICE spreads) may
not be republished. `observations` only ever grows: a revised value is a new row, and the old one stays.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

import config

DB_NAME = "macro.db"
SCHEMA_VERSION = 2
BACKUP_EVERY = timedelta(days=7)
BACKUPS_KEPT = 8

_SCHEMA = """
CREATE TABLE observations (
    series_id TEXT NOT NULL, obs_date TEXT NOT NULL, value REAL NOT NULL, first_seen TEXT NOT NULL, source TEXT NOT NULL,
    UNIQUE (series_id, obs_date, value, first_seen)
);
CREATE TRIGGER observations_no_update BEFORE UPDATE ON observations
    BEGIN SELECT RAISE(ABORT, 'observations are append-only'); END;
CREATE TRIGGER observations_no_delete BEFORE DELETE ON observations
    BEGIN SELECT RAISE(ABORT, 'observations are append-only'); END;
CREATE TABLE vintages (
    series_id TEXT NOT NULL, obs_date TEXT NOT NULL, value REAL, realtime_start TEXT NOT NULL, realtime_end TEXT NOT NULL
);
CREATE TABLE market_quotes (
    captured_at TEXT NOT NULL, source TEXT NOT NULL, instrument TEXT NOT NULL, event_key TEXT,
    bid REAL, ask REAL, last REAL, volume REAL, raw_json TEXT
);
CREATE TABLE forecasts (
    id INTEGER PRIMARY KEY, created_at TEXT NOT NULL, event_key TEXT NOT NULL, horizon TEXT NOT NULL,
    model_name TEXT NOT NULL, model_version TEXT, input_hash TEXT, probs_json TEXT, status TEXT NOT NULL
);
CREATE TABLE outcomes (event_key TEXT NOT NULL, resolved_at TEXT NOT NULL, outcome TEXT NOT NULL, source TEXT);
CREATE TABLE job_runs (
    job TEXT NOT NULL, started_at TEXT NOT NULL, finished_at TEXT, status TEXT NOT NULL, message TEXT
);
"""

# Version 2: a saved forecast or outcome can never be changed, removed or saved twice
_VERSION_2 = """
CREATE UNIQUE INDEX forecasts_once ON forecasts (event_key, horizon, model_name);
CREATE UNIQUE INDEX outcomes_once ON outcomes (event_key);
CREATE TRIGGER forecasts_no_update BEFORE UPDATE ON forecasts
    BEGIN SELECT RAISE(ABORT, 'forecasts are never edited'); END;
CREATE TRIGGER forecasts_no_delete BEFORE DELETE ON forecasts
    BEGIN SELECT RAISE(ABORT, 'forecasts are never deleted'); END;
CREATE TRIGGER outcomes_no_update BEFORE UPDATE ON outcomes
    BEGIN SELECT RAISE(ABORT, 'outcomes are never edited'); END;
CREATE TRIGGER outcomes_no_delete BEFORE DELETE ON outcomes
    BEGIN SELECT RAISE(ABORT, 'outcomes are never deleted'); END;
"""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def private_dir(setting: str) -> Path | None:
    """Folder named by `setting` (MACRO_DATA_DIR or MACRO_BACKUP_DIR), or None if unset.
    Raises ValueError for a relative path, or one inside this public repo."""
    raw = config.get_secret(setting).strip()
    if not raw:
        return None
    path = Path(raw).expanduser()
    if not path.is_absolute():
        raise ValueError(f"{setting} must be a full path")
    path = path.resolve()  # follows links, so a link into the repo is caught too
    if path.is_relative_to(config.PROJECT_ROOT):
        raise ValueError(f"{setting} is inside the repo, which is public. Choose a folder outside it")
    return path


def connect(folder: Path) -> sqlite3.Connection:
    """Open the archive in `folder`, creating it if needed. Close it when done."""
    folder.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(folder / DB_NAME, timeout=30, isolation_level=None)  # transactions are explicit, below
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            if version > SCHEMA_VERSION:
                raise RuntimeError(f"{DB_NAME} has schema {version}; this code knows up to {SCHEMA_VERSION}. Update the code")
            if version < SCHEMA_VERSION:
                for script in (_SCHEMA, _VERSION_2)[version:]:
                    for statement in _statements(script):
                        conn.execute(statement)
                conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
    except BaseException:
        conn.close()
        raise
    return conn


def _statements(script: str) -> list[str]:
    """Split a script on complete statements. (executescript would commit the transaction it runs in.)"""
    out, buffer = [], ""
    for line in script.strip().splitlines(keepends=True):
        buffer += line
        if sqlite3.complete_statement(buffer):
            out.append(buffer)
            buffer = ""
    return out


def add_observations(conn: sqlite3.Connection, series_id: str, series: pd.Series, source: str,
                     seen_at: str | None = None) -> int:
    """Append dates that are new, or whose value differs from the latest one stored. Returns the rows added.
    Missing values are skipped, never filled."""
    seen_at = seen_at or utc_now()
    with conn:
        conn.execute("BEGIN IMMEDIATE")  # read and write as one step, so two collectors can't both add a row
        # Later rows overwrite earlier ones, leaving the latest value for each date
        latest = dict(conn.execute(
            "SELECT obs_date, value FROM observations WHERE series_id = ? ORDER BY first_seen, rowid", (series_id,)))
        rows = [(series_id, day, value, seen_at, source)
                for day, value in ((pd.Timestamp(d).date().isoformat(), float(v)) for d, v in series.dropna().items())
                if latest.get(day) != value]
        conn.executemany("INSERT INTO observations VALUES (?, ?, ?, ?, ?)", rows)
    return len(rows)


def replace_vintages(conn: sqlite3.Connection, series_id: str, vintages: pd.DataFrame) -> int:
    """Swap in a fresh copy of a series' vintages (FRED keeps them all, and closes old rows as new ones come). Returns the
    rows gained. Fewer rows than before means a bad download, so the old copy is kept."""
    rows = [(series_id, r.obs_date, None if pd.isna(r.value) else r.value, r.realtime_start, r.realtime_end)
            for r in vintages.itertuples()]
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        before = conn.execute("SELECT COUNT(*) FROM vintages WHERE series_id = ?", (series_id,)).fetchone()[0]
        if len(rows) < max(before, 1):
            raise ValueError(f"only {len(rows)} vintage rows, down from {before}")
        conn.execute("DELETE FROM vintages WHERE series_id = ?", (series_id,))
        conn.executemany("INSERT INTO vintages VALUES (?, ?, ?, ?, ?)", rows)
    return len(rows) - before


def read_vintages(conn: sqlite3.Connection, series_id: str) -> pd.DataFrame:
    df = pd.read_sql_query("SELECT obs_date, value, realtime_start, realtime_end FROM vintages WHERE series_id = ?",
                           conn, params=(series_id,))
    df["realtime_end"] = df["realtime_end"].replace("9999-12-31", "2262-01-01")  # the last date pandas can hold
    for column in ("obs_date", "realtime_start", "realtime_end"):
        df[column] = pd.to_datetime(df[column]).astype("datetime64[ns]")
    df["value"] = df["value"].astype(float)
    return df


def add_quotes(conn: sqlite3.Connection, source: str, quotes: list[dict], captured_at: str | None = None) -> int:
    """Save one capture of market quotes. Every row shares the capture time. Returns the rows added."""
    captured_at = captured_at or utc_now()
    fields = ("instrument", "event_key", "bid", "ask", "last", "volume", "raw_json")
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.executemany("INSERT INTO market_quotes VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                         [(captured_at, source, *(q.get(f) for f in fields)) for q in quotes])
    return len(quotes)


def connect_read_only(folder: Path) -> sqlite3.Connection | None:
    """The archive for reading, or None if there isn't one yet. Creates and changes nothing."""
    path = folder / DB_NAME
    return sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True, timeout=30) if path.is_file() else None


def read_series(conn: sqlite3.Connection, series_id: str) -> pd.Series:
    """The latest value stored for each date."""
    latest = dict(conn.execute(
        "SELECT obs_date, value FROM observations WHERE series_id = ? ORDER BY first_seen, rowid", (series_id,)))
    return pd.Series(latest.values(), index=pd.DatetimeIndex(list(latest)), dtype=float).sort_index()


def read_daily_quotes(conn: sqlite3.Connection, source: str, since: str) -> dict[pd.Timestamp, pd.DataFrame]:
    """{capture time (UTC): its quotes} for the last capture of each day from `since` on, oldest first."""
    last = [t for t, in conn.execute(
        "SELECT MAX(captured_at) FROM market_quotes WHERE source = ? AND captured_at >= ? "
        "GROUP BY substr(captured_at, 1, 10) ORDER BY 1", (source, since))]
    return {pd.Timestamp(t): pd.read_sql_query(
        "SELECT instrument, event_key, bid, ask, last, volume, raw_json FROM market_quotes "
        "WHERE source = ? AND captured_at = ?", conn, params=(source, t)) for t in last}


def save_forecast(conn: sqlite3.Connection, event_key: str, horizon: int, model_name: str, *, odds: dict | None, model_version: str = "",
                  input_hash: str = "") -> None:
    """Record a forecast once. odds=None records that it was missed."""
    conn.execute("INSERT INTO forecasts (created_at, event_key, horizon, model_name, model_version, input_hash, probs_json, status) "
                 "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                 (utc_now(), event_key, str(horizon), model_name, model_version, input_hash, None if odds is None else json.dumps(odds),
                  "missed" if odds is None else "ok"))


def read_forecasts(conn: sqlite3.Connection) -> pd.DataFrame:
    return pd.read_sql_query("SELECT created_at, event_key, horizon, model_name, model_version, input_hash, probs_json, status "
                             "FROM forecasts ORDER BY id", conn)


def save_outcome(conn: sqlite3.Connection, event_key: str, outcome: str, source: str) -> None:
    conn.execute("INSERT INTO outcomes VALUES (?, ?, ?, ?)", (event_key, utc_now(), outcome, source))


def read_outcomes(conn: sqlite3.Connection) -> dict[str, str]:
    return dict(conn.execute("SELECT event_key, outcome FROM outcomes"))


def first_run(conn: sqlite3.Connection, job: str) -> str | None:
    """When a job first started (UTC)."""
    return conn.execute("SELECT MIN(started_at) FROM job_runs WHERE job = ?", (job,)).fetchone()[0]


def last_runs(conn: sqlite3.Connection) -> pd.DataFrame:
    """The latest run of each job."""
    return pd.read_sql_query("SELECT job, started_at, status, message FROM job_runs WHERE rowid IN "
                             "(SELECT MAX(rowid) FROM job_runs GROUP BY job) ORDER BY job", conn)


def recent_dates(conn: sqlite3.Connection, series_id: str, count: int = 13) -> pd.DatetimeIndex:
    """The latest dates stored for a series, oldest first."""
    rows = conn.execute("SELECT DISTINCT obs_date FROM observations WHERE series_id = ? ORDER BY obs_date DESC LIMIT ?", (series_id, count))
    return pd.DatetimeIndex([d for d, in rows][::-1])


def start_job(conn: sqlite3.Connection, job: str) -> int:
    """Record that a job began. A row left at 'running' means it was cut off."""
    return conn.execute("INSERT INTO job_runs (job, started_at, status) VALUES (?, ?, 'running')",
                        (job, utc_now())).lastrowid


def finish_job(conn: sqlite3.Connection, run: int, status: str, message: str = "") -> None:
    conn.execute("UPDATE job_runs SET finished_at = ?, status = ?, message = ? WHERE rowid = ?",
                 (utc_now(), status, message, run))


def _backups(folder: Path) -> list[tuple[date, Path]]:
    """Our own dated copies in `folder`, oldest first. Anything else there is ignored."""
    found = []
    for path in folder.glob("macro-*.db"):
        try:
            found.append((date.fromisoformat(path.stem.removeprefix("macro-")), path))
        except ValueError:
            continue
    return sorted(found)


def backup_if_due(conn: sqlite3.Connection, folder: Path, today: date | None = None) -> Path | None:
    """Copy the archive to `folder` if the newest copy is a week old, keeping the last BACKUPS_KEPT."""
    today = today or date.today()
    folder.mkdir(parents=True, exist_ok=True)
    existing = _backups(folder)
    if existing and today - existing[-1][0] < BACKUP_EVERY:
        return None
    target, partial = folder / f"macro-{today.isoformat()}.db", folder / "macro-partial.tmp"
    partial.unlink(missing_ok=True)
    copy = sqlite3.connect(partial)
    try:
        conn.backup(copy)
        copy.execute("PRAGMA journal_mode=DELETE")  # a single self-contained file
        if copy.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise RuntimeError("the backup copy failed its integrity check")
    finally:
        copy.close()
    partial.replace(target)
    for _day, path in _backups(folder)[:-BACKUPS_KEPT]:
        path.unlink()
    return target
