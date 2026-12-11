"""SQLite persistence for AeroSense telemetry observations.

The database location is configurable with AEROSENSE_DB_PATH. For Streamlit
Community Cloud, the default is a writable temporary directory. For durable
history, configure a persistent mounted volume or use an external database.
"""
from __future__ import annotations

import os
import sqlite3
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import pandas as pd


def _default_db_path() -> Path:
    # Keep mutable application data out of the source checkout.
    return Path(tempfile.gettempdir()) / "aerosense" / "aerosense.db"


def _database_path() -> Path:
    configured = os.getenv("AEROSENSE_DB_PATH")
    path = Path(configured).expanduser() if configured else _default_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


DB_PATH = _database_path()


@contextmanager
def _connect() -> Iterator[sqlite3.Connection]:
    """Open and reliably close a conservative SQLite connection.

    WAL is deliberately not enabled: some hosted or mounted filesystems do
    not support SQLite's journal-mode transition and can fail during startup.
    """
    conn = sqlite3.connect(str(_database_path()), timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=30000")
    conn.execute("PRAGMA foreign_keys=ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """Create the observations table if it does not already exist."""
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS observations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                engine_id INTEGER,
                cycle INTEGER,
                anomaly INTEGER,
                anomaly_score REAL,
                deviation_index REAL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
            """
        )


def save_observations(df: pd.DataFrame | None) -> None:
    """Append prediction/anomaly observations to the local history database."""
    if df is None or df.empty:
        return

    required = [
        "engine_id",
        "cycle",
        "anomaly",
        "anomaly_score",
        "deviation_index",
    ]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Missing observation columns: {missing}")

    rows = df[required].copy()
    rows["engine_id"] = pd.to_numeric(rows["engine_id"], errors="raise").astype(int)
    rows["cycle"] = pd.to_numeric(rows["cycle"], errors="raise").astype(int)
    rows["anomaly"] = rows["anomaly"].astype(bool).astype(int)
    rows["anomaly_score"] = pd.to_numeric(rows["anomaly_score"], errors="coerce")
    rows["deviation_index"] = pd.to_numeric(
        rows["deviation_index"], errors="coerce"
    )

    with _connect() as conn:
        rows.to_sql("observations", conn, if_exists="append", index=False)


def load_history(limit: int = 200) -> pd.DataFrame:
    """Return the newest stored observations."""
    safe_limit = max(1, min(int(limit), 10000))
    with _connect() as conn:
        return pd.read_sql_query(
            "SELECT * FROM observations ORDER BY id DESC LIMIT ?",
            conn,
            params=(safe_limit,),
        )


def load_alerts(limit: int = 200) -> pd.DataFrame:
    """Return the newest observations flagged as anomalies."""
    safe_limit = max(1, min(int(limit), 10000))
    with _connect() as conn:
        return pd.read_sql_query(
            """
            SELECT * FROM observations
            WHERE anomaly = 1
            ORDER BY id DESC
            LIMIT ?
            """,
            conn,
            params=(safe_limit,),
        )
