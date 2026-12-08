"""SQLite schema, connection management, and seed data for the Mock Best Practice PMS."""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator

DEFAULT_DB_PATH = Path(os.getenv("PMS_DB_PATH", "data/pms.sqlite3"))

SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS patients (
    id TEXT PRIMARY KEY,
    first_name TEXT NOT NULL,
    last_name TEXT NOT NULL,
    dob TEXT NOT NULL,
    phone TEXT NOT NULL,
    medicare_last4 TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS doctors (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    specialty TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS appointments (
    id TEXT PRIMARY KEY,
    patient_id TEXT REFERENCES patients(id),
    doctor_id TEXT NOT NULL REFERENCES doctors(id),
    slot_time TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('available', 'booked', 'cancelled')),
    reason TEXT,
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS idempotency_keys (
    key TEXT PRIMARY KEY,
    endpoint TEXT NOT NULL,
    request_hash TEXT NOT NULL,
    response_json TEXT NOT NULL,
    status_code INTEGER NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS outbox (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    idempotency_key TEXT NOT NULL UNIQUE,
    operation TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'completed', 'failed')),
    attempts INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS callback_tickets (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    patient_id TEXT REFERENCES patients(id),
    reason TEXT NOT NULL,
    severity TEXT NOT NULL CHECK (severity IN ('red_flag', 'urgent', 'routine')),
    transcript_excerpt TEXT,
    status TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'in_progress', 'closed')),
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""


def get_connection(db_path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection with row factory and foreign keys enabled."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


@contextmanager
def db_session(db_path: str | Path = DEFAULT_DB_PATH) -> Iterator[sqlite3.Connection]:
    """Context manager yielding a committed/rolled-back SQLite connection."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: str | Path = DEFAULT_DB_PATH) -> None:
    """Initialize all PMS tables and seed sample clinic data if empty."""
    with db_session(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
        _seed_if_empty(conn)


def _seed_if_empty(conn: sqlite3.Connection) -> None:
    count = conn.execute("SELECT COUNT(*) FROM patients").fetchone()[0]
    if count > 0:
        return

    patients = [
        ("pat_001", "Sarah", "Chen", "1988-04-12", "+61412345678", "4821"),
        ("pat_002", "Liam", "Patel", "1975-11-03", "+61423456789", "9104"),
        ("pat_003", "Maya", "Nguyen", "1992-07-21", "+61434567890", "3377"),
    ]
    conn.executemany(
        "INSERT INTO patients (id, first_name, last_name, dob, phone, medicare_last4) VALUES (?, ?, ?, ?, ?, ?)",
        patients,
    )

    doctors = [
        ("doc_001", "Dr. Elena Vance", "General Practice"),
        ("doc_002", "Dr. Marcus Thorne", "General Practice"),
    ]
    conn.executemany(
        "INSERT INTO doctors (id, name, specialty) VALUES (?, ?, ?)",
        doctors,
    )

    base_day = (datetime.now(timezone.utc) + timedelta(days=1)).replace(
        hour=9, minute=0, second=0, microsecond=0
    )
    appointments = [
        ("apt_100", "pat_001", "doc_001", base_day.isoformat(), "booked", "Annual check-up"),
        (
            "apt_101",
            None,
            "doc_001",
            (base_day + timedelta(minutes=30)).isoformat(),
            "available",
            None,
        ),
        (
            "apt_102",
            None,
            "doc_001",
            (base_day + timedelta(hours=1)).isoformat(),
            "available",
            None,
        ),
        (
            "apt_103",
            None,
            "doc_002",
            (base_day + timedelta(minutes=30)).isoformat(),
            "available",
            None,
        ),
        (
            "apt_104",
            None,
            "doc_002",
            (base_day + timedelta(hours=2)).isoformat(),
            "available",
            None,
        ),
    ]
    conn.executemany(
        "INSERT INTO appointments (id, patient_id, doctor_id, slot_time, status, reason) VALUES (?, ?, ?, ?, ?, ?)",
        appointments,
    )
