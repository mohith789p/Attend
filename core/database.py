import sqlite3
import os
from datetime import datetime, date

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "attendance.db")


def _connect():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init():
    with _connect() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'present'
            )
        """)
        conn.commit()


def insert(name: str, timestamp: str, status: str = "present"):
    with _connect() as conn:
        conn.execute(
            "INSERT INTO attendance (name, timestamp, status) VALUES (?, ?, ?)",
            (name, timestamp, status),
        )
        conn.commit()


def get_by_date(target_date: str | None = None) -> list[dict]:
    if target_date is None:
        target_date = date.today().isoformat()

    with _connect() as conn:
        rows = conn.execute(
            "SELECT id, name, timestamp, status FROM attendance WHERE date(timestamp) = ? ORDER BY timestamp DESC",
            (target_date,),
        ).fetchall()
        return [dict(r) for r in rows]


def get_stats() -> dict:
    today = date.today().isoformat()
    with _connect() as conn:
        total = conn.execute(
            "SELECT COUNT(*) FROM attendance WHERE date(timestamp) = ?", (today,)
        ).fetchone()[0]

        unique = conn.execute(
            "SELECT COUNT(DISTINCT name) FROM attendance WHERE date(timestamp) = ?",
            (today,),
        ).fetchone()[0]

        latest = conn.execute(
            "SELECT name, timestamp FROM attendance WHERE date(timestamp) = ? ORDER BY timestamp DESC LIMIT 1",
            (today,),
        ).fetchone()

        return {
            "total_today": total,
            "unique_people": unique,
            "latest": dict(latest) if latest else None,
        }
