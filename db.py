"""
Minimal SQLite storage. One table, JSON columns for the nested data.
Deliberately not normalized into multiple tables - this is a POC,
and a single query to fetch "last session for this candidate" is
simpler and more honest than a join.
"""

import sqlite3
import json
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path(__file__).parent / "interview_poc.db"


def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_conn()
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            candidate_id TEXT NOT NULL,
            session_num INTEGER NOT NULL,
            transcript TEXT NOT NULL,
            scores_json TEXT NOT NULL,
            issues_json TEXT NOT NULL,
            summary TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()


def get_last_session(candidate_id: str):
    conn = get_conn()
    row = conn.execute(
        """
        SELECT * FROM sessions
        WHERE candidate_id = ?
        ORDER BY session_num DESC
        LIMIT 1
        """,
        (candidate_id,),
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def get_all_sessions(candidate_id: str):
    conn = get_conn()
    rows = conn.execute(
        """
        SELECT * FROM sessions
        WHERE candidate_id = ?
        ORDER BY session_num ASC
        """,
        (candidate_id,),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def save_session(candidate_id: str, transcript: str, scores: dict, issues: list, summary: str):
    last = get_last_session(candidate_id)
    next_num = (last["session_num"] + 1) if last else 1

    conn = get_conn()
    conn.execute(
        """
        INSERT INTO sessions (candidate_id, session_num, transcript, scores_json, issues_json, summary, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            candidate_id,
            next_num,
            transcript,
            json.dumps(scores),
            json.dumps(issues),
            summary,
            datetime.now(timezone.utc).isoformat(),
        ),
    )
    conn.commit()
    conn.close()
    return next_num


def get_open_issues(candidate_id: str) -> list:
    """Pull the open issue list from the most recent session, if any."""
    last = get_last_session(candidate_id)
    if not last:
        return []
    all_issues = json.loads(last["issues_json"])
    return [i for i in all_issues if i.get("status") == "open"]


def get_all_candidate_ids() -> list:
    """Distinct candidate IDs that have at least one saved session, for the dashboard picker."""
    conn = get_conn()
    rows = conn.execute(
        "SELECT DISTINCT candidate_id FROM sessions ORDER BY candidate_id ASC"
    ).fetchall()
    conn.close()
    return [r["candidate_id"] for r in rows]