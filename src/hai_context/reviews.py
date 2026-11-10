"""Anonymous guest reviews: a shared question and its answer, pooled with everyone's.

A row holds the text, the model, the app version and the UTC hour, never the login, nothing
derived from it and no exact time, so the owner cannot match a row to a guest. Rows are
deleted once their hour is 24 h old, on every write, every read and at open.
"""

from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

KEEP = timedelta(hours=24)
FIELDS = ("question", "answer", "model", "app_version")
LIMITS = {"question": 32000, "answer": 32000, "model": 200, "app_version": 200}


def valid(body: object) -> dict[str, str] | None:
    """The four strings within their limits, or None for any other body."""
    if not isinstance(body, dict) or set(body) != set(FIELDS):
        return None
    if not all(isinstance(body[k], str) and len(body[k]) <= LIMITS[k] for k in FIELDS):
        return None
    return {k: body[k] for k in FIELDS}


def _hour(at: datetime) -> str:
    return at.astimezone(UTC).replace(minute=0, second=0, microsecond=0).isoformat()


def _connect(path: Path) -> sqlite3.Connection:
    db = sqlite3.connect(path)
    # A deleted row's text would otherwise stay readable in the file's free pages.
    db.execute("PRAGMA secure_delete = ON")
    return db


class Reviews:
    """The store at `path`; a connection lives only as long as one call."""

    def __init__(self, path: Path) -> None:
        self._path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(_connect(path)) as db:
            with db:
                db.execute(
                    "CREATE TABLE IF NOT EXISTS reviews (question TEXT NOT NULL,"
                    " answer TEXT NOT NULL, model TEXT NOT NULL, app_version TEXT NOT NULL,"
                    " hour TEXT NOT NULL)"
                )
            self._expire(db, datetime.now(UTC))
        os.chmod(path, 0o600)

    @staticmethod
    def _expire(db: sqlite3.Connection, now: datetime) -> None:
        with db:
            db.execute("DELETE FROM reviews WHERE hour <= ?", (_hour(now - KEEP),))

    def add(self, review: dict[str, str], now: datetime | None = None) -> None:
        now = now or datetime.now(UTC)
        with closing(_connect(self._path)) as db, db:  # one transaction
            db.execute("DELETE FROM reviews WHERE hour <= ?", (_hour(now - KEEP),))
            db.execute("INSERT INTO reviews VALUES (?, ?, ?, ?, ?)",
                       (*(review[k] for k in FIELDS), _hour(now)))  # fmt: skip

    def read(self, now: datetime | None = None) -> list[dict[str, str]]:
        """By hour, then at random within it: insertion order says nothing."""
        with closing(_connect(self._path)) as db:
            self._expire(db, now or datetime.now(UTC))
            rows = db.execute(
                "SELECT question, answer, model, app_version, hour FROM reviews"
                " ORDER BY hour, RANDOM()"
            ).fetchall()
        return [dict(zip((*FIELDS, "hour"), row, strict=True)) for row in rows]
