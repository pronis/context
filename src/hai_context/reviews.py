"""Anonymous guest reviews: a shared question and its answer, or a whole chat the guest chose to
send, pooled with everyone's.

A row holds the text, the model, the app version and the UTC hour, never the login, nothing
derived from it and no exact time, so the owner cannot match a row to a guest. Rows are
deleted once their hour is 24 h old, on every write, every read and at open.
"""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

KEEP = timedelta(hours=24)
FIELDS = ("question", "answer", "model", "app_version")
LIMITS = {"question": 32000, "answer": 32000, "model": 200, "app_version": 200}
# A whole chat, sent from its share button (app 1.0.18 on): the turns in order, nothing else.
CHAT_FIELDS = ("conversation", "model", "app_version")
CHAT_TURNS = 400
# Optional on a chat (app 1.0.19 on): what went wrong, and which turn the friend marked.
NOTE_MAX = 2000
CHAT_EXTRAS = ("note", "flagged")
ROLES = ("user", "assistant")


def _turn(turn: object) -> bool:
    return (isinstance(turn, dict) and set(turn) == {"role", "content"}
            and turn["role"] in ROLES and isinstance(turn["content"], str)
            and len(turn["content"]) <= LIMITS["question"])  # fmt: skip


def valid(body: object) -> dict | None:
    """A stored row: the four strings within their limits, or a chat of 1 to CHAT_TURNS user
    and assistant turns with the model and app version; None for any other body. A chat's
    turns are kept as JSON in `conversation`; a question and answer leave it empty. A chat may
    also carry `note` (a string) and `flagged` (the index of an assistant turn)."""
    if not isinstance(body, dict):
        return None
    if set(body) - set(CHAT_EXTRAS) == set(CHAT_FIELDS):
        turns = body["conversation"]
        if not (isinstance(turns, list) and 0 < len(turns) <= CHAT_TURNS
                and all(_turn(t) for t in turns)):  # fmt: skip
            return None
        note, flagged = body.get("note", ""), body.get("flagged")
        if not (isinstance(note, str) and len(note) <= NOTE_MAX):
            return None
        if "flagged" in body and not (
            type(flagged) is int and 0 <= flagged < len(turns)
            and turns[flagged]["role"] == "assistant"):  # fmt: skip
            return None
        body = {"question": "", "answer": "", "model": body["model"],
                "app_version": body["app_version"], "conversation": json.dumps(turns),
                "note": note, "flagged": flagged}  # fmt: skip
    elif set(body) == set(FIELDS):
        body = body | {"conversation": "", "note": "", "flagged": None}
    else:
        return None
    if not all(isinstance(body[k], str) and len(body[k]) <= LIMITS[k] for k in FIELDS):
        return None
    return body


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
                    " hour TEXT NOT NULL, conversation TEXT NOT NULL DEFAULT '')"
                )
                columns = {row[1] for row in db.execute("PRAGMA table_info(reviews)")}
                if "conversation" not in columns:  # a store made before whole chats
                    db.execute("ALTER TABLE reviews ADD COLUMN conversation TEXT NOT NULL"
                               " DEFAULT ''")  # fmt: skip
                if "note" not in columns:  # a store made before notes
                    db.execute("ALTER TABLE reviews ADD COLUMN note TEXT NOT NULL DEFAULT ''")
                if "flagged" not in columns:
                    db.execute("ALTER TABLE reviews ADD COLUMN flagged INTEGER")
            self._expire(db, datetime.now(UTC))
        os.chmod(path, 0o600)

    @staticmethod
    def _expire(db: sqlite3.Connection, now: datetime) -> None:
        with db:
            db.execute("DELETE FROM reviews WHERE hour <= ?", (_hour(now - KEEP),))

    def add(self, review: dict, now: datetime | None = None) -> None:
        now = now or datetime.now(UTC)
        with closing(_connect(self._path)) as db, db:  # one transaction
            db.execute("DELETE FROM reviews WHERE hour <= ?", (_hour(now - KEEP),))
            db.execute("INSERT INTO reviews (question, answer, model, app_version, hour,"
                       " conversation, note, flagged) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                       (*(review[k] for k in FIELDS), _hour(now),
                        review.get("conversation", ""), review.get("note", ""),
                        review.get("flagged")))  # fmt: skip

    def read(self, now: datetime | None = None) -> list[dict]:
        """By hour, then at random within it: insertion order says nothing."""
        with closing(_connect(self._path)) as db:
            self._expire(db, now or datetime.now(UTC))
            rows = db.execute(
                "SELECT question, answer, model, app_version, hour, conversation, note,"
                " flagged FROM reviews"
                " ORDER BY hour, RANDOM()"
            ).fetchall()
        return [dict(zip((*FIELDS, "hour"), row[:5], strict=True))
                | {"conversation": json.loads(row[5]) if row[5] else [], "note": row[6],
                   "flagged": row[7]} for row in rows]  # fmt: skip
