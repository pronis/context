"""The scroll: every turn kept verbatim in SQLite FTS5, evicted by sequence span.

Eviction never rewrites and never summarises a turn — it marks a contiguous span of
sequence numbers as evicted and leaves one headline in its place. The rows stay where
they were, so `span_turns` gives the span back byte for byte.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

DEFAULT_WINDOW_TOKENS = 8192
EVICT_AT = 0.80
# The newest turns are what the next request is about; a span never swallows them.
KEEP_LATEST = 2
HEADLINE_QUOTE = 80

# A caller that knows its own conversation says so; nothing in the OpenAI request
# model does (Fabric Specs §"threadId / runId are not on the wire").
SESSION_HEADERS = ("x-hai-session", "x-session-id")

SCHEMA = """
CREATE TABLE IF NOT EXISTS spans (
    id          INTEGER PRIMARY KEY,
    session_key TEXT NOT NULL,
    first_seq   INTEGER NOT NULL,
    last_seq    INTEGER NOT NULL,
    tokens      INTEGER NOT NULL,
    headline    TEXT NOT NULL,
    evicted_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS turns (
    id           INTEGER PRIMARY KEY,
    session_key  TEXT NOT NULL,
    seq          INTEGER NOT NULL,
    role         TEXT NOT NULL,
    content      TEXT NOT NULL,
    digest       TEXT NOT NULL,
    tokens       INTEGER NOT NULL,
    token_source TEXT NOT NULL,
    created_at   TEXT NOT NULL,
    span_id      INTEGER REFERENCES spans (id),
    UNIQUE (session_key, seq)
);
CREATE INDEX IF NOT EXISTS turns_by_session ON turns (session_key, seq);
CREATE VIRTUAL TABLE IF NOT EXISTS turns_fts
    USING fts5 (content, content='turns', content_rowid='id');
CREATE TRIGGER IF NOT EXISTS turns_fts_insert AFTER INSERT ON turns BEGIN
    INSERT INTO turns_fts (rowid, content) VALUES (new.id, new.content);
END;
CREATE TRIGGER IF NOT EXISTS turns_fts_delete AFTER DELETE ON turns BEGIN
    INSERT INTO turns_fts (turns_fts, rowid, content) VALUES ('delete', old.id, old.content);
END;
"""


def _now() -> str:
    return datetime.now(UTC).isoformat()


def digest(role: str, content: str) -> str:
    return hashlib.sha256(f"{role}\x00{content}".encode()).hexdigest()


def message_text(message: dict) -> str:
    """OpenAI content is a string, or a list of parts of which we keep the text ones."""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return "" if content is None else json.dumps(content, sort_keys=True)


def session_key(headers, messages: list[dict]) -> str:
    """The caller's session id when it sends one, else the conversation's own opening.

    The first system+user pair is stable for the life of a conversation even as the core
    truncates the middle of the history it resends, so it identifies the scroll to append to.
    """
    for name in SESSION_HEADERS:
        value = (headers.get(name) or "").strip()
        if value:
            return value
    seed: list[str] = []
    for role in ("system", "user"):
        for message in messages:
            if message.get("role") == role:
                seed.append(f"{role}\x00{message_text(message)}")
                break
    return "auto-" + hashlib.sha256("\x1e".join(seed).encode()).hexdigest()[:16]


@dataclass(frozen=True)
class Turn:
    role: str
    content: str
    tokens: int
    token_source: str


def headline_for(rows: list[sqlite3.Row]) -> str:
    """One line, and every word of it verbatim or arithmetic — never a summary."""
    quote = " ".join(rows[0]["content"].split())[:HEADLINE_QUOTE]
    tokens = sum(row["tokens"] for row in rows)
    return (
        f"[evicted] turns {rows[0]['seq']}-{rows[-1]['seq']} ({len(rows)} turns, {tokens} tokens)"
        f' opening "{quote}" — recall in full: GET /v1/context/spans/{{span}}'
    )


class ScrollStore:
    def __init__(self, path: Path, window_tokens: int = DEFAULT_WINDOW_TOKENS) -> None:
        self.window_tokens = window_tokens
        if str(path) != ":memory:":
            path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(SCHEMA)
        self._db.commit()

    def close(self) -> None:
        self._db.close()

    @property
    def evict_above(self) -> int:
        return int(self.window_tokens * EVICT_AT)

    def append(self, session_key: str, turn: Turn) -> int:
        row = self._db.execute(
            "SELECT COALESCE(MAX(seq), 0) AS seq FROM turns WHERE session_key = ?", (session_key,)
        ).fetchone()
        seq = row["seq"] + 1
        self._db.execute(
            "INSERT INTO turns (session_key, seq, role, content, digest, tokens, token_source,"
            " created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                session_key,
                seq,
                turn.role,
                turn.content,
                digest(turn.role, turn.content),
                turn.tokens,
                turn.token_source,
                _now(),
            ),
        )
        self._db.commit()
        return seq

    def unrecorded(self, session_key: str, messages: list[dict]) -> list[tuple[str, str]]:
        """The messages of this request that are not already on the scroll.

        A client resends its whole history every call, so all but the tail is a repeat.
        Matching is by content digest and by count, so a genuine repeat ("ok" twice) is
        recorded twice.
        """
        known = Counter(
            row["digest"]
            for row in self._db.execute(
                "SELECT digest FROM turns WHERE session_key = ?", (session_key,)
            )
        )
        new: list[tuple[str, str]] = []
        for message in messages:
            role, content = message.get("role", "user"), message_text(message)
            key = digest(role, content)
            if known[key]:
                known[key] -= 1
                continue
            new.append((role, content))
        return new

    def turns(self, session_key: str) -> list[sqlite3.Row]:
        return self._db.execute(
            "SELECT * FROM turns WHERE session_key = ? ORDER BY seq", (session_key,)
        ).fetchall()

    def live_turns(self, session_key: str) -> list[sqlite3.Row]:
        return self._db.execute(
            "SELECT * FROM turns WHERE session_key = ? AND span_id IS NULL ORDER BY seq",
            (session_key,),
        ).fetchall()

    def live_tokens(self, session_key: str) -> int:
        row = self._db.execute(
            "SELECT COALESCE(SUM(tokens), 0) AS t FROM turns"
            " WHERE session_key = ? AND span_id IS NULL",
            (session_key,),
        ).fetchone()
        return int(row["t"])

    def span(self, span_id: int) -> sqlite3.Row | None:
        return self._db.execute("SELECT * FROM spans WHERE id = ?", (span_id,)).fetchone()

    def spans(self, session_key: str) -> list[sqlite3.Row]:
        return self._db.execute(
            "SELECT * FROM spans WHERE session_key = ? ORDER BY first_seq", (session_key,)
        ).fetchall()

    def span_turns(self, span_id: int) -> list[sqlite3.Row]:
        return self._db.execute(
            "SELECT * FROM turns WHERE span_id = ? ORDER BY seq", (span_id,)
        ).fetchall()

    def view(self, session_key: str) -> list[dict]:
        """The scroll as the window sees it: each evicted span as its one headline, in place."""
        entries = [
            {
                "kind": "headline",
                "seq": row["first_seq"],
                "span": row["id"],
                "text": row["headline"],
            }
            for row in self.spans(session_key)
        ]
        entries += [
            {
                "kind": "turn",
                "seq": row["seq"],
                "role": row["role"],
                "content": row["content"],
                "tokens": row["tokens"],
                "token_source": row["token_source"],
            }
            for row in self.live_turns(session_key)
        ]
        return sorted(entries, key=lambda entry: entry["seq"])

    def evict_to_budget(self, session_key: str) -> int | None:
        """Evict the oldest contiguous span until the live scroll is back under 80%."""
        live = self.live_turns(session_key)
        total = sum(row["tokens"] for row in live)
        if total <= self.evict_above:
            return None
        evicted: list[sqlite3.Row] = []
        for row in live[: max(len(live) - KEEP_LATEST, 0)]:
            if total <= self.evict_above:
                break
            evicted.append(row)
            total -= row["tokens"]
        if not evicted:
            return None
        cursor = self._db.execute(
            "INSERT INTO spans (session_key, first_seq, last_seq, tokens, headline, evicted_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (
                session_key,
                evicted[0]["seq"],
                evicted[-1]["seq"],
                sum(row["tokens"] for row in evicted),
                headline_for(evicted),
                _now(),
            ),
        )
        span_id = int(cursor.lastrowid)
        self._db.execute(
            "UPDATE spans SET headline = REPLACE(headline, '{span}', ?) WHERE id = ?",
            (str(span_id), span_id),
        )
        self._db.execute(
            "UPDATE turns SET span_id = ? WHERE session_key = ? AND seq BETWEEN ? AND ?",
            (span_id, session_key, evicted[0]["seq"], evicted[-1]["seq"]),
        )
        self._db.commit()
        return span_id

    def search(self, query: str, *, session_key: str | None = None, limit: int = 20) -> list[dict]:
        sql = (
            "SELECT turns.* FROM turns_fts JOIN turns ON turns.id = turns_fts.rowid"
            " WHERE turns_fts MATCH ?"
        )
        params: list[object] = [query]
        if session_key is not None:
            sql += " AND turns.session_key = ?"
            params.append(session_key)
        sql += " ORDER BY rank LIMIT ?"
        params.append(limit)
        return [dict(row) for row in self._db.execute(sql, params)]
