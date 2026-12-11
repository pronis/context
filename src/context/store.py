"""Verbatim transcript store: request and response bytes exactly as they crossed the port."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS exchanges (
    id               INTEGER PRIMARY KEY,
    started_at       TEXT NOT NULL,
    finished_at      TEXT,
    method           TEXT NOT NULL,
    path             TEXT NOT NULL,
    upstream         TEXT NOT NULL,
    request_headers  TEXT NOT NULL,
    request_body     BLOB NOT NULL,
    status           INTEGER,
    response_headers TEXT,
    response_body    BLOB,
    error            TEXT,
    concept_sources  TEXT
);
"""
# `concept_sources` (concepts.py): which composition source named each concept added
# to this exchange, `"none"` if composition ran and found nothing, NULL if it never
# ran. Migrated in rather than added to CREATE TABLE alone, so a store opened against
# an existing db (scroll.py's own ADDED_COLUMNS pattern) still gets the column.
# `principal` (auth.principal): which token's holder sent the request, NULL when none
# matched; with the `x-pronis-task` it sent, it is how the bar names who is using the model.
ADDED_COLUMNS = (
    ("exchanges", "concept_sources", "TEXT"),
    ("exchanges", "principal", "TEXT"),
)


def _tokens_in(body: bytes | None) -> int:
    """`usage.total_tokens` out of one recorded reply, whole or streamed.

    Every real chat request through this proxy is streamed, and a streamed reply is
    not JSON — it is `data: {...}` frames, so parsing the body as one object failed
    on its first character and every such exchange counted as zero. The meter read
    46 tokens on a day that actually spent thousands, and the trust dial reads that
    number: a budget that is never approached is a budget that never fires.

    The usage frame is the last one carrying it, so the frames are walked from the
    end and the walk stops at the first hit rather than parsing 180 KB of deltas.
    """
    if not body:
        return 0
    try:
        payload = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        payload = None
    if payload is None:
        for line in reversed(body.split(b"\n")):
            if not line.startswith(b"data:") or b'"usage"' not in line:
                continue
            try:
                frame = json.loads(line[5:].strip())
            except (ValueError, UnicodeDecodeError):
                continue
            if isinstance(frame, dict) and isinstance(frame.get("usage"), dict):
                payload = frame
                break
    usage = payload.get("usage") if isinstance(payload, dict) else None
    tokens = usage.get("total_tokens") if isinstance(usage, dict) else None
    return tokens if isinstance(tokens, int) else 0


def _now() -> str:
    return datetime.now(UTC).isoformat()


class TranscriptStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        if str(path) != ":memory:":
            path.parent.mkdir(parents=True, exist_ok=True)
        # One connection, one process, short writes: sqlite's own locking is enough.
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(SCHEMA)
        for table, column, definition in ADDED_COLUMNS:
            present = {row[1] for row in self._db.execute(f"PRAGMA table_info({table})")}
            if column not in present:
                self._db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")
        self._db.commit()

    def close(self) -> None:
        self._db.close()

    def begin(
        self,
        *,
        method: str,
        path: str,
        upstream: str,
        headers: dict[str, str],
        body: bytes,
        concept_sources: str | None = None,
        principal: str | None = None,
    ) -> int:
        cur = self._db.execute(
            "INSERT INTO exchanges (started_at, method, path, upstream, request_headers,"
            " request_body, concept_sources, principal) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (_now(), method, path, upstream, json.dumps(headers), body, concept_sources,
             principal),
        )
        self._db.commit()
        return int(cur.lastrowid)

    def finish(
        self,
        exchange_id: int,
        *,
        status: int | None,
        headers: dict[str, str] | None = None,
        body: bytes = b"",
        error: str | None = None,
    ) -> None:
        self._db.execute(
            "UPDATE exchanges SET finished_at = ?, status = ?, response_headers = ?,"
            " response_body = ?, error = ? WHERE id = ?",
            (
                _now(),
                status,
                None if headers is None else json.dumps(headers),
                body,
                error,
                exchange_id,
            ),
        )
        self._db.commit()

    def exchanges(self) -> list[sqlite3.Row]:
        self._db.row_factory = sqlite3.Row
        try:
            return self._db.execute("SELECT * FROM exchanges ORDER BY id").fetchall()
        finally:
            self._db.row_factory = None

    def tokens_spent(self, *, start: str, end: str) -> int:
        """Sum of `usage.total_tokens` over exchanges with `started_at` in `[start, end)`
        (UTC ISO strings, the same format `started_at` is written in — the caller converts
        whatever boundary it means into that format before calling).

        `response_body` is a BLOB holding the reply exactly as it came back, not something
        SQLite can filter with `LIKE`, so every candidate row is decoded here rather than
        at the query. Two shapes, because the proxy records both: a whole JSON object, and
        a stream of `data:` frames. A row with no `usage` object at all — a `/v1/models`
        listing, a failed exchange, a stream the client cut off before the final frame —
        is normal, not corrupt: it contributes zero and is never allowed to raise.
        """
        total = 0
        for (body,) in self._db.execute(
            "SELECT response_body FROM exchanges WHERE started_at >= ? AND started_at < ?",
            (start, end),
        ):
            total += _tokens_in(body)
        return total
