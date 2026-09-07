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
ADDED_COLUMNS = (("exchanges", "concept_sources", "TEXT"),)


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
    ) -> int:
        cur = self._db.execute(
            "INSERT INTO exchanges (started_at, method, path, upstream, request_headers,"
            " request_body, concept_sources) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (_now(), method, path, upstream, json.dumps(headers), body, concept_sources),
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

        `response_body` is a BLOB holding plain JSON text, not something SQLite can filter
        with `LIKE`, so every candidate row is decoded and parsed here rather than at the
        query. A row with no `usage` object at all — a `/v1/models` listing, a failed
        exchange, a streamed reply with no final usage frame — is normal, not corrupt: it
        contributes zero and is never allowed to raise.
        """
        total = 0
        for (body,) in self._db.execute(
            "SELECT response_body FROM exchanges WHERE started_at >= ? AND started_at < ?",
            (start, end),
        ):
            if not body:
                continue
            try:
                payload = json.loads(body)
            except (ValueError, UnicodeDecodeError):
                continue
            usage = payload.get("usage") if isinstance(payload, dict) else None
            tokens = usage.get("total_tokens") if isinstance(usage, dict) else None
            if isinstance(tokens, int):
                total += tokens
        return total
