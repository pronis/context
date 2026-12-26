"""Transcript store: request and response bytes exactly as they crossed the port, and what each
call took. The bytes can be given a limited life (`drop_text`); the row itself stays."""

from __future__ import annotations

import json
import shutil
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
# `model` and the token counts are the reply's own, kept beside it so they outlive its text;
# `total_tokens` is 0 for a reply that counted nothing, NULL on a row nobody has counted (one
# still running, or from before the column). `text_dropped_at`: when the bodies were emptied.
ADDED_COLUMNS = (
    ("exchanges", "concept_sources", "TEXT"),
    ("exchanges", "principal", "TEXT"),
    ("exchanges", "model", "TEXT"),
    ("exchanges", "prompt_tokens", "INTEGER"),
    ("exchanges", "completion_tokens", "INTEGER"),
    ("exchanges", "total_tokens", "INTEGER"),
    ("exchanges", "text_dropped_at", "TEXT"),
)
# These columns sit after the bodies in a row, so reading one walks megabytes; the indexes answer
# the day's total and "which rows still hold old text" without touching a body.
INDEXES = """
CREATE INDEX IF NOT EXISTS exchanges_tokens ON exchanges (started_at, total_tokens);
CREATE INDEX IF NOT EXISTS exchanges_text ON exchanges (started_at) WHERE text_dropped_at IS NULL;
"""


def _counts_in(body: bytes | None) -> tuple[str | None, int | None, int | None, int]:
    """`(model, prompt, completion, total)` out of one recorded reply, whole or streamed.

    Every real chat request through this proxy is streamed, and a streamed reply is
    not JSON — it is `data: {...}` frames, so parsing the body as one object failed
    on its first character and every such exchange counted as zero. The meter read
    46 tokens on a day that actually spent thousands, and the trust dial reads that
    number: a budget that is never approached is a budget that never fires.

    The usage frame is the last one carrying it, so the frames are walked from the
    end and the walk stops at the first hit rather than parsing 180 KB of deltas.
    """
    if not body:
        return None, None, None, 0
    try:
        payload = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        payload = None
    if payload is None:
        for line in reversed(body.split(b"\n")):
            if not line.startswith(b"data:") or (payload and b'"usage"' not in line):
                continue
            try:
                frame = json.loads(line[5:].strip())
            except (ValueError, UnicodeDecodeError):
                continue
            if not isinstance(frame, dict):
                continue
            payload = payload or frame  # a reply that counted nothing still names its model
            if isinstance(frame.get("usage"), dict):
                payload = frame
                break
    if not isinstance(payload, dict):
        return None, None, None, 0
    usage = payload.get("usage")
    usage = usage if isinstance(usage, dict) else {}
    prompt, completion, total = (
        value if isinstance(value := usage.get(key), int) else None
        for key in ("prompt_tokens", "completion_tokens", "total_tokens")
    )
    model = payload.get("model")
    return model if isinstance(model, str) else None, prompt, completion, total or 0


def _now() -> str:
    return datetime.now(UTC).isoformat()


class TranscriptStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        if str(path) != ":memory:":
            path.parent.mkdir(parents=True, exist_ok=True)
        # One connection, one process, short writes: sqlite's own locking is enough.
        self._db = sqlite3.connect(path, check_same_thread=False)
        # Takes effect only on a new file: a log from before is switched by `reclaim`.
        self._db.execute("PRAGMA auto_vacuum = INCREMENTAL")
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(SCHEMA)
        for table, column, definition in ADDED_COLUMNS:
            present = {row[1] for row in self._db.execute(f"PRAGMA table_info({table})")}
            if column not in present:
                self._db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")
        self._db.executescript(INDEXES)
        # Debian builds sqlite to overwrite every freed page with zeros, which would write the
        # whole log out once more while `drop_text` empties it.
        self._db.execute("PRAGMA secure_delete = FAST")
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
            " response_body = ?, error = ?, model = ?, prompt_tokens = ?, completion_tokens = ?,"
            " total_tokens = ? WHERE id = ?",
            (
                _now(),
                status,
                None if headers is None else json.dumps(headers),
                body,
                error,
                *_counts_in(body),
                exchange_id,
            ),
        )
        self._db.commit()

    def drop_text(self, *, before: str, limit: int = 20) -> int:
        """Empty the bodies of up to `limit` exchanges started before `before`, oldest first, and
        say how many. When, who, status, headers, model and token counts stay: a row from before
        the counts were kept is counted here first, while its reply can still be read."""
        rows = self._db.execute(
            "SELECT id FROM exchanges WHERE text_dropped_at IS NULL AND started_at < ?"
            " ORDER BY started_at LIMIT ?", (before, limit),
        ).fetchall()
        # Waiting for the disk on each step would hold up every request; an emptying lost to a
        # power cut is done again, and the log's other writes still wait.
        synced = self._db.execute("PRAGMA synchronous").fetchone()[0]
        self._db.execute("PRAGMA synchronous = NORMAL")
        try:
            with self._db:
                for (exchange_id,) in rows:
                    body = self._db.execute(
                        "SELECT response_body FROM exchanges WHERE id = ?", (exchange_id,)
                    ).fetchone()[0]
                    self._db.execute(
                        "UPDATE exchanges SET request_body = x'', response_body = x'', model = ?,"
                        " prompt_tokens = ?, completion_tokens = ?, total_tokens = ?,"
                        " text_dropped_at = ? WHERE id = ?",
                        (*_counts_in(body), _now(), exchange_id),
                    )
        finally:
            self._db.execute(f"PRAGMA synchronous = {synced}")
        return len(rows)

    def reclaim(self, *, pages: int = 2048) -> int:
        """Give up to `pages` of the room `drop_text` freed back to the disk and say how many free
        pages are left. Without it the file never shrinks. A log from before incremental vacuum
        is rewritten whole once (VACUUM: about 105 s for 5 GB on an NVMe laptop, every request waiting),
        and only when the disk has room for a second copy; otherwise nothing changes."""
        if str(self.path) == ":memory:":
            return 0
        if self._db.execute("PRAGMA auto_vacuum").fetchone()[0] != 2:
            if not self._db.execute("PRAGMA freelist_count").fetchone()[0]:
                return 0
            if shutil.disk_usage(self.path.parent).free < 2 * self.path.stat().st_size:
                return 0
            self._db.execute("PRAGMA auto_vacuum = INCREMENTAL")
            self._db.execute("VACUUM")
        else:
            self._db.execute(f"PRAGMA incremental_vacuum({int(pages)})").fetchall()
        left = self._db.execute("PRAGMA freelist_count").fetchone()[0]
        if not left:  # the file shrinks only when the WAL is written back
            self._db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        return left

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

        Each row carries its own count from the moment its reply ended. Only a row from before
        the count was kept is decoded: its `response_body` holds the reply exactly as it came
        back, a whole JSON object or a stream of `data:` frames. A row with no `usage` object at
        all — a `/v1/models` listing, a failed exchange, a stream the client cut off before the
        final frame — is normal, not corrupt: it contributes zero and is never allowed to raise.
        """
        total = 0
        for exchange_id, tokens in self._db.execute(
            "SELECT id, total_tokens FROM exchanges WHERE started_at >= ? AND started_at < ?",
            (start, end),
        ).fetchall():
            if tokens is None:
                tokens = _counts_in(self._db.execute(
                    "SELECT response_body FROM exchanges WHERE id = ?", (exchange_id,)
                ).fetchone()[0])[3]
            total += tokens
        return total
