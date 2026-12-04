"""TokenJuice: a tool output over the size floor is stashed verbatim under its own
hash and replaced by a short preview carrying a ⟦tj:<hash>⟧ marker, but only when that
preview is smaller than the original — the marker line has a fixed cost, so a short
enough input comes back unchanged instead. Nothing under the floor is touched, and the
marker always points at a byte-exact original — retrieved, ranged or whole, through
`JuiceStash.get`.
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

# Below this many bytes, stashing costs more than it saves.
FLOOR_BYTES = 2048
# Chars of the original kept in the clear at each end of a squeezed preview.
PREVIEW_CHARS = 200

MARKER_RE = re.compile(r"⟦tj:([0-9a-f]{64})⟧")

SCHEMA = """
CREATE TABLE IF NOT EXISTS juice_stash (
    digest     TEXT PRIMARY KEY,
    content    BLOB NOT NULL,
    length     INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now(UTC).isoformat()


def marker(digest: str) -> str:
    return f"⟦tj:{digest}⟧"


class JuiceStash:
    """Verbatim originals, keyed by their own SHA-256 — the same content stashed twice
    lands on the same row, so a repeated tool output costs nothing extra to keep."""

    def __init__(self, path: Path) -> None:
        self.path = path
        if str(path) != ":memory:":
            path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(SCHEMA)
        self._db.commit()

    def close(self) -> None:
        self._db.close()

    def put(self, content: bytes) -> str:
        digest = hashlib.sha256(content).hexdigest()
        self._db.execute(
            "INSERT OR IGNORE INTO juice_stash (digest, content, length, created_at)"
            " VALUES (?, ?, ?, ?)",
            (digest, content, len(content), _now()),
        )
        self._db.commit()
        return digest

    def length(self, digest: str) -> int | None:
        row = self._db.execute(
            "SELECT length FROM juice_stash WHERE digest = ?", (digest,)
        ).fetchone()
        return None if row is None else int(row[0])

    def get(self, digest: str, start: int = 0, end: int | None = None) -> bytes | None:
        """The stashed original, or the `[start, end)` byte slice of it. None if unknown."""
        row = self._db.execute(
            "SELECT content, length FROM juice_stash WHERE digest = ?", (digest,)
        ).fetchone()
        if row is None:
            return None
        content, length = row
        start = max(0, start)
        end = length if end is None else min(end, length)
        return content[start:end]


def _preview(text: str, digest: str, raw_len: int) -> str:
    head = text[:PREVIEW_CHARS]
    tail = text[-PREVIEW_CHARS:] if len(text) > 2 * PREVIEW_CHARS else ""
    line = (
        f"{marker(digest)} {raw_len} bytes stashed —"
        f" GET /v1/context/juice/{digest} (Range: bytes=start-end for a slice)"
    )
    parts = [p for p in (head, line, tail) if p]
    return "\n".join(parts)


def squeeze(text: str, stash: JuiceStash, floor: int = FLOOR_BYTES) -> str:
    """Text at or under the floor comes back unchanged. Over it, the original is stashed
    verbatim and a short preview with its retrieval marker comes back instead, but only
    if that preview is actually smaller — never grows what went in. `floor` defaults to
    the module's own, but a caller with a configured size (B1's artifact floor) or a
    last-resort compaction (floor 0) passes its own.
    """
    raw = text.encode("utf-8")
    if len(raw) <= floor:
        return text
    digest = stash.put(raw)
    preview = _preview(text, digest, len(raw))
    if len(preview.encode("utf-8")) >= len(raw):
        # The marker line itself is fixed-size (~180 bytes): for input this short,
        # even the leanest preview would grow it. Stashing already happened above
        # (harmless — content-addressed, and a caller can still fetch it by digest
        # if it learns the hash some other way), but the window gets the original.
        return text
    return preview


def parse_range(header: str, length: int) -> tuple[int, int] | None:
    """A single `bytes=start-end` spec against a known length, RFC 9110 §14.1.2 semantics.
    None for anything malformed or unsatisfiable — the caller answers 416.
    """
    match = re.fullmatch(r"bytes=(\d*)-(\d*)", header.strip())
    if not match or match.group(1) == match.group(2) == "":
        return None
    start_s, end_s = match.groups()
    if start_s == "":
        suffix = int(end_s)
        if suffix == 0:
            return None
        return max(0, length - suffix), length
    start = int(start_s)
    end = length if end_s == "" else int(end_s) + 1
    if start >= length or start >= end:
        return None
    return start, min(end, length)


__all__ = [
    "FLOOR_BYTES",
    "JuiceStash",
    "MARKER_RE",
    "marker",
    "parse_range",
    "squeeze",
]
