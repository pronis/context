"""The scroll: every turn kept verbatim in SQLite FTS5, evicted by sequence span.

Eviction never rewrites and never summarises a turn — it marks a span of sequence
numbers as evicted and leaves one headline in its place. The rows stay where they were,
so `span_turns` gives the span back byte for byte. Which turns may go, in what order,
and when loose headlines fold into one compaction marker is the policy table's call
(`policy.POLICY`); a compaction keeps every span and turn under it and restores in one call.

An optional `Refiner` (refine.py) may supply that headline's text instead of the mechanical
`headline_for`; either way the rows it describes are untouched and `span_turns` still hands
them back verbatim. See refine.py for what that seam is and is not for.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from pronis_context.egress import LOCAL, excluded, provenance_of
from pronis_context.policy import HISTORY, POLICY, Policy, section_of
from pronis_context.refine import Refiner
from pronis_context.window import CONFIGURED
from pronis_context.wire import header

DEFAULT_WINDOW_TOKENS = 8192
EVICT_AT = POLICY.evict_at
# The newest turns are what the next request is about; a span never swallows them.
KEEP_LATEST = 2
HEADLINE_QUOTE = 80

# A caller that knows its own conversation says so; nothing in the OpenAI request
# model does (Fabric Specs §"threadId / runId are not on the wire").
# Read through wire.header, so x-pronis-session counts too.
SESSION_HEADERS = ("x-hai-session", "x-session-id")

SCHEMA = """
CREATE TABLE IF NOT EXISTS compactions (
    id          INTEGER PRIMARY KEY,
    session_key TEXT NOT NULL,
    first_seq   INTEGER NOT NULL,
    last_seq    INTEGER NOT NULL,
    spans       INTEGER NOT NULL,
    tokens      INTEGER NOT NULL,
    marker      TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    restored_at TEXT,
    superseded_by INTEGER REFERENCES compactions (id)
);
CREATE TABLE IF NOT EXISTS spans (
    id            INTEGER PRIMARY KEY,
    session_key   TEXT NOT NULL,
    first_seq     INTEGER NOT NULL,
    last_seq      INTEGER NOT NULL,
    tokens        INTEGER NOT NULL,
    headline      TEXT NOT NULL,
    evicted_at    TEXT NOT NULL,
    compaction_id INTEGER REFERENCES compactions (id)
);
CREATE TABLE IF NOT EXISTS turns (
    id            INTEGER PRIMARY KEY,
    session_key   TEXT NOT NULL,
    seq           INTEGER NOT NULL,
    role          TEXT NOT NULL,
    section       TEXT NOT NULL DEFAULT 'history',
    provenance    TEXT NOT NULL DEFAULT 'local',
    content       TEXT NOT NULL,
    digest        TEXT NOT NULL,
    tokens        INTEGER NOT NULL,
    token_source  TEXT NOT NULL,
    model         TEXT,
    window_source TEXT NOT NULL DEFAULT 'configured',
    created_at    TEXT NOT NULL,
    span_id       INTEGER REFERENCES spans (id),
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
ADDED_COLUMNS = (
    ("turns", "section", "TEXT NOT NULL DEFAULT 'history'"),
    ("turns", "provenance", "TEXT NOT NULL DEFAULT 'local'"),
    ("turns", "model", "TEXT"),
    ("turns", "window_source", "TEXT NOT NULL DEFAULT 'configured'"),
    ("spans", "compaction_id", "INTEGER REFERENCES compactions (id)"),
)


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
        value = header(headers, name).strip()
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
    section: str = HISTORY
    # Where the turn came from (`egress.provenance_of`); the egress fence filters on it.
    provenance: str = LOCAL
    # What a pre-prune squeeze started from, when `content` is a stashed preview of it —
    # dedup keys off what the client actually sent, not the shrunk form kept on the scroll.
    dedup_content: str | None = None
    # The `model` field of the request this turn was recorded from — already on the wire
    # of every OpenAI-compatible chat-completions body (window.py records the analogous
    # fact for the window itself).
    model: str | None = None
    window_source: str = CONFIGURED


def headline_for(rows: list[sqlite3.Row]) -> str:
    """One line, and every word of it verbatim or arithmetic — never a summary."""
    quote = " ".join(rows[0]["content"].split())[:HEADLINE_QUOTE]
    tokens = sum(row["tokens"] for row in rows)
    return (
        f"[evicted] turns {rows[0]['seq']}-{rows[-1]['seq']} ({len(rows)} turns, {tokens} tokens)"
        f' opening "{quote}" — recall in full: GET /v1/context/spans/{{span}}'
    )


def compaction_marker(spans: list[sqlite3.Row], turns: int) -> str:
    """One line; every word verbatim or arithmetic, like a headline."""
    tokens = sum(span["tokens"] for span in spans)
    return (
        f"[compacted] turns {spans[0]['first_seq']}-{spans[-1]['last_seq']}"
        f" ({len(spans)} spans, {turns} turns, {tokens} tokens) kept verbatim:"
        " GET /v1/context/compactions/{compaction} — restore:"
        " POST /v1/context/compactions/{compaction}/restore"
    )


class ScrollStore:
    def __init__(
        self,
        path: Path,
        window_tokens: int = DEFAULT_WINDOW_TOKENS,
        policy: Policy = POLICY,
        refiner: Refiner | None = None,
    ) -> None:
        self.window_tokens = window_tokens
        self.policy = policy
        # None (the default) reproduces today's behaviour byte for byte: the headline
        # stays exactly `headline_for(rows)`. See refine.py for what setting this changes
        # and, just as deliberately, what it does not.
        self.refiner = refiner
        if str(path) != ":memory:":
            path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(SCHEMA)
        for table, column, definition in ADDED_COLUMNS:
            present = {row["name"] for row in self._db.execute(f"PRAGMA table_info({table})")}
            if column not in present:
                self._db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")
        self._db.commit()

    def close(self) -> None:
        self._db.close()

    @property
    def evict_above(self) -> int:
        return self.policy.evict_above(self.window_tokens)

    @property
    def budgets(self) -> dict[str, int]:
        return self.policy.budget_table(self.window_tokens)

    def append(self, session_key: str, turn: Turn) -> int:
        row = self._db.execute(
            "SELECT COALESCE(MAX(seq), 0) AS seq FROM turns WHERE session_key = ?", (session_key,)
        ).fetchone()
        seq = row["seq"] + 1
        dedup_content = turn.content if turn.dedup_content is None else turn.dedup_content
        self._db.execute(
            "INSERT INTO turns (session_key, seq, role, section, provenance, content, digest,"
            " tokens, token_source, model, window_source, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                session_key,
                seq,
                turn.role,
                turn.section,
                turn.provenance,
                turn.content,
                digest(turn.role, dedup_content),
                turn.tokens,
                turn.token_source,
                turn.model,
                turn.window_source,
                _now(),
            ),
        )
        self._db.commit()
        return seq

    def unrecorded(self, session_key: str, messages: list[dict]) -> list[Turn]:
        """The messages of this request that are not already on the scroll, uncounted.

        A client resends its whole history every call, so all but the tail is a repeat.
        Matching is by content digest and by count, so a genuine repeat ("ok" twice) is
        recorded twice. Token counting is the caller's; `tokens` comes back as 0.
        """
        known = Counter(
            row["digest"]
            for row in self._db.execute(
                "SELECT digest FROM turns WHERE session_key = ?", (session_key,)
            )
        )
        new: list[Turn] = []
        for message in messages:
            role, content = message.get("role", "user"), message_text(message)
            key = digest(role, content)
            if known[key]:
                known[key] -= 1
                continue
            new.append(Turn(role, content, 0, "", section_of(message), provenance_of(message)))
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

    def section_tokens(self, session_key: str) -> dict[str, int]:
        return {
            row["section"]: int(row["t"])
            for row in self._db.execute(
                "SELECT section, SUM(tokens) AS t FROM turns"
                " WHERE session_key = ? AND span_id IS NULL GROUP BY section",
                (session_key,),
            )
        }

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

    def compaction(self, compaction_id: int) -> sqlite3.Row | None:
        return self._db.execute(
            "SELECT * FROM compactions WHERE id = ?", (compaction_id,)
        ).fetchone()

    def compaction_spans(self, compaction_id: int) -> list[sqlite3.Row]:
        return self._db.execute(
            "SELECT * FROM spans WHERE compaction_id = ? ORDER BY first_seq", (compaction_id,)
        ).fetchall()

    def compaction_turns(self, compaction_id: int) -> list[sqlite3.Row]:
        return self._db.execute(
            "SELECT turns.* FROM turns JOIN spans ON spans.id = turns.span_id"
            " WHERE spans.compaction_id = ? ORDER BY turns.seq",
            (compaction_id,),
        ).fetchall()

    def view(self, session_key: str) -> list[dict]:
        """The scroll as the window sees it: pinned and live turns, one headline per loose
        span, one marker per compaction, each in the place of what it stands for."""
        entries = [
            {
                "kind": "headline",
                "seq": row["first_seq"],
                "span": row["id"],
                "text": row["headline"],
            }
            for row in self.spans(session_key)
            if row["compaction_id"] is None
        ]
        entries += [
            {
                "kind": "compaction",
                "seq": row["first_seq"],
                "compaction": row["id"],
                "text": row["marker"],
            }
            for row in self._db.execute(
                "SELECT * FROM compactions WHERE session_key = ? AND restored_at IS NULL"
                " AND superseded_by IS NULL",
                (session_key,),
            )
        ]
        entries += [
            {
                "kind": "turn",
                "seq": row["seq"],
                "role": row["role"],
                "section": row["section"],
                "content": row["content"],
                "tokens": row["tokens"],
                "token_source": row["token_source"],
                "model": row["model"],
                "window_source": row["window_source"],
            }
            for row in self.live_turns(session_key)
        ]
        return sorted(entries, key=lambda entry: entry["seq"])

    def evict_to_budget(self, session_key: str) -> int | None:
        """Drain sections in the policy's order, oldest first, until the scroll is back under
        budget; pinned sections and the newest turns are never taken. Returns the id of the
        last span cut, then folds loose headlines when the policy says so."""
        live = self.live_turns(session_key)
        totals = Counter({row["section"]: 0 for row in live})
        for row in live:
            totals[row["section"]] += row["tokens"]
        total = sum(totals.values())
        keep = {row["seq"] for row in live[len(live) - KEEP_LATEST :]}
        limits = self.budgets
        span_id = None
        for section in self.policy.evict_order:
            if section in self.policy.pinned:
                continue
            capped = section in self.policy.budgets
            taken: list[sqlite3.Row] = []
            for row in live:
                if row["section"] != section or row["seq"] in keep:
                    continue
                if total <= self.evict_above and not (capped and totals[section] > limits[section]):
                    break
                taken.append(row)
                total -= row["tokens"]
                totals[section] -= row["tokens"]
            if taken:
                span_id = self._cut_span(session_key, taken)
        if span_id is not None:
            self.compact_if_due(session_key)
        return span_id

    def _cut_span(self, session_key: str, rows: list[sqlite3.Row]) -> int:
        headline = headline_for(rows) if self.refiner is None else self.refiner.refine(rows)
        cursor = self._db.execute(
            "INSERT INTO spans (session_key, first_seq, last_seq, tokens, headline, evicted_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (
                session_key,
                rows[0]["seq"],
                rows[-1]["seq"],
                sum(row["tokens"] for row in rows),
                headline,
                _now(),
            ),
        )
        span_id = int(cursor.lastrowid)
        self._db.execute(
            "UPDATE spans SET headline = REPLACE(headline, '{span}', ?) WHERE id = ?",
            (str(span_id), span_id),
        )
        self._db.executemany(
            "UPDATE turns SET span_id = ? WHERE id = ?", [(span_id, row["id"]) for row in rows]
        )
        self._db.commit()
        return span_id

    def active_compaction(self, session_key: str) -> sqlite3.Row | None:
        return self._db.execute(
            "SELECT * FROM compactions WHERE session_key = ? AND restored_at IS NULL"
            " AND superseded_by IS NULL",
            (session_key,),
        ).fetchone()

    def compact_if_due(self, session_key: str) -> int | None:
        """Fold the loose headlines into one marker once there are more than the policy
        allows. A session shows one marker: the new one takes over the spans of the one
        before it. Nothing under a marker moves — spans and turns stay, `restore` undoes it."""
        loose = [s for s in self.spans(session_key) if s["compaction_id"] is None]
        if len(loose) <= self.policy.compact_after:
            return None
        previous = self.active_compaction(session_key)
        if previous is not None:
            loose = self.compaction_spans(previous["id"]) + loose
        turns = sum(len(self.span_turns(span["id"])) for span in loose)
        cursor = self._db.execute(
            "INSERT INTO compactions (session_key, first_seq, last_seq, spans, tokens, marker,"
            " created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                session_key,
                loose[0]["first_seq"],
                loose[-1]["last_seq"],
                len(loose),
                sum(span["tokens"] for span in loose),
                compaction_marker(loose, turns),
                _now(),
            ),
        )
        compaction_id = int(cursor.lastrowid)
        self._db.execute(
            "UPDATE compactions SET marker = REPLACE(marker, '{compaction}', ?) WHERE id = ?",
            (str(compaction_id), compaction_id),
        )
        self._db.executemany(
            "UPDATE spans SET compaction_id = ? WHERE id = ?",
            [(compaction_id, span["id"]) for span in loose],
        )
        if previous is not None:
            self._db.execute(
                "UPDATE compactions SET superseded_by = ? WHERE id = ?",
                (compaction_id, previous["id"]),
            )
        self._db.commit()
        return compaction_id

    def restore_compaction(self, compaction_id: int) -> sqlite3.Row | None:
        """Put the headlines back where the marker stood. The marker row stays, dated, so the
        transcript still shows that a compaction happened and was undone."""
        row = self.compaction(compaction_id)
        if row is None:
            return None
        if row["restored_at"] is None:
            self._db.execute(
                "UPDATE spans SET compaction_id = NULL WHERE compaction_id = ?", (compaction_id,)
            )
            self._db.execute(
                "UPDATE compactions SET restored_at = ? WHERE id = ?", (_now(), compaction_id)
            )
            self._db.commit()
        return self.compaction(compaction_id)

    def retrieve(self, session_key: str, *, exclude_provenance: tuple[str, ...]) -> list[dict]:
        """The live scroll as a cloud-bound prompt may see it — the only retrieval the cloud
        path is allowed to call, and the one place its provenance filter can still be applied
        (Spec 4 rule 2). `exclude_provenance` has no default on purpose: forgetting the filter
        raises, it does not quietly send the texts.
        """
        return [
            dict(row)
            for row in self.live_turns(session_key)
            if not excluded(row["provenance"], exclude_provenance)
        ]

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
