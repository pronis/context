"""The R8 ledger: every cloud call is a logged exception, with its budget.

One row per attempted escalation — sent or refused — carrying model, tokens, cost, and the
reason R4 gave for leaving the box. The caps are read from the same rows: spend for today and
spend for one task, both hard stops, checked before the request is built rather than after.

The second table holds the egress descriptors: one row written *before* each non-local
request is sent, resolved afterwards with the model that actually answered. The two halves
are one row on purpose — a descriptor whose promise was never checked against the answer is
the failure this mechanism exists to catch.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

SENT = "sent"
BLOCKED = "blocked"
FAILED = "failed"
# Where the cost number came from, in the token_source idiom of `tokens.py`: an estimate is
# never later read as a measurement.
UPSTREAM = "upstream"
ESTIMATE = "estimate"

SCHEMA = """
CREATE TABLE IF NOT EXISTS cloud_calls (
    id                INTEGER PRIMARY KEY,
    at                TEXT NOT NULL,
    day               TEXT NOT NULL,
    session_key       TEXT NOT NULL,
    task              TEXT NOT NULL,
    purpose           TEXT NOT NULL,
    model             TEXT NOT NULL,
    reason            TEXT NOT NULL,
    status            TEXT NOT NULL,
    prompt_tokens     INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL,
    cost_usd          REAL NOT NULL,
    cost_source       TEXT NOT NULL,
    redactions        INTEGER NOT NULL,
    detail            TEXT
);
CREATE INDEX IF NOT EXISTS cloud_calls_by_day ON cloud_calls (day);

CREATE TABLE IF NOT EXISTS egress_events (
    id              INTEGER PRIMARY KEY,
    at              TEXT NOT NULL,
    session_key     TEXT NOT NULL,
    task            TEXT NOT NULL,
    purpose         TEXT NOT NULL,
    service         TEXT NOT NULL,
    model_requested TEXT NOT NULL,
    model_selection TEXT NOT NULL,
    data_kinds      TEXT NOT NULL,
    reason          TEXT NOT NULL,
    risk            TEXT NOT NULL,
    model_answered  TEXT,
    model_match     TEXT NOT NULL
);
"""

# How the model that answered compared with the one the descriptor promised.
PENDING = "pending"
MATCH = "match"
MISMATCH = "mismatch"
# The upstream named no model in its answer; `auto` in particular may not.
UNREPORTED = "unreported"


def _now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True)
class CloudCall:
    session_key: str
    task: str
    purpose: str
    model: str
    reason: str
    status: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    cost_source: str = ESTIMATE
    redactions: int = 0
    detail: str | None = None


@dataclass(frozen=True)
class Caps:
    per_day_usd: float
    per_task_usd: float
    per_month_usd: float


class Ledger:
    def __init__(self, path: Path) -> None:
        if str(path) != ":memory:":
            path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(SCHEMA)
        self._db.commit()

    def close(self) -> None:
        self._db.close()

    def record(self, call: CloudCall) -> int:
        now = _now()
        cursor = self._db.execute(
            "INSERT INTO cloud_calls (at, day, session_key, task, purpose, model, reason,"
            " status, prompt_tokens, completion_tokens, cost_usd, cost_source, redactions,"
            " detail) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                now.isoformat(),
                now.date().isoformat(),
                call.session_key,
                call.task,
                call.purpose,
                call.model,
                call.reason,
                call.status,
                call.prompt_tokens,
                call.completion_tokens,
                call.cost_usd,
                call.cost_source,
                call.redactions,
                call.detail,
            ),
        )
        self._db.commit()
        return int(cursor.lastrowid)

    def entries(self, limit: int = 100) -> list[dict]:
        return [
            dict(row)
            for row in self._db.execute(
                "SELECT * FROM cloud_calls ORDER BY id DESC LIMIT ?", (limit,)
            )
        ]

    def record_egress(
        self, *, session_key: str, task: str, purpose: str, descriptor
    ) -> int:
        """The descriptor row, written before the request leaves. `pending` until the answer
        comes back: a row still pending after the call means the request never resolved."""
        cursor = self._db.execute(
            "INSERT INTO egress_events (at, session_key, task, purpose, service,"
            " model_requested, model_selection, data_kinds, reason, risk, model_answered,"
            " model_match) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)",
            (
                _now().isoformat(),
                session_key,
                task,
                purpose,
                descriptor.service,
                descriptor.model_requested,
                descriptor.model_selection,
                json.dumps(list(descriptor.data_kinds)),
                descriptor.reason,
                descriptor.risk,
                PENDING,
            ),
        )
        self._db.commit()
        return int(cursor.lastrowid)

    def resolve_egress(self, event_id: int, model_answered: str | None) -> str:
        """Close a descriptor with the model that actually answered, and say whether it is
        the one we announced. Returns the verdict it recorded."""
        row = self._db.execute(
            "SELECT model_requested FROM egress_events WHERE id = ?", (event_id,)
        ).fetchone()
        if row is None:
            return UNREPORTED
        if not model_answered:
            verdict = UNREPORTED
        else:
            verdict = MATCH if model_answered == row["model_requested"] else MISMATCH
        self._db.execute(
            "UPDATE egress_events SET model_answered = ?, model_match = ? WHERE id = ?",
            (model_answered or None, verdict, event_id),
        )
        self._db.commit()
        return verdict

    def egress_entries(self, limit: int = 100) -> list[dict]:
        return [
            dict(row, data_kinds=json.loads(row["data_kinds"]))
            for row in self._db.execute(
                "SELECT * FROM egress_events ORDER BY id DESC LIMIT ?", (limit,)
            )
        ]

    def spent_today(self) -> float:
        return self._sum("day = ?", (_now().date().isoformat(),))

    def spent_this_month(self) -> float:
        return self._sum("day LIKE ?", (_now().strftime("%Y-%m") + "-%",))

    def spent_on_task(self, task: str) -> float:
        return self._sum("task = ?", (task,))

    def _sum(self, where: str, params: tuple) -> float:
        row = self._db.execute(
            f"SELECT COALESCE(SUM(cost_usd), 0) AS c FROM cloud_calls WHERE {where}", params
        ).fetchone()
        return float(row["c"])

    def over_cap(self, caps: Caps, task: str, estimate: float) -> str | None:
        """The hard stop: the sentence to refuse with, or None to let the call leave.

        Charged against what this call would cost at the table's prices — a call is refused
        before it is sent, never merely noticed once the money is gone.
        """
        day = self.spent_today()
        if day + estimate > caps.per_day_usd:
            return (
                f"daily cloud budget exhausted: ${day:.4f} spent today, this call is worth"
                f" ${estimate:.4f}, cap is ${caps.per_day_usd:.2f}"
            )
        month = self.spent_this_month()
        if month + estimate > caps.per_month_usd:
            return (
                f"monthly cloud budget exhausted: ${month:.4f} spent this month, this call is"
                f" worth ${estimate:.4f}, cap is ${caps.per_month_usd:.2f}"
            )
        on_task = self.spent_on_task(task)
        if on_task + estimate > caps.per_task_usd:
            return (
                f"task cloud budget exhausted for {task!r}: ${on_task:.4f} spent, this call is"
                f" worth ${estimate:.4f}, cap is ${caps.per_task_usd:.2f}"
            )
        return None


__all__ = [
    "BLOCKED",
    "ESTIMATE",
    "FAILED",
    "MATCH",
    "MISMATCH",
    "PENDING",
    "SENT",
    "UNREPORTED",
    "UPSTREAM",
    "Caps",
    "CloudCall",
    "Ledger",
]
