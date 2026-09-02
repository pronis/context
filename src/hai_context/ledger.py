"""The R8 ledger: every cloud call is a logged exception, with its budget.

One row per attempted escalation — sent or refused — carrying model, tokens, cost, and the
reason R4 gave for leaving the box. The caps are read from the same rows: spend for today and
spend for one task, both hard stops, checked before the request is built rather than after.
"""

from __future__ import annotations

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
"""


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

    def spent_today(self) -> float:
        return self._sum("day = ?", (_now().date().isoformat(),))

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
        on_task = self.spent_on_task(task)
        if on_task + estimate > caps.per_task_usd:
            return (
                f"task cloud budget exhausted for {task!r}: ${on_task:.4f} spent, this call is"
                f" worth ${estimate:.4f}, cap is ${caps.per_task_usd:.2f}"
            )
        return None


__all__ = ["BLOCKED", "ESTIMATE", "FAILED", "SENT", "UPSTREAM", "Caps", "CloudCall", "Ledger"]
