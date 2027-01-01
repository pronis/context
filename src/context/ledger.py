"""The R8 ledger: every cloud call is a logged exception, with its budget.

One row per attempted escalation — sent or refused — carrying model, tokens, cost, and the
reason R4 gave for leaving the box. The caps are read from the same rows: spend for today and
spend for one task, both hard stops, checked before the request is built rather than after.
Because the caps are enforced from these same rows (`spent_today`, `spent_this_month`,
`spent_on_task`, `over_cap`), a deleted or edited row does not just hide a call — it hands
back budget. `cloud_calls` rows are hash-chained (`prev_hash`, `row_hash`) so a targeted edit
or deletion no longer passes `verify()` unnoticed.

This is tamper-EVIDENCE, not tamper-proofing: anything that can write the sqlite file can
recompute the whole chain from scratch. What the chain buys is that a quiet edit or deletion
of one row — a component trimming its own spend — no longer passes silently; it does not
defend against an attacker with the discipline to rewrite everything after the point they
touch.

A chain that only links neighbours has a blind spot: deleting the newest rows leaves the
survivors linking correctly to each other, so a walk from row 1 finds nothing wrong — nothing
records how long the chain is supposed to be. `chain_head` closes that: one row holding the
last `row_hash` and the total row count, written in the same transaction as each `record()`
so the two can never disagree through an ordinary crash. `verify()` compares it against the
table's actual tail and reports a mismatch as truncation, distinct from a mid-chain edit. This
narrows the blind spot, it does not close it: the head lives in the same sqlite file as the
rows it watches, so whatever can truncate `cloud_calls` can also rewrite `chain_head` to match
— what this buys is that truncation stops being free, not that it becomes impossible.

`egress_events` is deliberately NOT chained: `resolve_egress` mutates a row after insert by
design (the answering model arrives later), and chaining a row that is meant to change is how
a verifier ends up crying wolf on every ordinary use.

The second table holds the egress descriptors: one row written *before* each non-local
request is sent, resolved afterwards with the model that actually answered. The two halves
are one row on purpose — a descriptor whose promise was never checked against the answer is
the failure this mechanism exists to catch.

The day and month caps are the owner's, not one box's: with a `spend_dir` (a folder Syncthing
carries between his boxes) each ledger writes its own totals to `<host>.json` there and counts
the other boxes' files against the caps. Only totals cross, never the database, and each file
has one writer. The task cap stays local, since a task runs on one box.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import threading
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

logger = logging.getLogger(__name__)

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
    detail            TEXT,
    prev_hash         TEXT,
    row_hash          TEXT
);
CREATE INDEX IF NOT EXISTS cloud_calls_by_day ON cloud_calls (day);

-- The chain's expected tail, one row (id=1), kept current by record() so a deletion of the
-- newest cloud_calls rows leaves a stale head behind instead of an unremarkable clean chain.
CREATE TABLE IF NOT EXISTS chain_head (
    id        INTEGER PRIMARY KEY CHECK (id = 1),
    row_count INTEGER NOT NULL,
    row_hash  TEXT NOT NULL
);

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


def local_today() -> date:
    """The owner's day, in the machine's own timezone: the cap day here and the token
    meter's day (`app.tokens_spent`) are this one definition, so the caps do not reset at
    01:00 or 02:00 while the meter resets at midnight."""
    return _now().astimezone().date()


# The fixed, documented field order the row hash is computed over. Changing this order
# changes every future hash and breaks `verify()` against rows written before the change.
_ROW_HASH_FIELDS = (
    "at",
    "day",
    "session_key",
    "task",
    "purpose",
    "model",
    "reason",
    "status",
    "prompt_tokens",
    "completion_tokens",
    "cost_usd",
    "cost_source",
    "redactions",
    "detail",
)


def _row_hash(prev_hash: str, values: tuple) -> str:
    """sha256 over the previous row's hash followed by this row's own fields, in
    `_ROW_HASH_FIELDS` order, NUL-separated so no field's text can bleed into the next."""
    digest = hashlib.sha256()
    digest.update(prev_hash.encode("utf-8"))
    for value in values:
        digest.update(b"\x00")
        digest.update(str(value).encode("utf-8"))
    return digest.hexdigest()


@dataclass(frozen=True)
class ChainStatus:
    """The result of walking the `cloud_calls` hash chain once.

    `tampered_id` is the id of the first row whose stored hash no longer matches what its
    fields and the previous row's hash recompute to, or None when the chain is whole.
    `unchained` counts rows written before this mechanism existed (NULL `row_hash`) — those
    are old, not forged, so they are reported separately rather than folded into tampering.
    `truncated` is True when every surviving row links correctly but the table is shorter
    than `chain_head` says it should be — the newest rows were deleted rather than one in the
    middle edited. A missing `chain_head` row (a database that has never had `record()` called
    against this fix) is reported as `unchained`, not truncated: old is not forged. `truncated`
    and a non-None `tampered_id` are never both true — a mid-chain break is reported as
    tampering even if the table is also short, since that already pins the point of tampering.
    """

    tampered_id: int | None
    unchained: int
    truncated: bool = False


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
    def __init__(self, path: Path, spend_dir: Path | None = None) -> None:
        self._spend_dir = spend_dir
        if str(path) != ":memory:":
            path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(SCHEMA)
        self._migrate_row_hash_columns()
        self._db.commit()
        # Calls that have been cleared to leave and have no row yet, at what each reserved.
        # `over_cap` counts them, so a call near the cap is judged against what is already
        # in flight and not only against what has settled.
        self._held: list[tuple[str, float]] = []
        self._held_lock = threading.Lock()
        self._publish()

    def _migrate_row_hash_columns(self) -> None:
        """A database created before the hash chain existed has `cloud_calls` without
        `prev_hash`/`row_hash`. Add them in place so it keeps opening and its old rows are
        read back as unchained (see `ChainStatus`), not as tampered."""
        columns = {row["name"] for row in self._db.execute("PRAGMA table_info(cloud_calls)")}
        if "prev_hash" not in columns:
            self._db.execute("ALTER TABLE cloud_calls ADD COLUMN prev_hash TEXT")
        if "row_hash" not in columns:
            self._db.execute("ALTER TABLE cloud_calls ADD COLUMN row_hash TEXT")

    def close(self) -> None:
        self._db.close()

    def record(self, call: CloudCall) -> int:
        now = _now()
        values = (
            now.isoformat(),
            local_today().isoformat(),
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
        )
        last = self._db.execute(
            "SELECT row_hash FROM cloud_calls ORDER BY id DESC LIMIT 1"
        ).fetchone()
        prev_hash = (last["row_hash"] or "") if last is not None else ""
        row_hash = _row_hash(prev_hash, values)
        cursor = self._db.execute(
            "INSERT INTO cloud_calls (at, day, session_key, task, purpose, model, reason,"
            " status, prompt_tokens, completion_tokens, cost_usd, cost_source, redactions,"
            " detail, prev_hash, row_hash) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,"
            " ?, ?)",
            values + (prev_hash, row_hash),
        )
        row_count = self._db.execute("SELECT COUNT(*) AS c FROM cloud_calls").fetchone()["c"]
        self._db.execute(
            "INSERT INTO chain_head (id, row_count, row_hash) VALUES (1, ?, ?)"
            " ON CONFLICT(id) DO UPDATE SET row_count = excluded.row_count,"
            " row_hash = excluded.row_hash",
            (row_count, row_hash),
        )
        self._db.commit()
        if call.cost_usd:
            self._publish()
        return int(cursor.lastrowid)

    def _publish(self) -> None:
        """This box's own totals, where its owner's other boxes read them. A failure is logged and
        never costs the call: the row is already written."""
        if self._spend_dir is None:
            return
        host = os.uname().nodename
        target = self._spend_dir / f"{host}.json"
        tmp = self._spend_dir / f".{host}.json.tmp"
        try:
            self._spend_dir.mkdir(exist_ok=True)  # not its parent: no shared folder, one box
            tmp.write_text(json.dumps({
                "host": host,
                "day": local_today().isoformat(),
                "spent_today_usd": self.spent_today(),
                "spent_this_month_usd": self.spent_this_month(),
            }) + "\n", encoding="utf-8")
            tmp.replace(target)
        except FileNotFoundError:
            return
        except OSError as exc:
            logger.warning("cloud spend not shared with the other boxes: %s", exc)

    def other_boxes(self) -> list[dict]:
        """What each of the owner's other boxes last said it spent today and this month.

        A file from an earlier day counts nothing today, one from an earlier month nothing at
        all. One that cannot be read is listed with None and counted as nothing: refusing every
        call here until another box repairs its file would be worse than that box's own cap.
        """
        if self._spend_dir is None:
            return []
        today = local_today().isoformat()
        found = []
        for path in sorted(self._spend_dir.glob("[!.]*.json")):
            # A conflict copy repeats a box already counted.
            if path.stem == os.uname().nodename or ".sync-conflict-" in path.name:
                continue
            try:
                said = json.loads(path.read_text(encoding="utf-8"))
                spent_day, day, month = str(said["day"]), float(said["spent_today_usd"]), float(
                    said["spent_this_month_usd"])
                if not (0 <= day < float("inf") and 0 <= month < float("inf")):
                    raise ValueError("not an amount")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                logger.warning("cloud spend of another box unreadable (%s): %s", path.name, exc)
                day = month = None
            else:
                day = day if spent_day == today else 0.0
                month = month if spent_day[:7] == today[:7] else 0.0
            found.append({
                "host": path.stem, "spent_today_usd": day, "spent_this_month_usd": month,
            })
        return found

    def verify(self) -> ChainStatus:
        """Walk `cloud_calls` in id order, recomputing each row's hash from its own fields
        and the previous row's hash. Stops at the first row that doesn't recompute — an
        edited field, a deleted row breaking the link, or a stored `prev_hash` that no
        longer matches the row actually before it — and reports its id. A NULL `row_hash`
        (a row written before this mechanism existed) resets the chain and is tallied in
        `unchained` instead of being treated as tampering.

        A chain that survives that walk intact can still be short: deleting the newest rows
        leaves every surviving link correct, since nothing about them changed. So once the
        walk finds no mid-chain break, the table's actual row count and last row hash are
        compared against `chain_head` — the tail `record()` last wrote inside its own
        transaction. A mismatch there is reported as `truncated`, not `tampered_id`, since no
        single row is at fault. A database with no `chain_head` row has never had `record()`
        run against this fix, so it is reported as `unchained` rather than truncated.
        """
        prev_hash = ""
        unchained = 0
        rows_seen = 0
        last_row = None
        for row in self._db.execute(
            "SELECT id, prev_hash, row_hash, "
            + ", ".join(_ROW_HASH_FIELDS)
            + " FROM cloud_calls ORDER BY id"
        ):
            rows_seen += 1
            last_row = row
            if row["row_hash"] is None:
                unchained += 1
                prev_hash = ""
                continue
            values = tuple(row[field] for field in _ROW_HASH_FIELDS)
            expected = _row_hash(prev_hash, values)
            if row["prev_hash"] != prev_hash or row["row_hash"] != expected:
                return ChainStatus(tampered_id=row["id"], unchained=unchained)
            prev_hash = row["row_hash"]
        head = self._db.execute(
            "SELECT row_count, row_hash FROM chain_head WHERE id = 1"
        ).fetchone()
        if head is not None:
            actual_hash = last_row["row_hash"] if last_row is not None else None
            if head["row_count"] != rows_seen or head["row_hash"] != actual_hash:
                return ChainStatus(tampered_id=None, unchained=unchained, truncated=True)
        return ChainStatus(tampered_id=None, unchained=unchained)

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
        return self._sum("day = ?", (local_today().isoformat(),))

    def spent_this_month(self) -> float:
        return self._sum("day LIKE ?", (local_today().strftime("%Y-%m") + "-%",))

    def spent_on_task(self, task: str) -> float:
        return self._sum("task = ?", (task,))

    def _sum(self, where: str, params: tuple) -> float:
        row = self._db.execute(
            f"SELECT COALESCE(SUM(cost_usd), 0) AS c FROM cloud_calls WHERE {where}", params
        ).fetchone()
        return float(row["c"])

    def over_cap(
        self, caps: Caps, task: str, estimate: float, *, hold: bool = False
    ) -> str | None:
        """The hard stop: the sentence to refuse with, or None to let the call leave.

        Charged against what this call would cost at the table's prices — a call is refused
        before it is sent, never merely noticed once the money is gone. Calls still in flight
        count at their reservation. `hold=True` reserves `estimate` in the same step as the
        check, so ten calls started together cannot each see an empty ledger; the caller
        gives it back with `release` once the call's row is written or the send failed.
        """
        with self._held_lock:
            stop = self._stop(caps, task, estimate)
            if stop is None and hold:
                self._held.append((task, estimate))
            return stop

    def release(self, task: str, estimate: float) -> None:
        with self._held_lock:
            self._held.remove((task, estimate))

    def in_flight(self) -> int:
        """Cloud calls reserved and not yet written or released: what a restart would cut."""
        with self._held_lock:
            return len(self._held)

    def _stop(self, caps: Caps, task: str, estimate: float) -> str | None:
        held = sum(amount for _, amount in self._held)
        others = self.other_boxes()
        day = self.spent_today() + held + total(others, "spent_today_usd")
        if day + estimate > caps.per_day_usd:
            return (
                f"daily cloud budget exhausted: ${day:.4f} spent today, this call is worth"
                f" ${estimate:.4f}, cap is ${caps.per_day_usd:.2f}"
            )
        month = self.spent_this_month() + held + total(others, "spent_this_month_usd")
        if month + estimate > caps.per_month_usd:
            return (
                f"monthly cloud budget exhausted: ${month:.4f} spent this month, this call is"
                f" worth ${estimate:.4f}, cap is ${caps.per_month_usd:.2f}"
            )
        on_task = self.spent_on_task(task) + sum(a for t, a in self._held if t == task)
        if on_task + estimate > caps.per_task_usd:
            return (
                f"task cloud budget exhausted for {task!r}: ${on_task:.4f} spent, this call is"
                f" worth ${estimate:.4f}, cap is ${caps.per_task_usd:.2f}"
            )
        return None


def total(boxes: list[dict], field: str) -> float:
    """One amount summed over `Ledger.other_boxes`, an unreadable box counting nothing."""
    return sum(box[field] or 0.0 for box in boxes)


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
    "ChainStatus",
    "CloudCall",
    "Ledger",
    "local_today",
    "total",
]
