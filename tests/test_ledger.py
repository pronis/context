"""The cloud_calls hash chain: an edit or deletion must surface through verify(), a
deletion of the newest rows must surface as truncation rather than reading clean, and a
database written before the chain (or before the chain_head fix) existed must keep opening
and recording."""

from __future__ import annotations

import sqlite3
import time
from datetime import UTC, datetime

import pytest

from pronis_context import ledger as ledger_module
from pronis_context.ledger import SENT, CloudCall, Ledger
from tests.conftest import TOKEN


def _call(task: str = "t1", cost_usd: float = 0.01) -> CloudCall:
    return CloudCall(
        session_key="s1",
        task=task,
        purpose="chat",
        model="gpt-4o-mini",
        reason="over token budget",
        status=SENT,
        prompt_tokens=10,
        completion_tokens=5,
        cost_usd=cost_usd,
        redactions=0,
        detail=None,
    )


def test_clean_chain_verifies(tmp_path):
    ledger = Ledger(tmp_path / "ledger.db")
    ledger.record(_call())
    ledger.record(_call())
    ledger.record(_call())

    status = ledger.verify()

    assert status.tampered_id is None
    assert status.unchained == 0
    assert status.truncated is False
    ledger.close()


def test_deleting_the_newest_rows_is_caught_as_truncation(tmp_path):
    """MEASURED 2026-09-06: before chain_head, this exact sequence — four calls costing
    0.10, 0.20, 4.00, 0.50, then deleting id >= 3 — took spent_today() from 4.8 to 0.30
    while verify() still returned ChainStatus(tampered_id=None, unchained=0). The survivors
    (rows 1-2) still linked correctly to each other, so nothing recorded that the chain used
    to be four rows long."""
    db_path = tmp_path / "ledger.db"
    ledger = Ledger(db_path)
    ledger.record(_call(cost_usd=0.10))
    ledger.record(_call(cost_usd=0.20))
    ledger.record(_call(cost_usd=4.00))
    ledger.record(_call(cost_usd=0.50))
    assert ledger.spent_today() == 4.8
    ledger.close()

    raw = sqlite3.connect(db_path)
    raw.execute("DELETE FROM cloud_calls WHERE id >= 3")
    raw.commit()
    raw.close()

    ledger = Ledger(db_path)
    assert ledger.spent_today() == pytest.approx(0.3)  # the budget handed back, undetected
    status = ledger.verify()

    assert status.tampered_id is None
    assert status.truncated is True
    ledger.close()


def test_deleting_middle_row_is_caught(tmp_path):
    db_path = tmp_path / "ledger.db"
    ledger = Ledger(db_path)
    ledger.record(_call())
    id2 = ledger.record(_call())
    id3 = ledger.record(_call())
    ledger.close()

    raw = sqlite3.connect(db_path)
    raw.execute("DELETE FROM cloud_calls WHERE id = ?", (id2,))
    raw.commit()
    raw.close()

    ledger = Ledger(db_path)
    status = ledger.verify()

    assert status.tampered_id == id3
    assert status.truncated is False
    ledger.close()


def test_rewriting_a_field_is_caught(tmp_path):
    db_path = tmp_path / "ledger.db"
    ledger = Ledger(db_path)
    id1 = ledger.record(_call())
    ledger.record(_call())
    ledger.close()

    raw = sqlite3.connect(db_path)
    raw.execute("UPDATE cloud_calls SET cost_usd = 99.0 WHERE id = ?", (id1,))
    raw.commit()
    raw.close()

    ledger = Ledger(db_path)
    status = ledger.verify()

    assert status.tampered_id == id1
    assert status.truncated is False
    ledger.close()


def test_pre_existing_database_opens_and_reports_unchained(tmp_path):
    db_path = tmp_path / "ledger.db"
    raw = sqlite3.connect(db_path)
    raw.execute(
        "CREATE TABLE cloud_calls ("
        " id INTEGER PRIMARY KEY, at TEXT NOT NULL, day TEXT NOT NULL,"
        " session_key TEXT NOT NULL, task TEXT NOT NULL, purpose TEXT NOT NULL,"
        " model TEXT NOT NULL, reason TEXT NOT NULL, status TEXT NOT NULL,"
        " prompt_tokens INTEGER NOT NULL, completion_tokens INTEGER NOT NULL,"
        " cost_usd REAL NOT NULL, cost_source TEXT NOT NULL, redactions INTEGER NOT NULL,"
        " detail TEXT)"
    )
    raw.execute(
        "INSERT INTO cloud_calls (at, day, session_key, task, purpose, model, reason,"
        " status, prompt_tokens, completion_tokens, cost_usd, cost_source, redactions,"
        " detail) VALUES ('2026-01-01T00:00:00+00:00', '2026-01-01', 's1', 't1', 'chat',"
        " 'gpt-4o-mini', 'legacy', 'sent', 1, 1, 0.01, 'estimate', 0, NULL)"
    )
    raw.commit()
    raw.close()

    ledger = Ledger(db_path)
    status_before = ledger.verify()
    assert status_before.tampered_id is None
    assert status_before.unchained == 1
    assert status_before.truncated is False  # no chain_head row yet: old, not truncated

    new_id = ledger.record(_call())

    status_after = ledger.verify()
    assert status_after.tampered_id is None
    assert status_after.unchained == 1
    assert status_after.truncated is False
    assert ledger.entries(limit=1)[0]["id"] == new_id
    ledger.close()


@pytest.fixture
def half_past_midnight_in_brussels(monkeypatch):
    """22:30 UTC on 21 Oct is 00:30 on the 22nd in CEST, the hour the UTC and local days
    disagree. A POSIX zone string, so it needs no tz database on the box."""
    monkeypatch.setenv("TZ", "CET-1CEST,M3.5.0,M10.5.0/3")
    time.tzset()
    monkeypatch.setattr(ledger_module, "_now", lambda: datetime(2026, 10, 21, 22, 30, tzinfo=UTC))
    yield
    monkeypatch.undo()
    time.tzset()


async def test_the_cap_day_is_the_local_day_the_token_meter_reports(
    half_past_midnight_in_brussels, client, app
):
    ledger = app.state.ledger
    ledger.record(_call(cost_usd=1.25))

    (row,) = ledger.entries()
    assert row["day"] == "2026-10-22"
    assert ledger.spent_today() == 1.25
    assert ledger.spent_this_month() == 1.25
    meter = await client.get("/v1/tokens/spent", headers={"authorization": f"Bearer {TOKEN}"})
    assert meter.json()["day"] == row["day"]
