"""The cloud_calls hash chain: an edit or deletion must surface through verify(), and a
database written before the chain existed must keep opening and recording."""

from __future__ import annotations

import sqlite3

from hai_context.ledger import SENT, CloudCall, Ledger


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

    new_id = ledger.record(_call())

    status_after = ledger.verify()
    assert status_after.tampered_id is None
    assert status_after.unchained == 1
    assert ledger.entries(limit=1)[0]["id"] == new_id
    ledger.close()
