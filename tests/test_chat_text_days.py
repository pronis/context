"""The chat log's text has a limited life when the owner sets one: past it a row keeps when, who,
status, headers, model and token counts, and loses the two bodies."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from dataclasses import replace

import pytest

from context.app import create_app
from context.config import Config, ConfigError
from context.store import TranscriptStore

OLD, NEW = "2026-01-02T05:00:00+00:00", "2026-01-09T05:00:00+00:00"
CUT = "2026-01-05T00:00:00+00:00"
USAGE = {"prompt_tokens": 40, "completion_tokens": 7, "total_tokens": 47}


@pytest.fixture
def path(tmp_path):
    return tmp_path / "transcripts.sqlite3"


def write(path, started_at: str, *, counted: bool = True) -> None:
    store = TranscriptStore(path)
    xid = store.begin(method="POST", path="/v1/chat/completions", upstream="http://u",
                      headers={"x-a": "b"}, body=b'{"messages": []}', principal="omp")
    frames = [{"choices": [{"delta": {"content": "hi"}}]},
              {"model": "qwen", "choices": [], "usage": USAGE}]
    store.finish(xid, status=200, headers={},
                 body="".join(f"data: {json.dumps(f)}\n\n" for f in frames).encode())
    store._db.execute("UPDATE exchanges SET started_at = ? WHERE id = ?", (started_at, xid))
    if not counted:  # as a row from before the columns reads
        store._db.execute("UPDATE exchanges SET model = NULL, prompt_tokens = NULL,"
                          " completion_tokens = NULL, total_tokens = NULL WHERE id = ?", (xid,))
    store._db.commit()
    store.close()


def rows(path) -> list[dict]:
    store = TranscriptStore(path)
    try:
        return [dict(r) for r in store.exchanges()]
    finally:
        store.close()


@pytest.mark.parametrize("counted", [True, False])
def test_old_text_goes_and_what_the_call_took_stays(path, counted):
    write(path, OLD, counted=counted)
    write(path, NEW)
    store = TranscriptStore(path)
    synced = store._db.execute("PRAGMA synchronous").fetchone()
    assert store.drop_text(before=CUT) == 1
    assert store._db.execute("PRAGMA synchronous").fetchone() == synced != (1,)
    assert store.drop_text(before=CUT) == 0, "a row already emptied came up again"
    assert store.tokens_spent(start="2026-01-01", end="2026-01-31") == 94
    store.close()
    old, new = rows(path)
    assert (old["request_body"], old["response_body"]) == (b"", b"")
    assert (old["started_at"], old["principal"], old["status"]) == (OLD, "omp", 200)
    assert json.loads(old["request_headers"]) == {"x-a": "b"}
    assert (old["model"], old["prompt_tokens"], old["completion_tokens"]) == ("qwen", 40, 7)
    assert new["request_body"] == b'{"messages": []}' and new["text_dropped_at"] is None


def test_a_log_from_before_the_columns_opens_and_is_counted(path):
    """The shape every box arrives in: the first release's table, with a reply already in it."""
    raw = sqlite3.connect(path)
    raw.execute("CREATE TABLE exchanges (id INTEGER PRIMARY KEY, started_at TEXT NOT NULL,"
                " finished_at TEXT, method TEXT NOT NULL, path TEXT NOT NULL,"
                " upstream TEXT NOT NULL,"
                " request_headers TEXT NOT NULL, request_body BLOB NOT NULL, status INTEGER,"
                " response_headers TEXT, response_body BLOB, error TEXT)")
    raw.execute("INSERT INTO exchanges (started_at, method, path, upstream, request_headers,"
                " request_body, response_body) VALUES (?, 'POST', '/', 'u', '{}', x'00', ?)",
                (OLD, json.dumps({"model": "m", "usage": USAGE}).encode()))
    raw.commit()
    raw.close()
    store = TranscriptStore(path)
    assert store.tokens_spent(start="2026-01-01", end="2026-01-31") == 47
    store.close()


def test_the_days_total_is_read_off_the_index(path):
    store = TranscriptStore(path)
    plan = store._db.execute(
        "EXPLAIN QUERY PLAN SELECT id, total_tokens FROM exchanges"
        " WHERE started_at >= ? AND started_at < ?", (OLD, NEW)).fetchall()
    store.close()
    assert "COVERING INDEX exchanges_tokens" in plan[0][3]


@pytest.mark.parametrize(("days", "left"), [(0.0, b'{"messages": []}'), (7.0, b"")])
async def test_the_service_drops_text_only_when_the_box_set_a_limit(config, days, left):
    write(config.db_path, OLD)
    write(config.db_path, OLD)
    app = create_app(replace(config, chat_text_days=days))
    async with app.router.lifespan_context(app):
        await asyncio.sleep(0.2)
    assert [r["request_body"] for r in rows(config.db_path)] == [left, left]


def test_the_limit_is_read_from_the_environment_and_off_by_default(tmp_path):
    token = tmp_path / "token"
    token.write_text("t")
    env = {"PRONIS_TOKEN_FILE": str(token), "PRONIS_TOKEN_DIR": str(tmp_path / "none")}
    assert Config.from_env(env).chat_text_days == 0
    assert Config.from_env({**env, "PRONIS_CHAT_TEXT_DAYS": "7"}).chat_text_days == 7
    for wrong in ("-1", "inf", "nan", "1e9"):
        with pytest.raises(ConfigError):
            Config.from_env({**env, "PRONIS_CHAT_TEXT_DAYS": wrong})


@pytest.mark.parametrize("body", [
    b'data: {"model": "qwen", "choices": []}\n\ndata: {"model": "qwen", "choices": [{}]}\n\n',
    b'{"model": "qwen", "choices": []}',
])  # fmt: skip
def test_a_reply_that_counted_nothing_still_keeps_its_model(path, body):
    store = TranscriptStore(path)
    xid = store.begin(method="POST", path="/", upstream="u", headers={}, body=b"{}")
    store.finish(xid, status=200, headers={}, body=body)
    store.close()
    (row,) = rows(path)
    assert (row["model"], row["prompt_tokens"], row["total_tokens"]) == ("qwen", None, 0)
