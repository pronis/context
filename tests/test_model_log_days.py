"""The chat log's text has a limited life when the owner sets one (the Background panel's
trim-model-log job): past it a row keeps when, who,
status, headers, model and token counts, and loses the two bodies."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from dataclasses import replace
from datetime import UTC, datetime

import httpx
import pytest

from context.app import create_app
from context.auth import SCHEDULER
from context.store import TranscriptStore
from tests.conftest import TOKEN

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


def fill(path, rows: int, *, auto_vacuum: int) -> None:
    """A log holding `rows` old calls of 64 KB each, written with the given auto_vacuum."""
    raw = sqlite3.connect(path)
    raw.execute(f"PRAGMA auto_vacuum = {auto_vacuum}")
    raw.execute("CREATE TABLE made_before (x)")  # the setting holds once the file has a table
    raw.close()
    store = TranscriptStore(path)
    for _ in range(rows):
        xid = store.begin(method="POST", path="/", upstream="u", headers={}, body=b"x" * 65536)
        store._db.execute("UPDATE exchanges SET started_at = ? WHERE id = ?", (OLD, xid))
    store._db.commit()
    store.close()


def test_a_new_log_can_give_freed_pages_back(path):
    store = TranscriptStore(path)
    assert store._db.execute("PRAGMA auto_vacuum").fetchone() == (2,)
    store.close()


@pytest.mark.parametrize("auto_vacuum", [0, 2], ids=["log-from-before", "new-log"])
def test_emptied_text_gives_its_room_back_to_the_disk(path, auto_vacuum):
    fill(path, 100, auto_vacuum=auto_vacuum)
    store = TranscriptStore(path)
    opened = store._db.execute("PRAGMA auto_vacuum").fetchone()
    assert opened == (auto_vacuum,), "opening rewrote it"
    full = path.stat().st_size
    assert full > 6_000_000
    while store.drop_text(before=CUT):
        pass
    while store.reclaim(pages=64):
        pass
    assert store._db.execute("PRAGMA auto_vacuum").fetchone() == (2,)
    assert store._db.execute("PRAGMA freelist_count").fetchone() == (0,)
    store.close()
    assert path.stat().st_size < full / 10
    assert len(rows(path)) == 100


def test_no_room_for_the_one_rewrite_leaves_the_log_as_it_is(path, monkeypatch):
    fill(path, 20, auto_vacuum=0)
    store = TranscriptStore(path)
    while store.drop_text(before=CUT):
        pass
    monkeypatch.setattr("context.store.shutil.disk_usage", lambda _: type("U", (), {"free": 0})())
    assert store.reclaim() == 0
    assert store._db.execute("PRAGMA auto_vacuum").fetchone() == (0,)
    store.close()


def test_the_days_total_is_read_off_the_index(path):
    store = TranscriptStore(path)
    plan = store._db.execute(
        "EXPLAIN QUERY PLAN SELECT id, total_tokens FROM exchanges"
        " WHERE started_at >= ? AND started_at < ?", (OLD, NEW)).fetchall()
    store.close()
    assert "COVERING INDEX exchanges_tokens" in plan[0][3]


SCHEDULER_TOKEN = "scheduler-only-secret"
DROP = "/v1/context/drop-text"


@pytest.fixture
async def ctx(config):
    app = create_app(replace(config, tokens={**config.tokens, SCHEDULER: SCHEDULER_TOKEN}))
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://ctx") as client:
            yield client


def as_scheduler(days) -> dict:
    return {"json": {"days": days}, "headers": {"authorization": f"Bearer {SCHEDULER_TOKEN}"}}


async def test_the_background_job_empties_text_past_its_days_and_nothing_newer(config, ctx):
    write(config.db_path, OLD)
    write(config.db_path, OLD)
    write(config.db_path, datetime.now(UTC).isoformat())

    answer = await ctx.post(DROP, **as_scheduler(7))

    assert answer.status_code == 200
    assert answer.json() == {"emptied": 2, "more": False}
    assert [r["request_body"] for r in rows(config.db_path)] == [b"", b"", b'{"messages": []}']
    again = await ctx.post(DROP, **as_scheduler(7))
    assert again.json() == {"emptied": 0, "more": False}, "a row already emptied came up again"


async def test_the_background_job_shrinks_a_log_from_before(config, ctx):
    fill(config.db_path, 100, auto_vacuum=0)
    full = config.db_path.stat().st_size
    answer = await ctx.post(DROP, **as_scheduler(7))
    assert answer.json() == {"emptied": 100, "more": False}
    assert config.db_path.stat().st_size < full / 10


async def test_the_service_never_empties_text_by_itself(config):
    write(config.db_path, OLD)
    app = create_app(config)
    async with app.router.lifespan_context(app):
        await asyncio.sleep(0.2)
    assert [r["request_body"] for r in rows(config.db_path)] == [b'{"messages": []}']


@pytest.mark.parametrize("token", [None, "wrong", TOKEN])
async def test_only_the_job_runner_may_empty_text(config, ctx, token):
    write(config.db_path, OLD)
    headers = {"authorization": f"Bearer {token}"} if token else {}

    answer = await ctx.post(DROP, json={"days": 7}, headers=headers)

    assert answer.status_code == (403 if token == TOKEN else 401)
    assert [r["request_body"] for r in rows(config.db_path)] == [b'{"messages": []}']


@pytest.mark.parametrize("body", [
    '{"days": 0}', '{"days": -1}', '{"days": "7"}', '{"days": true}', '{"days": null}',
    '{"days": 1e9}', '{"days": NaN}', "{}", "7", "x",
])  # fmt: skip
async def test_a_wrong_number_of_days_empties_nothing(config, ctx, body):
    write(config.db_path, OLD)

    answer = await ctx.post(DROP, content=body, headers={
        "authorization": f"Bearer {SCHEDULER_TOKEN}", "content-type": "application/json"})

    assert answer.status_code == 400
    assert [r["request_body"] for r in rows(config.db_path)] == [b'{"messages": []}']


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
