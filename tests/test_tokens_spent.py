"""The token meter (hai-os R9): `usage.total_tokens` summed out of recorded exchanges,
never estimated. `TranscriptStore.tokens_spent` is the primitive; `/v1/tokens/spent` is
how this repo already exposes a read-only view of its own recorded state.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta

import pytest

from pronis_context.app import local_day_bounds
from pronis_context.store import TranscriptStore
from tests.conftest import TOKEN

AUTH = {"authorization": f"Bearer {TOKEN}"}


def _backdate(store: TranscriptStore, exchange_id: int, started_at: str) -> None:
    """`begin`/`finish` always stamp `_now()`; a second connection is what a real clock
    cannot do, so tests move a row's `started_at` the same way `test_cloud.py` forges a
    row's fields — a raw connection to the same file."""
    raw = sqlite3.connect(store.path)
    raw.execute("UPDATE exchanges SET started_at = ? WHERE id = ?", (started_at, exchange_id))
    raw.commit()
    raw.close()


def _write_exchange(store: TranscriptStore, *, started_at: str, usage: dict | None) -> None:
    exchange_id = store.begin(
        method="POST",
        path="/v1/chat/completions",
        upstream="http://upstream.invalid:8080",
        headers={},
        body=b"{}",
    )
    payload: dict = {"choices": []}
    if usage is not None:
        payload["usage"] = usage
    store.finish(exchange_id, status=200, headers={}, body=json.dumps(payload).encode())
    _backdate(store, exchange_id, started_at)


def _write_failed_exchange(store: TranscriptStore, *, started_at: str) -> None:
    """No response body was ever received — the shape a dropped connection leaves behind."""
    exchange_id = store.begin(
        method="POST",
        path="/v1/chat/completions",
        upstream="http://upstream.invalid:8080",
        headers={},
        body=b"{}",
    )
    store.finish(exchange_id, status=None, error="ConnectError: refused")
    _backdate(store, exchange_id, started_at)


@pytest.fixture
def store(tmp_path):
    s = TranscriptStore(tmp_path / "transcripts.sqlite3")
    yield s
    s.close()


def test_tokens_spent_sums_only_rows_inside_the_window_and_skips_usage_less_rows(store):
    window_start = "2026-01-02T00:00:00+00:00"
    window_end = "2026-01-03T00:00:00+00:00"
    in_window_usages = [
        {"completion_tokens": 117, "prompt_tokens": 117, "total_tokens": 234},
        {"completion_tokens": 10, "prompt_tokens": 5, "total_tokens": 15},
    ]
    for usage in in_window_usages:
        _write_exchange(store, started_at="2026-01-02T05:00:00+00:00", usage=usage)
    # Real exchanges just outside the window on each side — the boundary is [start, end).
    _write_exchange(
        store,
        started_at="2026-01-01T23:59:59+00:00",
        usage={"completion_tokens": 1, "prompt_tokens": 1, "total_tokens": 999},
    )
    _write_exchange(
        store,
        started_at=window_end,
        usage={"completion_tokens": 1, "prompt_tokens": 1, "total_tokens": 999},
    )
    # A `/v1/models` listing: 200 OK, valid JSON, no `usage` object at all.
    _write_exchange(store, started_at="2026-01-02T06:00:00+00:00", usage=None)
    # A failed exchange: no response body was ever received.
    _write_failed_exchange(store, started_at="2026-01-02T07:00:00+00:00")

    total = store.tokens_spent(start=window_start, end=window_end)

    assert total == sum(u["total_tokens"] for u in in_window_usages)


def _write_streamed_exchange(store: TranscriptStore, *, started_at: str, total: int) -> None:
    """What a real chat reply looks like on disk: `data:` frames, not one JSON object."""
    exchange_id = store.begin(
        method="POST",
        path="/v1/chat/completions",
        upstream="http://upstream.invalid:8080",
        headers={},
        body=b"{}",
    )
    frames = [
        {"choices": [{"delta": {"content": "hel"}}]},
        {"choices": [{"delta": {"content": "lo"}}]},
        {"choices": [{"finish_reason": "stop", "delta": {}}]},
        {"choices": [], "usage": {"prompt_tokens": 40, "completion_tokens": total - 40,
                                  "total_tokens": total}},
    ]
    body = "".join(f"data: {json.dumps(f)}\n\n" for f in frames) + "data: [DONE]\n\n"
    store.finish(exchange_id, status=200, headers={}, body=body.encode())
    _backdate(store, exchange_id, started_at)


def test_a_streamed_reply_is_metered_from_its_own_usage_frame(store):
    """Every real chat request is streamed; parsing that body as one object read zero."""
    window_start, window_end = "2026-01-02T00:00:00+00:00", "2026-01-03T00:00:00+00:00"
    _write_streamed_exchange(store, started_at="2026-01-02T05:00:00+00:00", total=636)
    _write_exchange(
        store,
        started_at="2026-01-02T06:00:00+00:00",
        usage={"completion_tokens": 4, "prompt_tokens": 6, "total_tokens": 10},
    )

    assert store.tokens_spent(start=window_start, end=window_end) == 646


def test_a_stream_that_never_reached_its_usage_frame_counts_zero(store):
    """A client that hung up mid-reply is normal — it must not raise and must not guess."""
    exchange_id = store.begin(
        method="POST", path="/v1/chat/completions",
        upstream="http://upstream.invalid:8080", headers={}, body=b"{}",
    )
    store.finish(exchange_id, status=200, headers={},
                 body=b'data: {"choices": [{"delta": {"content": "hel"}}]}\n\n')
    _backdate(store, exchange_id, "2026-01-02T05:00:00+00:00")

    assert store.tokens_spent(
        start="2026-01-02T00:00:00+00:00", end="2026-01-03T00:00:00+00:00") == 0


def test_local_day_bounds_span_exactly_24_hours_bracketing_today():
    start, end = local_day_bounds()

    assert datetime.fromisoformat(end) - datetime.fromisoformat(start) == timedelta(days=1)
    now_local = datetime.now().astimezone()
    assert datetime.fromisoformat(start) <= now_local < datetime.fromisoformat(end)


async def test_the_tokens_spent_route_needs_the_shared_local_token(client):
    assert (await client.get("/v1/tokens/spent")).status_code == 401


async def test_the_tokens_spent_route_reports_todays_total_and_ignores_yesterdays(
    app, client
):
    start, end = local_day_bounds()
    midpoint = datetime.fromisoformat(start) + (
        datetime.fromisoformat(end) - datetime.fromisoformat(start)
    ) / 2
    usage = {"completion_tokens": 40, "prompt_tokens": 60, "total_tokens": 100}
    _write_exchange(app.state.store, started_at=midpoint.isoformat(), usage=usage)
    # A day before today: must not be counted in today's total.
    yesterday = datetime.fromisoformat(start) - timedelta(hours=1)
    _write_exchange(
        app.state.store,
        started_at=yesterday.isoformat(),
        usage={"completion_tokens": 1, "prompt_tokens": 1, "total_tokens": 999},
    )

    body = (await client.get("/v1/tokens/spent", headers=AUTH)).json()

    assert body["tokens_spent"] == usage["total_tokens"]
    assert body["since"] == start
    assert body["until"] == end
