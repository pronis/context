"""What the port records and gives back: turns through the proxy, spans, recall, search."""

from __future__ import annotations

import asyncio
import socket
from dataclasses import replace

import httpx
import pytest

from context.app import create_app
from context.scroll import session_key
from tests.conftest import TOKEN

CHAT = "/v1/chat/completions"
AUTH = {"x-pronis-token": TOKEN, "x-pronis-session": "chat-1"}


def payload(*contents: str) -> dict:
    return {
        "model": "qwen3",
        "stream": True,
        "messages": [{"role": "user", "content": c} for c in contents],
    }


@pytest.fixture
def narrow_app(config, upstream):
    """A 20-token window, so a handful of short questions crosses 80% and evicts."""
    return create_app(replace(config, window_tokens=20), httpx.AsyncClient(transport=upstream))


async def test_a_chat_turn_and_its_answer_land_on_the_scroll(client, upstream, app):
    upstream.chunks = [
        b'data: {"choices":[{"delta":{"content":"the "}}]}\n\n',
        b'data: {"choices":[{"delta":{"content":"answer"}}]}\n\n',
        b"data: [DONE]\n\n",
    ]

    await client.post(CHAT, json=payload("a question"), headers=AUTH)

    turns = app.state.scroll.turns("chat-1")
    assert [(row["role"], row["content"]) for row in turns] == [
        ("user", "a question"),
        ("assistant", "the answer"),
    ]


async def test_a_non_streaming_answer_is_recorded_too(client, upstream, app):
    upstream.headers = {"content-type": "application/json"}
    upstream.chunks = [b'{"choices":[{"message":{"role":"assistant","content":"plain"}}]}']

    await client.post(CHAT, json=payload("a question"), headers=AUTH)

    assert app.state.scroll.turns("chat-1")[-1]["content"] == "plain"


async def test_resent_history_is_not_recorded_twice(client, app):
    await client.post(CHAT, json=payload("one"), headers=AUTH)
    await client.post(CHAT, json=payload("one", "two"), headers=AUTH)

    contents = [row["content"] for row in app.state.scroll.turns("chat-1")]
    assert contents.count("one") == 1
    assert "two" in contents


async def test_a_squeezed_tool_turn_is_still_deduped_when_the_client_resends_it(client, app):
    """Pre-prune shrinks what lands on the scroll; resend-dedup must still key off what the
    client actually sent, or every resend of the same tool output looks like a new one."""
    big = "tool output line\n" * 200  # over tokenjuice.FLOOR_BYTES
    first = {
        "model": "qwen3",
        "stream": True,
        "messages": [{"role": "user", "content": "q"}, {"role": "tool", "content": big}],
    }
    second = {
        "model": "qwen3",
        "stream": True,
        "messages": [
            *first["messages"],
            {"role": "assistant", "content": "hi"},
            {"role": "user", "content": "q2"},
        ],
    }

    await client.post(CHAT, json=first, headers=AUTH)
    await client.post(CHAT, json=second, headers=AUTH)

    tool_turns = [row for row in app.state.scroll.turns("chat-1") if row["role"] == "tool"]
    assert len(tool_turns) == 1
    assert tool_turns[0]["content"] != big
    assert "⟦tj:" in tool_turns[0]["content"]


async def test_the_count_falls_back_to_an_estimate_and_says_so(client, upstream, app):
    await client.post(CHAT, json=payload("four chars times eight!"), headers=AUTH)

    first = app.state.scroll.turns("chat-1")[0]
    assert first["token_source"] == "estimate"
    assert first["tokens"] == 6
    assert len(upstream.tokenize_requests) == 1  # asked once, then stopped asking


async def test_the_upstream_tokenizer_is_used_when_it_has_one(client, upstream, app):
    upstream.tokenizer = True

    await client.post(CHAT, json=payload("one two three"), headers=AUTH)

    first = app.state.scroll.turns("chat-1")[0]
    assert (first["token_source"], first["tokens"]) == ("upstream", 3)


async def _count_with_backend(config, upstream, backend: str, session: str) -> str:
    app = create_app(replace(config, llama_backend=backend), httpx.AsyncClient(transport=upstream))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://ctx") as c:
        headers = {**AUTH, "x-pronis-session": session}
        await c.post(CHAT, json=payload("one two three"), headers=headers)
    return app.state.scroll.turns(session)[0]["token_source"]


async def test_a_count_never_wakes_a_stopped_or_sleeping_model(config, upstream):
    # A turn answered on another box still loaded this box's model just to count its tokens
    # (Nemotron, three loads in one Talk turn, 2026-12-09).
    upstream.tokenizer = True
    with socket.socket() as closed:
        closed.bind(("127.0.0.1", 0))
        stopped = f"127.0.0.1:{closed.getsockname()[1]}"
    assert await _count_with_backend(config, upstream, stopped, "stopped") == "estimate"
    assert upstream.tokenize_requests == []

    server = await asyncio.start_server(lambda r, w: w.close(), "127.0.0.1", 0)
    awake = f"127.0.0.1:{server.sockets[0].getsockname()[1]}"
    try:
        upstream.props = {"is_sleeping": True, "default_generation_settings": {"n_ctx": 4096}}
        assert await _count_with_backend(config, upstream, awake, "sleeping") == "estimate"
        assert upstream.tokenize_requests == []
        upstream.props = {"is_sleeping": False, "default_generation_settings": {"n_ctx": 4096}}
        assert await _count_with_backend(config, upstream, awake, "awake") == "upstream"
    finally:
        server.close()
    assert upstream.tokenize_requests  # awake: the real count, question and reply


async def test_a_dropped_tokenize_call_is_retried_not_latched_off(client, upstream, app):
    """A connection drop on the first /tokenize call must not read like the 404 that means
    'this upstream has no tokenizer' — it should not stop the counter from asking again."""
    upstream.tokenizer = True
    upstream.tokenize_error = httpx.ConnectError("dropped")

    await client.post(CHAT, json=payload("one"), headers=AUTH)

    turns = app.state.scroll.turns("chat-1")
    assert turns[0]["token_source"] == "estimate"
    assert turns[1]["token_source"] == "upstream"
    assert len(upstream.tokenize_requests) == 2


async def test_a_session_without_a_header_is_keyed_by_its_opening(client, app):
    await client.post(CHAT, json=payload("hello there"), headers={"x-pronis-token": TOKEN})

    (hit,) = app.state.scroll.search("hello")
    assert hit["session_key"] == session_key({}, payload("hello there")["messages"])


async def test_crossing_the_window_evicts_a_span_that_recall_expands_back(narrow_app):
    transport = httpx.ASGITransport(app=narrow_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://ctx") as talk:
        for i in range(4):
            question = payload(f"question number {i} with some length")
            await talk.post(CHAT, json=question, headers=AUTH)

        view = await talk.get("/v1/context/sessions/chat-1", headers={"x-pronis-token": TOKEN})
        body = view.json()
        assert body["evict_above"] == 16
        assert body["live_tokens"] <= 16
        headline = body["entries"][0]
        assert headline["kind"] == "headline"
        assert "[evicted]" in headline["text"]

        recall = await talk.get(
            f"/v1/context/spans/{headline['span']}", headers={"x-pronis-token": TOKEN}
        )

    turns = recall.json()["turns"]
    assert [t["seq"] for t in turns] == list(range(1, len(turns) + 1))
    assert turns[0]["content"] == "question number 0 with some length"
    assert recall.json()["span"]["last_seq"] == turns[-1]["seq"]


async def test_search_finds_a_turn_and_needs_the_token(client, app):
    await client.post(CHAT, json=payload("the aardvark ate the ants"), headers=AUTH)

    found = await client.get("/v1/context/search?q=aardvark", headers={"x-pronis-token": TOKEN})
    refused = await client.get("/v1/context/search?q=aardvark")

    assert [hit["content"] for hit in found.json()["hits"]] == ["the aardvark ate the ants"]
    assert refused.status_code == 401


async def test_recall_of_an_unknown_span_is_a_404(client):
    response = await client.get("/v1/context/spans/99", headers={"x-pronis-token": TOKEN})

    assert response.status_code == 404


async def test_recall_needs_the_shared_local_token(client):
    response = await client.get("/v1/context/spans/1")

    assert response.status_code == 401
