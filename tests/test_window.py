"""The real upstream context window (window.py) and the request's own model, both read
off the wire instead of trusted from PRONIS_CONTEXT_WINDOW alone or left unrecorded."""

from __future__ import annotations

import socket

import httpx

from context.app import BUDGET_HEADER, create_app
from context.tokens import estimate
from context.window import CONFIGURED, MEASURED, WindowProbe
from tests.conftest import TOKEN

CHAT = "/v1/chat/completions"
AUTH = {"x-pronis-token": TOKEN, "x-pronis-session": "win-1"}


def payload(*contents: str) -> dict:
    return {
        "model": "qwen3-instruct",
        "stream": True,
        "messages": [{"role": "user", "content": c} for c in contents],
    }


async def test_props_yields_the_real_window_and_the_turn_records_it(client, upstream, app):
    upstream.props = {"default_generation_settings": {"n_ctx": 16384}}

    await client.post(CHAT, json=payload("hello"), headers=AUTH)

    first = app.state.scroll.turns("win-1")[0]
    assert first["window_source"] == MEASURED
    assert app.state.scroll.window_tokens == 16384
    assert len(upstream.props_requests) == 1  # asked once, then cached


async def test_no_props_falls_back_to_the_configured_window(client, upstream, app, config):
    await client.post(CHAT, json=payload("hello"), headers=AUTH)

    first = app.state.scroll.turns("win-1")[0]
    assert first["window_source"] == CONFIGURED
    assert app.state.scroll.window_tokens == config.window_tokens


async def test_the_requests_model_lands_on_the_turn_record(client, upstream, app):
    await client.post(CHAT, json=payload("hello"), headers=AUTH)

    turns = app.state.scroll.turns("win-1")
    assert turns[0]["model"] == "qwen3-instruct"
    assert turns[-1]["role"] == "assistant"
    assert turns[-1]["model"] == "qwen3-instruct"


async def test_over_budget_header_still_fires_against_the_measured_window(config, upstream):
    """Same REPORTED-ONLY contract as before (test_proxy.py), now checked against a window
    read from /props instead of only ever the configured fallback."""
    upstream.props = {"default_generation_settings": {"n_ctx": 10}}
    long_content = "x" * 400
    tracked = estimate(long_content)
    upstream.headers = {"content-type": "application/json"}
    upstream.chunks = [b'{"choices":[{"message":{"content":"ok"}}]}']

    app = create_app(config, httpx.AsyncClient(transport=upstream))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://ctx") as talk:
        response = await talk.post(
            CHAT,
            json={"model": "qwen3", "messages": [{"role": "user", "content": long_content}]},
            headers={"x-pronis-token": TOKEN},
        )

    assert response.status_code == 200
    assert response.headers[BUDGET_HEADER] == f"tracked={tracked} configured=10"


async def test_a_stopped_model_is_never_asked_and_one_started_later_is_measured(upstream):
    """A box whose own model is off got one refused connection per stored turn (41,247 in
    14 days, 2026-12-15), and where the model loads on demand the question would load it."""
    upstream.props = {"default_generation_settings": {"n_ctx": 16384}}
    with socket.socket() as backend:
        backend.bind(("127.0.0.1", 0))
        probe = WindowProbe(
            httpx.AsyncClient(transport=upstream),
            "http://upstream",
            8192,
            f"127.0.0.1:{backend.getsockname()[1]}",
        )
        assert [await probe.window() for _ in range(3)] == [(8192, CONFIGURED)] * 3
        assert upstream.props_requests == []

        backend.listen()
        assert await probe.window() == (16384, MEASURED)
