"""Each exchange row names the principal that sent it, next to the `x-pronis-task` it
carried: the pair is how the polybar GPU label (the composition machine/install/polybar) names
who is using the local model, which a socket scan alone sees only as context."""

from __future__ import annotations

import json

import httpx

from context.app import create_app
from context.auth import GATEWAY
from tests.conftest import TOKEN

CHAT = "/v1/chat/completions"


async def test_a_local_exchange_records_its_principal_and_task(config, upstream):
    app = create_app(config, httpx.AsyncClient(transport=upstream))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://ctx") as client:
        await client.post(
            CHAT,
            json={"model": "qwen3", "messages": [{"role": "user", "content": "hi"}]},
            headers={"x-pronis-token": TOKEN, "x-pronis-session": "s1", "x-pronis-task": "morning"},
        )
    (exchange,) = app.state.store.exchanges()
    assert exchange["principal"] == GATEWAY
    assert json.loads(exchange["request_headers"])["x-pronis-task"] == "morning"


async def test_an_unauthenticated_exchange_records_no_principal(config, upstream):
    app = create_app(config, httpx.AsyncClient(transport=upstream))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://ctx") as client:
        await client.post(CHAT, json={"model": "qwen3", "messages": []},
                          headers={"x-pronis-token": "wrong"})
    (exchange,) = app.state.store.exchanges()
    assert exchange["status"] == 401
    assert exchange["principal"] is None
