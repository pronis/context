"""The outgoing-prompt double shot (config.doubleshot_when): opt-in, off by default.

Distinct from refine.py's eviction-headline seam — this one runs on what is about to be
sent upstream, before the model reads it, so it changes caller intent and must be asked
for explicitly. StubRefiner throughout: CloudRefiner is never constructed or called here.
"""

from __future__ import annotations

import json
from dataclasses import replace

import httpx

from hai_context.app import create_app
from hai_context.refine import StubRefiner
from hai_context.tokens import estimate
from tests.conftest import TOKEN

CHAT = "/v1/chat/completions"
HEADERS = {"x-hai-token": TOKEN, "x-hai-session": "s1"}


def _payload(text: str) -> dict:
    return {"model": "qwen3", "messages": [{"role": "user", "content": text}], "stream": False}


async def test_first_turn_refines_the_prompt_second_turn_passes_through(config, upstream):
    app = create_app(
        replace(config, doubleshot_when="first-turn"),
        httpx.AsyncClient(transport=upstream),
        doubleshot_refiner=StubRefiner(),
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://ctx") as client:
        await client.post(CHAT, json=_payload("hello there"), headers=HEADERS)
        await client.post(CHAT, json=_payload("and then"), headers=HEADERS)

    first_sent = json.loads(upstream.requests[0].content)
    second_sent = json.loads(upstream.requests[1].content)

    expected = StubRefiner().refine(
        [{"role": "user", "content": "hello there", "tokens": estimate("hello there")}]
    )
    assert first_sent["messages"][-1]["content"] == expected
    assert second_sent["messages"][-1]["content"] == "and then"


async def test_off_by_default_the_outgoing_prompt_is_byte_identical(config, upstream):
    """Regression guard: with doubleshot_when left at its default ("off"), the body
    forwarded upstream is untouched even when a refiner is available to run it."""
    app = create_app(
        config, httpx.AsyncClient(transport=upstream), doubleshot_refiner=StubRefiner()
    )
    body = json.dumps(_payload("hello there")).encode()

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://ctx") as client:
        await client.post(CHAT, content=body, headers=HEADERS)

    assert upstream.requests[-1].content == body
