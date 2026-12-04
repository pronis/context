"""The outgoing-prompt double shot (config.doubleshot_when): opt-in, off by default.

Distinct from refine.py's eviction-headline seam — this one runs on what is about to be
sent upstream, before the model reads it, so it changes caller intent and must be asked
for explicitly. StubRefiner throughout: CloudRefiner is never constructed or called here.
"""

from __future__ import annotations

import json
from dataclasses import replace

import httpx

from pronis_context.app import create_app
from pronis_context.refine import StubRefiner
from pronis_context.tokens import estimate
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
    body = json.dumps({**_payload("hello there"), "stream": True}).encode()

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://ctx") as client:
        await client.post(CHAT, content=body, headers=HEADERS)

    assert upstream.requests[-1].content == body


# ---- the double shot is a cloud call, so it takes the escalation lane's own fence -----


async def test_excluded_provenance_never_reaches_the_cloud_through_the_double_shot(
    config, upstream
):
    """Mirrors test_cloud.py's escalation-lane fence test: a doubleshot that would
    otherwise fire on every turn must not carry a vault:private or texting: turn to the
    cloud any more than an escalation would. No injected refiner: this is the real
    CloudRefiner the fixture's cloud key constructs, answered by the fake openrouter.ai
    transport (conftest.FakeUpstream)."""
    app = create_app(
        replace(config, doubleshot_when="every-turn"), httpx.AsyncClient(transport=upstream)
    )
    payload = {
        "model": "qwen3",
        "messages": [
            {"role": "user", "content": "what did we agree", "provenance": "vault:private"}
        ],
    }

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://ctx") as client:
        response = await client.post(CHAT, json=payload, headers=HEADERS)

    assert response.status_code == 200
    assert upstream.cloud_requests == []
    assert app.state.ledger.entries() == []


async def test_a_fired_double_shot_leaves_one_sent_ledger_row(config, upstream):
    """RULES, "one escalation contract": every cloud call is a logged exception. The
    double shot is one, so a fire must leave the same kind of R8 row an escalation does —
    not just rewrite the prompt and say nothing about what it spent."""
    app = create_app(
        replace(config, doubleshot_when="every-turn"),
        httpx.AsyncClient(transport=upstream),
        doubleshot_refiner=StubRefiner(),
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://ctx") as client:
        response = await client.post(CHAT, json=_payload("hello there"), headers=HEADERS)

    assert response.status_code == 200
    (row,) = app.state.ledger.entries()
    assert row["status"] == "sent"
    assert row["purpose"] == "cheap"
    assert row["model"] == "deepseek/deepseek-v4.1-flash"

    (egress_row,) = app.state.ledger.egress_entries()
    assert egress_row["service"] == "openrouter.ai"
    assert egress_row["model_requested"] == "deepseek/deepseek-v4.1-flash"
    assert egress_row["purpose"] == "cheap"
