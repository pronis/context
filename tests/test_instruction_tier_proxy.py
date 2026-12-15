"""The proxy's instruction-tier rewrite (config.instruction_tier): opt-in, off by
default, additive alongside compact_tools and the double shot at the same app.py call
site. Distinct from test_instructions.py's unit tests: these drive the real proxy so
the tier that actually reaches the wire, and the off-by-default regression, are both
proven end to end."""

from __future__ import annotations

import json
from dataclasses import replace

import httpx

from context.app import create_app
from tests.conftest import TOKEN

CHAT = "/v1/chat/completions"
# A named task: these are a script's instruction blocks, not the engine's chat, which is
# told where it runs (test_owner_where.py).
HEADERS = {"x-pronis-token": TOKEN, "x-pronis-session": "s1", "x-pronis-task": "tiering"}
TASK_BLOCK = "Ship the fix.\nCheck the other callers before patching one."


def _payload(model: str) -> dict:
    return {
        "model": model,
        "messages": [
            {"role": "system", "name": "task", "content": TASK_BLOCK},
            {"role": "user", "content": "go"},
        ],
        "stream": False,
    }


async def _forwarded_task_content(config, upstream, model: str) -> str:
    app = create_app(
        replace(config, instruction_tier="on"), httpx.AsyncClient(transport=upstream)
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://ctx") as client:
        await client.post(CHAT, json=_payload(model), headers=HEADERS)
    sent = json.loads(upstream.requests[0].content)
    return next(m for m in sent["messages"] if m.get("name") == "task")["content"]


async def test_small_model_gets_the_terse_tier(config, upstream):
    content = await _forwarded_task_content(config, upstream, "qwen3-0.6b-instruct")
    assert content == "Ship the fix."


async def test_large_model_gets_the_full_tier_from_the_same_source_block(config, upstream):
    content = await _forwarded_task_content(config, upstream, "qwen3-27b")
    assert content == TASK_BLOCK


async def test_unknown_model_falls_back_to_the_full_tier_rather_than_guessing_small(
    config, upstream
):
    content = await _forwarded_task_content(config, upstream, "some-mystery-model")
    assert content == TASK_BLOCK


async def test_off_by_default_the_forwarded_body_is_byte_identical(config, upstream):
    """Regression guard: with instruction_tier left at its default ("off"), the body
    forwarded upstream is untouched even for a model that would otherwise get the
    terse tier."""
    app = create_app(config, httpx.AsyncClient(transport=upstream))
    body = json.dumps({**_payload("qwen3-0.6b-instruct"), "stream": True}).encode()

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://ctx") as client:
        await client.post(CHAT, content=body, headers=HEADERS)

    assert upstream.requests[-1].content == body
