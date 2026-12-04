"""The constitution reaching the wire, driven through the real proxy.

Distinct from `test_identity.py`'s unit tests: these prove the block actually
lands in the forwarded body, that it is tiered by the step after it rather than
escaping it, and that a caller naming no audience is byte-identical to today.
"""

from __future__ import annotations

import json
from dataclasses import replace

import httpx
import pytest

from pronis_context.app import create_app
from pronis_context.identity import AUDIENCE_HEADER, IDENTITY, KIND_HEADER
from tests.conftest import TOKEN

CHAT = "/v1/chat/completions"
JUDGE = {AUDIENCE_HEADER: "owner", KIND_HEADER: "reasoning"}
HEADERS = {"x-hai-token": TOKEN, "x-hai-session": "s1"}
JUDGE_SOUL = "Grade what the run did.\nNever grade what it claimed."
OWNER_SOUL = "Owner only.\nThe box's map lives here."


@pytest.fixture
def personas(tmp_path, monkeypatch):
    # The judge is the owner's reasoning lane (D.84): its persona sits a kind below.
    for folder, text in (("owner/reasoning", JUDGE_SOUL), ("owner", OWNER_SOUL)):
        (tmp_path / folder).mkdir(parents=True, exist_ok=True)
        (tmp_path / folder / "SOUL.md").write_text(text)
    monkeypatch.setenv("HAI_PERSONAS_ROOT", str(tmp_path))
    return tmp_path


def _payload(model: str = "qwen3-27b") -> dict:
    return {"model": model, "messages": [{"role": "user", "content": "go"}], "stream": False}


async def _forward(config, upstream, headers: dict, model: str = "qwen3-27b") -> dict:
    app = create_app(config, httpx.AsyncClient(transport=upstream))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://ctx") as client:
        await client.post(CHAT, json=_payload(model), headers={**HEADERS, **headers})
    return json.loads(upstream.requests[-1].content)


async def test_the_judge_lane_reaches_the_model_with_a_constitution(
    config, upstream, personas
):
    """`background/plugin.py` sends one user message and no system prompt. This
    is what puts the owner's rules in front of it."""
    sent = await _forward(config, upstream, JUDGE)

    assert sent["messages"][0]["name"] == IDENTITY
    assert sent["messages"][0]["content"] == JUDGE_SOUL
    assert sent["messages"][-1] == {"role": "user", "content": "go"}


async def test_an_audience_never_receives_anothers_constitution(config, upstream, personas):
    sent = await _forward(config, upstream, JUDGE)
    assert "The box's map lives here" not in json.dumps(sent)


async def test_naming_no_audience_forwards_the_body_untouched(config, upstream, personas):
    """Regression guard: the engine's own agent loop carries its persona from
    the builder and must not be given a second one."""
    app = create_app(config, httpx.AsyncClient(transport=upstream))
    body = json.dumps({**_payload(), "stream": True}).encode()

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://ctx") as client:
        await client.post(CHAT, content=body, headers=HEADERS)

    assert upstream.requests[-1].content == body


async def test_the_injected_block_is_tiered_by_the_step_after_it(
    config, upstream, personas, capabilities_file
):
    """Marked `identity`, so `compact_instructions` renders it at the serving
    model's tier — the two axes composing without either knowing the other.
    Which sections an audience gets is decided here; how much of each the model
    gets is decided by its size, and neither step knows about the other."""
    # The 0.6b is cleared for no kind by default (D.150); the owner's file clears it here.
    capabilities_file.write_text(json.dumps({"models": {"qwen3-0.6b-instruct": ["reasoning"]}}))
    sent = await _forward(
        replace(config, instruction_tier="on"), upstream,
        JUDGE, model="qwen3-0.6b-instruct",
    )
    assert sent["messages"][0]["content"] == "Grade what the run did."


async def test_with_tiering_off_the_small_model_still_gets_the_whole_block(
    config, upstream, personas, capabilities_file
):
    """Identity injection is not gated on the tiering flag: the constitution
    reaches the lane either way, and tiering only decides how much of it."""
    capabilities_file.write_text(json.dumps({"models": {"qwen3-0.6b-instruct": ["reasoning"]}}))
    sent = await _forward(
        config, upstream, JUDGE, model="qwen3-0.6b-instruct"
    )
    assert sent["messages"][0]["content"] == JUDGE_SOUL
