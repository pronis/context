"""End-to-end: a realistic chat-with-tools session through the real proxy app,
against a fake OpenAI client and a fake upstream — transcripts, the scroll,
budgets and TokenJuice pre-prune all engaging together on one session, the way
they would with a real core and a real llama-server on the other side."""

from __future__ import annotations

import json
from dataclasses import replace

import httpx
import pytest

from pronis_context.app import create_app
from pronis_context.policy import RETRIEVED
from pronis_context.tokenjuice import FLOOR_BYTES, MARKER_RE
from tests.conftest import TOKEN

CHAT = "/v1/chat/completions"
SESSION = "chat-with-tools-1"
AUTH = {"x-hai-token": TOKEN, "x-hai-session": SESSION}
TURNS = 14  # not a multiple of TOOL_EVERY: the session ends on an ordinary turn,
TOOL_EVERY = 3  # so the newest-two-turns guard is not still shielding a tool call
BIG_TOOL_OUTPUT = "line of tool output, over and over\n" * 200  # well over FLOOR_BYTES


@pytest.fixture
def narrow_app(config, upstream):
    """A small window, so a realistic run of questions and tool calls actually
    crosses budgets and evicts, the way a long session would against an 8k model."""
    return create_app(replace(config, window_tokens=200), httpx.AsyncClient(transport=upstream))


async def test_a_realistic_tool_using_session_engages_every_layer(narrow_app):
    assert len(BIG_TOOL_OUTPUT.encode("utf-8")) > FLOOR_BYTES
    transport = httpx.ASGITransport(app=narrow_app)
    messages = [
        {"role": "system", "content": "you are hai"},
        {"role": "system", "name": "task", "content": "today: help with the incident"},
    ]

    async with httpx.AsyncClient(transport=transport, base_url="http://ctx") as talk:
        for i in range(1, TURNS + 1):
            messages.append({"role": "user", "content": f"question number {i} about the incident"})
            if i % TOOL_EVERY == 0:
                messages.append({"role": "tool", "content": BIG_TOOL_OUTPUT})
            body = {"model": "qwen3", "stream": True, "messages": messages}
            response = await talk.post(CHAT, json=body, headers=AUTH)
            assert response.status_code == 200
            messages.append({"role": "assistant", "content": "hi"})  # what the fake upstream sent

        view = (await talk.get(f"/v1/context/sessions/{SESSION}", headers=AUTH)).json()

    # Transcripts: every exchange recorded verbatim, tool output included unsqueezed —
    # pre-prune shrinks what the scroll tracks, never the caller's own wire body.
    exchanges = narrow_app.state.store.exchanges()
    assert len(exchanges) == TURNS
    a_tool_call = TOOL_EVERY - 1  # 0-indexed exchange for the first request carrying a tool turn
    tool_request = json.loads(exchanges[a_tool_call]["request_body"])
    assert any(
        m["role"] == "tool" and m["content"] == BIG_TOOL_OUTPUT for m in tool_request["messages"]
    )

    # Scroll + pre-prune: every recorded tool turn is squeezed, carries a retrieval
    # marker, and the original is never stored in the scroll at all.
    tool_turns = [row for row in narrow_app.state.scroll.turns(SESSION) if row["role"] == "tool"]
    assert tool_turns  # the narrow window evicted some, but not from the transcript
    assert len(tool_turns) == TURNS // TOOL_EVERY
    for row in tool_turns:
        assert row["section"] == RETRIEVED
        assert row["content"] != BIG_TOOL_OUTPUT
        assert len(row["content"].encode("utf-8")) < len(BIG_TOOL_OUTPUT.encode("utf-8"))
        match = MARKER_RE.search(row["content"])
        assert match is not None
        # the token count recorded — and so what counts against the retrieved
        # budget — is the squeezed preview's, an order of magnitude down.
        assert row["tokens"] < 200

        digest = match.group(1)
        original = await _fetch_juice(narrow_app, digest)
        assert original == BIG_TOOL_OUTPUT.encode("utf-8")

    # Budgets: the session never carries more than the policy allows live.
    assert view["live_tokens"] <= view["evict_above"]
    assert view["sections"].get(RETRIEVED, 0) <= view["budgets"][RETRIEVED]

    # Eviction/compaction: a session this long against this window did not just
    # grow forever — something was folded out of the live view.
    kinds = {entry["kind"] for entry in view["entries"]}
    assert kinds & {"headline", "compaction"}


async def _fetch_juice(app, digest: str) -> bytes:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://ctx") as talk:
        response = await talk.get(f"/v1/context/juice/{digest}", headers={"x-hai-token": TOKEN})
    assert response.status_code == 200
    return response.content
