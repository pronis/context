"""The proxy's concept-composition rewrite (config.concept_sources): opt-in, off by
default, additive alongside compact_tools, compact_instructions and the double shot
at the same app.py call site. Distinct from test_concepts.py's unit tests: these
drive the real proxy so the forwarded body and the exchange's turn record (which
source fired, or that none did) are both proven end to end."""

from __future__ import annotations

import json
from dataclasses import replace

import httpx

from pronis_context.app import create_app
from tests.conftest import TOKEN

CHAT = "/v1/chat/completions"
HEADERS = {"x-hai-token": TOKEN, "x-hai-session": "s1"}
CATALOG = {"commit-hygiene": "Commit locally, never push without asking."}


def _payload(user_text: str) -> dict:
    return {
        "model": "qwen3",
        "messages": [{"role": "user", "content": user_text}],
        "stream": False,
    }


async def _drive(config, upstream, user_text: str, *, catalog=CATALOG):
    app = create_app(
        replace(config, concept_sources=frozenset({"lexical"})),
        httpx.AsyncClient(transport=upstream),
        concept_catalog=catalog,
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://ctx") as client:
        await client.post(CHAT, json=_payload(user_text), headers=HEADERS)
    (exchange,) = app.state.store.exchanges()
    sent = json.loads(upstream.requests[0].content)
    return sent, exchange


async def test_a_named_concept_is_added_and_the_turn_record_names_the_source(config, upstream):
    sent, exchange = await _drive(config, upstream, "follow commit-hygiene here")

    added = next(m for m in sent["messages"] if m.get("name") == "concept:commit-hygiene")
    assert added["content"] == CATALOG["commit-hygiene"]
    assert exchange["concept_sources"] == '{"commit-hygiene": ["lexical"]}'


async def test_a_request_that_loads_nothing_records_the_explicit_none_tag(config, upstream):
    sent, exchange = await _drive(config, upstream, "just ship it")

    assert all(m.get("name") != "concept:commit-hygiene" for m in sent["messages"])
    assert exchange["concept_sources"] == "none"


async def test_off_by_default_the_forwarded_body_is_byte_identical(config, upstream):
    """Regression guard: with concept_sources left at its default (empty), the body
    forwarded upstream is untouched even for text that would otherwise match, and the
    exchange's turn record carries no concept_sources value at all."""
    app = create_app(
        config, httpx.AsyncClient(transport=upstream), concept_catalog=CATALOG
    )
    body = json.dumps({**_payload("follow commit-hygiene here"), "stream": True}).encode()

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://ctx") as client:
        await client.post(CHAT, content=body, headers=HEADERS)

    assert upstream.requests[-1].content == body
    (exchange,) = app.state.store.exchanges()
    assert exchange["concept_sources"] is None
