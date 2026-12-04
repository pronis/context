"""The `x-pronis-*` headers and `pronis_*` fields are read exactly as the older `x-hai-*`, `hai_*`.

An older peer still sends the old names and a newer one the new, so each reader takes both.
"""

from __future__ import annotations

import json

import httpx

from pronis_context.app import create_app
from pronis_context.auth import presented_token, redact
from pronis_context.gate import is_background
from pronis_context.scroll import session_key
from pronis_context.wire import has_header, header, wire_field
from tests.conftest import TOKEN
from tests.test_identity_proxy import CHAT, JUDGE_SOUL, _payload, personas  # noqa: F401

NEW = {"x-pronis-token": TOKEN, "x-pronis-session": "s1", "x-pronis-audience": "owner",
       "x-pronis-kind": "reasoning"}
OLD = {"x-hai-token": TOKEN, "x-hai-session": "s1", "x-hai-audience": "owner",
       "x-hai-kind": "reasoning"}


def test_header_reads_the_new_spelling_first_then_the_old():
    assert header({"x-hai-kind": "old"}, "x-hai-kind") == "old"
    assert header({"x-pronis-kind": "new"}, "x-hai-kind") == "new"
    assert header({"x-pronis-kind": "new", "x-hai-kind": "old"}, "x-hai-kind") == "new"
    assert header({}, "x-hai-kind", "dflt") == "dflt"
    assert has_header({"x-pronis-escalate": "r"}, "x-hai-escalate")
    assert not has_header({}, "x-hai-escalate")


def test_wire_field_reads_the_new_spelling_first_then_the_old():
    assert wire_field({"hai_load": 1}, "hai_load") == 1
    assert wire_field({"pronis_load": 2}, "hai_load") == 2
    assert wire_field({"pronis_load": 2, "hai_load": 1}, "hai_load") == 2
    assert wire_field({}, "hai_load") is None


def test_a_session_credential_and_priority_in_the_new_spelling_are_read():
    assert session_key({"x-pronis-session": "abc"}, []) == "abc"
    assert presented_token({"x-pronis-token": "t"}) == "t"
    assert is_background({"x-pronis-priority": "background"})
    assert redact({"x-pronis-token": "t", "x-pronis-kind": "k"}) == {
        "x-pronis-token": "<redacted>", "x-pronis-kind": "k"}


async def _forward(config, upstream, headers: dict) -> dict:
    app = create_app(config, httpx.AsyncClient(transport=upstream))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://ctx") as client:
        answer = await client.post(CHAT, json=_payload(), headers=headers)
    assert answer.status_code == 200, answer.text
    return json.loads(upstream.requests[-1].content)


async def test_a_request_with_only_the_new_spelling_is_handled_as_the_old(
    config, upstream, personas  # noqa: F811
):
    old = await _forward(config, upstream, OLD)
    new = await _forward(config, upstream, NEW)

    assert old["messages"][0]["content"] == JUDGE_SOUL
    assert new == old


async def test_an_own_box_row_in_the_new_spelling_is_listed_as_the_old():
    from pronis_context.own import OwnLane

    rows = [{"id": "qwen", "pronis_box": {"available": True, "loaded": True},
             "pronis_load": {"running": 1, "queued": 2}},
            {"id": "local", "pronis_own": {"name": "Card"}}]

    def answer(request):
        return httpx.Response(200, json={"data": rows})

    lane = OwnLane(httpx.AsyncClient(transport=httpx.MockTransport(answer)), None, None, 18701)
    got = await lane._listing("hai", "http://door")

    assert [(e["id"], e["hai_shared"]["loaded"]) for e in got] == [
        ("shared/hai/qwen", True), ("shared/hai/local", True)]
    assert got[0]["hai_load"] == {"loaded": True, "waiting": 3}
