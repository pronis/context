"""The `x-pronis-*` headers and `pronis_*` fields are read exactly as the older `x-hai-*`, `hai_*`.

An older peer still sends the old names and a newer one the new, so each reader takes both.
"""

from __future__ import annotations

import json

import httpx

from context.app import create_app
from context.auth import presented_token, redact
from context.gate import is_background
from context.scroll import session_key
from context.wire import has_header, header, wire_field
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
    assert is_background({"x-pronis-priority": "background"}, "surface")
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


async def test_an_own_box_row_in_the_new_spelling_is_listed_as_the_new():
    from context.own import OwnLane

    rows = [{"id": "qwen", "pronis_box": {"available": True, "loaded": True},
             "pronis_load": {"running": 1, "queued": 2}},
            {"id": "local", "pronis_own": {"name": "Card"}}]

    def answer(request):
        return httpx.Response(200, json={"data": rows})

    lane = OwnLane(httpx.AsyncClient(transport=httpx.MockTransport(answer)), None, None, 18701)
    got = await lane._listing("hai", "http://door")

    assert [(e["id"], e["pronis_shared"]["loaded"]) for e in got] == [
        ("shared/hai/qwen", True), ("shared/hai/local", True)]
    assert got[0]["pronis_load"] == {"loaded": True, "waiting": 3}


def _pronis(row: dict) -> dict:
    return {("pronis_" + k[4:] if k.startswith("hai_") else k): v for k, v in row.items()}


async def test_shared_rows_in_the_new_spelling_are_picked_as_the_old():
    from context.remotes import lent_first
    from tests.test_lent_first import friend, own

    listed = [friend("friend", "m"), own("box/tiiny/Q"), own("local")]

    assert listed[2].get("hai_shared") and not listed[2].get("pronis_shared")
    assert lent_first([_pronis(r) for r in listed])["id"] == lent_first(listed)["id"] == (
        "shared/hai/local")
    busy = [own("local", waiting=1), friend("friend", "m")]
    assert lent_first([_pronis(r) for r in busy])["id"] == lent_first(busy)["id"] == (
        "shared/friend/m")


async def test_the_door_reads_the_shared_rows_it_lists_in_either_spelling():
    from context.own import OwnLane

    rows = [{"id": "shared/hai/box/tiiny/Q", "object": "model", "owned_by": "hai",
             "pronis_shared": {"remote": "hai", "own": True, "available": True, "loaded": True}}]

    lane = OwnLane(httpx.AsyncClient(), None, None, 18701)

    async def models():
        return rows

    lane.models = models  # the listing is what is under test, not the network
    await lane._refresh()
    assert lane._running == [("hai", "box/tiiny/Q")]


def test_every_header_constant_is_read_in_the_old_spelling_and_the_new_wins():
    import context.app as app
    import context.egress as egress
    import context.gate as gate
    import context.guest_research as gr
    import context.guests as guests
    import context.identity as identity
    consts = [v for m in (app, egress, gate, gr, guests, identity)
              for k, v in vars(m).items()
              if k.endswith("_HEADER") and isinstance(v, str) and v.lower().startswith("x-pronis-")]
    assert len(consts) >= 10
    for name in consts:
        assert name.lower().startswith("x-pronis-"), name
        old = "x-hai-" + name.lower()[len("x-pronis-"):]
        assert header({old: "old"}, name) == "old", name
        assert has_header({old: "old"}, name), name
        assert header({old: "old", name.lower(): "new"}, name) == "new", name


def test_the_cross_box_hops_send_both_spellings():
    from context.gate import PRIORITY_HEADER
    from context.guests import STRICT_HEADER
    from context.wire import both

    assert both(STRICT_HEADER, "1") == {"x-pronis-model-strict": "1", "x-hai-model-strict": "1"}
    assert both(PRIORITY_HEADER, "background") == {"x-pronis-priority": "background",
                                                   "x-hai-priority": "background"}


def test_both_token_spellings_are_redacted_in_the_transcript():
    got = redact({"x-pronis-token": "secret", "X-Hai-Token": "secret", "x-pronis-task": "t"})
    assert got == {"x-pronis-token": "<redacted>", "X-Hai-Token": "<redacted>",
                   "x-pronis-task": "t"}
