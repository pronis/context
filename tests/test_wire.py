"""The wire speaks `x-pronis-*` and `pronis_*` alone, bar one hop to a friend's door.

`both` is that one place: a box on a commit before the rename reads only `x-hai-*`, and where the
header it misses decides the answer it silently serves another model or queues in front.
"""

from __future__ import annotations

import httpx

from context.auth import presented_token, redact
from context.gate import is_background
from context.scroll import session_key


def test_a_session_credential_and_priority_in_the_new_spelling_are_read():
    assert session_key({"x-pronis-session": "abc"}, []) == "abc"
    assert presented_token({"x-pronis-token": "t"}) == "t"
    assert is_background({"x-pronis-priority": "background"}, "surface")
    assert redact({"x-pronis-token": "t", "x-pronis-kind": "k"}) == {
        "x-pronis-token": "<redacted>", "x-pronis-kind": "k"}



async def test_an_own_box_row_is_listed_with_its_load():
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



async def test_the_door_reads_the_shared_rows_it_lists():
    from context.own import OwnLane

    rows = [{"id": "shared/hai/box/tiiny/Q", "object": "model", "owned_by": "hai",
             "pronis_shared": {"remote": "hai", "own": True, "available": True, "loaded": True}}]

    lane = OwnLane(httpx.AsyncClient(), None, None, 18701)

    async def models():
        return rows

    lane.models = models  # the listing is what is under test, not the network
    await lane._refresh()
    assert lane._running == [("hai", "box/tiiny/Q")]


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


def test_private_text_is_held_back_under_either_spelling_and_only_the_new_yes_frees_it():
    from context.egress import private_unapproved

    assert private_unapproved({"x-hai-taint": "external,user_private"}) == "user_private"
    assert private_unapproved({"x-pronis-taint": "external", "x-hai-taint": "pii"}) == "pii"
    assert private_unapproved({"x-hai-taint": "pii", "x-hai-private-ok": "1"}) == "pii"
    assert private_unapproved({"x-hai-taint": "pii", "x-pronis-private-ok": "1"}) == ""
    assert private_unapproved({"x-hai-taint": "external"}) == ""
