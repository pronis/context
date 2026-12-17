"""The Talk limit: which models the chat lane may reach, read from `talk-ceiling.json` on every
request (pronis D.207).

One test per journey, on the real request path against a fake upstream: the owner's chat (the
gateway token with no task header) is refused before a cloud call, a friend's model or the
double shot, at the values that exclude them; every other lane keeps escalating at every value;
and a limit only refuses or skips, so a request with no `x-pronis-escalate` header never reaches
the cloud at any of the four values. The unit tests under them cover the file's reader.
"""

from __future__ import annotations

import json
import logging
from dataclasses import replace

import httpx
import pytest

from context import ceiling
from context.app import create_app
from context.auth import GATEWAY
from context.cloud import PASSTHROUGH_MODELS
from context.refine import StubRefiner
from tests.conftest import TOKEN
from tests.test_guest_door import CHAT, chat, talk, within
from tests.test_own_boxes import (  # noqa: F401  (fixtures the own-box journey runs on)
    OWNER,
    laptop,
    net,
    only_card,
    tailnet,
    their_door,
    their_model,
    theirs,
    tiiny,
)
from tests.test_shared_lane import PEER, REMOTES, Peer

VALUES = ("none", "local", "cloud", "subscription")
# What each value lets the owner's chat reach (the plan's table): the owner's own computers
# always; a friend's model at every value but `local`; OpenRouter at `none` and `cloud` only.
OPENROUTER = {"none": True, "local": False, "cloud": True, "subscription": False}
FRIEND = {"none": True, "local": False, "cloud": True, "subscription": True}
AUTH = {"authorization": f"Bearer {TOKEN}", "x-pronis-session": "s1"}
ESCALATE = {**AUTH, "x-pronis-escalate": "reason"}
PAYLOAD = {"model": "qwen3", "messages": [{"role": "user", "content": "prove this theorem"}]}


def limit(path, value) -> None:
    path.write_text(json.dumps({"ceiling": value}))


async def post(client, payload=None, headers=None) -> httpx.Response:
    return await client.post(CHAT, json=payload or PAYLOAD, headers=headers or AUTH)


# --- the journeys -------------------------------------------------------------------------


@pytest.mark.parametrize("value", VALUES)
async def test_the_owners_escalation_leaves_only_where_the_limit_allows(
    value, talk_ceiling_file, client, app, upstream
):
    limit(talk_ceiling_file, value)

    response = await post(client, headers=ESCALATE)

    if OPENROUTER[value]:
        assert response.status_code == 200
        assert len(upstream.cloud_requests) == 1
        assert len(app.state.ledger.entries()) == 1
    else:
        assert response.status_code == 403
        assert response.json()["error"]["code"] == "talk_ceiling"
        # No call, no ledger row, no egress descriptor: the refusal is before all of them.
        assert upstream.cloud_requests == [] and upstream.requests == []
        assert app.state.ledger.entries() == [] and app.state.ledger.egress_entries() == []


@pytest.mark.parametrize("value", VALUES)
async def test_the_owners_agent_on_a_cloud_model_leaves_only_where_the_limit_allows(
    value, talk_ceiling_file, client, app, upstream
):
    limit(talk_ceiling_file, value)

    response = await post(client, {**PAYLOAD, "model": PASSTHROUGH_MODELS[0]})

    if OPENROUTER[value]:
        assert response.status_code == 200 and len(upstream.cloud_requests) == 1
    else:
        assert response.status_code == 403
        assert response.json()["error"]["code"] == "talk_ceiling"
        assert upstream.cloud_requests == [] and upstream.requests == []
        assert app.state.ledger.entries() == []


@pytest.mark.parametrize("value", VALUES)
async def test_the_double_shot_is_skipped_when_the_limit_forbids_a_cloud_call(
    value, talk_ceiling_file, config, upstream
):
    limit(talk_ceiling_file, value)
    app = create_app(
        replace(config, doubleshot_when="every-turn"),
        httpx.AsyncClient(transport=upstream),
        doubleshot_refiner=StubRefiner(),
    )
    async with talk(app) as c:
        response = await post(c, {**PAYLOAD, "stream": False})

    assert response.status_code == 200
    sent = json.loads(upstream.requests[-1].content)["messages"][-1]["content"]
    refined = sent != PAYLOAD["messages"][0]["content"]
    assert refined is OPENROUTER[value]
    # The local answer still came: a skipped double shot is not a refusal.
    assert len(app.state.ledger.entries()) == int(OPENROUTER[value])


async def test_a_background_caller_keeps_its_double_shot_at_local(
    talk_ceiling_file, config, upstream
):
    """The double shot is limited only for the chat lane: a named task is some other lane."""
    limit(talk_ceiling_file, "local")
    app = create_app(
        replace(config, doubleshot_when="every-turn"),
        httpx.AsyncClient(transport=upstream),
        doubleshot_refiner=StubRefiner(),
    )
    async with talk(app) as c:
        await post(c, {**PAYLOAD, "stream": False}, {**AUTH, "x-pronis-task": "dream-wrap"})

    assert len(app.state.ledger.entries()) == 1


@pytest.fixture
def friend(remotes_file, net):  # noqa: F811
    remotes_file.write_text(json.dumps(REMOTES))
    seen: list[httpx.Request] = []
    answer = {"choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}}]}
    net.peers[PEER] = Peer(body=answer, on_request=seen.append)
    return seen


FRIENDS_MODEL = {**chat(model="shared/friend/model-a", stream=False)}


@pytest.mark.parametrize("value", VALUES)
async def test_a_friends_model_answers_the_owner_only_where_the_limit_allows(
    value, talk_ceiling_file, config, net, friend  # noqa: F811
):
    limit(talk_ceiling_file, value)
    app = laptop(config, net)

    async with talk(app) as c:
        response = await within(c.post(CHAT, json=FRIENDS_MODEL, headers=OWNER))

    if FRIEND[value]:
        assert response.status_code == 200, response.text
        assert len(friend) == 1
    else:
        assert response.status_code == 403
        assert response.json()["error"]["code"] == "talk_ceiling"
        assert friend == []


async def test_any_shared_is_a_friends_model_so_local_refuses_it_before_asking_who_lends(
    talk_ceiling_file, config, net, friend  # noqa: F811
):
    limit(talk_ceiling_file, "local")
    async with talk(laptop(config, net)) as c:
        response = await within(c.post(CHAT, json={**FRIENDS_MODEL, "model": "any-shared"},
                                       headers=OWNER))  # fmt: skip

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "talk_ceiling"
    assert friend == []


async def test_the_menus_any_shared_answers_on_an_own_box_at_local_and_never_on_a_friends(
    talk_ceiling_file, config, net, friend, their_model, tiiny  # noqa: F811
):
    limit(talk_ceiling_file, "local")
    only_card(tiiny)
    async with talk(laptop(config, net)) as c:
        response = await within(c.post(CHAT, json={**FRIENDS_MODEL, "model": "shared/any"},
                                       headers=OWNER))  # fmt: skip

    assert response.status_code == 200, response.text
    assert len(their_model.chats) == 1
    assert [r for r in friend if r.method == "POST"] == []


@pytest.mark.parametrize("value", VALUES)
async def test_the_owners_other_computer_answers_at_every_value(
    value, talk_ceiling_file, config, net, their_model, tiiny  # noqa: F811
):
    limit(talk_ceiling_file, value)
    only_card(tiiny)
    body = chat(model="shared/hai/local", stream=False)

    async with talk(laptop(config, net)) as c:
        response = await within(c.post(CHAT, json=body, headers=OWNER))

    assert response.status_code == 200, response.text
    assert len(their_model.chats) == 1


@pytest.mark.parametrize("value", VALUES)
@pytest.mark.parametrize(
    "task",
    ["scout-7", "dream-reason", "model-estimate", "research", "coder-judge"],
)
async def test_every_lane_but_the_owners_chat_still_escalates_at_every_value(
    task, value, talk_ceiling_file, client, app, upstream
):
    limit(talk_ceiling_file, value)

    response = await post(client, headers={**ESCALATE, "x-pronis-task": task})

    assert response.status_code == 200, response.text
    assert len(upstream.cloud_requests) == 1


@pytest.mark.parametrize("value", VALUES)
async def test_without_an_escalate_header_nothing_reaches_the_cloud_at_any_value(
    value, talk_ceiling_file, client, app, upstream
):
    limit(talk_ceiling_file, value)

    response = await post(client)

    assert response.status_code == 200
    assert upstream.cloud_requests == [] and len(upstream.requests) == 1
    assert app.state.ledger.entries() == []
    # The limit never adds the header either: what went upstream is a local request.
    assert "x-pronis-escalate" not in upstream.requests[0].headers


@pytest.mark.parametrize("value", [None, *VALUES])
async def test_a_local_chat_goes_out_byte_for_byte_at_every_value(
    value, talk_ceiling_file, config, upstream
):
    """`none` must equal the build before this change; the other values refuse a cloud call
    and a friend, never rewrite a local request."""
    if value:
        limit(talk_ceiling_file, value)
    app = create_app(config, httpx.AsyncClient(transport=upstream))
    body = json.dumps({**PAYLOAD, "stream": True}).encode()

    async with talk(app) as c:
        await c.post(CHAT, content=body, headers=AUTH)

    assert upstream.requests[-1].content == body


async def test_a_change_between_two_calls_applies_with_no_restart(
    talk_ceiling_file, client, upstream
):
    assert (await post(client, headers=ESCALATE)).status_code == 200
    limit(talk_ceiling_file, "local")
    assert (await post(client, headers=ESCALATE)).status_code == 403
    limit(talk_ceiling_file, "cloud")
    assert (await post(client, headers=ESCALATE)).status_code == 200
    assert len(upstream.cloud_requests) == 2


@pytest.mark.parametrize("value", VALUES)
async def test_the_ledger_says_which_limit_this_build_reads(value, talk_ceiling_file, client):
    limit(talk_ceiling_file, value)
    body = (await client.get("/v1/cloud/ledger", headers=AUTH)).json()
    assert body["talk_limit"] == value


# --- the file's reader ---------------------------------------------------------------------


def test_no_file_means_no_limit(talk_ceiling_file):
    assert not talk_ceiling_file.exists()
    assert ceiling.current() == "none"


@pytest.mark.parametrize("value", VALUES)
def test_each_value_reads_back(value, talk_ceiling_file):
    limit(talk_ceiling_file, value)
    assert ceiling.current() == value


@pytest.mark.parametrize(
    "text",
    ["", "{", "[]", "null", '{"ceiling": "friends"}', '{"ceiling": 3}', '{"other": "none"}',
     '{"ceiling": null}'],
)
def test_a_file_that_cannot_be_read_counts_as_local_and_says_so(text, talk_ceiling_file, caplog):
    talk_ceiling_file.write_text(text)
    with caplog.at_level(logging.WARNING, logger="context.ceiling"):
        assert ceiling.current() == "local"
    assert str(talk_ceiling_file) in caplog.text


def test_a_file_that_is_a_directory_counts_as_local(talk_ceiling_file, caplog):
    talk_ceiling_file.mkdir()
    with caplog.at_level(logging.WARNING, logger="context.ceiling"):
        assert ceiling.current() == "local"
    assert caplog.text


def test_the_table_of_what_each_value_forbids():
    cases = {
        "none": (False, False),
        "local": (True, True),
        "cloud": (False, False),
        "subscription": (True, False),
    }
    for value, (metered, friend) in cases.items():
        assert ceiling.forbids(value, ceiling.METERED) is metered, value
        assert ceiling.forbids(value, ceiling.FRIEND) is friend, value


def test_only_the_gateway_chat_lane_is_limited():
    from context import thinking
    from context.auth import SURFACE

    assert thinking.lane_of(GATEWAY, "") == thinking.CHAT
    assert thinking.lane_of(SURFACE, "chat") == thinking.CHAT
    for task in ("scout-1", "dream-reason", "model-estimate", "research", "coder-judge"):
        assert thinking.lane_of(GATEWAY, task) != thinking.CHAT
