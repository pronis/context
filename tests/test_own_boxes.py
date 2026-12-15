"""The owner's own boxes on the tailnet (own.py): this laptop using the other box's card and the
Tiiny plugged into it, through that box's real guest door.

Tailscale is the suite's stand-in status (conftest `tailnet_status`): one owner with this laptop,
`hai` (the composition, a Tiiny on its USB link), a phone with no door, an offline box and a tagged
server; a friend's node beside them.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import replace
from datetime import UTC, datetime

import httpx
import pytest

from context import boxes
from context.app import create_app
from context.auth import GATEWAY, SURFACE
from context.cloud import CloudConfig
from context.egress import Privacy
from context.guests import create_guest_app
from context.own import OwnerDoor, Tailnet
from tests.conftest import CLOUD_KEY, TOKEN
from tests.test_box_lane import QWEN, Tiiny
from tests.test_box_lane import Net as BoxNet
from tests.test_guest_door import CHAT, LOGIN, SHARING, ModelServer, chat, talk, within
from tests.test_shared_lane import Door, Llama, Net, Peer

HAI = "hai.tail1234.ts.net"
PHONE = "phone.tail1234.ts.net"
OWNER_LOGIN = {"tailscale-user-login": "Owner@github"}
OWNER = {"authorization": f"Bearer {TOKEN}"}
SURFACE_TOKEN = "surface-only-secret"
COCKPIT = {"authorization": f"Bearer {SURFACE_TOKEN}"}
STATUS = {
    "Self": {"DNSName": "lap.tail1234.ts.net.", "UserID": 1},
    "User": {"1": {"LoginName": "Owner@github"}, "2": {"LoginName": "friend@github"}},
    "Peer": {
        "a": {"DNSName": f"{HAI}.", "UserID": 1, "Online": True},
        "b": {"DNSName": f"{PHONE}.", "UserID": 1, "Online": True},
        "c": {"DNSName": "friend.tail1234.ts.net.", "UserID": 2, "Online": True},
        "d": {"DNSName": "old.tail1234.ts.net.", "UserID": 1, "Online": False},
        "e": {"DNSName": "srv.tail1234.ts.net.", "UserID": 1, "Online": True,
              "Tags": ["tag:server"]},
    },
}  # fmt: skip


@pytest.fixture(autouse=True)
def tailnet(tailnet_status):
    tailnet_status.update(json.loads(json.dumps(STATUS)))
    return tailnet_status


@pytest.fixture
def tiiny(boxes_file, tmp_path) -> Tiiny:
    """The Tiiny on `hai`'s USB link. boxes.json is one file in the suite, so this laptop sees
    it too; every assertion below reads `shared/hai/...` alone."""
    boxes_file.write_text(json.dumps({"boxes": {"tiiny": {"url": "http://172.16.7.177"}}}))
    (tmp_path / "credentials").mkdir(exist_ok=True)
    (tmp_path / "credentials" / "box-tiiny").write_text("box-key-for-the-fake-tiiny\n")
    return Tiiny()


@pytest.fixture
def their_model() -> ModelServer:
    return ModelServer()


@pytest.fixture
def theirs(config, tmp_path, their_model, tiiny):
    """`hai`: its owner app, for the gate, the client and the box lane."""
    return create_app(replace(config, db_path=tmp_path / "hai.sqlite3"),
                      httpx.AsyncClient(transport=BoxNet(their_model, tiiny)))  # fmt: skip


@pytest.fixture
def their_door(theirs):
    s = theirs.state
    return create_guest_app(
        s.config,
        s.gate,
        s.client,
        boxes=s.boxes,
        owner=OwnerDoor(s.config, s.gate, s.client, s.boxes, s.tailnet, s.own),
    )


@pytest.fixture
def net(their_door) -> Net:
    net = Net(Llama())
    net.peers[HAI] = Door(their_door, login=OWNER_LOGIN["tailscale-user-login"])
    net.peers[PHONE] = Peer(error=httpx.ConnectError("connection refused"))
    return net


def laptop(config, net, **changes):
    both = replace(config, tokens={GATEWAY: TOKEN, SURFACE: SURFACE_TOKEN}, **changes)
    return create_app(both, httpx.AsyncClient(transport=net))


@pytest.fixture
def mine(config, net):
    return laptop(config, net)


async def menu(app) -> dict[str, dict]:
    async with talk(app) as c:
        response = await within(c.get("/v1/models?shared=only", headers=OWNER))
    assert response.status_code == 200
    return {m["id"]: m for m in response.json()["data"] if m["id"].startswith("shared/")}


# -- who the owner is ----------------------------------------------------------


async def test_the_owner_is_tailscales_word_and_his_nodes_are_his_online_untagged_ones():
    tailnet = Tailnet()
    assert await tailnet.own_login() == "owner@github"
    assert sorted(await tailnet.own_nodes()) == [f"{HAI}.", f"{PHONE}."]


async def test_a_tagged_node_has_no_owner(tailnet):
    tailnet["Self"]["Tags"] = ["tag:server"]
    assert await Tailnet().own_login() == ""
    assert await Tailnet().own_nodes() == []


async def test_no_tailscale_means_no_owner_and_no_own_box(tailnet):
    tailnet.clear()
    assert await Tailnet().own_login() == ""
    assert await Tailnet().own_nodes() == []


# -- the serving side: hai's door --------------------------------------------


async def test_the_owner_sees_this_card_and_every_box_model_with_sharing_off(their_door):
    async with talk(their_door) as c:
        response = await within(c.get("/v1/models", headers=OWNER_LOGIN))
    assert response.status_code == 200
    listed = {m["id"]: m for m in response.json()["data"]}
    # `local` names what would answer it now: the Tiiny's running chat model, not the card's.
    assert listed["local"]["pronis_own"] == {"name": "Ornith-1.0-35B"}
    assert listed[f"box/tiiny/{QWEN}"]["pronis_box"]["loaded"] is False
    assert listed["box/tiiny/Ornith-1.0-35B"]["pronis_box"]["loaded"] is True


def stream_models(raw: bytes) -> set[str]:
    frames = [f[6:] for f in raw.decode().split("\n\n") if f.startswith("data: {")]
    assert frames
    return {json.loads(f)["model"] for f in frames}


def only_card(tiiny):
    tiiny.running = [r for r in tiiny.running if r["type"] != "main"]


async def test_the_phones_local_goes_to_the_tiiny_when_it_runs_a_chat_model(
    their_door, their_model, tiiny
):
    async with talk(their_door) as c:
        whole = await within(c.post(CHAT, json=chat(model="local", stream=False),
                                    headers=OWNER_LOGIN))  # fmt: skip
        streamed = await within(c.post(CHAT, json=chat(model="local"), headers=OWNER_LOGIN))
    assert their_model.chats == []
    sent = [json.loads(r.content) for r in tiiny.seen if r.url.path == CHAT]
    assert [s["model"] for s in sent] == ["Ornith-1.0-35B"] * 2
    assert whole.json()["model"] == "Ornith-1.0-35B"
    assert stream_models(streamed.content) == {"Ornith-1.0-35B"}


async def test_the_phones_local_goes_to_the_card_when_no_box_runs_a_chat_model(
    their_door, their_model, tiiny
):
    only_card(tiiny)
    async with talk(their_door) as c:
        whole = await within(c.post(CHAT, json=chat(model="local", stream=False),
                                    headers=OWNER_LOGIN))  # fmt: skip
        streamed = await within(c.post(CHAT, json=chat(model="local"), headers=OWNER_LOGIN))
        listed = (await within(c.get("/v1/models", headers=OWNER_LOGIN))).json()["data"]
    assert len(their_model.chats) == 2
    assert [r for r in tiiny.seen if r.url.path == CHAT] == []
    assert whole.json()["model"] == "model-a"
    assert stream_models(streamed.content) == {"model-a"}
    assert {m["id"]: m for m in listed}["local"]["pronis_own"] == {"name": "model-a"}


async def test_the_phones_local_starts_the_idle_tiinys_last_model_rather_than_the_card(
    their_door, their_model, tiiny, monkeypatch
):
    monkeypatch.setattr(boxes, "LOAD_POLL_S", 0.0)
    async with talk(their_door) as c:
        await within(c.get("/v1/models", headers=OWNER_LOGIN))  # the box runs Ornith: remembered
        only_card(tiiny)
        listed = (await within(c.get("/v1/models", headers=OWNER_LOGIN))).json()["data"]
        whole = await within(c.post(CHAT, json=chat(model="local", stream=False),
                                    headers=OWNER_LOGIN))  # fmt: skip
    assert whole.status_code == 200, whole.text
    assert whole.json()["model"] == "Ornith-1.0-35B" and their_model.chats == []
    assert any(r.url.path.endswith("/Ornith-1.0-35B/launch") for r in tiiny.seen)
    assert {m["id"]: m for m in listed}["local"]["pronis_own"] == {"name": "Ornith-1.0-35B"}


@pytest.fixture
def my_door(config, net, mine):
    """This laptop's door, the one the phone reaches; the Tiiny hangs off `hai`."""
    s = mine.state
    return create_guest_app(s.config, s.gate, s.client, boxes=s.boxes,
                            owner=OwnerDoor(s.config, s.gate, s.client, s.boxes, s.tailnet, s.own))


@pytest.mark.parametrize("idle", [False, True])
async def test_the_phones_local_reaches_the_tiiny_on_another_of_the_owners_boxes(
    my_door, mine, net, their_model, tiiny, monkeypatch, idle
):
    monkeypatch.setattr(boxes, "LOAD_POLL_S", 0.0)
    tiiny_not_here(net)
    if idle:
        async with talk(mine) as c:
            await within(c.get("/v1/models?shared=only", headers=OWNER))  # `hai` sees Ornith run
        only_card(tiiny)
        mine.state.own._running_at = float("-inf")  # past STATUS_TTL_S
    async with talk(my_door) as c:
        response = await within(c.post(CHAT, json=chat(model="local", stream=False),
                                       headers=OWNER_LOGIN))  # fmt: skip
    assert response.status_code == 200, response.text
    sent = [json.loads(r.content) for r in tiiny.seen if r.url.path == CHAT]
    assert sent and sent[-1]["model"] == "Ornith-1.0-35B"
    assert net.local.chats == [] and their_model.chats == []
    assert any(r.url.path.endswith("/launch") for r in tiiny.seen) == idle


async def test_another_name_on_the_owners_door_still_goes_to_the_card(
    their_door, their_model, tiiny
):
    async with talk(their_door) as c:
        response = await within(c.post(CHAT, json=chat(model="whatever", stream=False),
                                       headers=OWNER_LOGIN))  # fmt: skip
    assert response.status_code == 200 and len(their_model.chats) == 1
    assert [r for r in tiiny.seen if r.url.path == CHAT] == []


async def test_a_friend_still_meets_the_guest_rules(their_door, sharing_file):
    async with talk(their_door) as c:
        assert (await c.get("/v1/models", headers=LOGIN)).json()["error"]["code"] == "sharing_off"
        sharing_file.write_text(json.dumps(SHARING))
        load = await c.post("/v1/load", json={"model": f"box/tiiny/{QWEN}"}, headers=LOGIN)
        nobody = await c.get("/v1/models")
    assert load.status_code == 404
    assert nobody.status_code == 401


async def test_the_owner_has_no_daily_cap_and_is_never_counted(their_door, sharing_file):
    sharing_file.write_text(
        json.dumps({**SHARING, "guests": {"friend@github": {"daily_tokens": 1}}})
    )
    async with talk(their_door) as c:
        for _ in range(3):
            response = await within(c.post(CHAT, json=chat(stream=False), headers=OWNER_LOGIN))
            assert response.status_code == 200
    assert their_door.state.usage.report() == {}


async def test_the_owner_from_another_box_holds_a_guest_on_this_card(
    theirs, their_door, their_model, sharing_file
):
    sharing_file.write_text(json.dumps(SHARING))
    async with talk(their_door) as c:
        first = asyncio.ensure_future(c.post(CHAT, json=chat("slow"), headers=OWNER_LOGIN))
        await asyncio.sleep(0.05)
        guest = asyncio.ensure_future(c.post(CHAT, json=chat(), headers=LOGIN))
        await asyncio.sleep(0.1)
        assert not guest.done()
        their_model.go.set()
        assert (await within(first)).status_code == 200
        assert (await within(guest)).status_code == 200
    assert theirs.state.gate._owners == 0


async def test_only_a_box_model_is_loaded(their_door):
    async with talk(their_door) as c:
        response = await c.post("/v1/load", json={"model": "local"}, headers=OWNER_LOGIN)
    assert response.status_code == 400


# -- the using side: this laptop ---------------------------------------------


async def test_the_menu_groups_the_other_boxs_models_and_leaves_out_what_cannot_answer(mine):
    listed = await menu(mine)
    assert listed["shared/hai/local"]["pronis_shared"] == {
        "remote": "hai",
        "own": True,
        "available": True,
        "loaded": True,
        "label": "Ornith-1.0-35B",  # what `local` answers with while the Tiiny runs a chat model
    }
    assert listed[f"shared/hai/box/tiiny/{QWEN}"]["pronis_shared"]["loaded"] is False
    assert listed["shared/hai/box/tiiny/Ornith-1.0-35B"]["pronis_shared"]["loaded"] is True
    # The phone has no door, friend is a friend, old is offline, srv is tagged.
    assert {m["owned_by"] for m in listed.values()} == {"hai"}


async def test_the_other_box_says_what_it_is_doing_as_a_friends_does(mine, theirs):
    """The owner's other box sees this one's load in the words a friend's door uses: the model
    running marked `loaded`, a count waiting, and busy-until only while a declared end is ahead."""
    gate = theirs.state.boxes.gate("tiiny")
    end = time.time() + 3 * 3600
    gate.declare_busy(end, "bench")
    listed = await menu(mine)
    running = listed["shared/hai/box/tiiny/Ornith-1.0-35B"]["pronis_load"]
    assert running == {"loaded": True, "waiting": 0,
                       "busy_until": datetime.fromtimestamp(int(end), UTC).isoformat()
                       .replace("+00:00", "Z")}  # fmt: skip
    assert listed[f"shared/hai/box/tiiny/{QWEN}"]["pronis_load"]["loaded"] is False
    assert listed["shared/hai/local"]["pronis_load"] == {"loaded": True, "waiting": 0}
    gate.declare_busy(None)
    listed = await menu(mine)
    assert "busy_until" not in listed["shared/hai/box/tiiny/Ornith-1.0-35B"]["pronis_load"]


async def test_a_chat_on_the_other_box_counts_as_local(config, net, their_model, tiiny):
    only_card(tiiny)  # `local` there answers on the card only when no box runs a chat model
    private = laptop(
        config,
        net,
        upstream="http://127.0.0.1:18703",
        cloud=CloudConfig(),
        privacy=Privacy(local_only=True),
    )
    body = chat(f"my key is {CLOUD_KEY}", model="shared/hai/local", stream=False)
    async with talk(private) as c:
        response = await within(c.post(CHAT, json=body, headers=OWNER))
    assert response.status_code == 200
    (sent,) = their_model.chats
    assert CLOUD_KEY in sent.content.decode()  # the same box for privacy: nothing redacted
    assert private.state.ledger.egress_entries() == []
    # Nothing that authenticates this laptop crosses: the door knows the owner by his login.
    (_, _, headers, _) = net.seen[-1]
    assert "authorization" not in headers


def tiiny_not_here(net) -> None:
    """The Tiiny hangs off `hai`'s USB link: this laptop cannot reach it itself."""
    net.peers["172.16.7.177"] = Peer(error=httpx.ConnectError("no route to host"))


async def test_any_local_goes_to_the_other_boxs_tiiny_when_no_box_here_runs_one(
    mine, net, their_model, tiiny
):
    tiiny_not_here(net)
    async with talk(mine) as c:
        response = await within(c.post(CHAT, json=chat(model="any-local", stream=False),
                                       headers=OWNER))  # fmt: skip
    assert response.status_code == 200, response.text
    sent = [json.loads(r.content) for r in tiiny.seen if r.url.path == CHAT]
    assert [s["model"] for s in sent] == ["Ornith-1.0-35B"]
    assert their_model.chats == [] and net.local.chats == []


async def test_any_local_falls_back_to_this_card_when_the_other_boxs_tiiny_is_busy(
    mine, net, their_model, tiiny
):
    tiiny_not_here(net)
    tiiny.busy = True
    async with talk(mine) as c:
        response = await within(c.post(CHAT, json=chat(model="any-local", stream=False),
                                       headers=OWNER))  # fmt: skip
    assert response.status_code == 200, response.text
    assert [r for r in tiiny.seen if r.url.path == CHAT], "the Tiiny was tried first"
    assert len(net.local.chats) == 1


async def test_any_local_stays_on_this_card_when_no_box_anywhere_runs_one(
    mine, net, their_model, tiiny
):
    tiiny_not_here(net)
    only_card(tiiny)
    async with talk(mine) as c:
        response = await within(c.post(CHAT, json=chat(model="any-local", stream=False),
                                       headers=OWNER))  # fmt: skip
    assert response.status_code == 200, response.text
    assert len(net.local.chats) == 1
    assert their_model.chats == [] and [r for r in tiiny.seen if r.url.path == CHAT] == []


async def test_any_local_starts_the_other_boxs_idle_tiiny_rather_than_this_card(
    mine, net, their_model, tiiny, monkeypatch
):
    monkeypatch.setattr(boxes, "LOAD_POLL_S", 0.0)
    tiiny_not_here(net)
    async with talk(mine) as c:
        await within(c.get("/v1/models?shared=only", headers=OWNER))  # `hai` sees Ornith run
    only_card(tiiny)
    mine.state.own._running_at = float("-inf")  # past STATUS_TTL_S
    async with talk(mine) as c:
        response = await within(c.post(CHAT, json=chat(model="any-local", stream=False),
                                       headers=OWNER))  # fmt: skip
    assert response.status_code == 200, response.text
    assert any(r.url.path.endswith("/Ornith-1.0-35B/launch") for r in tiiny.seen)
    assert net.local.chats == [] and their_model.chats == []


async def test_any_local_falls_back_to_this_card_when_the_other_boxs_idle_tiiny_is_busy(
    mine, net, their_model, tiiny, monkeypatch
):
    monkeypatch.setattr(boxes, "LOAD_POLL_S", 0.0)
    tiiny_not_here(net)
    async with talk(mine) as c:
        await within(c.get("/v1/models?shared=only", headers=OWNER))  # `hai` sees Ornith run
    only_card(tiiny)
    tiiny.busy = True
    mine.state.own._running_at = float("-inf")  # past STATUS_TTL_S
    async with talk(mine) as c:
        response = await within(c.post(CHAT, json=chat(model="any-local", stream=False),
                                       headers=OWNER))  # fmt: skip
    assert response.status_code == 200, response.text
    assert [r for r in tiiny.seen if r.url.path == CHAT], "the idle Tiiny was tried first"
    assert len(net.local.chats) == 1 and their_model.chats == []


async def test_picking_a_model_on_the_other_boxs_tiiny_loads_it_there(mine, tiiny):
    async with talk(mine) as c:
        refused = await c.post("/v1/remotes/hai/load", json={"model": f"box/tiiny/{QWEN}"},
                               headers=OWNER)  # fmt: skip
        assert refused.status_code == 403
        loaded = await within(
            c.post("/v1/remotes/hai/load", json={"model": f"box/tiiny/{QWEN}"}, headers=COCKPIT)
        )
        assert loaded.status_code == 200, loaded.text
        answer = await within(c.post(CHAT, json=chat(model=f"shared/hai/box/tiiny/{QWEN}",
                                                     stream=False), headers=OWNER))  # fmt: skip
    assert answer.status_code == 200
    assert [r["model_id"] for r in tiiny.running if r["type"] == "main"] == [QWEN]


async def test_a_box_that_is_not_the_owners_cannot_be_loaded(mine):
    async with talk(mine) as c:
        response = await c.post("/v1/remotes/friend/load", json={"model": "box/tiiny/x"},
                                headers=COCKPIT)  # fmt: skip
    assert response.status_code == 404


async def test_an_own_box_shadows_a_remotes_entry_of_the_same_name(mine, remotes_file):
    remotes_file.write_text(json.dumps({"remotes": {"hai": {"url": f"https://{HAI}:18710"}}}))
    listed = await menu(mine)
    assert "shared/hai" not in listed  # no greyed friend's entry beside the own one
    async with talk(mine) as c:
        response = await within(c.post(CHAT, json=chat(model="shared/hai/local", stream=False),
                                       headers=OWNER))  # fmt: skip
    assert response.status_code == 200
    assert mine.state.ledger.egress_entries() == []


# -- a browser page on one of his devices --------------------------------------

APP = "https://appassets.androidplatform.net"
LAPTOP_PAGE = "https://lap.tail1234.ts.net"


@pytest.mark.parametrize(
    "origin",
    [
        APP,
        "http://localhost:8471",
        "http://127.0.0.1:8471",
        LAPTOP_PAGE,
        f"https://{HAI}",
        f"https://{PHONE}:8443",
    ],
)
async def test_a_page_on_his_own_machine_may_read_the_door_as_the_owner(
    their_door, sharing_file, origin
):
    sharing_file.write_text(json.dumps(SHARING))
    async with talk(their_door) as c:
        preflight = await c.options(CHAT, headers={
            "origin": origin, "access-control-request-method": "POST",
            "access-control-request-private-network": "true"})  # fmt: skip
        mine = await within(c.get("/v1/models", headers={**OWNER_LOGIN, "origin": origin}))
        friend = await within(c.get("/v1/models", headers={**LOGIN, "origin": origin}))
    assert preflight.status_code == 204
    assert preflight.headers["access-control-allow-origin"] == origin
    assert preflight.headers["access-control-allow-private-network"] == "true"
    assert mine.status_code == 200 and mine.headers["access-control-allow-origin"] == origin
    # A friend is still served, but no page is let read the answer meant for them.
    assert friend.status_code == 200 and "access-control-allow-origin" not in friend.headers


@pytest.mark.parametrize("origin", [
    "https://example.com", "http://localhost.example.com", f"{APP}.example.com",
    "https://friend.tail1234.ts.net", "https://old.tail1234.ts.net", "https://srv.tail1234.ts.net",
    "http://lap.tail1234.ts.net", f"https://evil.com/{HAI}",
])  # fmt: skip
async def test_a_website_or_a_node_not_his_is_never_let_read_the_door(their_door, origin):
    async with talk(their_door) as c:
        preflight = await c.options(CHAT, headers={
            "origin": origin, "access-control-request-method": "POST"})  # fmt: skip
        mine = await within(c.get("/v1/models", headers={**OWNER_LOGIN, "origin": origin}))
    assert "access-control-allow-origin" not in preflight.headers
    assert mine.status_code == 200 and "access-control-allow-origin" not in mine.headers


async def test_a_background_any_local_waits_at_the_other_boxs_gate(
    mine, net, theirs, tiiny, sharing_file
):
    """The mark crosses the owner door: the box that serves holds it behind its owner's work."""
    tiiny_not_here(net)
    held = theirs.state.boxes.gate("tiiny").owner_start()
    background = {**OWNER, "x-pronis-priority": "background"}
    async with talk(mine) as c:
        later = asyncio.ensure_future(c.post(
            CHAT, json=chat(model="any-local", stream=False), headers=background))  # fmt: skip
        await asyncio.sleep(0.2)
        assert not later.done()
        held()
        assert (await within(later)).status_code == 200


async def test_the_window_of_any_local_is_the_other_boxs_tiiny_model_when_it_answers(
    mine, net, tiiny, tmp_path
):
    # the coding agent sizes its context by this (the root window hook); 32k was the bug.
    tiiny_not_here(net)
    (tmp_path / "box-last.json").write_text(
        json.dumps({"tiiny": {"model": "Ornith-1.0-35B", "window": 131072}}))
    async with talk(mine) as c:
        found = (await within(c.get("/v1/window", params={"model": "any-local"},
                                    headers=OWNER))).json()  # fmt: skip
    assert found == {"model": "any-local", "window": 131072, "source": "own"}


async def test_any_shared_answers_on_the_other_box_while_it_is_free(mine, their_model, tiiny):
    listed = await menu(mine)
    assert listed["shared/any"]["pronis_shared"] == {
        "remote": "hai", "available": True, "any": True, "label": "Ornith-1.0-35B"}
    async with talk(mine) as c:
        response = await within(c.post(CHAT, json=chat(model="shared/any", stream=False),
                                       headers=OWNER))  # fmt: skip
    assert response.status_code == 200
    sent = [json.loads(r.content) for r in tiiny.seen if r.url.path == CHAT]
    assert [s["model"] for s in sent] == ["Ornith-1.0-35B"]  # hai's `local`, on its Tiiny
    assert their_model.chats == [] and mine.state.ledger.egress_entries() == []


async def test_best_sees_the_box_plugged_in_and_the_box_another_computer_holds(mine, theirs):
    """`/v1/route` (pronis D.200) reads the same rows as the model list: a renamed row key once
    left every box out of it and the card answered for everything."""
    for app, box in ((theirs, "box/tiiny"), (mine, "shared/hai/box/tiiny")):
        async with talk(app) as client:
            answer = await within(client.post("/v1/route", headers=OWNER,
                                              json={"kind": "human", "weight": "heavy"}))
        assert answer.json()["model"] == f"{box}/Ornith-1.0-35B", answer.text
