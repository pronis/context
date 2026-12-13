"""A friend's `pronis_load` is carried onto the `shared/...` rows, validated, or left out."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from context.app import create_app
from context.remotes import valid_load
from tests.test_shared_lane import OWNER, PEER, REMOTES, Llama, Net, Peer, talk, within

SOON = (datetime.now(UTC) + timedelta(hours=2)).isoformat(timespec="seconds")
PAST = (datetime.now(UTC) - timedelta(hours=2)).isoformat(timespec="seconds")


async def listed(config, remotes_file, row: dict) -> dict:
    remotes_file.write_text(json.dumps(REMOTES))
    net = Net(Llama())
    net.peers[PEER] = Peer(body={"object": "list", "data": [{"id": "model-a", **row}]})
    app = create_app(config, httpx.AsyncClient(transport=net))
    async with talk(app) as client:
        answer = await within(client.get("/v1/models?shared=only", headers=OWNER))
    (entry,) = [m for m in answer.json()["data"] if m["id"] != "shared/any"]  # the menu's pick
    assert entry["id"] == "shared/friend/model-a"
    return entry


async def test_a_valid_load_rides_beside_pronis_shared(config, remotes_file):
    load = {"loaded": True, "waiting": 2, "busy_until": SOON}
    entry = await listed(config, remotes_file, {"pronis_load": load})
    assert entry["pronis_load"] == load
    assert entry["pronis_shared"] == {"remote": "friend", "available": True}


async def test_a_load_in_the_new_spelling_is_read_as_the_old(config, remotes_file):
    load = {"loaded": True, "waiting": 2, "busy_until": SOON}
    entry = await listed(config, remotes_file, {"pronis_load": load})
    assert entry["pronis_load"] == load


async def test_a_door_that_sends_none_gives_none_not_zeros(config, remotes_file):
    assert "pronis_load" not in await listed(config, remotes_file, {})


@pytest.mark.parametrize("bad", [
    "busy", [], {"loaded": "yes", "waiting": 1}, {"loaded": True, "waiting": -1},
    {"loaded": True, "waiting": True}, {"loaded": True, "waiting": 1.5}, {"loaded": True},
    {"waiting": 1},
])
async def test_a_malformed_load_is_dropped_whole(config, remotes_file, bad):
    assert "pronis_load" not in await listed(config, remotes_file, {"pronis_load": bad})


@pytest.mark.parametrize("until", [PAST, "tomorrow", 5, "2999-01-01T00:00:00"])
async def test_a_bad_or_past_end_is_dropped_alone(config, remotes_file, until):
    entry = await listed(config, remotes_file,
                         {"pronis_load": {"loaded": False, "waiting": 0, "busy_until": until}})
    assert entry["pronis_load"] == {"loaded": False, "waiting": 0}


def test_valid_load_ignores_what_it_does_not_know():
    assert valid_load({"loaded": True, "waiting": 0, "login": "friend@github"}) == {
        "loaded": True, "waiting": 0}
