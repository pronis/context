"""Two of the owner's boxes serve one model: `any-local` goes to the less busy one, and each door
says how busy it is on its `/v1/models` rows."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from context.own import OwnLane, Tailnet
from tests.test_own_boxes import (  # noqa: F401  (fixtures the door test needs)
    OWNER_LOGIN,
    QWEN,
    talk,
    their_door,
    their_model,
    theirs,
    tiiny,
    within,
)

NODES = ("aaa", "bbb")
MODEL = "box/tiiny/Ornith-1.0-35B"


@pytest.fixture(autouse=True)
def two_nodes(tailnet_status) -> None:
    tailnet_status.update({
        "Self": {"DNSName": "lap.tail1234.ts.net.", "UserID": 1},
        "User": {"1": {"LoginName": "Owner@github"}},
        "Peer": {n: {"DNSName": f"{n}.tail1234.ts.net.", "UserID": 1, "Online": True}
                 for n in NODES},
    })  # fmt: skip


class Doors(httpx.AsyncBaseTransport):
    """One door per node: its model row and the load it reports (None: no `pronis_load`, a number:
    running+queued, an exception: the read fails). `listed` stays what the 30 s listing saw."""

    def __init__(self, loads: dict[str, object]) -> None:
        self.loads = loads
        self.asked: list[str] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        node = request.url.host.split(".")[0]
        self.asked.append(node)
        load = self.loads[node]
        if isinstance(load, Exception):
            raise load
        row = {"id": MODEL, "object": "model",
               "pronis_box": {"box": "tiiny", "available": True, "loaded": True}}  # fmt: skip
        if load is not None:
            row["pronis_load"] = {"running": min(load, 1), "queued": max(load - 1, 0)}
        return httpx.Response(200, json={"data": [row]})


def lane(loads, load_s: float = 1.0) -> tuple[OwnLane, Doors]:
    doors = Doors(loads)
    own = OwnLane(httpx.AsyncClient(transport=doors), None, Tailnet(), 18710, load_s=load_s)
    return own, doors


async def test_the_idle_node_is_picked_over_a_busy_one_listed_first():
    own, doors = lane({"aaa": 3, "bbb": 0})
    assert len(await own.nodes()) == 2
    assert await own.running() == ("bbb", MODEL)


async def test_a_tie_keeps_the_listing_order():
    own, _ = lane({"aaa": 1, "bbb": 1})
    assert await own.running() == ("aaa", MODEL)


async def test_a_node_that_does_not_answer_the_load_read_keeps_the_order():
    # The listing answers once for both; the fresh load read of the first then fails.
    own, doors = lane({"aaa": 0, "bbb": 0})
    assert await own.running() == ("aaa", MODEL)
    doors.loads["aaa"] = httpx.ConnectError("down")
    doors.loads["bbb"] = 0
    assert await own.running() == ("aaa", MODEL)  # not dropped, not skipped for its silence
    doors.loads["aaa"] = 5
    doors.loads["bbb"] = httpx.ConnectError("down")
    assert await own.running() == ("aaa", MODEL)  # order kept although aaa is the busier


async def test_a_slow_load_read_times_out_into_the_order():
    own, doors = lane({"aaa": 0, "bbb": 0}, load_s=0.05)
    await own.running()
    slow = doors.handle_async_request

    async def late(request):
        await asyncio.sleep(1) if request.url.host.startswith("aaa") else None
        return await slow(request)

    doors.handle_async_request = late
    doors.loads["bbb"] = 0
    doors.loads["aaa"] = 9
    assert await own.running() == ("aaa", MODEL)


async def test_a_door_without_pronis_load_keeps_the_order():
    own, _ = lane({"aaa": None, "bbb": 0})
    assert await own.running() == ("aaa", MODEL)


async def test_one_candidate_is_not_asked_for_its_load():
    own, doors = lane({"aaa": 0, "bbb": 0})
    own._tailnet._cached = None
    await own.running()
    doors.asked.clear()
    doors.loads = {"aaa": 0}
    own._running = [("aaa", MODEL)]
    assert await own.running() == ("aaa", MODEL)
    assert doors.asked == []


async def test_load_is_read_fresh_while_the_listing_stays_cached():
    own, doors = lane({"aaa": 0, "bbb": 2})
    assert await own.running() == ("aaa", MODEL)
    doors.loads = {"aaa": 4, "bbb": 0}
    assert await own.running() == ("bbb", MODEL)


async def test_the_door_rows_carry_the_gates_load(theirs, their_door):  # noqa: F811
    gate = theirs.state.boxes.gate("tiiny")
    tickets = [gate.enqueue_guest(who) for who in ("ana@x", "ben@x", "cat@x")]
    await asyncio.wait_for(gate.admitted(tickets[0]), 2)
    async with talk(their_door) as c:
        response = await within(c.get("/v1/models", headers=OWNER_LOGIN))
    assert response.status_code == 200, response.text
    rows = {m["id"]: m for m in response.json()["data"]}
    assert rows and QWEN in "".join(rows)
    assert rows[MODEL]["pronis_load"] == {"running": 1, "queued": 2}
    assert rows["local"]["pronis_load"] == {"running": 0, "queued": 0}
    assert "ana@x" not in json.dumps(response.json())
