"""A friend who picks another model than the one a bench runs waits for the gap between two of
the bench's cells, never gets an error, and the bench gets its model back before its next cell
starts (owner, 2026-11-30: a friend's turn answered 503 `owner_busy` while run U held the Tiiny,
because every bench call counted as the owner using the box)."""

# ruff: noqa: F811 (the fixtures come from test_box_lane and are named in the signatures)
from __future__ import annotations

import asyncio
import json
import time

from tests.test_box_lane import (  # noqa: F401
    CHAT,
    COCKPIT,
    OWNER,
    QWEN,
    box_chat,
    box_on,
    door,
    llama,
    owner,
    owner_away,
    picker,
    quick,
    tiiny,
)
from tests.test_guest_door import LOGIN, chat, talk, within

BACKGROUND = {**OWNER, "x-pronis-priority": "background"}
BENCH_MODEL = "Ornith-1.0-35B"


def swaps(tiiny) -> list[str]:
    return [r.url.path for r in tiiny.seen if r.url.path.endswith(("/stop", "/launch"))]


def chat_models(tiiny) -> list[str]:
    return sorted(r["model_id"] for r in tiiny.running if r["model_id"] != "Qwen-Image")


async def hold(client, until: float | None):
    return await within(client.post("/v1/guests/hold", json={"box": "tiiny", "until": until},
                                    headers=COCKPIT))  # fmt: skip


async def test_a_bench_call_is_not_the_owner_using_the_box(owner, door, picker, tiiny, quick):
    owner_away(owner)
    async with talk(owner) as c:
        mine = await within(c.post(CHAT, json=box_chat(model=BENCH_MODEL, stream=False),
                                   headers=BACKGROUND))  # fmt: skip
    assert mine.status_code == 200, mine.text
    async with talk(door) as g:
        response = await within(g.post(CHAT, json=chat(model="Qwen3-8B", stream=False),
                                       headers=LOGIN))  # fmt: skip
    assert response.status_code == 200, response.text
    assert chat_models(tiiny) == [QWEN]


async def test_a_picker_waits_for_the_gap_between_cells_then_gets_its_model(
    owner, door, picker, tiiny, quick
):
    owner_away(owner)
    async with talk(owner) as c, talk(door) as g:
        held = await hold(c, time.time() + 600)
        assert held.status_code == 200, held.text
        asked = asyncio.create_task(
            g.post(CHAT, json=chat(model="Qwen3-8B", stream=False), headers=LOGIN))
        await asyncio.sleep(0.2)
        assert not asked.done() and swaps(tiiny) == []  # waits; no error, no swap mid-cell
        seen = (await within(c.get("/v1/guests/queue", headers=COCKPIT))).json()["boxes"]["tiiny"]
        assert seen["gap_waiting"] == 1 and seen["held_until"] > time.time()
        assert (await hold(c, None)).status_code == 200  # the cell ends
        response = await within(asked)
    assert response.status_code == 200, response.text
    assert chat_models(tiiny) == [QWEN]


async def test_the_next_cell_waits_for_the_picker_and_starts_on_its_own_model(
    owner, door, picker, tiiny, quick
):
    owner_away(owner)
    async with talk(owner) as c, talk(door) as g:
        response = await within(g.post(CHAT, json=chat(model="Qwen3-8B", stream=False),
                                       headers=LOGIN))  # fmt: skip
        assert response.status_code == 200 and chat_models(tiiny) == [QWEN]
        held = await hold(c, time.time() + 600)  # the next cell starts
    assert held.status_code == 200, held.text
    assert chat_models(tiiny) == [BENCH_MODEL]  # put back before the cell's first call


async def test_a_held_box_still_answers_a_friend_on_its_loaded_model(owner, door, picker, tiiny):
    async with talk(owner) as c, talk(door) as g:
        await hold(c, time.time() + 600)
        response = await within(g.post(CHAT, json=chat(model=BENCH_MODEL, stream=False),
                                       headers=LOGIN))  # fmt: skip
    assert response.status_code == 200, response.text
    assert swaps(tiiny) == []


async def test_a_hold_expires_by_itself(owner, door, picker, tiiny, quick):
    owner_away(owner)
    async with talk(owner) as c, talk(door) as g:
        await hold(c, time.time() + 0.3)  # a bench killed mid-cell never clears its hold
        response = await within(g.post(CHAT, json=chat(model="Qwen3-8B", stream=False),
                                       headers=LOGIN))  # fmt: skip
    assert response.status_code == 200, response.text
    assert chat_models(tiiny) == [QWEN]


async def test_only_the_cockpit_holds_a_box(owner):
    async with talk(owner) as c:
        response = await within(c.post("/v1/guests/hold", json={"box": "tiiny", "until": None},
                                       headers=OWNER))  # fmt: skip
        assert response.status_code == 403
        bad = await within(c.post("/v1/guests/hold", json={"box": "nope", "until": None},
                                  headers=COCKPIT))  # fmt: skip
    assert bad.status_code == 400
    assert json.loads(bad.text)["error"]["code"] == "invalid_request"


async def test_a_streaming_picker_hears_it_is_queued_then_gets_its_answer(
    owner, door, picker, tiiny, quick
):
    owner_away(owner)
    async with talk(owner) as c, talk(door) as g:
        await hold(c, time.time() + 600)

        async def read() -> bytes:
            async with g.stream("POST", CHAT, json=chat(model="Qwen3-8B", stream=True),
                                headers=LOGIN) as r:  # fmt: skip
                assert r.status_code == 200
                return b"".join([chunk async for chunk in r.aiter_bytes()])

        asked = asyncio.create_task(read())
        await asyncio.sleep(0.2)
        assert not asked.done() and swaps(tiiny) == []
        await hold(c, None)
        body = await within(asked)
    assert b": queued" in body and b"queue_timeout" not in body and b"[DONE]" in body
    assert chat_models(tiiny) == [QWEN]
