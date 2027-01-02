"""The owner's request swaps whatever model a box runs for his (`sharing.json` `owner_swap`): on
2026-11-27 a bench held the Tiiny on one model and three `@axela` turns asking for another
were answered 404 "is not loaded"."""

# ruff: noqa: F811 (the fixtures come from test_box_lane and are named in the signatures)
from __future__ import annotations

import json
import time

import pytest

from context import boxes
from tests.test_box_lane import (  # noqa: F401
    CHAT,
    LLAMA_KEY,
    OWNER,
    QWEN,
    Net,
    Tiiny,
    box_chat,
    box_on,
    llama,
    owner,
    quick,
    tiiny,
)
from tests.test_guest_door import talk, within

BENCH_MODEL = "Ornith-1.0-35B"
BACKGROUND = {**OWNER, "x-pronis-priority": "background"}


@pytest.fixture
def swap_on(sharing_file):
    sharing_file.write_text(json.dumps({"owner_swap": True, "swap_restore_s": 60}))
    return sharing_file


def chat_models(tiiny) -> list[str]:
    return sorted(r["model_id"] for r in tiiny.running if r["model_id"] != "Qwen-Image")


async def test_the_owner_request_swaps_out_a_model_a_job_holds_and_it_comes_back_when_quiet(
    owner, tiiny, box_on, quick, swap_on
):
    lane = owner.state.boxes
    lane.gate("tiiny").declare_busy(time.time() + 600, "bench", [BENCH_MODEL])
    async with talk(owner) as c:
        first = await within(c.post(CHAT, json=box_chat(stream=False), headers=OWNER))
        assert first.status_code == 200, first.text
        assert chat_models(tiiny) == [QWEN]
        saved = json.loads(boxes.swap_path().read_text())["tiiny"]
        assert saved["by"] == "owner" and saved["restore_s"] == 60
        assert BENCH_MODEL in [r["id"] for r in saved["before"]]
        # His next turn on the same model is not first undone by putting the job's back.
        launches = [r for r in tiiny.seen if r.url.path.endswith(("/stop", "/launch"))]
        again = await within(c.post(CHAT, json=box_chat(stream=False), headers=OWNER))
    assert again.status_code == 200, again.text
    assert [r for r in tiiny.seen if r.url.path.endswith(("/stop", "/launch"))] == launches
    assert chat_models(tiiny) == [QWEN]
    assert "tiiny" in json.loads(boxes.swap_path().read_text())

    lane._guest_at["tiiny"] -= 61  # quiet past restore_s

    async def no_wait(_s: float) -> None:
        return None

    await within(lane._restore_when_quiet(sleep=no_wait))
    assert chat_models(tiiny) == [BENCH_MODEL]
    assert json.loads(boxes.swap_path().read_text()) == {}


async def test_the_owner_request_swaps_a_box_no_job_declared(owner, tiiny, box_on, quick, swap_on):
    """2026-11-28: a bench outran its declared end by two minutes and an `@axela` turn got 404
    "not loaded" while the bench still held the box. His request wins whether or not a job
    declared the box busy; what ran before comes back once he is quiet."""
    async with talk(owner) as c:
        response = await within(c.post(CHAT, json=box_chat(stream=False), headers=OWNER))
    assert response.status_code == 200, response.text
    assert chat_models(tiiny) == [QWEN]
    saved = json.loads(boxes.swap_path().read_text())["tiiny"]
    assert saved["by"] == "owner" and BENCH_MODEL in [r["id"] for r in saved["before"]]


async def test_a_background_request_never_swaps(owner, tiiny, box_on, quick, swap_on):
    owner.state.boxes.gate("tiiny").declare_busy(time.time() + 600, "bench")
    async with talk(owner) as c:
        response = await within(c.post(CHAT, json=box_chat(stream=False), headers=BACKGROUND))
    assert response.status_code == 404
    assert [r for r in tiiny.seen if r.url.path.endswith(("/stop", "/launch"))] == []


async def test_owner_swap_is_on_unless_the_file_says_false(owner, tiiny, box_on, quick,
                                                           sharing_file):  # fmt: skip
    sharing_file.write_text(json.dumps({"owner_swap": False}))
    async with talk(owner) as c:
        response = await within(c.post(CHAT, json=box_chat(stream=False), headers=OWNER))
    assert response.status_code == 404
    sharing_file.write_text(json.dumps({"owner_first": True}))
    async with talk(owner) as c:
        response = await within(c.post(CHAT, json=box_chat(stream=False), headers=OWNER))
    assert response.status_code == 200, response.text


async def test_any_local_keeps_the_owners_own_swap(owner, tiiny, box_on, quick, swap_on):
    lane = owner.state.boxes
    lane.gate("tiiny").declare_busy(time.time() + 600, "bench")
    async with talk(owner) as c:
        assert (await within(c.post(CHAT, json=box_chat(stream=False),
                                    headers=OWNER))).status_code == 200  # fmt: skip
    await within(lane.restore_all())
    assert chat_models(tiiny) == [QWEN]


async def test_a_background_any_local_follows_a_swap_made_while_it_waited(
    owner, tiiny, box_on, quick, swap_on
):
    """2027-01-02: week-review's `any-local` was pointed at the model the owner had swapped in,
    the quiet restore put his own back while it waited its turn, and it was answered 404."""
    lane = owner.state.boxes
    turn = lane.slot

    async def swapped_meanwhile(box, **kw):
        free = await turn(box, **kw)
        for row in tiiny.running:
            if row["model_id"] == BENCH_MODEL:
                row["model_id"] = QWEN
        return free

    lane.slot = swapped_meanwhile
    async with talk(owner) as c:
        body = {**box_chat(stream=False), "model": "any-local"}
        response = await within(c.post(CHAT, json=body, headers=BACKGROUND))
    assert response.status_code == 200, response.text
    asked = [json.loads(r.content)["model"] for r in tiiny.seen if r.url.path == CHAT]
    assert asked == [BENCH_MODEL, QWEN]
    assert [r for r in tiiny.seen if r.url.path.endswith(("/stop", "/launch"))] == []
