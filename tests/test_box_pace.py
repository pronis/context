"""A box answers one request at a time and rests after each (`gate.Pace`, `BoxLane.slot`).

The Tiiny dropped off USB twice on 2026-11-12, each time after about 15 minutes of two to four
owner requests in flight with no gap between them (hai-context's own exchange log).
"""

from __future__ import annotations

import asyncio
import json
import time

import httpx

import tests.test_box_lane as lane
from context.boxes import read_boxes
from context.gate import Pace
from tests.test_box_lane import BOX_URL, OWNER, QWEN, Tiiny, box_chat
from tests.test_guest_door import CHAT, LOGIN, SHARING, chat, talk, within

box_on, door, llama, owner, tiiny = lane.box_on, lane.door, lane.llama, lane.owner, lane.tiiny

# -- Pace on its own -----------------------------------------------------------


async def test_a_second_take_waits_for_the_first_release_and_its_pause():
    pace = Pace()
    first = await pace.take(pause_s=0.2)
    second = asyncio.ensure_future(pace.take(pause_s=0.2))
    await asyncio.sleep(0.05)
    assert not second.done()
    freed = time.monotonic()
    first()
    release = await within(second)
    assert time.monotonic() - freed >= 0.19
    release()
    release()  # idempotent: the rest is not restarted, nothing is freed twice
    assert pace.snapshot()["busy"] is False


async def test_the_rest_grows_with_the_time_the_box_worked():
    pace = Pace()
    first = await pace.take(pause_s=0.0, rest_ratio=1.0)
    await asyncio.sleep(0.2)  # the box works 0.2 s, so it rests 0.2 s
    first()
    freed = time.monotonic()
    (await within(pace.take()))()
    assert time.monotonic() - freed >= 0.19


async def test_a_waiter_that_leaves_does_not_hold_the_box_from_the_next():
    pace = Pace()
    first = await pace.take()
    gone = asyncio.ensure_future(pace.take())
    after = asyncio.ensure_future(pace.take())
    await asyncio.sleep(0.01)
    gone.cancel()
    first()
    (await within(after))()
    assert pace.snapshot() == {"busy": False, "waiting": 0, "rest_s": 0.0}


async def test_takes_are_served_in_arrival_order():
    pace = Pace()
    held = await pace.take()
    served: list[int] = []

    async def one(n: int) -> None:
        (await pace.take())()
        served.append(n)

    waiting = [asyncio.ensure_future(one(n)) for n in range(4)]
    await asyncio.sleep(0.01)
    held()
    await within(asyncio.gather(*waiting))
    assert served == [0, 1, 2, 3]


# -- boxes.json ------------------------------------------------------------------


def test_the_rest_comes_from_boxes_json_and_a_wrong_value_removes_the_box(boxes_file):
    boxes_file.write_text(json.dumps({"boxes": {"tiiny": {"url": BOX_URL, "pause_s": 5,
                                                          "rest_ratio": 1.0}}}))  # fmt: skip
    box = read_boxes()["tiiny"]
    assert (box.pause_s, box.rest_ratio) == (5.0, 1.0)
    for wrong in ({"pause_s": -1}, {"pause_s": "5"}, {"rest_ratio": True}, {"rest_ratio": 11}):
        boxes_file.write_text(json.dumps({"boxes": {"tiiny": {"url": BOX_URL, **wrong}}}))
        assert read_boxes() == {}, wrong
    boxes_file.write_text(json.dumps({"boxes": {"tiiny": {"url": BOX_URL}}}))
    assert (read_boxes()["tiiny"].pause_s, read_boxes()["tiiny"].rest_ratio) == (0.0, 0.0)


# -- the box lane ----------------------------------------------------------------


class CountingTiiny(Tiiny):
    """The fake Tiiny, counting the chats it works on at once and when each one arrives."""

    def __init__(self) -> None:
        super().__init__()
        self.now = 0
        self.most = 0
        self.arrived: list[float] = []
        self.ended: list[float] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.path != CHAT:
            return await super().handle_async_request(request)
        self.arrived.append(time.monotonic())
        self.now += 1
        self.most = max(self.most, self.now)
        response = await super().handle_async_request(request)
        inner = response.stream

        async def counted():
            try:
                async for chunk in inner:
                    yield chunk
            finally:
                self.now -= 1
                self.ended.append(time.monotonic())

        return httpx.Response(response.status_code, headers=response.headers, content=counted())


async def test_two_owner_chats_reach_the_box_one_after_the_other(config, llama, box_on):
    """The defect behind both drops: requests reached the box together."""
    from dataclasses import replace

    from context.app import create_app
    from context.auth import GATEWAY, SURFACE
    from tests.conftest import TOKEN
    from tests.test_box_lane import SURFACE_TOKEN, Net

    box = CountingTiiny()
    box.run(QWEN)
    app = create_app(replace(config, tokens={GATEWAY: TOKEN, SURFACE: SURFACE_TOKEN}),
                     httpx.AsyncClient(transport=Net(llama, box)))  # fmt: skip
    async with talk(app) as c:
        first = asyncio.ensure_future(c.post(CHAT, json=box_chat("slow"), headers=OWNER))
        await asyncio.sleep(0.05)
        second = asyncio.ensure_future(c.post(CHAT, json=box_chat("slow"), headers=OWNER))
        await asyncio.sleep(0.1)
        assert len(box.arrived) == 1  # the second waits here, not on the box
        box.go.set()
        assert (await within(first)).status_code == 200
        assert (await within(second)).status_code == 200
    assert box.most == 1 and len(box.arrived) == 2


async def test_the_next_request_waits_out_the_rest_the_box_names(config, llama, box_on):
    from dataclasses import replace

    from context.app import create_app
    from context.auth import GATEWAY, SURFACE
    from tests.conftest import TOKEN
    from tests.test_box_lane import SURFACE_TOKEN, Net

    box_on(pause_s=0.3, person_run_s=0)  # a run of no length: every owner call rests
    box = CountingTiiny()
    box.run(QWEN)
    box.go.set()
    app = create_app(replace(config, tokens={GATEWAY: TOKEN, SURFACE: SURFACE_TOKEN}),
                     httpx.AsyncClient(transport=Net(llama, box)))  # fmt: skip
    async with talk(app) as c:
        for _ in range(2):
            assert (await within(c.post(CHAT, json=box_chat(), headers=OWNER))).status_code == 200
    assert box.arrived[1] - box.ended[0] >= 0.29


async def test_a_guest_on_the_box_waits_for_the_owners_request_on_the_box(
    owner, door, tiiny, box_on, sharing_file
):
    """A guest admitted by the gate still waits for the box's slot: the owner's background
    request (no owner mark) and the guest's reached the box together before."""
    sharing_file.write_text(json.dumps({**SHARING, "boxes": ["tiiny"]}))
    tiiny.run(QWEN)
    background = {**OWNER, "x-pronis-priority": "background"}
    async with talk(owner) as o, talk(door) as g:
        first = asyncio.ensure_future(o.post(CHAT, json=box_chat("slow"), headers=background))
        await asyncio.sleep(0.05)
        guest = asyncio.ensure_future(g.post(CHAT, json=chat(model="Qwen3-8B"), headers=LOGIN))
        await asyncio.sleep(0.1)
        chats = [r for r in tiiny.seen if r.url.path == CHAT]
        assert len(chats) == 1
        tiiny.go.set()
        assert (await within(first)).status_code == 200
        assert (await within(guest)).status_code == 200
    pace = owner.state.boxes.gate("tiiny").pace.snapshot()
    assert pace["busy"] is False and pace["waiting"] == 0


async def test_a_front_take_is_served_before_those_already_waiting():
    pace = Pace()
    held = await pace.take()
    served: list[str] = []

    async def one(name: str, front: bool = False) -> None:
        (await pace.take(front=front))()
        served.append(name)

    owner = asyncio.ensure_future(one("owner"))
    await asyncio.sleep(0.01)
    guest = asyncio.ensure_future(one("guest", front=True))
    await asyncio.sleep(0.01)
    held()
    await within(asyncio.gather(owner, guest))
    assert served == ["guest", "owner"]


async def test_a_guest_given_its_turn_goes_before_the_owner_request_that_gave_it(
    owner, door, tiiny, box_on, sharing_file
):
    """`turns` lets a guest in after `guest_turn_after` owner requests, but the box's own line
    (`Pace`) served arrivals in order, so the owner request that opened the turn reached the
    box first. Seen 2026-11-13: a friend waited about 3 min behind a bench on the Tiiny."""
    sharing_file.write_text(json.dumps({**SHARING, "boxes": ["tiiny"], "priority": "turns",
                                        "guest_turn_after": 1}))  # fmt: skip
    tiiny.run(QWEN)
    async with talk(owner) as o, talk(door) as g:
        first = asyncio.ensure_future(o.post(CHAT, json=box_chat("slow"), headers=OWNER))
        await asyncio.sleep(0.05)
        guest = asyncio.ensure_future(g.post(CHAT, json=chat(model="Qwen3-8B"), headers=LOGIN))
        await asyncio.sleep(0.05)
        second = asyncio.ensure_future(o.post(CHAT, json=box_chat("second"), headers=OWNER))
        await asyncio.sleep(0.1)
        tiiny.go.set()
        for request in (first, guest, second):
            assert (await within(request)).status_code == 200
    chats = [json.loads(r.content)["messages"][-1]["content"] for r in tiiny.seen
             if r.url.path == CHAT]  # fmt: skip
    assert chats == ["slow", "hello", "second"]


# -- The rest outlives a restart ------------------------------------------------


async def test_a_rest_a_previous_run_started_still_holds():
    """2026-11-26: git_sync restarted hai-context minutes after a 70-minute bench call, when the
    rest that keeps the box cool is longest, and the restart forgot it."""
    pace = Pace(rest_until=time.time() + 0.3)
    began = time.monotonic()
    (await within(pace.take()))()
    assert time.monotonic() - began >= 0.28


async def test_each_rest_is_handed_on_as_its_end_in_epoch_seconds():
    told: list[float] = []
    pace = Pace(on_rest=told.append)
    (await pace.take(pause_s=60))()
    assert len(told) == 1 and abs(told[0] - (time.time() + 60)) < 1


async def test_a_box_lane_rest_is_read_back_by_the_next_lane(owner, tiiny, box_on):
    from context.boxes import BoxLane, read_rest

    box_on(pause_s=60)
    tiiny.run(QWEN)
    async with talk(owner) as c:
        assert (await within(c.post(CHAT, json=box_chat("hi", stream=False),
                                    headers=OWNER))).status_code == 200  # fmt: skip
    saved = read_rest()["tiiny"]
    assert abs(saved - (time.time() + 60)) < 2
    fresh = BoxLane.__new__(BoxLane)  # only its gates: what a restarted lane sees first
    fresh._gates = {}
    assert fresh.gate("tiiny").pace.snapshot()["rest_s"] > 55


# -- A person waits only part of the rest -----------------------------------------


async def _worked(pace: Pace, seconds: float) -> None:
    release = await pace.take(pause_s=0.0, rest_ratio=1.0)
    await asyncio.sleep(seconds)
    release()


async def test_a_person_waits_part_of_the_rest_and_the_rest_comes_after_them():
    """2026-11-26: the owner's request waited out the full 26.5-minute rest of the bench call
    it had cut. He chose a shorter, proportional wait, with the remainder after his request."""
    pace = Pace()
    await _worked(pace, 0.4)  # owes 0.4 s
    began = time.monotonic()
    (await within(pace.take(rest_ratio=1.0, person=(0.25, 10.0))))()  # waits 0.1, skips 0.3
    waited = time.monotonic() - began
    assert 0.08 <= waited < 0.25, waited
    began = time.monotonic()
    (await within(pace.take()))()  # a background request owes what the person skipped
    assert time.monotonic() - began >= 0.27


async def test_a_persons_wait_is_capped():
    pace = Pace()
    await _worked(pace, 0.5)
    began = time.monotonic()
    (await within(pace.take(person=(1.0, 0.1))))()
    assert time.monotonic() - began < 0.3


async def test_the_next_person_does_not_wait_for_rest_an_earlier_one_already_skipped():
    """2026-12-11: after a 455 s lane call, every voice clip and chat turn waited its share of
    that same rest again, so a two-call chat answer took 428 s."""
    pace = Pace()
    await _worked(pace, 0.5)
    (await within(pace.take(rest_ratio=1.0, person=(0.2, 10.0))))()  # waits 0.1, skips 0.4
    began = time.monotonic()
    for _ in range(4):
        (await within(pace.take(rest_ratio=1.0, person=(0.2, 10.0))))()
    assert time.monotonic() - began < 0.1  # their own rest is next to nothing
    (await within(pace.take()))()  # the skipped rest is still owed before background work
    assert time.monotonic() - began >= 0.35


async def test_a_persons_calls_in_a_row_wait_no_pause_and_the_rest_comes_after_them():
    """The owner, 2026-12-12: an @axela turn of 16 model calls waited the Tiiny's 5 s pause
    between every one; the rest belongs after his requests, not between them."""
    pace = Pace()
    await _worked(pace, 0.3)
    # the first waits its share
    (await within(pace.take(pause_s=0.2, rest_ratio=1.0, person=(0.2, 10.0))))()
    began = time.monotonic()
    for _ in range(4):
        (await within(pace.take(pause_s=0.2, rest_ratio=1.0, person=(0.2, 10.0))))()
    assert time.monotonic() - began < 0.1  # no pause between one person's calls
    began = time.monotonic()
    (await within(pace.take()))()  # background work still waits out the rest owed
    assert time.monotonic() - began >= 0.19


async def test_a_persons_run_past_its_length_rests_once_and_runs_again():
    """No gap for 15 minutes dropped the Tiiny off USB (2026-11-12): a run rests once past `run`."""
    pace = Pace()
    gaps = []
    for _ in range(4):
        asked = time.monotonic()
        release = await within(pace.take(pause_s=0.15, rest_ratio=0.0, person=(0.0, 10.0, 0.25)))
        gaps.append(time.monotonic() - asked)
        await asyncio.sleep(0.1)
        release()
    # the first waits nothing (fresh box), the second and third run on, the fourth comes after
    # 0.3 s of work and so waits the pause
    assert gaps[1] < 0.05 and gaps[2] < 0.05 and gaps[3] >= 0.14, gaps


async def test_a_persons_calls_through_the_door_run_back_to_back(config, llama, box_on):
    from dataclasses import replace

    from context.app import create_app
    from context.auth import GATEWAY, SURFACE
    from tests.conftest import TOKEN
    from tests.test_box_lane import SURFACE_TOKEN, Net

    box_on(pause_s=0.3)
    box = CountingTiiny()
    box.run(QWEN)
    box.go.set()
    app = create_app(replace(config, tokens={GATEWAY: TOKEN, SURFACE: SURFACE_TOKEN}),
                     httpx.AsyncClient(transport=Net(llama, box)))  # fmt: skip
    async with talk(app) as c:
        for _ in range(3):
            assert (await within(c.post(CHAT, json=box_chat(), headers=OWNER))).status_code == 200
    assert box.arrived[2] - box.ended[1] < 0.2  # the run's second and third call skip the pause


async def test_rest_people_skip_is_owed_up_to_the_longest_single_rest():
    """2026-12-12: lane calls counted as the owner each skipped the last one's rest, and the
    rest owed before background work grew past four hours; the box then took no call at all."""
    pace = Pace()
    for _ in range(4):
        release = await within(pace.take(rest_ratio=1.0, person=(0.0, 0.0)))
        await asyncio.sleep(0.2)  # each works 0.2 s and skips all the rest before it
        release()
    began = time.monotonic()
    (await within(pace.take()))()
    waited = time.monotonic() - began
    assert 0.3 <= waited < 0.5, waited  # its own 0.2 s and one 0.2 s rest owed, not 0.8 s


async def test_no_rest_runs_past_its_most_and_a_saved_one_is_cut_to_it():
    """The owner, 2026-12-12: the box needs no rest over 5 minutes (`rest_max_s`)."""
    pace = Pace(rest_until=time.time() + 60)  # a rest a run before this one saved
    began = time.monotonic()
    release = await within(pace.take(rest_ratio=10.0, rest_max=0.2))
    assert time.monotonic() - began < 0.3
    await asyncio.sleep(0.1)  # earns 1 s of rest at ratio 10
    release()
    assert pace.snapshot()["rest_s"] <= 0.2


async def test_a_person_goes_ahead_of_a_background_request_still_resting():
    pace = Pace()
    await _worked(pace, 0.4)
    served: list[str] = []

    async def one(name: str, person: tuple[float, float] | None) -> None:
        (await pace.take(person=person))()
        served.append(name)

    background = asyncio.ensure_future(one("background", None))
    await asyncio.sleep(0.01)
    owner = asyncio.ensure_future(one("owner", (0.1, 10.0)))
    await within(asyncio.gather(background, owner))
    assert served == ["owner", "background"]


def test_the_person_rest_settings_default_to_the_whole_rest_and_are_checked(boxes_file):
    from context.boxes import read_boxes

    def write(**extra) -> None:
        boxes_file.write_text(json.dumps({"boxes": {"tiiny": {"url": BOX_URL, **extra}}}))

    write()
    box = read_boxes()["tiiny"]
    settings = (box.person_rest_ratio, box.person_rest_max_s, box.rest_max_s)
    assert settings == (1.0, float("inf"), 300.0)
    write(person_rest_ratio=0.2, person_rest_max_s=120, rest_max_s=300)
    box = read_boxes()["tiiny"]
    assert (box.person_rest_ratio, box.person_rest_max_s, box.rest_max_s) == (0.2, 120.0, 300.0)
    for wrong in ({"person_rest_ratio": 1.5}, {"person_rest_max_s": -1}, {"rest_max_s": -1},
                  {"person_rest_ratio": "0.2"}, {"person_rest_max_s": True}):
        write(**wrong)
        assert "tiiny" not in read_boxes(), wrong
