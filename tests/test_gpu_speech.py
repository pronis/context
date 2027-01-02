"""Transcription on this card: the pronis-whisper worker, the room check, the card lease and the
fallback to a lent box (`gpu_speech.py`, `Gate.lease`, `BoxLane.transcribe`)."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace

import httpx
import pytest

from context import guests
from context.app import create_app
from context.auth import GATEWAY, SURFACE
from context.gate import Gate
from context.gpu_speech import WHISPER_UNITS
from context.guests import (
    GuestUsage,
    create_guest_app,
    gpu_users,
    read_sharing,
    whisper_on_card,
)
from tests.conftest import TOKEN
from tests.test_box_lane import BOX_IP, OWNER
from tests.test_box_speech import ASR, TRANSCRIBE, WAV, SpeakingTiiny, box_on, lane  # noqa: F401
from tests.test_guest_door import CHAT, LOGIN, SHARING, ModelServer, chat, settle, talk, within

CLIP = {"file": ("clip.wav", WAV, "audio/wav")}


class Whisper(httpx.AsyncBaseTransport):
    """The pronis-whisper worker: the OpenAI form in, `{"text": ...}` out."""

    def __init__(self) -> None:
        self.mode = "ok"  # or "refused", "500", "timeout", "400"
        self.seen: list[httpx.Request] = []
        self.hold: asyncio.Event | None = None  # the clip is being heard until it is set
        self.started = asyncio.Event()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        request.read()
        self.seen.append(request)
        self.started.set()
        if self.mode == "refused":
            raise httpx.ConnectError("refused")
        if self.mode == "timeout":
            raise httpx.ReadTimeout("slow")
        if self.mode == "500":
            return httpx.Response(500, json={"error": {"message": "CUDA out of memory"}})
        if self.mode == "400":
            return httpx.Response(400, json={"error": {"message": "bad audio"}})
        if self.hold is not None:
            await self.hold.wait()
        return httpx.Response(200, json={"text": "Salut depuis le GPU."})


class Net(httpx.AsyncBaseTransport):
    def __init__(self, local, box, whisper) -> None:
        self.local, self.box, self.whisper = local, box, whisper

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.port == 18714:
            return await self.whisper.handle_async_request(request)
        if request.url.host == BOX_IP:
            return await self.box.handle_async_request(request)
        return await self.local.handle_async_request(request)


class Card:
    """What the door sees of the card: asleep or awake with so much free, and what it did."""

    def __init__(self) -> None:
        self.asleep = True
        self.free: int | None = 6000
        self.unloads = 0
        self.stopped: list[tuple[str, ...]] = []
        self.whisper = False  # the worker holds its model there


@pytest.fixture
def whisper() -> Whisper:
    return Whisper()


@pytest.fixture
def tiiny() -> SpeakingTiiny:
    return SpeakingTiiny()


@pytest.fixture
def card(monkeypatch) -> Card:
    card = Card()

    async def asleep(_backend: str) -> bool:
        return card.asleep

    async def free() -> int | None:
        return card.free

    async def unload(units=guests.MODEL_UNITS) -> None:
        if units == guests.MODEL_UNITS:
            card.unloads += 1
        else:
            card.stopped.append(units)

    monkeypatch.setattr("context.guests._asleep", asleep)
    monkeypatch.setattr("context.own._asleep", asleep)
    monkeypatch.setattr("context.gpu_speech.free_mib", free)
    monkeypatch.setattr("context.guests.unload_model", unload)
    monkeypatch.setattr("context.guests.whisper_on_card", lambda: card.whisper)
    return card


@pytest.fixture
def make(config, backend_key_file, whisper, tiiny):
    def build(**changes):
        backend_key_file.parent.mkdir(parents=True, exist_ok=True)
        backend_key_file.write_text("k")
        # Kept 0 unless a test asks: most tests watch the worker leave right after its clip.
        both = replace(config, tokens={GATEWAY: TOKEN, SURFACE: "s"},
                       **{"transcribe_box": "gpu", "whisper_keep_s": 0, **changes})  # fmt: skip
        app = create_app(both, httpx.AsyncClient(transport=Net(ModelServer(), tiiny, whisper)))
        door = create_guest_app(both, app.state.gate, app.state.client, boxes=app.state.boxes)
        return app, door

    return build


def lend(sharing_file, **changes) -> None:
    sharing_file.write_text(json.dumps({**SHARING, **changes}))


async def hear(client, **kw) -> httpx.Response:
    return await within(client.post(TRANSCRIBE, files=CLIP, **kw))


# -- the worker answers ---------------------------------------------------------


async def test_the_owner_is_heard_by_the_gpu_with_the_workers_model_and_no_swap(
    make, whisper, tiiny, card
):
    app, _ = make()
    async with talk(app) as c:
        response = await hear(c, headers=OWNER, data={"model": "whisper-1", "language": "fr"})
    assert response.json() == {"text": "Salut depuis le GPU."}
    (sent,) = whisper.seen
    assert b'name="model"\r\n\r\nlarge-v3-turbo' in sent.content
    assert b'name="language"\r\n\r\nfr' in sent.content
    assert b"RIFF" in sent.content  # the wav the door made, not the upload as it came
    assert not tiiny.seen and card.unloads == 0


async def test_the_gpu_target_keeps_the_size_limit_and_the_language_check(make, whisper, card):
    app, _ = make()
    async with talk(app) as c:
        bad = await hear(c, headers=OWNER, data={"language": "../x"})
        huge = await within(c.post(TRANSCRIBE, files=CLIP,
                                   headers={**OWNER, "content-length": str(10**9)}))  # fmt: skip
    assert (bad.status_code, huge.status_code) == (400, 413)
    assert not whisper.seen


# -- room on the card -----------------------------------------------------------


@pytest.mark.parametrize(
    ("asleep", "free", "model", "swaps"),
    [
        (True, None, "large-v3", False),  # asleep: the whole card is free, nothing is asked
        (False, 2000, "large-v3-turbo", False),  # turbo's 1600 fits in 2000
        (False, 1000, "large-v3-turbo", True),
        (False, 5500, "large-v3", False),
        (False, 4000, "large-v3", True),
        (False, 4000, "some-other", True),  # an unknown model is taken as a large one
        (False, None, "large-v3-turbo", True),  # nvidia-smi cannot say: no room
    ],
)
async def test_the_model_is_unloaded_only_when_the_whisper_model_does_not_fit(
    make, whisper, card, asleep, free, model, swaps
):
    app, _ = make(whisper_model=model)
    card.asleep, card.free = asleep, free
    async with talk(app) as c:
        response = await hear(c, headers=OWNER)
    assert response.status_code == 200
    assert card.unloads == (1 if swaps else 0)
    assert len(whisper.seen) == 1


async def test_a_model_already_beside_the_chat_model_needs_no_more_room(make, whisper, card):
    app, _ = make()
    card.asleep, card.free = False, 2000
    async with talk(app) as c:
        await hear(c, headers=OWNER)
        card.free, card.whisper = 500, True  # the worker's own 1.5 GB is in use now
        await hear(c, headers=OWNER)
        assert card.unloads == 0
        card.whisper = False  # it left after its idle time, and something else took the room
        await hear(c, headers=OWNER)
    assert card.unloads == 1 and len(whisper.seen) == 3


# -- warmed before the clip -----------------------------------------------------


async def warm(client, headers=OWNER) -> httpx.Response:
    return await within(client.post(TRANSCRIBE + "/warm", headers=headers))


async def test_a_microphone_that_opens_loads_the_model_and_the_clip_finds_it(make, whisper, card):
    app, _ = make()
    card.asleep, card.free = False, 2000
    async with talk(app) as c:
        assert (await warm(c)).json() == {"warm": True}
        (sent,) = whisper.seen
        assert sent.url.path == TRANSCRIBE + "/warm"
        assert json.loads(sent.content) == {"model": "large-v3-turbo"}
        card.free, card.whisper = 500, True
        assert (await hear(c, headers=OWNER)).status_code == 200
    assert card.unloads == 0


async def test_warming_never_takes_the_card_from_the_chat_model(make, whisper, card):
    app, _ = make()
    card.asleep, card.free = False, 1000
    async with talk(app) as c:
        assert (await warm(c)).json() == {"warm": False}
    assert card.unloads == 0 and not whisper.seen


@pytest.mark.parametrize("mode", ["refused", "timeout", "500", "400"])
async def test_a_worker_that_cannot_warm_is_not_an_error(make, whisper, card, mode):
    app, _ = make()
    whisper.mode = mode
    async with talk(app) as c:
        response = await warm(c)
    assert (response.status_code, response.json()) == (200, {"warm": False})


async def test_warming_leaves_a_box_alone(make, whisper, tiiny, box_on, card):  # noqa: F811
    app, _ = make(transcribe_box="tiiny")
    async with talk(app) as c:
        assert (await warm(c)).json() == {"warm": False}
    assert not whisper.seen and not tiiny.seen


async def test_warming_needs_a_local_token(make, whisper, card):
    app, _ = make()
    async with talk(app) as c:
        assert (await warm(c, headers={})).status_code == 401
    assert not whisper.seen


async def test_a_guest_warms_what_is_lent_and_it_is_not_counted(make, whisper, sharing_file, card):
    _, door = make()
    lend(sharing_file, daily_media=1)
    async with talk(door) as g:
        for _ in range(3):
            assert (await warm(g, headers=LOGIN)).json() == {"warm": True}
        assert (await hear(g, headers=LOGIN)).status_code == 200
        assert (await warm(g, headers=LOGIN)).status_code == 429  # the day's one clip is spent
        lend(sharing_file, speech=False)
        assert (await warm(g, headers=LOGIN)).status_code == 403
        assert (await warm(g, headers={})).status_code in (401, 403)
    assert len(whisper.seen) == 4


async def test_a_need_set_by_the_owner_beats_the_table(make, card):
    app, _ = make(whisper_need_mib=900)
    card.asleep, card.free = False, 1000
    async with talk(app) as c:
        await hear(c, headers=OWNER)
    assert card.unloads == 0


# -- the lease ------------------------------------------------------------------


async def test_the_swap_waits_for_requests_in_flight_then_holds_the_queue(make, whisper, card):
    app, door = make(whisper_model="large-v3")
    card.asleep, card.free = False, 1000
    gate = app.state.gate
    whisper.hold = asyncio.Event()
    release_owner = gate.owner_start()
    async with talk(app) as c:
        heard = asyncio.ensure_future(hear(c, headers=OWNER))
        await settle()
        assert card.unloads == 0  # the owner's request is still in flight
        release_owner()
        await settle()
        assert card.unloads == 1 and whisper.seen  # the lease is held, the clip is on the worker

        # A chat arriving now waits, owner and guest alike.
        owner_wait = asyncio.ensure_future(gate.clear())
        ticket = gate.enqueue_guest("ana")
        await settle()
        assert not owner_wait.done() and not ticket.ready.done()

        whisper.hold.set()
        assert (await within(heard)).json() == {"text": "Salut depuis le GPU."}
        # The worker leaves the card before anyone runs, or the chat model reloads into no room.
        assert card.stopped == [WHISPER_UNITS]
        await within(owner_wait)
        await within(ticket.ready)
    gate.release_guest(ticket.cancel)


async def test_live_clips_keep_one_lease_until_they_stop_coming(make, whisper, card):
    app, _ = make(whisper_model="large-v3", whisper_keep_s=0.3)
    card.asleep, card.free = False, 1000
    gate = app.state.gate
    async with talk(app) as c:
        for _ in range(3):
            assert (await hear(c, headers=OWNER)).status_code == 200
        # One swap for the three clips, the worker still warm, a chat still waiting.
        assert card.unloads == 1 and card.stopped == [] and len(whisper.seen) == 3
        owner_wait = asyncio.ensure_future(gate.clear())
        await settle()
        assert not owner_wait.done()
        # Quiet past the keep: the worker leaves first, then the card is given back.
        await within(owner_wait)
        assert card.stopped == [WHISPER_UNITS]
        assert (await hear(c, headers=OWNER)).status_code == 200
        assert card.unloads == 2  # a clip after the keep swaps again
        await within(gate.clear())


async def test_an_owner_chat_through_the_proxy_waits_for_a_lease(make, card):
    app, _ = make()
    gate = app.state.gate
    held, free = asyncio.Event(), asyncio.Event()

    async def lease() -> None:
        async with gate.lease():
            held.set()
            await free.wait()

    task = asyncio.ensure_future(lease())
    await within(held.wait())
    async with talk(app) as c:
        asked = asyncio.ensure_future(c.post(CHAT, headers=OWNER, json=chat("owner")))
        await settle()
        assert not asked.done()
        free.set()
        assert (await within(asked)).status_code == 200
    await task


async def test_a_guest_in_flight_also_ends_before_the_lease(make, card):
    gate = Gate(poll_s=60)
    held = await gate.admit_guest("ana")
    entered = asyncio.Event()

    async def take():
        async with gate.lease():
            entered.set()

    task = asyncio.ensure_future(take())
    await settle()
    assert not entered.is_set()
    gate.release_guest(held)
    await within(task)
    assert entered.is_set()


async def test_a_cancelled_transcription_gives_the_card_back(make, whisper, card):
    app, _ = make(whisper_model="large-v3")
    card.asleep, card.free = False, 1000
    gate = app.state.gate
    whisper.hold = asyncio.Event()  # never set: the clip hangs on the worker
    async with talk(app) as c:
        heard = asyncio.ensure_future(hear(c, headers=OWNER))
        await within(whisper.started.wait())
        ticket = gate.enqueue_guest("ana")
        await settle()
        assert not ticket.ready.done()
        heard.cancel()
        await asyncio.gather(heard, return_exceptions=True)
        await within(ticket.ready)  # the queue went on
        await within(gate.clear())
    gate.release_guest(ticket.cancel)


async def test_a_lease_wanted_twice_goes_one_at_a_time(make, card):
    gate = Gate(poll_s=60)
    order: list[str] = []

    async def take(name: str) -> None:
        async with gate.lease():
            order.append(name + " in")
            await settle()
            order.append(name + " out")

    await within(asyncio.gather(take("a"), take("b")))
    assert order == ["a in", "a out", "b in", "b out"]


# -- when the worker fails ------------------------------------------------------


@pytest.mark.parametrize("mode", ["refused", "500", "timeout"])
async def test_the_owner_falls_back_to_the_box_when_the_gpu_fails(
    make, whisper, tiiny, box_on, card, mode  # noqa: F811
):
    app, _ = make()
    whisper.mode = mode
    async with talk(app) as c:
        response = await hear(c, headers=OWNER)
    assert response.json() == {"text": "Bonjour, ceci est un essai."}
    assert [r for r in tiiny.seen if r.url.path == TRANSCRIBE]


async def test_without_a_box_the_gpu_error_is_the_answer(make, whisper, card):
    app, _ = make()
    whisper.mode = "refused"
    async with talk(app) as c:
        response = await hear(c, headers=OWNER)
    assert response.status_code == 502
    assert response.json()["error"]["code"] == "gpu_unreachable"
    assert "pronis-whisper" in response.json()["error"]["message"]


async def test_a_worker_that_fails_inside_says_why(make, whisper, card):
    app, _ = make()
    whisper.mode = "500"
    async with talk(app) as c:
        response = await hear(c, headers=OWNER)
    assert (response.status_code, response.json()["error"]["code"]) == (502, "gpu_error")
    assert "CUDA out of memory" in response.json()["error"]["message"]


async def test_a_refusal_of_the_clip_is_not_retried_on_the_box(
    make, whisper, tiiny, box_on, card  # noqa: F811
):
    app, _ = make()
    whisper.mode = "400"
    async with talk(app) as c:
        response = await hear(c, headers=OWNER)
    assert response.status_code == 400
    assert not [r for r in tiiny.seen if r.url.path == TRANSCRIBE]


async def test_a_gpu_that_answers_leaves_the_box_alone(make, tiiny, box_on, card):  # noqa: F811
    app, _ = make()
    async with talk(app) as c:
        await hear(c, headers=OWNER)
    assert not tiiny.seen


# -- guests ---------------------------------------------------------------------


async def test_a_guest_is_heard_by_the_gpu_without_a_box_lent(make, whisper, sharing_file, card):
    _, door = make()
    lend(sharing_file)  # no "boxes", no "speech": lending is on by default
    async with talk(door) as g:
        response = await hear(g, headers=LOGIN)
    assert response.json() == {"text": "Salut depuis le GPU."}


async def test_the_owner_can_stop_lending_transcription(
    make, whisper, tiiny, box_on, sharing_file, card  # noqa: F811
):
    _, door = make()
    lend(sharing_file, speech=False, boxes=["tiiny"])
    async with talk(door) as g:
        response = await hear(g, headers=LOGIN)
    assert response.status_code == 403
    assert not whisper.seen and not tiiny.seen


async def test_a_guest_falls_back_only_to_a_box_that_is_lent(
    make, whisper, tiiny, box_on, sharing_file, card  # noqa: F811
):
    _, door = make()
    whisper.mode = "refused"
    lend(sharing_file)
    async with talk(door) as g:
        unlent = await hear(g, headers=LOGIN)
    assert unlent.status_code == 502 and not tiiny.seen
    lend(sharing_file, boxes=["tiiny"])
    async with talk(door) as g:
        lent = await hear(g, headers=LOGIN)
    assert lent.json() == {"text": "Bonjour, ceci est un essai."}


async def test_a_guest_who_spent_the_day_is_refused_by_the_gpu_too(
    make, whisper, sharing_file, config, card
):
    _, door = make()
    lend(sharing_file)
    GuestUsage(config.db_path).add("friend@github", "m", 100, 0)  # the cap in SHARING is 100
    async with talk(door) as g:
        response = await hear(g, headers=LOGIN)
    assert response.status_code == 429 and not whisper.seen


def test_speech_is_lent_by_default_and_the_owner_can_switch_it_off(sharing_file):
    lend(sharing_file)
    assert read_sharing().speech is True
    lend(sharing_file, speech=False)
    assert read_sharing().speech is False
    lend(sharing_file, speech="no")  # anything but false keeps the default
    assert read_sharing().speech is True


# -- the card's other users -----------------------------------------------------


def test_the_whisper_worker_is_not_another_program_on_the_card(tmp_path):
    # `hai-whisper` is the worker of a voice addon still pinned before the rename.
    users = (
        ("10", "game"), ("11", "pronis-whisper"), ("12", "llama-server"), ("13", "hai-whisper"),
    )
    for pid, comm in users:
        (tmp_path / pid / "fd").mkdir(parents=True)
        (tmp_path / pid / "comm").write_text(comm + "\n")
        (tmp_path / pid / "fd" / "0").symlink_to("/dev/nvidia0")
    assert len(list(tmp_path.iterdir())) == 4
    assert gpu_users(tmp_path) == ["game"]
    assert whisper_on_card(tmp_path)
    for pid in ("11", "13"):
        (tmp_path / pid / "comm").write_text("game\n")
    assert not whisper_on_card(tmp_path)
