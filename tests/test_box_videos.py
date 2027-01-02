"""Videos through the box lane: the owner's Tiiny makes a clip for the owner and for the guests
whose entry ticks `videos` or `pick_models` (`POST /v1/videos/generations`, answered as MP4)."""

from __future__ import annotations

import asyncio
import json
import re
import shutil
import subprocess
import time
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

import context
import tests.test_box_images as images
import tests.test_box_lane as lane
from context import boxes as boxes_module
from context import guests as guest_module
from tests.test_box_images import OWNER_LOGIN, ZIMAGE, DrawingTiiny, with_media_cap
from tests.test_box_lane import KEY, OWNER, QWEN
from tests.test_guest_door import LOGIN, SHARING, chat, talk, within

VIDEOS = "/v1/videos/generations"
WAN = "Wan-AI/Wan2.2-TI2V-5B-Turbo"
MP4 = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 32
NO_INPUTS = {"first_frame": False, "last_frame": False}
GUEST = LOGIN["tailscale-user-login"].split("@")[0] + "@github"


SIZES = {"sizes": ["1280x704", "832x480"]}  # what the fake box's info lists


def video_row(model: str, status: str | None = None, **more) -> dict:
    """A catalogue entry of a video model, trimmed from the real Tiiny's."""
    row = {"id": model, "type": "Text-to-Video", "capabilities": ["Video"],
           "input": "Text,Image", "output": "Video", "progress": 0.0, **more}
    return {**row, "status": status} if status else row


class FilmingTiiny(DrawingTiiny):
    """The fake Tiiny with the async video API of `tiiny-video-api.md`: a job is queued, polled
    until `completed` or `failed`, downloaded, deleted. A model not running is a 404 until
    started."""

    def __init__(self) -> None:
        super().__init__()
        self.jobs: dict[str, dict] = {}
        self.polls_needed = 1  # polls answering in_progress before the end
        self.ends = "completed"  # or `failed`, or `never`
        self.lost = False  # the box restarted: every job is gone
        self.clip = MP4
        self.canvases = [{"width": 1280, "height": 704}, {"width": 832, "height": 480}]
        self.deleted: list[str] = []
        self.submit_delay = 0.0  # seconds a submit takes before the box answers
        self.poll_errors = 0  # polls that fail to connect before the box answers again
        self.after_submit = None  # called once a job is queued
        self.info_more: dict = {}  # `inputs`, `conditioning`...: what else the info says
        self.info_down = False  # the info answers 503 (the model is not running yet)
        self.list_delay = 0.0  # seconds a listing read (catalogue, running, info) hangs
        self.list_reads = 0  # listing reads the box has had
        self.info_reads = 0  # of them, the model info's, which only the `media` block asks
        # The catalogue's video rows as TiinyOS lists them; a row with no `status` says what the
        # running list says (`running`, else `downloaded`).
        self.video_rows: list[dict] = [video_row(WAN)]

    def reply(self, status: int, body: dict) -> httpx.Response:
        return httpx.Response(status, json=body)

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "GET" and path.startswith(("/api/v1/models", "/v1/video/info")):
            self.list_reads += 1
            self.info_reads += path.startswith("/v1/video/info")
            await asyncio.sleep(self.list_delay)
        if path == "/api/v1/models/" and not self.locked:
            running = [r["model_id"] for r in self.running]
            rows = [{"status": "running" if r["id"] in running else "downloaded", **r}
                    for r in self.video_rows]
            self.seen.append(request)
            return self.reply(200, {"data": [*self.installed, *rows]})
        if not path.startswith(("/v1/videos", "/v1/video/")):
            return await super().handle_async_request(request)
        request.read()
        self.seen.append(request)
        if request.headers.get("authorization") != f"Bearer {KEY}":
            return self.reply(401, {"code": 401, "msg": "Unauthorized"})
        if path == "/v1/video/info":
            if self.info_down:
                return self.reply(503, {"error": {"message": "not running"}})
            asked = request.url.params.get("model")
            if asked not in [r["model_id"] for r in self.running]:  # as the real box answers
                return self.reply(404, {"error": {"message": f'"{asked}" is not loaded.',
                                                  "type": "model_not_found", "code": 404}})
            return self.reply(200, {"model": WAN, "canvases": self.canvases, **self.info_more})
        if request.method == "POST":
            sent = json.loads(request.content)
            if sent["model"] not in [r["model_id"] for r in self.running]:
                return self.reply(404, {"error": {"message": f'"{sent["model"]}" is not loaded.',
                                                  "type": "model_not_found", "code": 404}})
            job = f"video_{len(self.jobs):032x}"
            self.jobs[job] = {"polls": 0, "sent": sent}
            self.drawing.set()
            if self.after_submit:
                self.after_submit()
            if self.submit_delay:
                await asyncio.sleep(self.submit_delay)
            return self.reply(200, {"id": job, "object": "video", "status": "queued",
                                    "progress": 0, "error": None})
        job = path.removeprefix("/v1/videos/").removesuffix("/content")
        if request.method == "DELETE":
            self.deleted.append(job)
            return self.reply(200, {"id": job, "object": "video.deleted", "deleted": True})
        if self.poll_errors and not path.endswith("/content"):
            self.poll_errors -= 1
            raise httpx.ConnectError("the box dropped the connection")
        if self.lost or job not in self.jobs:
            return self.reply(404, {"error": {"message": "video not found", "code": "not_found"}})
        if path.endswith("/content"):
            return httpx.Response(200, content=self.clip, headers={"content-type": "video/mp4"})
        state = self.jobs[job]
        if self.hold:
            await self.go.wait()
        state["polls"] += 1
        if self.ends == "never" or state["polls"] <= self.polls_needed:
            return self.reply(200, {"id": job, "status": "in_progress", "progress": 40,
                                    "error": None})
        if self.ends == "failed":
            return self.reply(200, {"id": job, "status": "failed", "progress": 40, "error": {
                "code": "runtime_failure", "message": "the model ran out of memory"}})
        if self.ends not in ("completed", "never"):  # cancelled, expired...: a status of its own
            return self.reply(200, {"id": job, "status": self.ends, "progress": 40, "error": None})
        return self.reply(200, {"id": job, "status": "completed", "progress": 100, "error": None})


@pytest.fixture
def tiiny() -> FilmingTiiny:
    return FilmingTiiny()


@pytest.fixture
def config(config, video_setting, media_cache_s, timeout_s):
    """A poll comes every 10 ms."""
    return replace(config, video_timeout_s=timeout_s, video_poll_s=0.01, video_model=video_setting,
                   video_media_cache_s=media_cache_s)


@pytest.fixture
def timeout_s() -> float:
    """A film's whole budget: long enough that a stall of a busy machine is not a timeout, and
    half a second in the tests where it must run out."""
    return 4.0


@pytest.fixture
def video_setting() -> str:
    return ""


@pytest.fixture
def media_cache_s() -> float:
    """Off, so a test that changes the box and lists again sees the change."""
    return 0.0


box_on, door, llama, owner = lane.box_on, lane.door, lane.llama, lane.owner
own_door = images.own_door


def made(tiiny: FilmingTiiny) -> list[httpx.Request]:
    return [r for r in tiiny.seen if r.url.path == "/v1/videos" and r.method == "POST"]


def sharing(sharing_file, *, tick: dict | None = None, boxes=("tiiny",), **extra) -> None:
    guest = {"daily_tokens": 100, **(tick or {})}
    sharing_file.write_text(json.dumps({**SHARING, "boxes": list(boxes), "guests": {
        "friend@github": guest}, **extra}))


def released(app) -> None:
    gate = app.state.boxes.gate("tiiny")
    assert gate.counts()["owner_requests"] == 0
    assert gate.counts()["friends_ahead"] == 0 and not gate.counts()["friend_answered"]


@pytest.fixture
def filmed(sharing_file, box_on, tiiny):
    sharing(sharing_file, tick={"videos": True})
    tiiny.run(WAN)


async def test_the_owner_gets_an_mp4_made_by_the_box_model(owner, own_door, tiiny, box_on):
    tiiny.run(WAN)
    async with talk(own_door) as c:
        response = await within(c.post(VIDEOS, headers=OWNER_LOGIN, json={
            "prompt": "a paper boat", "size": "832x480", "seconds": 3}))
    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == "video/mp4"
    assert response.content == MP4
    (sent,) = made(tiiny)
    body = json.loads(sent.content)
    assert (body["model"], body["prompt"], body["size"], body["seconds"]) == (
        WAN, "a paper boat", "832x480", 3)
    assert sent.headers["authorization"] == f"Bearer {KEY}"
    assert len(tiiny.deleted) == 1  # the job is deleted once downloaded
    released(owner)


async def test_the_defaults_are_the_largest_canvas_and_five_seconds(owner, own_door, tiiny,
                                                                    box_on):
    tiiny.run(WAN)
    async with talk(own_door) as c:
        response = await within(c.post(VIDEOS, headers=OWNER_LOGIN, json={"prompt": "x"}))
    assert response.status_code == 200
    body = json.loads(made(tiiny)[0].content)
    assert (body["size"], body["seconds"]) == ("1280x704", 5)


@pytest.mark.parametrize(("size", "submits"), [
    ({"size": "1280x704"}, 2),  # refused once, then made
    ({}, 1),  # started first, to read the sizes it makes
])  # fmt: skip
async def test_a_model_not_running_is_started_then_films(owner, own_door, tiiny, box_on,
                                                         monkeypatch, size, submits):
    monkeypatch.setattr(context.boxes, "LOAD_POLL_S", 0.01)  # the start is part of the budget
    async with talk(own_door) as c:
        response = await within(c.post(VIDEOS, headers=OWNER_LOGIN,
                                       json={"prompt": "x", **size}))  # fmt: skip
    assert response.status_code == 200, response.text
    assert any(r.url.path.endswith("/launch") and "Wan2.2" in r.url.path for r in tiiny.seen)
    assert len(made(tiiny)) == submits


async def test_a_guest_with_the_videos_tick_gets_an_mp4(door, filmed, tiiny):
    async with talk(door) as g:
        response = await within(g.post(VIDEOS, headers=LOGIN, json={"prompt": "x"}))
    assert response.status_code == 200, response.text
    assert response.content == MP4


async def test_a_guest_who_picks_models_gets_videos_without_the_tick(
        door, sharing_file, box_on, tiiny):
    sharing(sharing_file, tick={"pick_models": True})
    tiiny.run(WAN)
    async with talk(door) as g:
        response = await within(g.post(VIDEOS, headers=LOGIN, json={"prompt": "x"}))
    assert response.status_code == 200, response.text


async def test_a_guest_with_neither_tick_is_refused_before_the_box(door, sharing_file, box_on,
                                                                   tiiny):
    sharing(sharing_file, images=True, speech=True)  # every other thing lent, not videos
    tiiny.run(WAN)
    async with talk(door) as g:
        response = await within(g.post(VIDEOS, headers=LOGIN, json={"prompt": "x"}))
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "videos_not_shared"
    assert not made(tiiny)


async def test_a_tick_off_by_not_true_is_no_tick(door, sharing_file, box_on, tiiny):
    sharing(sharing_file, tick={"videos": "yes"})
    async with talk(door) as g:
        response = await within(g.post(VIDEOS, headers=LOGIN, json={"prompt": "x"}))
    assert response.status_code == 403


async def test_a_ticked_guest_gets_nothing_when_the_box_is_not_lent(door, sharing_file, box_on,
                                                                    tiiny):
    sharing(sharing_file, tick={"videos": True}, boxes=())
    async with talk(door) as g:
        response = await within(g.post(VIDEOS, headers=LOGIN, json={"prompt": "x"}))
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "videos_not_shared"
    assert not made(tiiny)


async def test_a_stranger_gets_no_video(door, filmed, tiiny):
    async with talk(door) as g:
        nobody = await within(g.post(VIDEOS, json={"prompt": "x"}))
        other = await within(g.post(VIDEOS, json={"prompt": "x"}, headers={
            "tailscale-user-login": "other@github"}))
    assert (nobody.status_code, other.status_code) == (401, 403)
    assert not made(tiiny)


async def test_a_video_counts_as_media_and_stops_at_the_cap(door, filmed, tiiny, sharing_file):
    with_media_cap(sharing_file, 1)
    async with talk(door) as g:
        seen = [await within(g.post(VIDEOS, headers=LOGIN, json={"prompt": "x"}))
                for _ in range(2)]
    assert [r.status_code for r in seen] == [200, 429]
    assert seen[1].json()["error"]["code"] == "daily_media_cap"
    assert len(made(tiiny)) == 1
    assert door.state.usage.spent_today(GUEST) == 0


@pytest.mark.parametrize(
    "body",
    [
        {"prompt": ""},
        {"prompt": "x" * 2001},
        {"prompt": "x", "size": "3840x2160"},
        {"prompt": "x", "size": "1281x705"},
        {"prompt": "x", "size": "big"},
        {"prompt": "x", "size": "640x480"},  # a size the box's canvases do not list
        {"prompt": "x", "seconds": 60},
        {"prompt": "x", "seconds": 0},
        {"prompt": "x", "seconds": "five"},
        {"prompt": "x", "seconds": True},
        {"prompt": "x", "seed": "abc"},
        ["not", "an", "object"],
    ],
)
async def test_a_bad_video_request_is_refused_before_a_job_starts(owner, own_door, tiiny, box_on,
                                                                  body):
    tiiny.run(WAN)
    async with talk(own_door) as c:
        response = await within(c.post(VIDEOS, headers=OWNER_LOGIN, json=body))
    assert response.status_code in (400, 413)
    assert not made(tiiny)
    released(owner)


async def test_a_box_that_cannot_list_its_canvases_gets_the_safe_limits(owner, own_door, tiiny,
                                                                        box_on):
    tiiny.run(WAN)
    tiiny.canvases = "none"  # the info answers, but not in a shape the door can read
    async with talk(own_door) as c:
        ok = await within(c.post(VIDEOS, headers=OWNER_LOGIN, json={"prompt": "x",
                                                                    "size": "704x1280"}))
        big = await within(c.post(VIDEOS, headers=OWNER_LOGIN, json={"prompt": "x",
                                                                     "size": "1536x1536"}))
    assert (ok.status_code, big.status_code) == (200, 400)


async def test_a_failed_job_is_a_clear_error_and_the_box_is_released(owner, own_door, tiiny,
                                                                     box_on):
    tiiny.run(WAN)
    tiiny.ends = "failed"
    async with talk(own_door) as c:
        response = await within(c.post(VIDEOS, headers=OWNER_LOGIN, json={"prompt": "x"}))
    assert response.status_code == 502
    error = response.json()["error"]
    assert error["code"] == "video_failed"
    assert "ran out of memory" in error["message"]
    assert len(tiiny.deleted) == 1
    released(owner)


async def test_a_job_lost_to_a_box_restart_is_a_clear_error(owner, own_door, tiiny, box_on):
    tiiny.run(WAN)
    tiiny.lost = True
    async with talk(own_door) as c:
        response = await within(c.post(VIDEOS, headers=OWNER_LOGIN, json={"prompt": "x"}))
    assert response.status_code == 502
    assert response.json()["error"]["code"] == "video_lost"
    released(owner)


@pytest.mark.parametrize("timeout_s", [0.5])
async def test_a_job_that_never_ends_times_out_and_is_cancelled(owner, own_door, tiiny, box_on):
    tiiny.run(WAN)
    tiiny.ends = "never"
    async with talk(own_door) as c:
        response = await within(c.post(VIDEOS, headers=OWNER_LOGIN, json={"prompt": "x"}))
    assert response.status_code == 504
    assert response.json()["error"]["code"] == "video_timeout"
    assert len(tiiny.deleted) == 1  # the box is told to stop and free it
    released(owner)


async def test_an_answer_that_is_no_mp4_is_a_box_error(owner, own_door, tiiny, box_on):
    tiiny.run(WAN)
    tiiny.clip = b"<html>nope</html>"
    async with talk(own_door) as c:
        response = await within(c.post(VIDEOS, headers=OWNER_LOGIN, json={"prompt": "x"}))
    assert response.status_code == 502
    assert response.json()["error"]["code"] == "box_error"
    released(owner)


async def test_a_guest_failure_releases_the_gate_for_the_next_guest(owner, door, filmed, tiiny):
    tiiny.ends = "failed"
    async with talk(door) as g:
        first = await within(g.post(VIDEOS, headers=LOGIN, json={"prompt": "x"}))
        tiiny.ends = "completed"
        second = await within(g.post(VIDEOS, headers=LOGIN, json={"prompt": "x"}))
    assert (first.status_code, second.status_code) == (502, 200)
    released(owner)


async def test_a_video_holds_the_box_and_a_guest_chat_waits_for_it(owner, door, filmed, tiiny):
    tiiny.hold = True
    tiiny.run(QWEN)
    async with talk(door) as g:
        video = asyncio.ensure_future(g.post(VIDEOS, headers=LOGIN, json={"prompt": "x"}))
        await within(tiiny.drawing.wait())
        guest = asyncio.ensure_future(g.post(
            "/v1/chat/completions", json=chat(model="Qwen3-8B"), headers=LOGIN))
        await asyncio.sleep(0.1)
        assert not guest.done()
        tiiny.go.set()
        assert (await within(video)).status_code == 200
        assert (await within(guest)).status_code == 200


async def test_the_owners_engine_gets_an_mp4_from_the_box_plugged_in_here(owner, tiiny, box_on):
    tiiny.run(WAN)
    async with talk(owner) as c:
        response = await within(c.post(VIDEOS, headers=OWNER, json={"prompt": "a boat"}))
        stranger = await within(c.post(VIDEOS, json={"prompt": "a boat"}))
    assert response.status_code == 200, response.text
    assert response.content == MP4
    assert stranger.status_code == 401


# -- the routes -----------------------------------------------------------------


def test_every_route_table_that_lists_pictures_lists_videos(owner):
    tables = {
        "OWNER_LENT": {p for _, p in guest_module.OWNER_LENT},
        "DEVICE_CORE_ROUTES": {p for _, p in guest_module.DEVICE_CORE_ROUTES},
        "the proxy's routes": {getattr(r, "path", "") for r in owner.routes},
    }
    assert all("/v1/images/generations" in paths for paths in tables.values())
    assert [name for name, paths in tables.items() if VIDEOS not in paths] == []
    assert ("POST", VIDEOS) in guest_module.OWNER_LENT


def test_every_source_file_that_names_the_picture_route_names_the_video_route():
    """A future table that lists pictures alone fails here, whatever shape it takes."""
    src = Path(context.__file__).parent
    pictured = [p for p in src.rglob("*.py")
                if re.search(r"/v1/images/generations|\bIMAGES\b", p.read_text())]
    assert pictured, "the pictures route is named somewhere"
    assert [p.name for p in pictured
            if not re.search(r"/v1/videos/generations|\bVIDEOS\b", p.read_text())] == []


# -- the model listing ------------------------------------------------------------


async def test_the_guest_listing_names_the_picture_and_video_models(door, filmed, tiiny,
                                                                    sharing_file):
    sharing(sharing_file, tick={"videos": True}, images=True)
    tiiny.run(ZIMAGE)
    async with talk(door) as g:
        body = (await within(g.get("/v1/models", headers=LOGIN))).json()
    assert body["media"] == {
        "image": {"model": ZIMAGE, "running": True, "available": True},
        "video": {"model": WAN, "running": True, "available": True,
                  "inputs": {"first_frame": True, "last_frame": False}, "limits": SIZES},
    }
    assert body["object"] == "list" and body["data"]  # what released apps read is unchanged


async def test_the_listing_says_when_a_model_is_not_running_or_not_for_this_guest(
        door, sharing_file, box_on, tiiny):
    sharing(sharing_file)  # box lent, no tick, images not lent
    async with talk(door) as g:
        body = (await within(g.get("/v1/models", headers=LOGIN))).json()
    assert body["media"] == {
        "image": {"model": ZIMAGE, "running": False, "available": False},
        "video": {"model": WAN, "running": False, "available": False, "inputs": NO_INPUTS},
    }


async def test_a_picker_sees_videos_available_but_not_running(door, sharing_file, box_on, tiiny):
    sharing(sharing_file, tick={"pick_models": True})
    async with talk(door) as g:
        body = (await within(g.get("/v1/models", headers=LOGIN))).json()
    # the box reads its video info only while the model runs, so a cold model shows none
    assert body["media"]["video"] == {"model": WAN, "running": False, "available": True,
                                      "inputs": NO_INPUTS}


async def test_the_owner_listing_has_the_media_block(owner, own_door, tiiny, box_on):
    tiiny.run(WAN)
    async with talk(own_door) as c:
        body = (await within(c.get("/v1/models", headers=OWNER_LOGIN))).json()
    assert body["media"]["video"] == {"model": WAN, "running": True, "available": True,
                                      "inputs": {"first_frame": True, "last_frame": False},
                                      "limits": SIZES}
    assert body["media"]["image"] == {"model": ZIMAGE, "running": False, "available": True}


async def test_a_locked_box_lists_its_media_as_not_running(own_door, tiiny, box_on):
    tiiny.locked = True
    async with talk(own_door) as c:
        body = (await within(c.get("/v1/models", headers=OWNER_LOGIN))).json()
    assert body["media"]["video"]["running"] is False



async def test_a_locked_box_keeps_the_model_it_last_resolved(owner, own_door, tiiny, box_on):
    """The catalogue is unreadable while locked: the last model resolved is shown, not none, and
    the owner still sees the video route as available (it is, once the box is unlocked)."""
    assert (await listed_video(own_door))["model"] == WAN
    tiiny.locked = True
    found = await listed_video(own_door)
    assert (found["model"], found["running"], found["available"]) == (WAN, False, True)


async def test_an_uninstalled_video_model_is_forgotten_not_remembered(
        owner, own_door, tiiny, box_on):
    assert (await listed_video(own_door))["model"] == WAN
    tiiny.video_rows = []  # readable catalogue, no video model left
    found = await listed_video(own_door)
    assert (found["model"], found["available"]) == ("", False)
    tiiny.locked = True  # a later unreadable catalogue must not bring the old one back
    found = await listed_video(own_door)
    assert (found["model"], found["available"]) == ("", False)


async def test_a_box_never_read_has_no_model_to_remember(own_door, tiiny, box_on):
    tiiny.locked = True
    found = await listed_video(own_door)
    assert (found["model"], found["available"]) == ("", False)


async def test_a_guest_without_the_tick_stays_unavailable_on_a_remembered_model(
        owner, own_door, door, sharing_file, tiiny, box_on):
    assert (await listed_video(own_door))["model"] == WAN  # the box lane now remembers it
    tiiny.locked = True
    sharing(sharing_file)  # box lent, no tick
    async with talk(door) as g:
        body = (await within(g.get("/v1/models", headers=LOGIN))).json()
    assert body["media"]["video"]["available"] is False


async def test_the_owner_sees_videos_available_when_another_node_has_the_box(
        owner, tiiny, monkeypatch):
    """No box here, but another of his nodes lends one: the route would reach it, so the
    listing says available, from the listing the door already holds (no extra call)."""
    async def lent(self):
        return [{"id": "shared/hai/box/tiiny/chat-model", "object": "model", "owned_by": "hai",
                 "pronis_shared": {"remote": "hai", "own": True, "available": True}}]

    monkeypatch.setattr(context.own.OwnLane, "models", lent)
    async with talk(owner) as c:
        body = (await within(c.get("/v1/models?shared=only", headers=OWNER))).json()
    assert body["media"]["video"]["available"] is True


async def test_the_owner_sees_videos_unavailable_when_no_node_has_the_box(owner, tiiny):
    async with talk(owner) as c:
        body = (await within(c.get("/v1/models?shared=only", headers=OWNER))).json()
    assert body["media"]["video"]["available"] is False



@pytest.mark.parametrize("video_setting", [WAN])
async def test_the_listing_asks_the_box_in_parallel(owner, own_door, tiiny, box_on):
    """A box that hangs costs one wait, not one per read (running, catalogue, info)."""
    tiiny.run(WAN)
    tiiny.list_delay = 0.3
    began = time.monotonic()
    found = await listed_video(own_door)
    assert found["running"] is True and tiiny.list_reads >= 3
    assert time.monotonic() - began < 0.7  # three in a row would take 0.9


@pytest.mark.parametrize("media_cache_s", [60.0])
async def test_a_listing_is_kept_for_a_few_seconds_per_box(owner, own_door, tiiny, box_on):
    tiiny.run(WAN)
    first = await listed_video(own_door)
    assert tiiny.info_reads == 1
    assert await listed_video(own_door) == first
    assert tiiny.info_reads == 1  # the second listing did not ask the box


@pytest.mark.parametrize("media_cache_s", [60.0])
async def test_a_kept_listing_differs_by_who_asks(owner, own_door, door, sharing_file, tiiny,
                                                  box_on):
    tiiny.run(WAN)
    assert (await listed_video(own_door))["available"] is True
    sharing(sharing_file)  # a guest without the tick, the same box
    async with talk(door) as g:
        body = (await within(g.get("/v1/models", headers=LOGIN))).json()
    assert body["media"]["video"]["available"] is False


async def test_the_cache_is_off_when_set_to_zero(owner, own_door, tiiny, box_on):
    tiiny.run(WAN)
    await listed_video(own_door)
    await listed_video(own_door)
    assert tiiny.info_reads == 2


# -- the video model is the one installed on the box -----------------------------------------

NO_MODEL = "No video model is installed on the box; install one in the TiinyOS model store."


async def listed_video(own_door) -> dict:
    async with talk(own_door) as c:
        return (await within(c.get("/v1/models", headers=OWNER_LOGIN))).json()["media"]["video"]


def rows(tiiny: FilmingTiiny, **statuses: str) -> None:
    """The box's catalogue holds these video models, `name=status` (names: A/m ... as ids)."""
    # As the real box lists them: an installed model at 100, a store entry at 0.
    tiiny.video_rows = [video_row(f"vendor/{n}", st,
                                  progress=0 if st == "not_downloaded" else 100.0)
                        for n, st in statuses.items()]  # fmt: skip


@pytest.mark.parametrize(
    ("statuses", "picked", "running"),
    [
        ({"err": "error", "down": "downloaded", "load": "loading", "run": "running"},
         "run", True),
        ({"err": "error", "down": "downloaded", "load": "loading"}, "load", False),
        ({"err": "error", "down": "downloaded", "store": "not_downloaded"}, "down", False),
        ({"store": "not_downloaded", "err": "error"}, "err", False),
    ],
)  # fmt: skip
async def test_the_installed_video_model_is_picked_running_first_then_by_state(
        owner, own_door, tiiny, box_on, statuses, picked, running):
    rows(tiiny, **statuses)
    found = await listed_video(own_door)
    assert found["model"] == f"vendor/{picked}" and found["running"] is running
    assert found["available"] is True


async def test_a_model_in_error_after_its_download_is_used(owner, own_door, tiiny, box_on):
    tiiny.video_rows = [video_row("lightx2v/MiniMax-H3-Turbo", "error", progress=100.0),
                        video_row(WAN, "not_downloaded")]
    found = await listed_video(own_door)
    assert found["model"] == "lightx2v/MiniMax-H3-Turbo" and found["running"] is False


async def test_a_download_that_failed_is_no_video_model(owner, own_door, tiiny, box_on):
    # The real box (2026-12-27): MiniMax's download stopped, `error` at progress 0.0; it can
    # never launch, so offering it would fail every video.
    tiiny.video_rows = [video_row("lightx2v/MiniMax-H3-Turbo", "error"),
                        video_row(WAN, "downloading", progress=25.34)]
    assert (await listed_video(own_door))["model"] == ""


@pytest.mark.parametrize("video_setting", ["vendor/chosen"])
async def test_a_set_video_model_wins_over_the_catalogue(owner, own_door, tiiny, box_on):
    rows(tiiny, run="running")
    tiiny.run("vendor/chosen")
    assert (await listed_video(own_door))["model"] == "vendor/chosen"
    async with talk(own_door) as c:
        response = await within(c.post(VIDEOS, headers=OWNER_LOGIN, json={"prompt": "a boat"}))
    assert response.status_code == 200 and json.loads(made(tiiny)[0].content)[
        "model"] == "vendor/chosen"  # fmt: skip


async def test_the_picked_model_is_the_one_asked_for_the_video(owner, own_door, tiiny, box_on):
    tiiny.video_rows = [video_row("lightx2v/MiniMax-H3-Turbo"), video_row(WAN, "not_downloaded")]
    tiiny.run("lightx2v/MiniMax-H3-Turbo")
    async with talk(own_door) as c:
        response = await within(c.post(VIDEOS, headers=OWNER_LOGIN, json={"prompt": "a boat"}))
    assert response.status_code == 200
    assert json.loads(made(tiiny)[0].content)["model"] == "lightx2v/MiniMax-H3-Turbo"


async def test_no_video_model_installed_is_said_in_the_listing_and_the_route(
        owner, own_door, tiiny, box_on):
    tiiny.video_rows = [video_row(WAN, "not_downloaded")]
    assert await listed_video(own_door) == {"model": "", "running": False, "available": False,
                                            "inputs": NO_INPUTS}
    async with talk(own_door) as c:
        response = await within(c.post(VIDEOS, headers=OWNER_LOGIN, json={"prompt": "a boat"}))
    assert response.status_code == 404
    assert response.json()["error"] == {"message": NO_MODEL, "type": "invalid_request_error",
                                        "code": "no_video_model"}  # fmt: skip
    assert not made(tiiny)
    released(owner)


# -- an error of the box here is the answer, not a reason to ask another node ---------------


def _elsewhere(owner, monkeypatch) -> list:
    """Record every ask the door makes of the owner's other nodes for a video."""
    asked: list = []

    async def video(self, request, box, *rest, **more):
        asked.append(box)
        return context.app._error(404, "no other node", "no_video_box")

    monkeypatch.setattr(context.own.OwnLane, "video", video)
    return asked


async def test_a_failed_job_is_not_made_again_on_another_node(owner, tiiny, box_on, monkeypatch):
    asked = _elsewhere(owner, monkeypatch)
    tiiny.run(WAN)
    tiiny.ends = "failed"
    async with talk(owner) as c:
        response = await within(c.post(VIDEOS, headers=OWNER, json={"prompt": "x"}))
    assert response.status_code == 502
    assert response.json()["error"]["code"] == "video_failed"
    assert asked == []


async def test_no_installed_video_model_reaches_the_owner_as_itself(owner, tiiny, box_on,
                                                                    monkeypatch):
    asked = _elsewhere(owner, monkeypatch)
    tiiny.video_rows = []
    async with talk(owner) as c:
        response = await within(c.post(VIDEOS, headers=OWNER, json={"prompt": "x"}))
    assert (response.status_code, response.json()["error"]["code"]) == (404, "no_video_model")
    assert asked == []


async def test_a_job_whose_polls_fail_is_not_made_again_on_another_node(
        owner, tiiny, box_on, monkeypatch):
    asked = _elsewhere(owner, monkeypatch)
    tiiny.run(WAN)
    tiiny.poll_errors = 100
    async with talk(owner) as c:
        response = await within(c.post(VIDEOS, headers=OWNER, json={"prompt": "x"}))
    assert (response.status_code, response.json()["error"]["code"]) == (502, "video_lost")
    assert asked == []


async def test_a_box_not_reached_before_the_job_is_asked_of_another_node(
        owner, tiiny, box_on, monkeypatch):
    asked = _elsewhere(owner, monkeypatch)
    tiiny.locked = True
    async with talk(owner) as c:
        await within(c.post(VIDEOS, headers=OWNER, json={"prompt": "x"}))
    assert len(asked) == 1


async def test_a_locked_box_reaches_the_owner_as_itself(owner, tiiny, box_on, monkeypatch):
    # A box out of reach may hang off another node, so that is asked; none holds it, and the
    # box's own answer stands instead of "not plugged in".
    _elsewhere(owner, monkeypatch)
    tiiny.locked = True
    async with talk(owner) as c:
        response = await within(c.post(VIDEOS, headers=OWNER, json={"prompt": "x"}))
    assert (response.status_code, response.json()["error"]["code"]) == (503, "box_unreachable")


# -- a body is read only up to its cap -----------------------------------------------------


def chunked(chunks: int, size: int, sent: list | None = None):
    """A body with no content-length: the client streams it in `chunks` pieces, noting each in
    `sent` as the server takes it."""
    async def body():
        for _ in range(chunks):
            if sent is not None:
                sent.append(size)
            yield b"x" * size

    return body()


@pytest.mark.parametrize("route", [VIDEOS, images.IMAGES])
async def test_a_chunked_body_over_the_cap_is_refused(owner, tiiny, box_on, route):
    tiiny.run(WAN)
    sent: list = []
    async with talk(owner) as c:
        response = await within(c.post(route, headers=OWNER, content=chunked(40, 1 << 20, sent)))
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "too_large"
    assert len(sent) < 40  # the server stopped reading at the cap


@pytest.mark.parametrize("route", [VIDEOS, images.IMAGES])
async def test_a_length_that_is_no_number_is_a_bad_request_not_a_crash(owner, tiiny, box_on,
                                                                       route):
    async with talk(owner) as c:
        response = await within(c.post(route, headers={**OWNER, "content-length": "lots"},
                                       content=b"{}"))
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_request"


# -- what counts against the daily media cap ------------------------------------------------


async def test_the_media_cap_message_names_videos_too(door, filmed, tiiny, sharing_file):
    with_media_cap(sharing_file, 1)
    async with talk(door) as g:
        for _ in range(2):
            response = await within(g.post(VIDEOS, headers=LOGIN, json={"prompt": "x"}))
    assert response.status_code == 429
    assert "video" in response.json()["error"]["message"]


@pytest.mark.parametrize("body", [{"prompt": ""}, {"prompt": "x", "seconds": 600},
                                  {"prompt": "x", "size": "big"}])
async def test_a_refused_video_request_costs_no_media_call(door, filmed, tiiny, body):
    async with talk(door) as g:
        response = await within(g.post(VIDEOS, headers=LOGIN, json=body))
    assert response.status_code in (400, 413)
    assert door.state.usage.media_today(GUEST) == 0


async def test_no_installed_video_model_costs_no_media_call(door, filmed, tiiny):
    tiiny.video_rows = []
    async with talk(door) as g:
        response = await within(g.post(VIDEOS, headers=LOGIN, json={"prompt": "x"}))
    assert response.json()["error"]["code"] == "no_video_model"
    assert door.state.usage.media_today(GUEST) == 0


async def test_a_video_that_goes_to_the_box_costs_one_media_call(door, filmed, tiiny):
    async with talk(door) as g:
        response = await within(g.post(VIDEOS, headers=LOGIN, json={"prompt": "x"}))
    assert response.status_code == 200
    assert door.state.usage.media_today(GUEST) == 1


# -- the job: one budget, passing failures, every exit ------------------------------------


@pytest.mark.parametrize("timeout_s", [0.5])
async def test_the_timeout_is_the_whole_requests_budget_not_the_pollings(owner, own_door, tiiny,
                                                                         box_on):
    import time

    tiiny.run(WAN)
    tiiny.ends = "never"
    tiiny.submit_delay = 0.3  # the box takes its time to take the job: it is part of the 0.5 s
    started = time.perf_counter()
    async with talk(own_door) as c:
        response = await within(c.post(VIDEOS, headers=OWNER_LOGIN, json={"prompt": "x"}))
    assert response.status_code == 504
    assert time.perf_counter() - started < 0.7
    released(owner)


async def test_one_failed_poll_does_not_give_the_job_up(owner, own_door, tiiny, box_on):
    tiiny.run(WAN)
    tiiny.poll_errors = 1
    async with talk(own_door) as c:
        response = await within(c.post(VIDEOS, headers=OWNER_LOGIN, json={"prompt": "x"}))
    assert response.status_code == 200, response.text
    assert response.content == MP4
    released(owner)


async def test_polls_that_keep_failing_end_in_an_error_and_the_job_is_deleted(
        owner, own_door, tiiny, box_on):
    tiiny.run(WAN)
    tiiny.poll_errors = 100
    async with talk(own_door) as c:
        response = await within(c.post(VIDEOS, headers=OWNER_LOGIN, json={"prompt": "x"}))
    assert (response.status_code, response.json()["error"]["code"]) == (502, "video_lost")
    assert len(tiiny.jobs) == 1
    assert tiiny.poll_errors < 100 - 1  # tried more than once
    released(owner)


async def test_a_box_dropped_from_boxes_json_mid_job_still_has_its_job_deleted(
        owner, own_door, tiiny, box_on, boxes_file):
    tiiny.run(WAN)
    tiiny.after_submit = lambda: boxes_file.write_text(json.dumps({"boxes": {}}))
    async with talk(own_door) as c:
        response = await within(c.post(VIDEOS, headers=OWNER_LOGIN, json={"prompt": "x"}))
    assert response.status_code == 200, response.text
    assert len(tiiny.deleted) == 1
    released(owner)


@pytest.mark.parametrize("status", ["cancelled", "expired", "error", "something_new"])
async def test_a_status_that_is_not_in_progress_ends_the_job(owner, own_door, tiiny, box_on,
                                                              status):
    import time

    tiiny.run(WAN)
    tiiny.ends = status
    started = time.perf_counter()
    async with talk(own_door) as c:
        response = await within(c.post(VIDEOS, headers=OWNER_LOGIN, json={"prompt": "x"}))
    assert (response.status_code, response.json()["error"]["code"]) == (502, "video_failed")
    assert status in response.json()["error"]["message"]
    assert time.perf_counter() - started < 2  # not the 4 s timeout
    assert len(tiiny.deleted) == 1
    released(owner)


async def test_a_client_that_hangs_up_frees_the_box_and_deletes_the_job(owner, own_door, tiiny,
                                                                        box_on):
    tiiny.run(WAN)
    tiiny.ends = "never"
    async with talk(own_door) as c:
        asked = asyncio.ensure_future(
            c.post(VIDEOS, headers=OWNER_LOGIN, json={"prompt": "x"}))
        await within(tiiny.drawing.wait())
        asked.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asked
    assert len(tiiny.deleted) == 1
    released(owner)


async def test_a_first_picture_is_refused_when_the_model_takes_none(owner, own_door, tiiny,
                                                                    box_on):
    from tests.test_pictures import png, uri

    tiiny.run(WAN)
    tiiny.info_more = {"inputs": {"media_combinations": [["text"]]}}
    async with talk(own_door) as c:
        response = await within(c.post(VIDEOS, headers=OWNER_LOGIN, json={
            "prompt": "x", "image": uri(png(832, 480)), "size": "832x480"}))
    assert (response.status_code, response.json()["error"]["code"]) == (400, "invalid_request")
    assert not made(tiiny)
    released(owner)


async def test_a_refused_video_leaves_its_code_in_the_door_log(door, filmed, tiiny, caplog):
    async with talk(door) as g:
        response = await within(g.post(VIDEOS, headers=LOGIN,
                                json={"prompt": "a secret prompt", "size": "1x1"}))
    assert response.status_code == 400
    assert "video refused: 400 invalid_request" in caplog.text
    assert "a secret prompt" not in caplog.text


WAN_INFO = {"frames": {"max": 121}, "fps": 24, "audio": {"channels": 0}}
WAN_LIMITS = {"sizes": ["1280x704", "832x480"], "seconds": 5.0, "audio": False}


async def test_the_listing_says_what_the_model_can_make_and_keeps_it(owner, own_door, tiiny,
                                                                     box_on):
    tiiny.info_more = WAN_INFO
    tiiny.run(WAN)
    async with talk(own_door) as c:
        running = (await within(c.get("/v1/models", headers=OWNER_LOGIN))).json()["media"]
        tiiny.running.clear()  # unloaded: the box no longer answers for it
        stopped = (await within(c.get("/v1/models", headers=OWNER_LOGIN))).json()["media"]
    assert running["video"]["limits"] == stopped["video"]["limits"] == WAN_LIMITS


async def test_a_clip_longer_than_the_model_makes_is_refused_in_words(owner, own_door, tiiny,
                                                                      box_on):
    tiiny.info_more = WAN_INFO
    tiiny.run(WAN)
    async with talk(own_door) as c:
        response = await within(c.post(VIDEOS, headers=OWNER_LOGIN,
                                       json={"prompt": "x", "seconds": 10}))
    assert response.status_code == 400
    assert response.json()["error"]["message"] == "the box makes videos of at most 5 seconds"
    assert not made(tiiny)


def _header_seconds(clip: bytes) -> float:
    """What a phone's gallery reads: the length in the movie header (`mvhd`, version 0)."""
    at = clip.index(b"mvhd") + 4
    scale, length = (int.from_bytes(clip[at + n:at + n + 4], "big") for n in (12, 16))
    return length / scale


@pytest.fixture(scope="module")
def fragmented(tmp_path_factory) -> bytes:
    """A clip as the Tiiny makes them: in fragments, under a header that says 0 s."""
    if shutil.which("ffmpeg") is None:
        pytest.skip("needs ffmpeg")
    path = tmp_path_factory.mktemp("clip") / "box.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=d=2:s=64x64:r=12",
                    "-c:v", "mpeg4", "-movflags", "+frag_keyframe+empty_moov", str(path)],
                   check=True)  # fmt: skip
    clip = path.read_bytes()
    assert b"moof" in clip and _header_seconds(clip) == 0
    return clip


async def test_a_video_says_how_long_it_is(owner, own_door, tiiny, box_on, fragmented):
    """A phone's gallery showed a five second clip as 59:59."""
    tiiny.run(WAN)
    tiiny.clip = fragmented
    async with talk(own_door) as c:
        response = await within(c.post(VIDEOS, headers=OWNER_LOGIN, json={"prompt": "x"}))
    assert response.status_code == 200
    assert b"moof" not in response.content and _header_seconds(response.content) == 2.0


async def test_a_clip_that_cannot_be_rewritten_is_sent_as_it_came(monkeypatch, fragmented):
    broken = fragmented[:40] + b"moof"
    assert await boxes_module.with_length(broken) == broken
    monkeypatch.setattr(boxes_module, "FFMPEG", "no-such-ffmpeg")
    assert await boxes_module.with_length(fragmented) == fragmented
