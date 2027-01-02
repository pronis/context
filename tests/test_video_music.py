"""Music under a silent video: once the film is made its model makes room for the one that composes
(`POST /v1/videos/generations`, `music`), and what ran before comes back."""

# ruff: noqa: F811  (the imported fixtures are named in the signatures)
from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
from dataclasses import replace

import httpx
import pytest

import context.boxes as boxes
import tests.test_box_lane as lane
from context.config import Config
from tests.test_box_images import OWNER_LOGIN, ZIMAGE
from tests.test_box_lane import OWNER, QWEN
from tests.test_box_videos import (  # noqa: F401  (fixtures)
    LOGIN,
    MP4,
    VIDEOS,
    WAN,
    FilmingTiiny,
    filmed,
    fragmented,
    made,
    own_door,
    released,
    sharing,
    talk,
    within,
)  # fmt: skip

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg is not installed")
box_on, door, llama, owner = lane.box_on, lane.door, lane.llama, lane.owner
ACE = Config.video_music_model
EDIT = Config.image_edit_model
SHARE = {QWEN: 48, ACE: 40, ZIMAGE: 32, WAN: 32, EDIT: 63}  # % of the real Tiiny's NPU


class ScoringTiiny(FilmingTiiny):
    """The fake Tiiny with its music route and its room: a model that does not fit pushes out the
    ones started before it, as the real one does."""

    def __init__(self) -> None:
        super().__init__()
        self.installed.append({"id": ACE, "type": "Music"})
        self.running = [{"model_id": m, "type": t, "port": 1} for m, t in
                        ((QWEN, "main"), (ZIMAGE, "image"), ("hexgrad/Kokoro-82M", "speech"))]
        self.wav = b""
        self.composed: list[dict] = []
        self.beside: list[set[str]] = []  # what ran while it composed
        self.music_status = 200
        self.music_hangs = False

    def names(self) -> set[str]:
        return {r["model_id"] for r in self.running}

    def run(self, model: str) -> None:
        super().run(model)
        while sum(SHARE.get(m, 0) for m in self.names()) > 100:
            self.running.remove(next(r for r in self.running if SHARE.get(r["model_id"], 0)))

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.path != boxes.MUSIC_PATH:
            return await super().handle_async_request(request)
        request.read()
        sent = json.loads(request.content)
        assert sent["model"] in self.names()
        self.composed.append(sent["config"])
        self.beside.append(self.names())
        if self.music_hangs:
            await asyncio.sleep(60)
        return httpx.Response(self.music_status, content=self.wav)


@pytest.fixture(scope="module")
def wav(tmp_path_factory) -> bytes:
    """Twelve seconds that are quiet, then loud from the sixth on."""
    path = tmp_path_factory.mktemp("music") / "m.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=f=330:d=12", "-af",
                    "volume='if(lt(t,6),0.05,1)':eval=frame", "-ac", "2", "-ar", "48000",
                    str(path)], check=True)  # fmt: skip
    return path.read_bytes()


@pytest.fixture
def tiiny(wav, fragmented, monkeypatch) -> ScoringTiiny:
    monkeypatch.setattr(boxes, "LOAD_POLL_S", 0.01)
    box = ScoringTiiny()
    box.wav, box.clip = wav, fragmented
    return box


@pytest.fixture
def config(config):
    return replace(config, video_timeout_s=10.0, video_poll_s=0.01, video_media_cache_s=0.0,
                   video_music_timeout_s=20.0)


async def film(client, headers=OWNER_LOGIN, **body):
    async with talk(client) as c:
        return await asyncio.wait_for(c.post(VIDEOS, headers=headers, json={
            "prompt": "a man walks through fire", "seconds": 2, **body}), 30)


async def tidied(app) -> None:
    await asyncio.wait_for(asyncio.gather(*app.state.boxes._tidying), 5)


def streams(clip: bytes, tmp_path) -> dict[str, dict]:
    path = tmp_path / "out.mp4"
    path.write_bytes(clip)
    said = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)],
                          check=True, capture_output=True).stdout  # fmt: skip
    return {s["codec_type"]: s for s in json.loads(said)["streams"]}


async def test_a_silent_film_gets_music_by_default_and_the_models_come_back(
        owner, own_door, tiiny, box_on, tmp_path):
    before = tiiny.names()
    response = await film(own_door)
    assert response.status_code == 200, response.text
    assert response.headers[boxes.MUSIC_HEADER] == "added"
    found = streams(response.content, tmp_path)
    assert found["video"]["codec_name"] == "mpeg4"  # copied, not encoded again
    assert found["audio"]["codec_name"] == "aac"
    assert abs(float(found["audio"]["duration"]) - 2) < 0.1
    (asked,) = tiiny.composed
    assert asked["caption"].startswith(boxes.MUSIC_STYLE) and asked["seconds_total"] == 20
    # The film's model made room, so the chat model stayed through the music.
    assert WAN not in tiiny.beside[0] and {QWEN, ACE} <= tiiny.beside[0]
    await tidied(owner)
    assert tiiny.names() == before
    released(owner)


async def test_the_music_can_be_named_or_refused(owner, own_door, tiiny, box_on, tmp_path):
    named = await film(own_door, music="joyful folk, fiddle")
    assert named.headers[boxes.MUSIC_HEADER] == "added"
    assert tiiny.composed[0]["caption"].startswith("joyful folk, fiddle, instrumental")
    await tidied(owner)
    silent = await film(own_door, music=False)
    assert "audio" not in streams(silent.content, tmp_path)
    assert boxes.MUSIC_HEADER not in silent.headers and len(tiiny.composed) == 1


@pytest.mark.parametrize("music", [3, None, ["x"], "x" * 301])
async def test_a_bad_music_field_is_refused_before_a_job_starts(owner, own_door, tiiny, box_on,
                                                                music):
    response = await film(own_door, music=music)
    assert (response.status_code, response.json()["error"]["code"]) == (400, "invalid_request")
    assert not made(tiiny)


@pytest.mark.parametrize("fault", ["refused", "not a wav", "hangs", "silence"])
async def test_music_that_fails_never_costs_the_film(owner, own_door, tiiny, box_on, tmp_path,
                                                     monkeypatch, fault):
    if fault == "refused":
        tiiny.music_status = 500
    elif fault == "not a wav":
        tiiny.wav = b"<html>"
    elif fault == "silence":
        tiiny.wav = tiiny.wav[:200] + b"\x00" * 400_000
    else:
        tiiny.music_hangs = True
        whole = boxes.BoxLane._scored
        monkeypatch.setattr(boxes.BoxLane, "_scored", lambda *a, **k: whole(
            *a[:8], 0.2, *a[9:], **k))  # fmt: skip
    before = tiiny.names()
    response = await film(own_door)
    assert response.status_code == 200
    assert response.headers[boxes.MUSIC_HEADER] == "failed"
    assert "audio" not in streams(response.content, tmp_path)
    await tidied(owner)
    assert tiiny.names() == before
    released(owner)


@pytest.mark.parametrize("without", ["model", "ffmpeg", "setting"])
async def test_nothing_is_stopped_when_no_music_can_be_made(owner, own_door, tiiny, box_on,
                                                            monkeypatch, without):
    if without == "model":
        tiiny.installed.pop()
    elif without == "ffmpeg":
        monkeypatch.setattr(boxes, "FFMPEG", "no-such-ffmpeg")
    else:
        monkeypatch.setattr(boxes, "_holds", lambda rows, model: False)
    response = await film(own_door)
    assert response.status_code == 200 and boxes.MUSIC_HEADER not in response.headers
    assert not [r for r in tiiny.seen if r.url.path.endswith("/stop")]
    assert WAN in tiiny.names()


async def test_a_film_with_its_own_sound_keeps_it(owner, own_door, tiiny, box_on, tmp_path):
    path = tmp_path / "loud.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=d=1:s=64x64:r=12", "-f",
                    "lavfi", "-i", "sine=d=1", "-c:v", "mpeg4", str(path)], check=True)
    tiiny.clip = path.read_bytes()
    response = await film(own_door)
    assert response.content == tiiny.clip and not tiiny.composed


async def test_the_model_that_drew_the_first_frame_does_not_come_back(owner, own_door, tiiny,
                                                                      box_on):
    tiiny.run(EDIT)
    response = await film(own_door)
    assert response.headers[boxes.MUSIC_HEADER] == "added"
    await tidied(owner)
    assert EDIT not in tiiny.names()


async def test_a_friend_gets_music_too(door, sharing_file, box_on, tiiny):
    sharing(sharing_file, tick={"videos": True})
    response = await film(door, headers=LOGIN)
    assert response.headers[boxes.MUSIC_HEADER] == "added"


async def test_the_listing_says_videos_get_music(owner, tiiny, box_on):
    async with talk(owner) as c:
        listed = (await within(c.get("/v1/models?shared=only", headers=OWNER))).json()["media"]
        assert listed["video"]["music"] is True
        tiiny.installed.pop()
        listed = (await within(c.get("/v1/models?shared=only", headers=OWNER))).json()["media"]
        assert "music" not in listed["video"]


def test_the_stretch_taken_grows_and_ends_loud():
    levels = [60.0] * 8 + [40.0, 42.0, 50.0, 58.0, 66.0, 70.0] + [70.0] * 6
    assert boxes.rising_stretch(levels, 6) == 9
    assert boxes.rising_stretch([50.0], 6) == 0  # shorter than the film
