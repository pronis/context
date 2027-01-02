"""Speech through the box lane: the owner's box speaks and transcribes for the owner's own
services and for the guests he lends the box to (`POST /v1/audio/speech`,
`POST /v1/audio/transcriptions`, OpenAI-shaped, the model and voice the owner's config).
"""

from __future__ import annotations

import base64
import json
import shutil
import struct
import subprocess

import httpx
import pytest

import tests.test_box_lane as lane
from context import boxes
from context.boxes import unglued
from context.guests import create_guest_app
from context.own import OwnerDoor
from tests.test_box_lane import BOX_IP, KEY, OWNER, Tiiny
from tests.test_guest_door import LOGIN, SHARING, talk, within

SPEECH = "/v1/audio/speech"
SYNTHESIZE = "/v1/synthesize"  # the box's native route; its OpenAI one fails for Kokoro
TRANSCRIBE = "/v1/audio/transcriptions"
TTS = "hexgrad/Kokoro-82M"
ASR = "Qwen/Qwen3-ASR-1.7B"
BACKGROUND = {"x-pronis-priority": "background"}


def pcm(rate: int = 16000, channels: int = 1, frames: int = 160) -> bytes:
    """A silent PCM wav with a real header, 16-bit."""
    data = b"\x00\x00" * channels * frames
    fmt = struct.pack("<HHIIHH", 1, channels, rate, rate * channels * 2, channels * 2, 16)
    return (b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVEfmt " + struct.pack("<I", 16)
            + fmt + b"data" + struct.pack("<I", len(data)) + data)


WAV = pcm()  # what the box hears as is: 16 kHz mono


class SpeakingTiiny(Tiiny):
    """The fake Tiiny with its speech routes, as the real one answered 2026-11-08: a model not
    running is a 404 until started, the OpenAI speech route fails for Kokoro, and the native
    one answers JSON with a base64 wav."""

    def __init__(self) -> None:
        super().__init__()
        self.running += [{"model_id": ASR, "type": "ASR", "port": 9004}]
        self.heard = "Bonjour, ceci est un essai."
        self.speakers = {"ff_siwis", "af_heart"}

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path not in (SPEECH, SYNTHESIZE, TRANSCRIBE):
            return await super().handle_async_request(request)
        request.read()
        self.seen.append(request)
        if request.headers.get("authorization") != f"Bearer {KEY}":
            return httpx.Response(401, json={"code": 401, "msg": "Unauthorized"})
        loaded = [r["model_id"] for r in self.running]
        if path == TRANSCRIBE:
            model = ASR if f'name="model"\r\n\r\n{ASR}'.encode() in request.content else "?"
        else:
            model = json.loads(request.content)["model"]
        if model not in loaded:
            return httpx.Response(404, json={"error": {"message": f'"{model}" is not loaded.',
                                                       "type": "model_not_found", "code": 404}})
        if path == SPEECH:
            return httpx.Response(500, json={"error": {
                "message": "The upstream TTS model failed.", "type": "model_error"}})
        if path == SYNTHESIZE:
            speaker = (json.loads(request.content).get("config") or {}).get("speaker")
            if speaker not in self.speakers:
                return httpx.Response(400, json={"error": {
                    "code": "invalid_request", "message": f"Unsupported speaker: {speaker}"}})
            return httpx.Response(200, json={
                "audio_data": base64.b64encode(WAV).decode(), "sample_rate": 24000,
                "duration": 1.0, "success": True, "error": None})
        # The real box hears only wav: a webm or mp3 clip comes back as an empty transcript.
        heard = self.heard if b"RIFF" in request.content and b"WAVE" in request.content else ""
        return httpx.Response(200, json={"text": heard})


@pytest.fixture
def tiiny() -> SpeakingTiiny:
    return SpeakingTiiny()


# The box lane's own fixtures, built on this module's speaking `tiiny`.
box_on, door, lent, llama, owner = lane.box_on, lane.door, lane.lent, lane.llama, lane.owner


def spoken(sent: httpx.Request) -> dict:
    return json.loads(sent.content)


# -- the owner's services ------------------------------------------------------


async def test_the_owner_hears_the_box_speak_with_the_configured_model_and_voice(
    owner, tiiny, box_on
):
    tiiny.run(TTS)
    async with talk(owner) as c:
        response = await within(c.post(SPEECH, headers=OWNER, json={
            "model": "tts-1", "input": "Bonjour", "voice": "nova", "response_format": "mp3"}))
    assert response.status_code == 200
    # The box makes wav whatever format is asked; the answer says so.
    assert response.content == WAV
    assert response.headers["content-type"] == "audio/wav"
    (sent,) = [r for r in tiiny.seen if r.url.path in (SPEECH, SYNTHESIZE)]
    assert sent.url.path == SYNTHESIZE
    assert spoken(sent) == {"model": TTS, "text": "Bonjour", "config": {"speaker": "ff_siwis"}}
    assert sent.headers["authorization"] == f"Bearer {KEY}"


@pytest.mark.parametrize(("asked", "voice"), [("nova", "af_heart"), ("bm_george", "bm_george")])
async def test_an_english_text_is_read_by_an_english_voice(owner, tiiny, box_on, asked, voice):
    tiiny.run(TTS)
    tiiny.speakers = {"ff_siwis", "af_heart", "bm_george"}
    async with talk(owner) as c:
        response = await within(c.post(SPEECH, headers=OWNER, json={
            "input": "You have two things today.", "voice": asked}))
    assert response.status_code == 200
    (sent,) = [r for r in tiiny.seen if r.url.path == SYNTHESIZE]
    assert spoken(sent)["config"] == {"speaker": voice}


async def test_a_voice_the_box_does_not_have_is_its_refusal(owner, tiiny, box_on):
    tiiny.run(TTS)
    tiiny.speakers = {"af_heart"}
    async with talk(owner) as c:
        response = await within(c.post(SPEECH, headers=OWNER, json={"input": "Bonjour"}))
    assert response.status_code == 400
    assert "Unsupported speaker" in response.json()["error"]["message"]


async def test_a_voice_model_not_running_is_started_then_speaks(owner, tiiny, box_on):
    async with talk(owner) as c:
        response = await within(c.post(SPEECH, headers=OWNER, json={"input": "Salut"}))
    assert response.status_code == 200 and response.content == WAV
    assert any(r.url.path.endswith("/launch") and "Kokoro" in r.url.path for r in tiiny.seen)
    # A voice model starts beside the chat model; nothing running is stopped for it.
    assert not any(r.url.path.endswith("/stop") for r in tiiny.seen)


async def test_the_owner_gets_a_transcript_and_the_box_gets_the_configured_model(
    owner, tiiny, box_on
):
    async with talk(owner) as c:
        response = await within(c.post(TRANSCRIBE, headers=OWNER, data={"model": "whisper-1"},
                                       files={"file": ("clip.wav", WAV, "audio/wav")}))
    assert response.status_code == 200
    assert response.json() == {"text": "Bonjour, ceci est un essai."}
    (sent,) = [r for r in tiiny.seen if r.url.path == TRANSCRIBE]
    assert WAV in sent.content
    assert f'name="model"\r\n\r\n{ASR}'.encode() in sent.content
    assert b'name="response_format"\r\n\r\njson' in sent.content
    assert b'name="language"' not in sent.content  # left to the box to guess


async def test_the_language_asked_for_reaches_the_box(owner, tiiny, box_on):
    async with talk(owner) as c:
        response = await within(c.post(TRANSCRIBE, headers=OWNER, data={"language": "nl"},
                                       files={"file": ("clip.wav", WAV, "audio/wav")}))
    assert response.status_code == 200
    (sent,) = [r for r in tiiny.seen if r.url.path == TRANSCRIBE]
    assert b'name="language"\r\n\r\nnl' in sent.content


async def test_a_language_that_is_not_a_code_is_refused_before_the_box(owner, tiiny, box_on):
    async with talk(owner) as c:
        response = await within(c.post(TRANSCRIBE, headers=OWNER,
                                       data={"language": 'nl"\r\nname="model"'},
                                       files={"file": ("clip.wav", WAV, "audio/wav")}))
    assert response.status_code == 400
    assert not [r for r in tiiny.seen if r.url.path == TRANSCRIBE]


def webm() -> bytes:
    """A one-second clip in the browser's recording format (MediaRecorder: webm/opus)."""
    return subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=f=440:d=1", "-c:a", "libopus",
         "-f", "webm", "pipe:1"], capture_output=True, check=True).stdout  # fmt: skip


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg is not installed")
async def test_a_browser_recording_reaches_the_box_as_wav(owner, tiiny, box_on):
    async with talk(owner) as c:
        response = await within(c.post(TRANSCRIBE, headers=OWNER,
                                       files={"file": ("recording.webm", webm(), "audio/webm")}))
    assert response.json() == {"text": "Bonjour, ceci est un essai."}
    (sent,) = [r for r in tiiny.seen if r.url.path == TRANSCRIBE]
    assert b'filename="recording.wav"' in sent.content
    assert b"Content-Type: audio/wav" in sent.content or b"content-type: audio/wav" in sent.content


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg is not installed")
async def test_a_wav_at_another_rate_reaches_the_box_at_16_khz_mono(owner, tiiny, box_on):
    # tiiny: a 48 kHz wav passed through untouched came back as Chinese (seen 2026-11-09).
    async with talk(owner) as c:
        response = await within(c.post(TRANSCRIBE, headers=OWNER,
                                       files={"file": ("clip.wav", pcm(48000, 2), "audio/wav")}))
    assert response.status_code == 200
    (sent,) = [r for r in tiiny.seen if r.url.path == TRANSCRIBE]
    at = sent.content.index(b"WAVEfmt ") + 12
    assert struct.unpack("<HHI", sent.content[at:at + 8]) == (1, 1, 16000)


async def test_a_clip_that_is_not_audio_is_refused_before_the_box(owner, tiiny, box_on):
    async with talk(owner) as c:
        response = await within(c.post(TRANSCRIBE, headers=OWNER,
                                       files={"file": ("x.webm", b"not audio", "audio/webm")}))
    assert response.status_code == 415
    assert not [r for r in tiiny.seen if r.url.path == TRANSCRIBE]


async def test_without_ffmpeg_a_recording_is_refused_with_the_fix(owner, tiiny, box_on,
                                                                   monkeypatch):
    monkeypatch.setattr(boxes, "FFMPEG", "ffmpeg-not-installed-here")
    async with talk(owner) as c:
        response = await within(c.post(TRANSCRIBE, headers=OWNER,
                                       files={"file": ("r.webm", b"\x1aE\xdf\xa3", "audio/webm")}))
    assert response.status_code == 503
    assert "ffmpeg" in response.json()["error"]["message"]
    assert not [r for r in tiiny.seen if r.url.path == TRANSCRIBE]


async def test_the_box_glued_partials_are_dropped_from_a_transcript(owner, tiiny, box_on):
    tiiny.heard = ("Reminds me to call Nicholas tomorrow morning.Remind me to call Nicholas "
                   "tomorrow morning about the pocket lab.")  # fmt: skip
    async with talk(owner) as c:
        response = await within(c.post(TRANSCRIBE, headers=OWNER,
                                       files={"file": ("clip.wav", WAV, "audio/wav")}))
    assert response.json() == {
        "text": "Remind me to call Nicholas tomorrow morning about the pocket lab."
    }


@pytest.mark.parametrize(
    ("heard", "kept"),
    [
        # Seen on the real box 2026-11-08 (English clips; French came back clean).
        ("Reminds me to call Nicholas tomorrow morning.Remind me to call Nicholas tomorrow "
         "morning about the pocket lab.",
         "Remind me to call Nicholas tomorrow morning about the pocket lab."),
        ("Remind me to call Nicholas tomorrow morning.About the pocket lab.Remind me to call "
         "Nicholas tomorrow morning about the pocket lab.",
         "Remind me to call Nicholas tomorrow morning about the pocket lab."),
        # A partial cut mid-sentence, so no full stop before the final (French, seen 2026-11-08).
        ("Bonjour. Ceci vient deBonjour, ceci vient du moteur de l'application.",
         "Bonjour, ceci vient du moteur de l'application."),
        # A capital inside a word is not a glued partial.
        ("My iPhone broke and I cried.", "My iPhone broke and I cried."),
        ("We ate at McDonald and then at McDonald again.",
         "We ate at McDonald and then at McDonald again."),
        ("Bonjour, ceci est un essai. Une deuxième phrase.",
         "Bonjour, ceci est un essai. Une deuxième phrase."),
        # Glued but unrelated: nothing is dropped.
        ("I went home.Then the cat slept.", "I went home.Then the cat slept."),
        ("  Version 2.0 is out.  ", "Version 2.0 is out."),
        ("", ""),
    ],
)  # fmt: skip
def test_unglued_keeps_the_final_only_when_the_earlier_pieces_were_its_partials(heard, kept):
    assert unglued(heard) == kept


@pytest.mark.parametrize(
    ("path", "kwargs", "status"),
    [
        (SPEECH, {"json": {"input": ""}}, 400),
        (SPEECH, {"json": {"input": "x" * 4001}}, 413),
        (SPEECH, {"json": {"input": "x", "response_format": "exe"}}, 400),
        (SPEECH, {"content": b"not json"}, 400),
        (TRANSCRIBE, {"data": {"model": "x"}}, 400),
        (TRANSCRIBE, {"content": b"plain", "headers": {"content-type": "text/plain"}}, 400),
    ],
)
async def test_a_bad_speech_request_is_refused_before_the_box(
    owner, tiiny, box_on, path, kwargs, status
):
    headers = {**OWNER, **kwargs.pop("headers", {})}
    async with talk(owner) as c:
        response = await within(c.post(path, headers=headers, **kwargs))
    assert response.status_code == status
    assert not [r for r in tiiny.seen if r.url.path in (SPEECH, SYNTHESIZE, TRANSCRIBE)]


async def test_speech_needs_a_local_token(owner, tiiny, box_on):
    async with talk(owner) as c:
        for path in (SPEECH, TRANSCRIBE):
            response = await within(c.post(path, json={"input": "x"}))
            assert response.status_code == 401
    assert not [r for r in tiiny.seen if r.url.path in (SPEECH, SYNTHESIZE, TRANSCRIBE)]


async def test_an_unplugged_box_says_so(owner, box_on, tiiny):
    box_on(url="http://172.16.9.9")
    async with talk(owner) as c:
        response = await within(c.post(SPEECH, headers=OWNER, json={"input": "x"}))
    assert response.status_code == 502
    assert "plugged in" in response.json()["error"]["message"]


# -- guests ------------------------------------------------------------------


async def test_a_guest_the_box_is_lent_to_hears_it_and_is_transcribed(door, lent, tiiny):
    tiiny.run(TTS)
    async with talk(door) as g:
        heard = await within(g.post(SPEECH, headers=LOGIN, json={"input": "Bonjour"}))
        said = await within(g.post(TRANSCRIBE, headers=LOGIN,
                                   files={"file": ("clip.wav", WAV, "audio/wav")}))
    assert heard.status_code == 200 and heard.content == WAV
    assert said.json() == {"text": "Bonjour, ceci est un essai."}
    assert all("tailscale-user-login" not in r.headers for r in tiiny.seen)


async def test_speech_and_transcription_share_one_daily_media_count(
    door, lent, tiiny, sharing_file
):
    tiiny.run(TTS)
    sharing_file.write_text(json.dumps({**json.loads(sharing_file.read_text()), "daily_media": 2}))
    async with talk(door) as g:
        first = await within(g.post(SPEECH, headers=LOGIN, json={"input": "Bonjour"}))
        second = await within(g.post(TRANSCRIBE, headers=LOGIN,
                                     files={"file": ("clip.wav", WAV, "audio/wav")}))
        third = await within(g.post(SPEECH, headers=LOGIN, json={"input": "Bonjour"}))

    assert [first.status_code, second.status_code, third.status_code] == [200, 200, 429]
    assert third.json()["error"]["code"] == "daily_media_cap"
    assert door.state.usage.spent_today(LOGIN["tailscale-user-login"]) == 0


async def test_the_owners_own_speech_is_never_counted(owner, tiiny, box_on, sharing_file):
    tiiny.run(TTS)
    async with talk(owner) as c:
        done = [await within(c.post(SPEECH, headers=OWNER, json={"input": "x"})) for _ in range(3)]

    assert [r.status_code for r in done] == [200] * 3


async def test_a_guest_gets_no_speech_when_the_box_is_not_lent(door, box_on, tiiny, sharing_file):
    sharing_file.write_text(json.dumps(SHARING))
    async with talk(door) as g:
        response = await within(g.post(SPEECH, headers=LOGIN, json={"input": "x"}))
    assert response.status_code == 403
    assert not [r for r in tiiny.seen if r.url.path in (SPEECH, SYNTHESIZE)]


async def test_a_stranger_gets_no_speech(door, lent, tiiny):
    async with talk(door) as g:
        nobody = await within(g.post(SPEECH, json={"input": "x"}))
        stranger = await within(g.post(SPEECH, json={"input": "x"},
                                       headers={"tailscale-user-login": "who@github"}))
    assert (nobody.status_code, stranger.status_code) == (401, 403)
    assert not [r for r in tiiny.seen if r.url.path in (SPEECH, SYNTHESIZE)]


async def test_the_owner_from_another_box_is_transcribed_with_sharing_off(
    owner, tiiny, box_on, tailnet_status
):
    tailnet_status.update({"Self": {"DNSName": "hai.tail1234.ts.net.", "UserID": 1},
                           "User": {"1": {"LoginName": "Owner@github"}}})  # fmt: skip
    s = owner.state
    door = create_guest_app(s.config, s.gate, s.client, boxes=s.boxes,
                            owner=OwnerDoor(s.config, s.gate, s.client, s.boxes, s.tailnet))
    async with talk(door) as c:
        response = await within(c.post(TRANSCRIBE, data={"model": "whisper-1"},
                                       headers={"tailscale-user-login": "Owner@github"},
                                       files={"file": ("clip.wav", WAV, "audio/wav")}))
    assert response.json() == {"text": "Bonjour, ceci est un essai."}
    (sent,) = [r for r in tiiny.seen if r.url.path == TRANSCRIBE]
    assert f'name="model"\r\n\r\n{ASR}'.encode() in sent.content


def test_the_fake_box_is_on_the_usb_range():
    assert BOX_IP.startswith("172.")


@pytest.mark.parametrize(("marks", "person"), [({}, True), (BACKGROUND, False)])
async def test_speech_skips_the_box_rest_only_for_a_person(owner, tiiny, box_on, marks, person,
                                                           monkeypatch):  # fmt: skip
    """A clip counts as the owner's only when a person sent it, as a chat does: a job marked
    background takes the box's full rest (2026-12-12, nothing counts as him by default)."""
    tiiny.run(TTS)
    asked = spy_slot(owner, monkeypatch)
    async with talk(owner) as c:
        response = await within(c.post(SPEECH, headers={**OWNER, **marks},
                                       json={"input": "Bonjour"}))  # fmt: skip
    assert response.status_code == 200
    assert asked == [person]


def spy_slot(app, monkeypatch) -> list[bool]:
    """Each `person` the box lane's slot was taken with."""
    lane_ = app.state.boxes
    asked: list[bool] = []
    real = lane_.slot

    async def slot(box, front=False, person=False):
        asked.append(person)
        return await real(box, front, person)

    monkeypatch.setattr(lane_, "slot", slot)
    return asked

