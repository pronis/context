"""The box lane: a model on the owner's own inference box, plugged into this one by USB.

A chat naming `box/<name>/<model>` goes to the box `<name>` in `boxes.json`, after everything
this proxy does for any request, the way `shared/<name>/<model>` goes to a friend
(remotes.py). Unlike a friend's box, a box is the owner's own hardware on a point-to-point
USB link, so it counts as local: no redaction, no egress row, privacy mode lets it through.
That holds only for an address on the USB link, so `boxes.json` takes nothing else (D.105).

A box answers one request at a time, so it has a `Gate` of its own: owner requests to it hold
guests back as owner requests to this box's card do. Its key is a file beside the llama key,
read per call, and goes to that box alone.

The box today is a Tiiny AI Pocket Lab. Its HTTP contract was first read from third-party
clients' source (docs/plans/2026-10-30-sharing-inference.md, chunk 8), then checked on a real
unit with `machine/scripts/tiiny_probe.py` on 2026-11-08 (memoryfield "Tiiny HTTP contract").
A comment marked `tiiny:` is a reading of the box; two the unit has not shown yet are the busy
code (it queued a second request instead) and a start that does not fit the NPU.
"""

from __future__ import annotations

import array
import asyncio
import base64
import binascii
import contextlib
import email.parser
import email.policy
import functools
import hashlib
import ipaddress
import json
import logging
import math
import os
import random
import re
import shutil
import struct
import sys
import tempfile
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote, urlsplit

import httpx
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from context import pronis
from context.gate import Pace
from context.guests import (
    Gate,
    ReleasingStream,
    cuttable,
    named,
    named_frames,
    read_body,
    read_sharing,
    stop_read,
)
from context.pictures import DEFAULT_MAX_SIDE, PictureError, b64_len, read_picture
from context.remotes import tailnet_url
from context.thinking import StreamFailed, gather, sse_lines
from context.voices import voice_for

logger = logging.getLogger(__name__)
DEFAULT_BOXES_FILE = "~/.config/pronis/boxes.json"
DEFAULT_KEY_DIR = "~/.config/pronis/credentials"
# The chat model each box last ran, so the guest door still lends it while the box is idle.
DEFAULT_LAST_FILE = "~/.local/state/pronis/box-last.json"
# What each box ran before a guest allowed to pick its model swapped it (`wake`), put back after.
DEFAULT_SWAP_FILE = "~/.local/state/pronis/box-swapped.json"
#: When each box's rest ends (epoch seconds), so a restart right after long work, which is when
#: git_sync's restart lands (a bench just ended), does not wipe the rest that keeps it cool.
DEFAULT_REST_FILE = "~/.local/state/pronis/box-rest.json"
RESTORE_POLL_S = 30.0
PREFIX = "box/"
#: A chat naming this answers on the model running on the owner's box, else on this box's own
#: model: "whichever local model is loaded", for a caller that does not mind which (a job).
ANY_LOCAL = "any-local"
NAME = re.compile(r"^[a-z0-9][a-z0-9-]{0,31}$")
# The range a Tiiny's USB link takes (a /30 per device); a LAN address is refused, since its
# plain HTTP would carry prompts and the key across a shared network.
USB_NET = ipaddress.ip_network("172.16.0.0/12")
# tiiny: a busy box answers HTTP 200 with this code and no `choices`.
BUSY_CODE = 150004
CALL_TIMEOUT = httpx.Timeout(None, connect=5.0)
# A box on the menu or behind the door must not hold either up when it is unplugged.
LIST_TIMEOUT = httpx.Timeout(3.0, connect=1.5)
# tiiny: every route answers 502 for its first minutes after power-on, then serves with no
# login (seen 2026-11-09), and also until `tiiny login` after a reboot (seen 2026-11-08); the
# two look the same from here, so the owner is told to wait before unlocking.
NOT_READY = ("is starting up or locked; give it a few minutes, then run `tiiny login` in a "
             "terminal if it still says this")
LOAD_SECONDS = 240.0
LOAD_POLL_S = 2.0
# tiiny: the catalogue marks the model types that chat; anything else (images, OCR, speech)
# is left off the menu.
CHAT_TYPES = frozenset({"main", "chat", "llm", "text"})
# Speech, a line of text and a clip at most. tiiny: its OpenAI `/v1/audio/speech` answers 500
# "The upstream TTS model failed" for Kokoro and its native `/v1/synthesize` (what `tiiny run tts`
# calls) speaks, the voice under `config.speaker`, a base64 wav in JSON (seen 2026-11-08).
SPEECH_PATH = "/v1/audio/speech"
SYNTHESIZE_PATH = "/v1/synthesize"
TRANSCRIBE_PATH = "/v1/audio/transcriptions"
# tiiny: Z-Image-Turbo answers raw PNG bytes. Width and height are multiples of 16 and
# ceil_to_32(w/16 * h/16) <= 9216 (seen 2026-11-11); 512x512 takes ~9 s, 1024x1024 ~52 s.
IMAGE_PATH = "/v1/image/generate"
# How often a friend waiting for a picture or a video is checked to still be there.
HUNG_UP_POLL_S = 2.0
IMAGE_TIMEOUT = httpx.Timeout(180.0, connect=5.0)
MAX_IMAGE_BODY = 16 * 1024
MAX_IMAGE_PROMPT = 2000
MAX_IMAGE_CELLS = 9216
# tiiny: Qwen-Image-2.1 draws from pictures (`images`, data URIs). Width and height are multiples
# of 32 and ceil_to_32(w/16 * h/16) <= 16896. The plain route is cut at 600 s, so the streamed
# one is read to its `completed` event; with no preview steps it says nothing in between.
IMAGE_EDIT_PATH = "/v1/image/generate/stream"
IMAGE_EDIT_TIMEOUT = httpx.Timeout(1200.0, connect=5.0)
MAX_IMAGE_EDIT_CELLS = 16896
IMAGE_EDIT_STEPS = 40
MAX_IMAGE_PICTURES = 10
DEFAULT_IMAGE_EDIT_SIZE = "1024x1024"
NO_EDIT_MODEL = ("No model that draws from pictures is installed on the box; describe the picture "
                 "in words, or install one in the TiinyOS model store.")
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
# tiiny: `docs/plans/reference/tiiny-video-api.md`. An async job: POST /v1/videos, poll
# GET /v1/videos/{id} until `completed` or `failed`, GET its /content (an MP4), then DELETE it.
# The model must be running; a size outside `/v1/video/info`'s canvases is refused.
VIDEO_PATH = "/v1/videos"
VIDEO_INFO_PATH = "/v1/video/info"
VIDEO_CALL_TIMEOUT = httpx.Timeout(60.0, connect=5.0)
MAX_VIDEO_BODY = 16 * 1024
# The job statuses that mean the box is still at it; any other but `completed` ends the job.
VIDEO_RUNNING = frozenset({"queued", "in_progress"})
DEFAULT_VIDEO_IMAGE_MAX_BYTES = 10 * 1024 * 1024
VIDEO_PICTURE_FIELDS = ("image", "last_frame")


def video_body_cap(image_max_bytes: int) -> int:
    """The most a video request may be: the prompt and its fields, plus a first and a last
    picture at their limit as base64 text (and their JSON quoting and URI prefix)."""
    return MAX_VIDEO_BODY + len(VIDEO_PICTURE_FIELDS) * (b64_len(image_max_bytes) + 64)


async def read_image_request(request: Request, image_max_bytes: int
                             ) -> tuple[bytes, dict] | Response:  # fmt: skip
    """An image request's bytes and its JSON, or the refusal: as large as a video's when it
    carries pictures, `MAX_IMAGE_BODY` when it does not."""
    if isinstance(raw := await read_body(request, video_body_cap(image_max_bytes)), Response):
        return raw
    try:
        asked = json.loads(raw)
    except ValueError:
        asked = None
    if len(raw) > MAX_IMAGE_BODY and not (isinstance(asked, dict) and asked.get("images")):
        return _error(413, f"the request is over {MAX_IMAGE_BODY} bytes", "too_large")
    if not isinstance(asked, dict):
        return _error(400, "expected a JSON body with the text as `prompt`", "invalid_request")
    return raw, asked


def _edited_png(stream: str) -> bytes:
    """The picture of an edit's event stream (its `completed` event), or b"" when it has none."""
    for event in stream.replace("\r\n", "\n").split("\n\n"):
        lines = event.split("\n")
        if not any(line.replace(" ", "") == "event:completed" for line in lines):
            continue
        try:
            data = json.loads("".join(line[5:] for line in lines if line.startswith("data:")))
            return base64.b64decode(data["image"].partition(",")[2], validate=True)
        except (ValueError, KeyError, TypeError, AttributeError, binascii.Error):
            return b""
    return b""


def _combination_words(entry: object) -> set[str]:
    """The inputs one `media_combinations` entry names: a list of strings, or one string such
    as "image+last_frame". Wan2.2 on a Tiiny lists `[[], ["image"]]` (2027-01-02); the other
    spellings come from TiinyOS's docs."""
    parts = entry if isinstance(entry, list | tuple) else [entry]
    return {w for p in parts if isinstance(p, str) for w in re.split(r"[^a-z0-9_]+", p.lower())}


def video_inputs(info: dict | None) -> dict[str, bool]:
    """Which pictures the box's video model takes, from its `/v1/video/info` (None: unreadable)."""
    if info is None:
        return {"first_frame": False, "last_frame": False}
    combos = (info.get("inputs") or {}).get("media_combinations") if isinstance(
        info.get("inputs"), dict) else None  # fmt: skip
    words = [_combination_words(c) for c in combos] if isinstance(combos, list) and combos else []
    nested = info.get("conditioning")
    keyframes = info.get(
        "max_keyframes", nested.get("max_keyframes") if isinstance(nested, dict) else None)
    return {
        "first_frame": not words or any({"image", "first_frame"} & w for w in words),
        "last_frame": any("last_frame" in w for w in words) or (
            isinstance(keyframes, int) and not isinstance(keyframes, bool) and keyframes >= 2),
    }


def _canvases_of(info: dict | None) -> set[tuple[int, int]] | None:
    try:
        found = {(r["width"], r["height"]) for r in info["canvases"]}
    except (KeyError, TypeError):
        return None
    sane = all(isinstance(d, int) and not isinstance(d, bool) for wh in found for d in wh)
    return found if found and sane else None


def _max_seconds(info: dict | None) -> float | None:
    """The longest clip the box's model makes, from its frames and rate; None when unsaid."""
    try:
        most, fps = info["frames"]["max"], info["fps"]
        return round((most - 1) / fps, 2) if most > 1 and fps > 0 else None
    except (KeyError, TypeError):
        return None


def video_limits(info: dict | None) -> dict:
    """What the box's video model can make, for the model that asks: only what the box said."""
    found = {}
    if canvases := _canvases_of(info):
        found["sizes"] = [f"{w}x{h}" for w, h in sorted(canvases, reverse=True)]
    if (seconds := _max_seconds(info)) is not None:
        found["seconds"] = seconds
    if isinstance(info, dict) and isinstance(audio := info.get("audio"), dict):
        found["audio"] = bool(audio.get("channels"))
    return found


def _nearest_canvas(canvases: set[tuple[int, int]] | None, width: int, height: int) -> str | None:
    """The canvas whose aspect ratio is closest to a picture's (a tie: the larger area), among
    those the door would accept; None when there is none."""
    fits = [(w, h) for w, h in canvases or () if w >= 64 and h >= 64 and w % 16 == 0
            and h % 16 == 0 and w * h <= MAX_VIDEO_AREA]  # fmt: skip
    if not fits:
        return None
    w, h = min(fits, key=lambda c: (abs(math.log(c[0] / c[1] / (width / height))), -c[0] * c[1]))
    return f"{w}x{h}"


def _video_canvas(size: object) -> tuple[int, int] | None:
    """`size` ("WxH") as the door accepts it, else None."""
    match = _SIZE.fullmatch(size) if isinstance(size, str) else None
    w, h = (int(g) for g in match.groups()) if match else (0, 0)
    ok = w >= 64 and h >= 64 and w % 16 == 0 and h % 16 == 0 and w * h <= MAX_VIDEO_AREA
    return (w, h) if ok else None


MAX_VIDEO_PROMPT = 2000
NO_VIDEO_MODEL = "No video model is installed on the box; install one in the TiinyOS model store."
# tiiny: the catalogue statuses a video model is picked by, best first. `not_downloaded` is the
# store's, not the box's; `error` is used only when nothing else is installed (it may recover
# once launched), and never for a download that stopped (`_download_failed`).
VIDEO_STATUS_ORDER = ("running", "loading", "downloaded", "error")
# The default canvas is also the largest: a bigger one is refused when the box's canvases
# cannot be read, and a clip is at most this long.
DEFAULT_VIDEO_SIZE = "1280x704"
DEFAULT_VIDEO_SECONDS = 5
# tiiny: the largest canvas a store model makes (SANA-Video 2.5 makes this one alone).
MAX_VIDEO_AREA = 1344 * 768
MAX_VIDEO_SECONDS = 10
# tiiny: ACE-Step composes a WAV from a description, 20 s of it in about 40 s (seen 2027-01-02). A
# film takes the stretch that grows the most, so it gets a rise and not an intro.
MUSIC_PATH = "/v1/music/generate/wav"
MUSIC_SECONDS = 20
MAX_MUSIC_STYLE = 300
# The owner's pick among three for a first film (2027-01-02): what a video gets when nobody asks
# for another mood.
MUSIC_STYLE = ("cinematic film score, quiet opening, solo cello melody over soft choir pads, low "
               "pulsing drum, slow crescendo with full orchestra")
# Says on the MP4's answer whether the music asked for is in it: `added` or `failed`.
MUSIC_HEADER = "x-pronis-music"
SOUND_TRACK = re.compile(rb"hdlr.{8}soun", re.DOTALL)  # an MP4 that has sound already
_SIZE = re.compile(r"(\d{1,5})x(\d{1,5})")
SPEECH_TIMEOUT = httpx.Timeout(120.0, connect=5.0)
MAX_SPEECH_CHARS = 4000
MAX_AUDIO_BYTES = 25 * 1024 * 1024  # OpenAI's own limit for a transcription upload
SPEECH_FORMATS = frozenset({"mp3", "wav", "opus", "aac", "flac", "pcm"})
VOICE_START_S = 60.0  # speech: its callers leave after two minutes at most
# A Tiiny starts one model in very different times: Z-Image in 8 s or 97, ACE-Step in 47 or 172.
DRAW_START_S = LOAD_SECONDS
# How often a box that is slow to answer a listing, a stop or a start is asked again.
BOX_TRIES = 3
FFMPEG = "ffmpeg"
CONVERT_TIMEOUT_S = 60.0
# A sentence end, or a word cut short, run straight into a capitalised word.
_GLUED = re.compile(r"(?<=[.!?])(?=[A-ZÀ-ÖØ-Þ])|(?<=[a-zß-öø-ÿ])(?=[A-ZÀ-ÖØ-Þ][a-zß-öø-ÿ])")
# Share of the earlier pieces' words the final transcript must hold for them to be partials.
PARTIAL_OVERLAP = 0.6
# The Tiiny's Qwen3.6-35B-A3B crashed on a chat holding two images, twice on 2026-11-09, and
# took the model down for everyone; a chat with more is read one image per request first.
IMAGE_NOTE_TOKENS = 400
DESCRIBED_MAX = 64


REST_MAX_S = 300.0  # the default `rest_max_s`
PERSON_RUN_S = 180.0  # the default `person_run_s`: an agent turn's calls, about 3 minutes


@dataclass(frozen=True)
class Box:
    name: str
    url: str
    host: str = ""  # a Host header the box routes on, when its gateway needs one
    # The rest after each request (`Pace.take`): at least `pause_s` seconds, and `rest_ratio`
    # times as long as the box worked. surface writes both into a box it finds.
    pause_s: float = 0.0
    rest_ratio: float = 0.0
    # A person (the owner, a guest) waits only `person_rest_ratio` of that rest, at most
    # `person_rest_max_s`; the rest of it comes after their request. By default they wait it all.
    person_rest_ratio: float = 1.0
    person_rest_max_s: float = float("inf")
    # A person's calls in a row skip the rest between them, the rest coming after the run,
    # while the box has worked under `person_run_s` seconds since it last rested in full.
    person_run_s: float = PERSON_RUN_S
    # No rest, carried part included, runs past `rest_max_s` seconds (the owner, 2026-12-12:
    # the box needs no more than five minutes).
    rest_max_s: float = REST_MAX_S
    # "tiiny": the Tiiny's USB link and its own routes. "openai": a computer on the tailnet
    # running only an OpenAI-compatible server, spoken to with `/v1/models` and chat alone.
    kind: str = "tiiny"


KINDS = ("tiiny", "openai")
MAX_PAUSE_S = 600.0
MAX_REST_RATIO = 10.0
MAX_PERSON_REST_S = 86400.0


def _rest(entry: dict, key: str, most: float, absent: float = 0.0) -> float | None:
    """A rest setting as a number in range; None when it is wrong, which removes the box."""
    if key not in entry:
        return absent
    value = entry[key]
    if isinstance(value, bool) or not isinstance(value, int | float) or not 0 <= value <= most:
        return None
    return float(value)


def boxes_path() -> Path:
    return Path(pronis.env("PRONIS_BOXES_FILE", DEFAULT_BOXES_FILE)).expanduser()


def key_path(name: str) -> Path:
    base = Path(pronis.env("PRONIS_BOX_KEY_DIR", DEFAULT_KEY_DIR)).expanduser()
    return base / f"box-{name}"


def last_path() -> Path:
    return Path(pronis.env("PRONIS_BOX_LAST_FILE", DEFAULT_LAST_FILE)).expanduser()


def read_last() -> dict[str, dict]:
    """box name -> {"model", "window"} of the chat model it last ran; {} when none was seen."""
    try:
        raw = json.loads(last_path().read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    return {k: v for k, v in raw.items()
            if isinstance(v, dict) and isinstance(v.get("model"), str)} \
        if isinstance(raw, dict) else {}  # fmt: skip


def rest_path() -> Path:
    return Path(pronis.env("PRONIS_BOX_REST_FILE", DEFAULT_REST_FILE)).expanduser()


def read_rest() -> dict[str, float]:
    """box name -> when its rest ends, epoch seconds; an unreadable file is logged and read as
    none, so a damaged file never stops the proxy from booting."""
    try:
        raw = json.loads(rest_path().read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        logger.warning("could not read %s; boxes start rested", rest_path(), exc_info=True)
        return {}
    if not isinstance(raw, dict):
        return {}
    return {k: float(v) for k, v in raw.items()
            if isinstance(v, int | float) and not isinstance(v, bool)}  # fmt: skip


def write_rest(name: str, until: float) -> None:
    kept = {n: t for n, t in read_rest().items() if n != name and t > time.time()}
    kept[name] = until
    path = rest_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(kept), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:  # the rest still holds in memory; only a restart would forget it
        logger.warning("could not write %s", path, exc_info=True)


def swap_path() -> Path:
    return Path(pronis.env("PRONIS_BOX_SWAP_FILE", DEFAULT_SWAP_FILE)).expanduser()


def read_swapped() -> dict[str, dict]:
    """box name -> {"before": [{"id", "chat"}], "restore_s"} for each box a guest swapped; a
    file that is missing or unreadable is none (the box then keeps what it runs)."""
    try:
        raw = json.loads(swap_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    return {k: v for k, v in raw.items()
            if isinstance(v, dict) and isinstance(v.get("before"), list)}  # fmt: skip


def _write_swapped(swapped: dict[str, dict]) -> None:
    path = swap_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(swapped), encoding="utf-8")
    tmp.replace(path)


def _write_last(last: dict[str, dict]) -> None:
    path = last_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(last), encoding="utf-8")
    os.replace(tmp, path)


def box_key(name: str) -> str:
    """The box's key, or "" when none was saved. Read per call, like the llama key."""
    try:
        return key_path(name).read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return ""


def usb_url(raw: object) -> str | None:
    """The URL rebuilt from its address and port, or None unless it is plain HTTP to an IPv4
    address on the USB range. Rebuilt, as remotes.py does, so nothing else rides on it."""
    if not isinstance(raw, str):
        return None
    try:
        parts = urlsplit(raw.strip())
        port = parts.port
        address = ipaddress.ip_address(parts.hostname or "")
    except ValueError:
        return None
    if parts.scheme != "http" or parts.username or parts.password or address not in USB_NET:
        return None
    if parts.path not in ("", "/") or parts.query or parts.fragment:
        return None
    return f"http://{address}" + (f":{port}" if port else "")


# OpenAI's `language` (ISO 639-1, "nl") or a language name: only letters reach the box.
_LANGUAGE = re.compile(r"[A-Za-z]{2,20}(-[A-Za-z]{2,4})?")
_HOST = re.compile(r"^[a-z0-9-]+(\.[a-z0-9-]+)*$")


def read_boxes(path: Path | None = None) -> dict[str, Box]:
    """name -> Box, as far as `boxes.json` is usable, read on every call. Anything wrong can
    only remove a box."""
    try:
        raw = json.loads((path or boxes_path()).read_text())
    except (OSError, ValueError):
        return {}
    entries = raw.get("boxes") if isinstance(raw, dict) else None
    if not isinstance(entries, dict):
        return {}
    found: dict[str, Box] = {}
    for name, entry in entries.items():
        if not (isinstance(name, str) and NAME.match(name) and isinstance(entry, dict)):
            continue
        kind = entry.get("kind", "tiiny")
        if kind not in KINDS:
            continue
        url = (tailnet_url if kind == "openai" else usb_url)(entry.get("url"))
        host = entry["host"] if isinstance(entry.get("host"), str) else ""
        pause = _rest(entry, "pause_s", MAX_PAUSE_S)
        ratio = _rest(entry, "rest_ratio", MAX_REST_RATIO)
        share = _rest(entry, "person_rest_ratio", 1.0, 1.0)
        most = _rest(entry, "person_rest_max_s", MAX_PERSON_REST_S, float("inf"))
        cap = _rest(entry, "rest_max_s", MAX_PERSON_REST_S, REST_MAX_S)
        run = _rest(entry, "person_run_s", MAX_PERSON_REST_S, PERSON_RUN_S)
        rests = (pause, ratio, share, most, cap, run)
        if url and (not host or _HOST.match(host)) and None not in rests:
            found[name] = Box(name, url, host, pause, ratio,  # type: ignore[arg-type]
                              person_rest_ratio=share, person_rest_max_s=most,  # type: ignore[arg-type]
                              rest_max_s=cap, person_run_s=run, kind=kind)  # type: ignore[arg-type]
    return found


def box_target(model: str | None) -> tuple[str, str] | None:
    """`box/<name>/<model>` as (name, model); the model may itself hold a slash."""
    if not model or not model.startswith(PREFIX):
        return None
    name, _, rest = model[len(PREFIX) :].partition("/")
    return (name, rest) if name else None


def guest_name(model: str) -> str:
    """What a guest is shown for a box's model: its last path part (`Qwen/Qwen3-8B` reads
    `Qwen3-8B`), as a GGUF reads as its stem."""
    return model.rsplit("/", 1)[-1]


def busy(raw: bytes) -> bool:
    """tiiny: a 200 that carries a code and no answer is the box saying it is busy."""
    try:
        payload = json.loads(raw)
    except ValueError:
        return False
    return isinstance(payload, dict) and "choices" not in payload and bool(payload.get("code"))


def not_loaded(answer: Response) -> bool:
    """Whether a box refused a chat because it does not run that model."""
    return answer.status_code == 404 and b"not loaded" in getattr(answer, "body", b"")


async def _unless_cut(work: Awaitable, cut: asyncio.Event | None):
    """`work`'s result, or None when `cut` fires first (the work is stopped, as a guest's
    running answer is, through `cuttable`). A request with no `cut` just awaits."""
    if cut is None:
        return await work
    task, scope = cuttable(work)
    stop = asyncio.ensure_future(cut.wait())
    try:
        await asyncio.wait({task, stop}, return_when=asyncio.FIRST_COMPLETED)
        return task.result() if task.done() else None
    finally:
        stop.cancel()
        await stop_read(task, scope)


def _error(status: int, message: str, code: str, headers: dict[str, str] | None = None
           ) -> JSONResponse:  # fmt: skip
    return JSONResponse(
        {"error": {"message": message, "type": "invalid_request_error", "code": code}},
        status_code=status, headers=headers,
    )

# A stream already under way can only end: omp retries this on its "503 service unavailable"
# wording when nothing of the turn was shown yet (omp 19.1.0), and its retry queues at the gate.
OWNER_FIRST_FRAME = (
    b'data: {"error": {"message": "503 service unavailable: the owner needs the box now; '
    b'retry in a minute", "type": "server_error", "code": "owner_first"}}\n\ndata: [DONE]\n\n'
)


def _ids(listed: object, key: str = "id") -> list[str]:
    rows = listed if isinstance(listed, list) else []
    return [r[key] for r in rows if isinstance(r, dict) and isinstance(r.get(key), str)]


def unglued(text: str) -> str:
    """tiiny: Qwen3-ASR's `text` can carry the server's streaming partials glued, with no space,
    before the final transcript ("...morning.Remind me ... lab.", or a partial cut mid-sentence,
    "Ceci vient deBonjour, ceci vient ...", seen 2026-11-08). The pieces before the last are
    dropped only when most of their words are in the last, so a real "A.B" or "iPhone" stays."""
    text = text.strip()
    pieces = _GLUED.split(text)
    if len(pieces) < 2:
        return text
    final = set(re.findall(r"\w+", pieces[-1].lower()))
    earlier = re.findall(r"\w+", " ".join(pieces[:-1]).lower())
    if earlier and sum(w in final for w in earlier) >= PARTIAL_OVERLAP * len(earlier):
        return pieces[-1].strip()
    return text


def _upload(content_type: str, raw: bytes) -> tuple[str, bytes, str, str] | None:
    """(filename, bytes, type, language) of the `file` and `language` parts of a multipart form,
    by the stdlib's parser: the one form this lane reads does not earn python-multipart."""
    if not content_type.startswith("multipart/form-data"):
        return None
    message = email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(
        b"content-type: " + content_type.encode("latin-1") + b"\r\n\r\n" + raw
    )
    if not message.is_multipart():
        return None
    upload, language = None, ""
    for part in message.iter_parts():
        field = part.get_param("name", header="content-disposition")
        if field == "file" and upload is None:
            data = part.get_payload(decode=True)
            if isinstance(data, bytes) and data:
                upload = part.get_filename() or "audio.wav", data, part.get_content_type()
        elif field == "language":
            value = part.get_payload(decode=True)
            language = value.decode("latin-1").strip() if isinstance(value, bytes) else ""
    return None if upload is None else (*upload, language)


class AudioError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


def _heard_as_is(data: bytes) -> bool:
    """Whether the clip is already a 16 kHz mono 16-bit PCM wav. tiiny: a wav at another rate is
    not resampled — a 48 kHz clip came back as Chinese (seen 2026-11-09)."""
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return False
    at = 12
    while at + 8 <= len(data):
        size = int.from_bytes(data[at + 4:at + 8], "little")
        if data[at:at + 4] == b"fmt ":
            if size < 16 or at + 24 > len(data):
                return False
            kind, channels, rate, _, _, bits = struct.unpack("<HHIIHH", data[at + 8:at + 24])
            return (kind, channels, rate, bits) == (1, 1, 16000, 16)
        at += 8 + size + (size & 1)  # chunks are word-aligned
    return False


async def as_wav(data: bytes) -> bytes:
    """The clip as 16 kHz mono wav. tiiny: its ASR hears only wav; webm (what a browser's
    MediaRecorder makes) and mp3 come back as an empty transcript (seen 2026-11-08)."""
    if _heard_as_is(data):
        return data
    # A file, not stdin: an mp4 or m4a recording keeps its index at the end, past a pipe's reach.
    with tempfile.NamedTemporaryFile(prefix="pronis-clip-") as clip:
        clip.write(data)
        clip.flush()
        try:
            proc = await asyncio.create_subprocess_exec(
                FFMPEG, "-v", "error", "-i", clip.name, "-ac", "1", "-ar", "16000",
                "-f", "wav", "pipe:1", stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)  # fmt: skip
        except FileNotFoundError:
            raise AudioError(503, "only a 16 kHz mono wav can be heard until ffmpeg is installed "
                             "on the owner's machine (apt or pacman install ffmpeg)") from None
        try:
            out, _ = await asyncio.wait_for(proc.communicate(), CONVERT_TIMEOUT_S)
        except TimeoutError:
            proc.kill()
            await proc.wait()
            raise AudioError(413, "the clip took too long to convert") from None
    at = out.find(b"data", 12)
    if proc.returncode != 0 or at < 0 or len(out) <= at + 8:
        raise AudioError(415, "the clip is not audio this machine can read")
    # ffmpeg cannot seek back into a pipe, so the RIFF and data sizes are placeholders.
    size = lambda n: n.to_bytes(4, "little")  # noqa: E731
    return b"RIFF" + size(len(out) - 8) + out[8:at + 4] + size(len(out) - at - 8) + out[at + 8:]


async def with_length(clip: bytes) -> bytes:
    """The MP4 with its length in its header. tiiny: a clip comes in fragments with a header that
    says 0 s, which a player works out and a phone's gallery shows as 59:59 (2026-12-30). Nothing
    is encoded again; a clip ffmpeg cannot rewrite, or a machine without it, keeps the original."""
    if b"moof" not in clip:
        return clip
    with tempfile.TemporaryDirectory(prefix="pronis-video-") as folder:
        made, whole = Path(folder, "made.mp4"), Path(folder, "whole.mp4")
        made.write_bytes(clip)
        try:
            done = await _ffmpeg("-i", str(made), "-c", "copy", "-movflags", "+faststart",
                                 str(whole))  # fmt: skip
        except FileNotFoundError:
            logger.warning("a video keeps a header without its length: ffmpeg is not installed")
            return clip
        if done is None or not whole.is_file():
            logger.warning("a video keeps a header without its length: ffmpeg could not rewrite it")
            return clip
        return whole.read_bytes()


async def _ffmpeg(*args: str) -> bytes | None:
    """What ffmpeg writes to its standard output, or None when it fails or takes too long."""
    proc = await asyncio.create_subprocess_exec(
        FFMPEG, "-v", "error", *args, stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)  # fmt: skip
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), CONVERT_TIMEOUT_S)
        return out if proc.returncode == 0 else None
    except TimeoutError:
        return None
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()


def rising_stretch(levels: list[float], width: int) -> int:
    """Where the `width` levels (dB) that start quiet and end loud begin; a stretch with a silence
    in it only when there is no other."""
    third, top = max(width // 3, 1), max(levels)
    def score(i: int) -> float:
        part = levels[i:i + width]
        rise = 1.5 * sum(part[-third:]) / third - 0.5 * sum(part[:third]) / third
        return rise - (100 if min(part) < top - 40 else 0)
    return max(range(max(len(levels) - width, 0) + 1), key=score)


async def with_music(film: bytes, music: bytes, seconds: float) -> bytes | None:
    """The MP4 with `music` (a WAV) under it, faded in and out, its picture copied as it is; None
    when ffmpeg cannot."""
    with tempfile.TemporaryDirectory(prefix="pronis-music-") as folder:
        silent, score, whole = (Path(folder, n) for n in ("film.mp4", "music.wav", "whole.mp4"))
        silent.write_bytes(film)
        score.write_bytes(music)
        rate = 8000
        raw = await _ffmpeg("-i", str(score), "-ac", "1", "-ar", str(rate), "-f", "s16le", "-")
        heard = array.array("h", (raw or b"")[:len(raw or b"") // 2 * 2])
        if sys.byteorder == "big":
            heard.byteswap()
        step = rate // 4
        levels = [10 * math.log10(sum(v * v for v in heard[i:i + step]) / step + 1)
                  for i in range(0, len(heard) - step + 1, step)]  # fmt: skip
        if not levels or max(levels) < 20:  # nothing came, or silence did
            return None
        start = rising_stretch(levels, math.ceil(seconds * 4)) / 4
        fade = min(0.9, seconds / 3)
        # The limiter works at 192 kHz so a peak between two samples does not clip.
        sound = (f"afade=d={min(0.5, seconds / 3)},loudnorm=I=-16:TP=-2:LRA=20,"
                 f"afade=t=out:st={seconds - fade}:d={fade},aresample=192000,"
                 "alimiter=limit=0.75:level=0,aresample=48000")
        done = await _ffmpeg("-i", str(silent), "-ss", str(start), "-t", str(seconds), "-i",
                             str(score), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-af", sound,
                             "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
                             str(whole))  # fmt: skip
        return whole.read_bytes() if done is not None and whole.is_file() else None


class ImageError(Exception):
    """An image the box could not describe; `response` is what the caller returns."""

    def __init__(self, response: Response) -> None:
        super().__init__("image not described")
        self.response = response


def _is_image(part: object) -> bool:
    return isinstance(part, dict) and part.get("type") in ("image_url", "input_image")


def image_count(payload: dict) -> int:
    messages = payload.get("messages")
    return sum(
        _is_image(part)
        for m in (messages if isinstance(messages, list) else [])
        if isinstance(m, dict) and isinstance(m.get("content"), list)
        for part in m["content"]
    )


def _describe_prompt(asked: str) -> str:
    request = f" The request about it: «{asked}»." if asked else ""
    return ("Describe this image for someone who cannot see it: what it shows, every text, "
            "number and name in it word for word, and anything that bears on the request."
            + request)


class NotOwned(httpx.TransportError):
    """An `openai` box whose host is not one of the owner's own Tailscale nodes: never called.
    An `httpx` error, so every status read already treats it as a box that does not answer."""


class BoxLane:
    def __init__(self, client: httpx.AsyncClient, store, gpu=None, tailnet=None) -> None:
        self._client = client
        self._store = store
        self._tailnet = tailnet  # `own.Tailnet`: whose nodes an `openai` box may be on
        self.gpu = gpu  # `gpu_speech.GpuSpeech`: this card's transcriber, when there is one
        self._gates: dict[str, Gate] = {}
        self._media_kept: dict[tuple, tuple[float, dict]] = {}  # `media` answers, by arguments
        self._tidying: set[asyncio.Task] = set()  # boxes getting their models back after a video
        # One video at a time on a box, until its models are back: each stops models another uses.
        self._films: dict[str, asyncio.Lock] = {}
        self._closing = False
        self._video_models: dict[str, str] = {}  # box -> the video model last read from it
        # (box, model) -> its last info: the box says it only while the model runs.
        # shortcut: in memory, so unknown after a restart until the model has run once.
        self._video_infos: dict[tuple[str, str], dict] = {}
        # box -> the chat models it listed as running at the last `loaded`.
        self._running_now: dict[str, set[str]] = {}
        # Image descriptions by image and request: a conversation resends its images each turn.
        self._described: OrderedDict[str, str] = OrderedDict()
        # (box, model) -> the tokens the box says the model holds: its `/v1/models` row's
        # `context_window`, kept from the last listing so the door can say it without asking again.
        self._windows: dict[tuple[str, str], int] = {}
        # When the owner (his chats, jobs and loads) and a swapping guest last used each box;
        # a box never used since this process started counts from its start.
        self._started = time.monotonic()
        self._owner_at: dict[str, float] = {}
        self._guest_at: dict[str, float] = {}
        self._swapped = read_swapped()
        self._restorer: asyncio.Task | None = None

    # For the guest door, which cannot import this module (it imports the door's Gate).
    guest_name = staticmethod(guest_name)
    busy = staticmethod(busy)
    ImageError = ImageError

    def running_on(self, box: str) -> set[str]:
        """The chat models `box` listed the last time `loaded` asked it (the door's listing asks
        just before); empty for a box never asked. No network."""
        return self._running_now.get(box, set())

    def is_running(self, box: str, model: str) -> bool:
        return model in self.running_on(box)

    async def _guest_turn(self, gate: Gate, guest: str, request: Request, wait_s: float | None
                          ) -> asyncio.Event | None:  # fmt: skip
        """`Gate.admit_guest` for a caller nothing is sent to while he waits: None once he hung
        up, so nothing is made for nobody. Raises TimeoutError past `wait_s`."""
        ticket = gate.enqueue_guest(guest)
        deadline = float("inf") if wait_s is None else time.monotonic() + wait_s
        try:
            while not ticket.ready.done():
                left = deadline - time.monotonic()
                if left <= 0:
                    raise TimeoutError
                await asyncio.wait({ticket.ready}, timeout=min(HUNG_UP_POLL_S, left))
                if await request.is_disconnected():
                    gate.leave(ticket)
                    return None
        except BaseException:
            gate.leave(ticket)
            raise
        return ticket.cancel

    def gate(self, name: str) -> Gate:
        """The box's own gate, shared with the guest door."""
        gate = self._gates.get(name)
        if gate is None:
            gate = self._gates[name] = Gate()
            gate.pace = Pace(rest_until=read_rest().get(name, 0.0),
                             on_rest=functools.partial(write_rest, name))  # fmt: skip
        return gate

    async def slot(self, box: Box, front: bool = False, person: bool = False
                   ) -> Callable[..., None]:  # fmt: skip
        """Wait for the box to be free and rested, then hold it (`Pace`): every request that
        makes the box work takes this, whoever sent it; status reads do not. A guest the gate
        admitted takes it `front`, so the gate's order holds on the box too."""
        person_rest = (
            (box.person_rest_ratio, box.person_rest_max_s, box.person_run_s) if person else None
        )
        return await self.gate(box.name).pace.take(box.pause_s, box.rest_ratio, front, person_rest,
                                                   box.rest_max_s)  # fmt: skip

    @staticmethod
    def headers(box: Box) -> dict[str, str]:
        """The key goes to its own box only; a box with none saved gets no Authorization."""
        out = {"content-type": "application/json"}
        if key := box_key(box.name):
            out["authorization"] = f"Bearer {key}"
        if box.host:
            out["host"] = box.host
        return out

    @staticmethod
    def wire(payload: dict) -> bytes:
        """A chat body as the box gets it, the owner's or a guest's. The box's server thinks
        unless told not to, and Qwen3.6 there thought 4000 tokens over a greeting and never
        answered (2026-11-08): thinking is off, as on this box's own model (D.22), unless the
        caller named it."""
        kwargs = payload.get("chat_template_kwargs")
        kwargs = kwargs if isinstance(kwargs, dict) else {}
        kwargs = {"enable_thinking": False, **kwargs}
        return json.dumps({**payload, "chat_template_kwargs": kwargs}).encode()

    def request(self, box: Box, body: bytes, timeout: httpx.Timeout = CALL_TIMEOUT):
        return self._client.build_request(
            "POST", box.url + "/v1/chat/completions", content=body, headers=self.headers(box),
            timeout=timeout,
        )  # fmt: skip

    async def owned(self, box: Box) -> bool:
        """A Tiiny is on the USB link (`usb_url`); an `openai` box only on a node the owner's
        own Tailscale user owns, as `OwnLane`'s peers are: a box skips the fence friends'
        doors go through, and a node a friend shared in passes the `*.ts.net` check too."""
        if box.kind != "openai":
            return True
        if self._tailnet is None:
            return False
        return (urlsplit(box.url).hostname or "").lower() in {
            name.rstrip(".") for name in await self._tailnet.own_names()}  # fmt: skip

    async def _get(self, box: Box, path: str) -> httpx.Response:
        if not await self.owned(box):
            raise NotOwned(f"{box.name} is not on one of the owner's own nodes")
        headers = {k: v for k, v in self.headers(box).items() if k != "content-type"}
        return await self._client.get(box.url + path, headers=headers, timeout=LIST_TIMEOUT,
                                      auth=None)  # fmt: skip

    async def refusal(self, box: Box, response: httpx.Response, raw: bytes) -> JSONResponse:
        """A box's non-answer as the owner reads it. tiiny: a 502 the catalogue repeats is
        the box starting up or locked (NOT_READY)."""
        if response.status_code == 401:
            return _error(503, f"{box.name}: its key was refused; paste it again in Setup",
                          "box_key")  # fmt: skip
        if response.status_code == 502 and box.kind == "tiiny":
            try:
                locked = (await self._get(box, "/api/v1/models/")).status_code == 502
            except httpx.HTTPError:
                locked = False
            if locked:
                return _error(503, f"{box.name} {NOT_READY}", "box_locked")
        try:
            error = json.loads(raw)["error"]
            message = str(error["message"])
        except (ValueError, KeyError, TypeError):
            message = f"HTTP {response.status_code}"
        return _error(response.status_code, f"{box.name}: {message}", "box_error")

    async def chat(self, *, name: str, model: str, payload: dict, path: str, who: str,
                   shown: str | None = None, background: bool = False,
                   left: Callable[[], Awaitable[bool]] | None = None):  # fmt: skip
        """Forward a chat to `model` on box `name`; `shown`, when given, is the `model` the
        answer reports (the door's display id for it). A box running no chat model starts
        `model` first, as a guest's turn does (`wake`): after a power-on the Tiiny runs none,
        and the owner's request answered "not loaded" while a guest's started it (2026-11-11).
        A model another chat runs is stopped for it unless `sharing.json` `owner_swap` is false,
        whether or not a job declared the box busy (2026-11-27: a bench's model refused three
        `@axela` turns; 2026-11-28: one more, two minutes after the bench's declared end while it
        still ran); `restore` puts back what ran once he is quiet. A `background` request waits its
        turn at the box's gate (`Gate.background_start`); one whose caller has `left` by its
        turn is answered 499 and never sent. One cut by the owner before it sent its caller
        anything waits behind him and is sent again, as often as he comes back (2026-11-29)."""
        if name in self._swapped and (box := read_boxes().get(name)) is not None:
            if self._swapped[name].get("by") != "owner":
                await self.restore(box)  # the owner's request gets his models back first
            elif not background:
                self._guest_at[name] = time.monotonic()  # his own swap stands while he uses it
        send = functools.partial(self._chat_once, name=name, model=model, payload=payload,
                                 path=path, who=who, shown=shown,
                                 background=background, left=left)  # fmt: skip
        answer = await send()
        while answer.status_code == 503 and b'"owner_first"' in getattr(answer, "body", b""):
            answer = await send()  # background_start waits until the owner is done
        if not not_loaded(answer):
            return answer
        box = read_boxes().get(name)
        try:
            if box is None or box.kind == "openai":
                return answer
            if running := await self.loaded(box):
                if background:
                    return answer
                sharing = read_sharing()
                if not sharing.owner_swap:
                    return answer
                if name not in self._swapped:
                    before = await self._instances(box)
                    self._swapped[name] = {"before": before, "by": "owner",
                                           "restore_s": sharing.swap_restore_s}  # fmt: skip
                    _write_swapped(self._swapped)
                    logger.info("%s: the owner's request swaps out %s",
                                name, running)  # fmt: skip
        except (httpx.HTTPError, ValueError, AttributeError):
            return answer
        started = await self.load(name, model)
        if name in self._swapped:
            self._guest_at[name] = time.monotonic()
            self._watch_restore()
        return await send() if started.status_code == 200 else started

    async def _chat_once(self, *, name: str, model: str, payload: dict, path: str, who: str,
                         shown: str | None, background: bool,
                         left: Callable[[], Awaitable[bool]] | None = None):  # fmt: skip
        box = read_boxes().get(name)
        if box is None:
            return _error(404, f"no box named {name!r} in boxes.json", "box_unknown")
        if box.kind == "tiiny" and not box_key(name):
            return _error(503, f"{name} has no key yet; paste it in Setup", "box_key")
        if not await self.owned(box):
            return _error(403, f"{name} is not one of your own Tailscale nodes; a friend's "
                          "computer goes in remotes.json, which fences it", "box_not_owned")
        gate = self.gate(name)
        cut = None
        person = not background
        if person:  # a bench's calls are not him using the box (2026-11-30)
            self._owner_at[name] = time.monotonic()
        if not person:
            mark, cut = await gate.background_start()
        else:
            mark = gate.owner_start()
        try:
            free = await self.slot(box, person=person)
        except BaseException:
            mark()
            raise

        def release_owner() -> None:
            free()
            mark()

        if left is not None and await left():
            # Left while queued (a caller's timeout): a generation now would run for nobody.
            release_owner()
            return Response(status_code=499)
        try:
            payload = await self.one_image_each(box, model, payload)
        except ImageError as exc:
            release_owner()
            return exc.response
        except BaseException:
            release_owner()
            raise
        # A Tiiny cuts a non-streamed reply at 600 s (measured 2026-11-26) but not a streamed
        # one: a caller who wants a whole reply gets it fetched as a stream and assembled.
        whole = box.kind == "tiiny" and not payload.get("stream")
        if whole:
            options = payload.get("stream_options")
            payload = {**payload, "stream": True, "stream_options": {
                "include_usage": True, **(options if isinstance(options, dict) else {})}}
        wire = self.wire({**payload, "model": model}) if box.kind == "tiiny" \
            else json.dumps({**payload, "model": model}).encode()  # fmt: skip
        exchange_id = self._store.begin(
            method="POST",
            path=path,
            upstream=f"{box.url}/v1/chat/completions#{model}",
            headers={"content-type": "application/json"},
            body=wire,
            principal=who,
        )
        handed_off = False

        def owner_first() -> JSONResponse:
            self._store.finish(exchange_id, status=503, error="owner_first")
            return _error(503, f"{name}: the owner needs the box now; retry in a minute",
                          "owner_first", {"Retry-After": "60"})  # fmt: skip

        if cut is not None and cut.is_set():
            # The owner asked while this waited for the box: it gives way before it is sent.
            free(worked=False)
            release_owner()
            return owner_first()
        try:
            try:
                response = await _unless_cut(
                    self._client.send(self.request(box, wire), stream=True, auth=None), cut)
            except httpx.HTTPError as exc:
                self._store.finish(exchange_id, status=None, error=f"{type(exc).__name__}: {exc}")
                return _error(502, f"{name} did not answer; is it plugged in?", "box_unreachable")
            if response is None:
                return owner_first()
            content_type = response.headers.get("content-type", "")
            if response.status_code != 200 or "json" in content_type:
                try:
                    raw = await _unless_cut(response.aread(), cut)
                finally:
                    await response.aclose()
                if raw is None:
                    return owner_first()
                if box.kind == "tiiny" and response.status_code == 200 and busy(raw):
                    self._store.finish(exchange_id, status=503, body=raw, error="box busy")
                    return _error(503, f"{name} is busy with another request; retry shortly",
                                  "box_busy")  # fmt: skip
                self._store.finish(exchange_id, status=response.status_code, body=raw)
                if response.status_code != 200:
                    return await self.refusal(box, response, raw)
                return Response(named(raw, shown) if shown else raw, status_code=200,
                                media_type=content_type)  # fmt: skip
            if whole:
                try:
                    raw = await _unless_cut(gather(sse_lines(response), lambda piece: None),
                                            cut)  # fmt: skip
                except (StreamFailed, ValueError) as exc:
                    self._store.finish(exchange_id, status=502,
                                       error=f"{type(exc).__name__}: {exc}")  # fmt: skip
                    return _error(502, f"{name} sent an error mid-reply", "box_stream_error")
                except httpx.HTTPError as exc:
                    self._store.finish(exchange_id, status=None,
                                       error=f"{type(exc).__name__}: {exc}")  # fmt: skip
                    return _error(502, f"{name} failed mid-reply: {exc}", "box_unreachable")
                except asyncio.CancelledError:
                    self._store.finish(exchange_id, status=499, error="caller left mid-reply")
                    raise
                finally:
                    await response.aclose()
                if raw is None:
                    return owner_first()
                self._store.finish(exchange_id, status=200, body=raw,
                                   headers={"content-type": "application/json"})  # fmt: skip
                return Response(named(raw, shown) if shown else raw, status_code=200,
                                media_type="application/json")  # fmt: skip
            chunks: list[bytes] = []
            state = {"error": None, "settled": False}

            def settle() -> None:
                if state["settled"]:
                    return
                state["settled"] = True
                release_owner()
                self._store.finish(exchange_id, status=200, headers={"content-type": content_type},
                                   body=b"".join(chunks), error=state["error"])  # fmt: skip

            def release() -> None:
                settle()
                if not response.is_closed:
                    asyncio.get_running_loop().create_task(response.aclose())

            async def stream():
                async def tee():
                    frames = response.aiter_bytes().__aiter__()
                    while True:
                        try:
                            chunk = await _unless_cut(frames.__anext__(), cut)
                        except StopAsyncIteration:
                            return
                        if chunk is None:  # headers are sent: the cut can only end the stream
                            state["error"] = "owner_first"
                            yield OWNER_FIRST_FRAME
                            return
                        chunks.append(chunk)
                        yield chunk

                try:
                    async for chunk in (named_frames(tee(), shown) if shown else tee()):
                        yield chunk
                except httpx.HTTPError as exc:
                    state["error"] = f"{type(exc).__name__}: {exc}"
                    raise
                finally:
                    settle()
                    await response.aclose()

            handed_off = True
            return ReleasingStream(stream(), release=release, media_type=content_type or None)
        finally:
            if not handed_off:
                release_owner()

    async def one_image_each(self, box: Box, model: str, payload: dict) -> dict:
        """The payload as the box can take it: with more than one image, each image is first
        described alone (with its message's text), and the descriptions replace the images.
        Raises ImageError with the response to return when a description fails."""
        if image_count(payload) <= 1:
            return payload
        seen = 0
        messages = []
        for m in payload["messages"]:
            content = m.get("content") if isinstance(m, dict) else None
            if not isinstance(content, list) or not any(map(_is_image, content)):
                messages.append(m)
                continue
            asked = " ".join(str(p.get("text") or "") for p in content
                             if isinstance(p, dict) and p.get("type") == "text").strip()
            parts = []
            for part in content:
                if not _is_image(part):
                    parts.append(part)
                    continue
                seen += 1
                said = await self._describe(box, model, part, asked, seen)
                parts.append({"type": "text", "text": f"[Image {seen}, described: {said}]"})
            messages.append({**m, "content": parts})
        return {**payload, "messages": messages}

    async def _describe(self, box: Box, model: str, image: dict, asked: str, n: int) -> str:
        key = hashlib.sha256(json.dumps([model, image, asked], sort_keys=True).encode()).hexdigest()
        if (hit := self._described.get(key)) is not None:
            self._described.move_to_end(key)
            return hit
        body = self.wire({"model": model, "stream": False, "max_tokens": IMAGE_NOTE_TOKENS,
                          "messages": [{"role": "user", "content": [
                              {"type": "text", "text": _describe_prompt(asked)}, image]}]})
        try:
            response = await self._client.send(self.request(box, body), auth=None)
        except httpx.HTTPError as exc:
            raise ImageError(_error(502, f"{box.name} did not answer while reading image {n}",
                                    "box_unreachable")) from exc
        raw = response.content
        if response.status_code != 200 or busy(raw):
            refused = (_error(503, f"{box.name} is busy with another request; retry shortly",
                              "box_busy") if response.status_code == 200
                       else await self.refusal(box, response, raw))
            raise ImageError(refused)
        try:
            said = str(json.loads(raw)["choices"][0]["message"]["content"] or "").strip()
        except (ValueError, KeyError, IndexError, TypeError):
            said = ""
        if not said:
            raise ImageError(_error(502, f"{box.name} said nothing about image {n}", "box_error"))
        self._described[key] = said
        while len(self._described) > DESCRIBED_MAX:
            self._described.popitem(last=False)
        return said

    async def loaded(self, box: Box) -> list[str]:
        """The chat models running on the box now. tiiny: `/v1/models` lists loaded ones only,
        an image or speech model among them with `supports_chat: false`."""
        response = await self._get(box, "/v1/models")
        response.raise_for_status()
        rows = response.json().get("data")
        chat = [r for r in rows if isinstance(r, dict) and r.get("supports_chat") is not False] \
            if isinstance(rows, list) else []  # fmt: skip
        for r in chat:
            size = r.get("context_window")
            if isinstance(r.get("id"), str) and isinstance(size, int) and size > 0:
                self._windows[box.name, r["id"]] = size
        ids = _ids(chat)
        self._running_now[box.name] = set(ids)
        if ids and box.kind == "tiiny":  # a bare server has no idle model to wake
            self._remember(box.name, ids[0])
        return ids

    def _remember(self, box: str, model: str) -> None:
        """Keeps `model` as the one the door lends while `box` idles; written only on change."""
        try:
            last = read_last()
        except ValueError:
            last = {}  # a corrupt file is replaced by what the box says now
        entry = {"model": model, "window": self._windows.get((box, model))}
        if last.get(box) != entry:
            _write_last({**last, box: entry})

    async def wake(self, box: Box, model: str, swap: tuple[int, int] | None = None
                   ) -> Response | None:  # fmt: skip
        """Starts `model`, the one the door lends while `box` idles, before a guest's request
        goes to it: None once it runs, else the refusal. Never stops a model the owner runs,
        unless `swap` = (idle_s, restore_s) lets this guest pick any installed model: then the
        box swaps once the owner has left it alone `idle_s` seconds with nothing of his queued,
        and what ran before is put back after the guest's `restore_s` quiet seconds (`restore`)."""
        try:
            running = await self.loaded(box)
        except (httpx.HTTPError, ValueError, AttributeError):
            return _error(502, f"{box.name} did not answer; is it plugged in?", "box_unreachable")
        if box.kind == "openai":  # nothing here can start a model
            return None if model in running else _error(
                503, f"{box.name} does not run {model}", "model_not_found")
        if swap is not None:
            self._guest_at[box.name] = time.monotonic()
        if model in running:
            return None
        if running and swap is None:
            return _error(503, f"{box.name} now runs another model; ask for the list again",
                          "model_not_found")  # fmt: skip
        if running and not self.owner_idle(box.name, swap[0]):
            return _error(503, f"the owner is using {box.name}; its loaded model "
                          f"{guest_name(running[0])} answers meanwhile", "owner_busy")  # fmt: skip
        try:
            last = (read_last().get(box.name) or {}).get("model")
        except ValueError:
            last = None
        # An idle box starting another model than its last may evict speech models too.
        if swap is not None and (running or model != last) and box.name not in self._swapped:
            try:
                before = await self._instances(box)
            except (httpx.HTTPError, ValueError, AttributeError):
                return _error(502, f"{box.name} did not answer; is it plugged in?",
                              "box_unreachable")  # fmt: skip
            self._swapped[box.name] = {"before": before, "restore_s": swap[1]}
            _write_swapped(self._swapped)
        loaded = await self.load(box.name, model, paced=False)  # the guest holds the slot
        if box.name in self._swapped:
            self._guest_at[box.name] = time.monotonic()
            self._watch_restore()
        return None if loaded.status_code == 200 else loaded

    async def restore_guest_swap(self, box: Box) -> None:
        """Puts back what a guest swapped out on `box`; the owner's own swap stays."""
        entry = self._swapped.get(box.name)
        if entry is not None and entry.get("by") != "owner":
            await self.restore(box)

    async def restore_all(self) -> None:
        """Puts back every box a guest swapped, before an owner's `any-local` is routed; the
        owner's own swap serves him and stays."""
        for name, entry in list(self._swapped.items()):
            if entry.get("by") != "owner" and (box := read_boxes().get(name)) is not None:
                await self.restore(box)

    def owner_idle(self, name: str, idle_s: float) -> bool:
        """Nothing of the owner's runs or waits on box `name`, and he last used it `idle_s`
        seconds ago or more."""
        return self.owner_wait(name, idle_s) <= 0

    def owner_wait(self, name: str, idle_s: float) -> float:
        """Seconds until `owner_idle`, if he leaves box `name` alone from now on."""
        if self.gate(name).counts()["owner_requests"]:
            return max(idle_s, 1.0)
        return idle_s - (time.monotonic() - self._owner_at.get(name, self._started))

    async def _instances(self, box: Box) -> list[dict]:
        """Every model running on the box now (speech and image ones too), as {"id", "chat"}."""
        running = await self._get(box, "/api/v1/models/running")
        running.raise_for_status()
        rows = (running.json().get("instances") or {}).get("running") or []
        return [{"id": r["model_id"], "chat": _chats(r)} for r in rows
                if isinstance(r, dict) and isinstance(r.get("model_id"), str)]

    async def restore(self, box: Box) -> None:
        """Put back what ran on `box` before a guest swapped it: its chat model through `load`,
        then each other model it ran (a big load evicts the small ones). The record is dropped
        once tried, so a box that refuses is not retried forever; the outcome is logged."""
        entry = self._swapped.get(box.name)
        if entry is None:
            return
        free = await self.slot(box)
        try:
            if box.name not in self._swapped:  # another caller restored it while this waited
                return
            before = [r for r in entry["before"]
                      if isinstance(r, dict) and isinstance(r.get("id"), str)]  # fmt: skip
            chat = next((r["id"] for r in before if r.get("chat")), None)
            if chat is not None:
                answer = await self._load(box, chat, asyncio.sleep)
                if answer.status_code != 200:
                    logger.warning("%s: putting %s back failed: %s", box.name, chat,
                                   answer.body[:200])  # fmt: skip
            try:
                if chat is None:  # the box ran no chat model: stop the guest's
                    for row in await self._instances(box):
                        if row["chat"]:
                            quoted = quote(row["id"], safe="")
                            await self._post(box, f"/api/v1/models/{quoted}/stop", {})
                now = {r["id"] for r in await self._instances(box)}
                for row in before:
                    if row["id"] not in now and not row.get("chat"):
                        await self._start(box, row["id"])
            except (httpx.HTTPError, ValueError, AttributeError) as exc:
                logger.warning("%s: putting its other models back failed: %s", box.name, exc)
            logger.info("%s: put back %s after a guest's swap", box.name,
                        [r["id"] for r in before])  # fmt: skip
        finally:
            self._swapped.pop(box.name, None)
            self._guest_at.pop(box.name, None)
            _write_swapped(self._swapped)
            free()

    def _watch_restore(self) -> None:
        if self._restorer is None or self._restorer.done():
            self._restorer = asyncio.get_running_loop().create_task(self._restore_when_quiet())

    async def _restore_when_quiet(self, sleep: Callable = asyncio.sleep) -> None:
        """Puts each swapped box back once its guest has been quiet its `restore_s`."""
        while self._swapped:
            await sleep(RESTORE_POLL_S)
            for name, entry in list(self._swapped.items()):
                box = read_boxes().get(name)
                quiet = time.monotonic() - self._guest_at.get(name, self._started)
                if box is None:
                    self._swapped.pop(name, None)
                    _write_swapped(self._swapped)
                elif quiet >= float(entry.get("restore_s") or 0) and \
                        not self.gate(name).counts()["friend_answered"]:  # fmt: skip
                    await self.restore(box)

    def window(self, box: str, model: str) -> int | None:
        """The tokens `model` on `box` holds, as the box last listed it; None when it never said."""
        if (box, model) in self._windows:
            return self._windows[box, model]
        try:
            entry = read_last().get(box) or {}
        except ValueError:
            return None
        return entry.get("window") if entry.get("model") == model else None

    async def running(self) -> tuple[str, str] | None:
        """(box name, model) of the first keyed box with a chat model running now, else None:
        where an `ANY_LOCAL` chat goes. A box unplugged or locked is passed over."""
        for box in read_boxes().values():
            if box.kind == "tiiny" and not box_key(box.name):
                continue
            try:
                found = await self.loaded(box)
            except (httpx.HTTPError, ValueError, AttributeError):
                continue
            if found:
                return box.name, found[0]
        return None

    async def idle(self) -> tuple[str, str] | None:
        """(box name, model) of the first keyed box that answers, runs no chat model and
        remembers the one it last ran, else None: where an `ANY_LOCAL` chat goes when no box
        runs one, so the owner's job starts the box's model rather than fall to the card (the
        owner, 2026-11-11). `chat` starts it."""
        try:
            last = read_last()
        except ValueError:
            return None
        for box in read_boxes().values():
            model = (last.get(box.name) or {}).get("model")
            if not model or not box_key(box.name):
                continue
            try:
                if await self.loaded(box):
                    continue
            except (httpx.HTTPError, ValueError, AttributeError):
                continue
            return box.name, model
        return None

    async def offered(self, names: tuple[str, ...], every: bool = False,
                      withheld: tuple[str, ...] = ()) -> dict[str, tuple[Box, str]]:  # fmt: skip
        """For the guest door: guest name -> (box, model id) of each model loaded on a box the
        owner shares, or, while it runs none, the one it last ran (`wake` starts it); with
        `every`, a guest allowed to pick also gets each chat model installed there, after the
        loaded ones. A model whose name holds a `withheld` word is left out, so a box running
        only such a model lends nothing. A box that is unplugged or locked lends nothing; it
        never fails the door."""
        boxes = read_boxes()
        picked = [boxes[n] for n in names if n in boxes]
        try:
            last = read_last()
        except ValueError:
            logger.warning("%s is not JSON; idle boxes lend nothing until a model runs",
                           last_path())  # fmt: skip
            last = {}

        async def one(box: Box) -> list[tuple[Box, str]]:
            try:
                running = await self.loaded(box)
            except (httpx.HTTPError, ValueError, AttributeError):
                return []
            if not running and box.name in last:
                running = [last[box.name]["model"]]
            if every:
                try:
                    running = list(dict.fromkeys([*running, *await self.installed(box)]))
                except (httpx.HTTPError, ValueError, AttributeError):
                    pass
            return [(box, m) for m in running if not any(w in m.lower() for w in withheld)]

        groups = await asyncio.gather(*(one(b) for b in picked))
        out: dict[str, tuple[Box, str]] = {}
        for box, model in (pair for group in groups for pair in group):
            out.setdefault(guest_name(model).lower(), (box, model))
        return out

    async def models(self, *, every: bool = False) -> list[dict]:
        """One entry per chat model installed on each box, `loaded` marking the running ones,
        else one greyed entry saying why none. `every` lists the speech, image and other
        models too (the cockpit's model panel, which removes them): `pronis_box.chat` tells them
        apart, and nothing that routes a chat asks for it."""
        groups = await asyncio.gather(*(self._listing(b, every) for b in read_boxes().values()))
        return [entry for group in groups for entry in group]

    async def _listing(self, box: Box, every: bool = False) -> list[dict]:
        def gone(reason: str) -> list[dict]:
            return [{"id": PREFIX + box.name, "object": "model", "owned_by": box.name,
                     "pronis_box": {"box": box.name, "available": False, "reason": reason}}]

        if box.kind == "tiiny" and not box_key(box.name):
            return gone("no key yet; paste it in Setup")
        try:
            if box.kind == "openai":
                return [{"id": f"{PREFIX}{box.name}/{m}", "object": "model", "owned_by": box.name,
                         "pronis_box": {"box": box.name, "available": True, "loaded": True,
                                     **({"window": w} if (w := self.window(box.name, m)) else {})}}
                        for m in await self.loaded(box)] or gone("lists no model")
            catalogue = await self._get(box, "/api/v1/models/?including_downloading=false")
            if catalogue.status_code == 502:
                return gone(NOT_READY)
            if catalogue.status_code == 401:
                return gone("its key was refused; paste it again in Setup")
            catalogue.raise_for_status()
            running = set(await self.loaded(box))
            rows = catalogue.json().get("data")
        except httpx.HTTPError:
            return gone("not answering; is it plugged in?")
        except (ValueError, AttributeError):
            return gone("answered with something that is not a model list")
        chat = _installed_chat(rows)
        listed = {r["id"]: r for r in (rows if isinstance(rows, list) else [])
                  if isinstance(r, dict) and isinstance(r.get("id"), str)}
        ids = list(dict.fromkeys([*chat, *sorted(running), *(listed if every else ())]))
        if not ids:
            return gone("has no chat model installed")
        try:
            # The model an idle box would start for `any-local` (`idle`), for another box's lane.
            last = None if running else (read_last().get(box.name) or {}).get("model")
        except ValueError:
            last = None
        return [{"id": f"{PREFIX}{box.name}/{m}", "object": "model", "owned_by": box.name,
                 "pronis_box": {"box": box.name, "available": True, "loaded": m in running,
                             # a running model the catalogue does not list is taken to chat
                             "chat": m in chat or m not in listed,
                             **({"type": t} if isinstance(t := listed.get(m, {}).get("type"), str)
                                else {}),
                             **({"size_bytes": n} if type(n := listed.get(m, {}).get("total_size"))
                                is int else {}),
                             **({"last": True} if m == last else {}),
                             **({"window": w} if (w := self.window(box.name, m)) else {})}}
                for m in ids]

    async def installed(self, box: Box) -> list[str]:
        """The chat models installed on the box, from its catalogue. A bare server has no
        catalogue: what it lists is what it runs."""
        if box.kind == "openai":
            return await self.loaded(box)
        catalogue = await self._get(box, "/api/v1/models/?including_downloading=false")
        catalogue.raise_for_status()
        rows = catalogue.json().get("data")
        for r in rows if isinstance(rows, list) else []:
            size = r.get("context_window") if isinstance(r, dict) else None
            # The running list's word wins: it is what the loaded instance holds.
            if isinstance(size, int) and size > 0 and isinstance(r.get("id"), str):
                self._windows.setdefault((box.name, r["id"]), size)
        return _installed_chat(rows)

    async def load(self, name: str, model: str, *, sleep: Callable = asyncio.sleep,
                   paced: bool = True) -> Response:  # fmt: skip
        """Make `model` the chat model running on the box: stop the other chat models running
        there, start this one, wait for it to run and prove it with a one-token answer. Holds
        the box's slot throughout unless the caller already holds it (`paced=False`).

        tiiny: a start that does not fit the NPU answers like any other and then never runs,
        so only the answer proves the load."""
        box = read_boxes().get(name)
        if box is None:
            return _error(404, f"no box named {name!r} in boxes.json", "box_unknown")
        if box.kind == "openai":
            return _error(400, f"{name} is a bare model server: it runs what it runs and "
                          "cannot load another model", "box_kind")  # fmt: skip
        if not box_key(name):
            return _error(503, f"{name} has no key yet; paste it in Setup", "box_key")
        free = await self.slot(box, person=True) if paced else None
        try:
            return await self._load(box, model, sleep)
        finally:
            if free is not None:
                free()

    async def _load(self, box: Box, model: str, sleep: Callable) -> Response:
        name = box.name
        try:
            # Before the running model is stopped: stopping it for a model the box no longer
            # has leaves the box with no chat model (2026-12-12).
            if model not in await self.installed(box):
                return _error(404, f"{model} is not installed on {name}", "model_not_installed")
            running = await self._get(box, "/api/v1/models/running")
            running.raise_for_status()
            instances = (running.json().get("instances") or {}).get("running") or []
            for row in instances if isinstance(instances, list) else []:
                other = row.get("model_id") if isinstance(row, dict) else None
                if isinstance(other, str) and other != model and _chats(row):
                    # Every swap is logged: the box keeps no history of who changed its model.
                    logger.info("%s: stopping %s to run %s", name, other, model)
                    await self._post(box, f"/api/v1/models/{quote(other, safe='')}/stop", {})
            if model not in await self.loaded(box):
                logger.info("%s: starting %s", name, model)
                started = await self._start(box, model)
                if started.status_code >= 400:
                    return await self.refusal(box, started, started.content)
        except httpx.HTTPError:
            return _error(502, f"{name} did not answer; is it plugged in?", "box_unreachable")
        except (ValueError, AttributeError):
            return _error(502, f"{name} answered with something unreadable", "box_error")
        deadline = time.monotonic() + LOAD_SECONDS
        probe = json.dumps({"model": model, "max_tokens": 1, "stream": False,
                            "messages": [{"role": "user", "content": "hi"}]}).encode()
        while time.monotonic() < deadline:
            try:
                answer = await self._client.send(self.request(box, probe, LIST_TIMEOUT),
                                                 auth=None)  # fmt: skip
                if answer.status_code == 200 and not busy(answer.content):
                    return JSONResponse({"box": name, "loaded": model})
            except httpx.HTTPError:
                pass
            await sleep(LOAD_POLL_S)
        return _error(504, f"{model} did not start on {name}; it may not fit beside what runs "
                      "there", "box_load_timeout")  # fmt: skip

    async def _start(self, box: Box, model: str) -> httpx.Response:
        """Ask the box to run `model` beside what runs there. tiiny: the clients disagree on the
        verb; the one the box does not know is 404."""
        quoted = quote(model, safe="")
        started = await self._post(box, f"/api/v1/models/{quoted}/launch", {"model_id": model})
        if started.status_code in (404, 405):
            started = await self._post(box, f"/api/v1/models/{quoted}/start", {})
        return started

    async def remove(self, name: str, model: str) -> Response:
        """Delete an installed model from a tiiny's storage. Refused for a running model and for
        one a job declared busy there may need (all of them while it named none); any other goes
        while the box serves the rest. It waits its turn on the box's slot, so no load of the
        same model is under way meanwhile. The box answers 200 even for an id it never had, so
        the catalogue is read first and decides what is not found."""
        box = read_boxes().get(name)
        if box is None:
            return _error(404, f"no box named {name!r} in boxes.json", "box_not_found")
        if box.kind != "tiiny":
            return _error(400, f"{name} is a bare model server: it holds no models to remove",
                          "box_kind")  # fmt: skip
        if not box_key(name):
            return _error(503, f"{name} has no key yet; paste it in Setup", "box_key")
        gate = self.gate(name)
        if gate.busy_needs(model):
            return _error(409, f"a job declared {name} busy and may need {model}; remove it "
                          "once the job ends", "box_busy")  # fmt: skip
        free = await self.slot(box, front=True, person=True)
        try:
            return await self._remove(box, model)
        finally:
            free()

    async def _remove(self, box: Box, model: str) -> Response:
        name = box.name
        try:
            catalogue = await self._get(box, "/api/v1/models/?including_downloading=false")
            catalogue.raise_for_status()
            rows = catalogue.json().get("data")
            row = next((r for r in rows if isinstance(r, dict) and r.get("id") == model), None) \
                if isinstance(rows, list) else None
            if row is None:
                return _error(404, f"{name} has no model {model!r} installed", "model_not_found")
            if row.get("status") == "running" or model in await self.loaded(box):
                return _error(409, f"{model} is running on {name}; load another model there "
                              "first", "model_running")  # fmt: skip
            gone = await self._delete(box, f"/api/v1/models/{quote(model, safe='')}")
        except httpx.HTTPError:
            return _error(502, f"{name} did not answer; is it plugged in?", "box_unreachable")
        except (ValueError, AttributeError):
            return _error(502, f"{name} answered with something unreadable", "box_error")
        if gone.status_code >= 300:
            return _error(502, f"{name} refused to remove {model!r} (HTTP {gone.status_code})",
                          "box_refused")  # fmt: skip
        logger.info("%s: removed %s", name, model)
        size = row.get("total_size")
        return JSONResponse({"removed": model, "box": name,
                             "freed_bytes": size if isinstance(size, int) else 0})

    async def speak(self, request: Request, *, name: str, model: str, voice: str,
                    person: bool) -> Response:  # fmt: skip
        """`POST /v1/audio/speech` from the box: the caller's text, the owner's model, a voice
        that speaks the text's language (`voices.voice_for`), always wav, the one format the
        box makes."""
        try:
            asked = json.loads(await request.body())
            text = asked["input"]
            fmt = asked.get("response_format") or "mp3"
        except (ValueError, KeyError, TypeError):
            return _error(400, "expected a JSON body with the text as `input`", "invalid_request")
        if not isinstance(text, str) or not text.strip():
            return _error(400, "`input` is empty", "invalid_request")
        if len(text) > MAX_SPEECH_CHARS:
            return _error(413, f"`input` is over {MAX_SPEECH_CHARS} characters", "too_large")
        if fmt not in SPEECH_FORMATS:
            kinds = ", ".join(sorted(SPEECH_FORMATS))
            return _error(400, f"response_format must be one of {kinds}", "invalid_request")
        speaker = voice_for(text, asked.get("voice"), voice)
        body = {"model": model, "text": text, "config": {"speaker": speaker}}
        answer = await self._voice(name, model, person, lambda box: self._client.post(
            box.url + SYNTHESIZE_PATH, json=body, headers=self.headers(box),
            timeout=SPEECH_TIMEOUT, auth=None))  # fmt: skip
        if answer.status_code != 200:
            return answer
        try:
            spoken = json.loads(answer.body)
            audio = base64.b64decode(spoken["audio_data"], validate=True)
        except (ValueError, KeyError, TypeError, binascii.Error):
            audio = b""
        if not audio:
            return _error(502, f"{name} answered with no audio", "box_error")
        # shortcut: wav even when mp3 is asked; transcode once a client cannot play wav.
        return Response(audio, status_code=200, media_type="audio/wav")

    async def image(self, request: Request, *, name: str, model: str, edit_model: str = "",
                    guest: str | None = None, wait_s: float | None = None, person: bool,
                    may_edit: bool = True,
                    image_max_bytes: int = DEFAULT_VIDEO_IMAGE_MAX_BYTES,
                    image_max_side: int = DEFAULT_MAX_SIDE) -> Response:  # fmt: skip
        """`POST /v1/images/generations` from the box, OpenAI-shaped: one PNG, base64 in
        `data[0].b64_json`. The owner's model, never a cloud one. The box runs one request at a
        time and an image blocks every chat for seconds, so unlike speech this holds the box's
        gate: as the owner (`guest` None) or as that guest's turn, waiting at most `wait_s`.
        With `images`, data URIs held to the limits of a video's pictures, `edit_model` draws from
        them instead of `model`. It takes minutes and pushes the box's chat model out, which the
        next chat starts again, so a caller without `may_edit` is refused it.
        shortcut: not counted in `guest_usage`; a per-guest image count joins it if leaned on."""
        if isinstance(read := await read_image_request(request, image_max_bytes), Response):
            return read
        asked = read[1]
        pictures = asked.get("images") or []
        prompt = asked.get("prompt")
        size = asked.get("size") or (DEFAULT_IMAGE_EDIT_SIZE if pictures else "512x512")
        n, fmt = asked.get("n", 1), asked.get("response_format") or "b64_json"
        if not isinstance(prompt, str) or not prompt.strip():
            return _error(400, "`prompt` is empty", "invalid_request")
        if len(prompt) > MAX_IMAGE_PROMPT:
            return _error(413, f"`prompt` is over {MAX_IMAGE_PROMPT} characters", "too_large")
        if n != 1 or isinstance(n, bool):
            return _error(400, "only n=1 is made", "invalid_request")
        if fmt != "b64_json":
            return _error(400, "response_format must be b64_json", "invalid_request")
        match = _SIZE.fullmatch(size) if isinstance(size, str) else None
        w, h = (int(g) for g in match.groups()) if match else (0, 0)
        cells = (w // 16) * (h // 16)
        padded = -(-cells // 32) * 32
        step, most, area = (32, MAX_IMAGE_EDIT_CELLS, "2048x2048") if pictures else (
            16, MAX_IMAGE_CELLS, "1536x1536")  # fmt: skip
        if not (w and h and w % step == 0 and h % step == 0 and padded <= most):
            return _error(400, f"size is WxH, both multiples of {step}, at most {area} in area",
                          "invalid_request")  # fmt: skip
        seed = int.from_bytes(os.urandom(2), "big")
        body = {"model": model, "prompt": prompt, "negative_prompt": "", "width": w,
                "height": h, "steps": 9, "cfg_scale": 0.7, "seed": str(seed)}  # fmt: skip
        path, timeout = IMAGE_PATH, IMAGE_TIMEOUT
        if pictures:
            if not may_edit:
                return _error(403, "the owner does not lend drawing from pictures to this login; "
                              "describe the picture in words", "pictures_not_shared")  # fmt: skip
            if not isinstance(pictures, list) or len(pictures) > MAX_IMAGE_PICTURES:
                return _error(400, f"`images` is a list of at most {MAX_IMAGE_PICTURES} pictures",
                              "invalid_request")  # fmt: skip
            try:
                for i, picture in enumerate(pictures):
                    read_picture(picture, f"images[{i}]", image_max_bytes, image_max_side)
            except PictureError as exc:
                return _error(exc.status, exc.message, exc.code)
            rows = await self._catalogue(name)
            if not edit_model or (rows is not None and not _holds(rows, edit_model)):
                return _error(404, NO_EDIT_MODEL, "no_edit_model")
            model, path, timeout = edit_model, IMAGE_EDIT_PATH, IMAGE_EDIT_TIMEOUT
            body = {"model": model, "prompt": prompt, "width": w, "height": h, "seed": seed,
                    "steps": IMAGE_EDIT_STEPS, "guidance_scale": 1, "images": pictures,
                    "stream_return_steps": []}  # fmt: skip
        gate = self.gate(name)
        if guest is None and person:
            release = gate.owner_start()
        elif guest is None:
            release, _ = await gate.background_start()
        else:
            try:
                held = await self._guest_turn(gate, guest, request, wait_s)
            except TimeoutError:
                return _error(503, "the box is busy; retry shortly", "queue_timeout")
            if held is None:
                return Response(status_code=499)
            release = functools.partial(gate.release_guest, held)
        async def draw(box: Box) -> httpx.Response:
            # The read timeout alone restarts at every byte of the edit's stream.
            async with asyncio.timeout(timeout.read):
                return await self._client.post(box.url + path, json=body, timeout=timeout,
                                               headers=self.headers(box), auth=None)  # fmt: skip

        try:
            answer = await self._voice(name, model, person, draw, front=guest is not None,
                                       start_s=DRAW_START_S)  # fmt: skip
        except TimeoutError:
            return _error(504, f"the picture took more than {timeout.read:g} s on {name}",
                          "image_timeout")  # fmt: skip
        finally:
            release()
        if answer.status_code != 200:
            return answer
        png = _edited_png(answer.body.decode("utf-8", "replace")) if pictures else answer.body
        if not png.startswith(PNG_MAGIC):
            if pictures and len(answer.body) < 2000:  # the stream's own reason, never a picture
                # Its codes only: the rest can repeat the prompt.
                codes = re.findall(rb'"(?:code|type)"\s*:\s*"?[\w-]{1,40}', answer.body)[:4]
                logger.warning("%s drew nothing from pictures: %s", name, codes)
            return _error(502, f"{name} answered with no image", "box_error")
        return JSONResponse({"created": int(time.time()),
                             "data": [{"b64_json": base64.b64encode(png).decode()}]})

    async def video(self, request: Request, *, name: str, model: str, timeout_s: float,
                    poll_s: float, guest: str | None = None, wait_s: float | None = None,
                    person: bool, count: Callable[[], None] | None = None, poll_tries: int = 3,
                    image_max_bytes: int = DEFAULT_VIDEO_IMAGE_MAX_BYTES,
                    image_max_side: int = DEFAULT_MAX_SIDE, music_model: str = "",
                    music_timeout_s: float = 300.0, image_model: str = "",
                    edit_model: str = "") -> Response:  # fmt: skip
        """`POST /v1/videos/generations`: one MP4 made by the box's video model, answered as
        `video/mp4`. Body: `prompt`, optional `size` ("WxH"), `seconds`, `seed`, and the pictures
        `image` (the first frame) and `last_frame` (only for a model that takes one), each a
        data URI of at most `image_max_bytes` and `image_max_side` pixels a side; with `image` and
        no `size` the box's canvas of the picture's aspect is used, and with neither
        `DEFAULT_VIDEO_SIZE` or the model's canvas closest to it. The box makes
        one clip at a time and for minutes, so, as `image` does, this holds the box's gate for
        the whole job: as the owner (`guest` None) or as that guest's turn, waiting at most
        `wait_s` for it; the job is given up on, and deleted on the box, `timeout_s` after its
        turn began, the model's start included. A poll that
        fails (no answer, a 5xx) is asked again up to `poll_tries` times in a row.
        While the box has `music_model`, a clip without sound then gets music (`_scored`), in the
        style `music` names, or `MUSIC_STYLE`; `"music": false` leaves it silent.
        `count`, when given, is called once the body, the picture and the model are checked and
        before the gate is waited for: the caller's tally of calls (a guest's `daily_media`).
        shortcut: pictures are forwarded as JSON data URIs (no multipart `input_reference`) and
        the clip is held in memory; add a size cap on the download when a caller needs it."""
        cap = video_body_cap(image_max_bytes)
        if isinstance(raw := await read_body(request, cap), Response):
            return raw
        try:
            asked = json.loads(raw)
            prompt = asked["prompt"]
            size = asked.get("size")
            seconds = asked.get("seconds", DEFAULT_VIDEO_SECONDS)
            seed = asked.get("seed")
            music = asked.get("music", True)
        except (ValueError, KeyError, TypeError, AttributeError):
            return _error(400, "expected a JSON body with the text as `prompt`", "invalid_request")
        if not isinstance(prompt, str) or not prompt.strip():
            return _error(400, "`prompt` is empty", "invalid_request")
        if not isinstance(music, bool | str) or len(str(music)) > MAX_MUSIC_STYLE:
            return _error(400, "`music` is false, or the style of the music in at most "
                          f"{MAX_MUSIC_STYLE} characters", "invalid_request")  # fmt: skip
        if len(prompt) > MAX_VIDEO_PROMPT:
            return _error(413, f"`prompt` is over {MAX_VIDEO_PROMPT} characters", "too_large")
        pictures = {f: asked[f] for f in VIDEO_PICTURE_FIELDS if asked.get(f) is not None}
        try:
            looked = {f: read_picture(v, f, image_max_bytes, image_max_side)
                      for f, v in pictures.items()}
        except PictureError as exc:
            return _error(exc.status, exc.message, exc.code)
        if isinstance(seconds, bool) or not isinstance(seconds, int | float) \
                or not 0 < seconds <= MAX_VIDEO_SECONDS:
            return _error(400, f"seconds is a number up to {MAX_VIDEO_SECONDS}", "invalid_request")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            return _error(400, "seed is a whole number", "invalid_request")
        # An explicit size is checked now, before the box's gate is waited for; one taken from
        # the picture's shape, or from what the model makes, waits for the box's canvases.
        if size:
            if (canvas := _video_canvas(size)) is None:
                return _error(400, "size is WxH, both multiples of 16, at most 1344x768 in area",
                              "invalid_request")  # fmt: skip
        rows = await self._catalogue(name)
        if not model and rows is None:
            return _error(503, f"{name} did not answer, or is locked; is it plugged in?",
                          "box_unreachable")  # fmt: skip
        picked, _ = _video_choice(rows, model)
        if not picked:
            return _error(404, NO_VIDEO_MODEL, "no_video_model")
        model = picked
        if count is not None:  # `count`: the caller's tally, taken once the request is valid
            count()
        gate = self.gate(name)
        if guest is None and person:
            release = gate.owner_start()
        elif guest is None:
            release, _ = await gate.background_start()
        else:
            try:
                held = await self._guest_turn(gate, guest, request, wait_s)
            except TimeoutError:
                return _error(503, "the box is busy; retry shortly", "queue_timeout")
            if held is None:
                return Response(status_code=499)
            release = functools.partial(gate.release_guest, held)
        scored = bool(music) and _holds(rows, music_model) and shutil.which(FFMPEG) is not None
        box, film, free = None, None, None
        # What runs now, and whether it chats: it comes back. None: not known, so nothing is
        # stopped for music, and nothing is put back.
        before: dict[str, bool] | None = None
        ran: dict[str, bool] = {}
        stopped = False
        lock = self._films.setdefault(name, asyncio.Lock())
        # Another video is waited for inside `timeout_s`, whoever asked: a caller who gave up by
        # then would have a film made for nobody.
        queued, most = time.monotonic(), timeout_s / 2
        try:
            mine = await self._film_turn(lock, request, most if wait_s is None
                                         else min(wait_s, most))  # fmt: skip
        except TimeoutError:
            release()
            return _error(503, "the box is making another video; retry in a few minutes",
                          "queue_timeout")  # fmt: skip
        except BaseException:
            release()
            raise
        if not mine:
            release()
            return Response(status_code=499)
        queued = time.monotonic() - queued
        try:
            box = read_boxes().get(name)
            if box is not None and box.kind != "openai" and box_key(name):
                # Under the slot, so a picture being drawn for someone else is finished first.
                hold = await self.slot(box, guest is not None, person=person)
                try:
                    if await request.is_disconnected():
                        return Response(status_code=499)
                    ran = await self._read_running(box)
                    # Not `edit_model`: it only drew the first frame, and leaves the chat no room.
                    before = {m: chats for m, chats in ran.items() if m != edit_model}
                    # The picture models go first, or the box may drop the chat's for the film's.
                    # Without music nothing comes back, so only the one too big to stay goes.
                    if model not in ran:
                        for drawer in ran.keys() & ({image_model, edit_model} if scored
                                                    else {edit_model}):  # fmt: skip
                            stopped = True
                            await self._stop(box, drawer)
                except (httpx.HTTPError, ValueError, AttributeError) as exc:
                    logger.warning("%s: its models were not read before a video: %s", name, exc)
                finally:
                    hold(worked=stopped)
            began = time.monotonic() - queued  # the wait for the box itself is not counted
            info = ...  # not asked for yet (a size was given and no picture)
            if looked or not size:
                info = await self._video_info(name, model)
                if info is None and model not in ran:
                    # Info is readable only while the model runs: start it, then ask again.
                    started = await self._voice(name, model, person, self._info_probe(model),
                                                front=guest is not None,
                                                start_s=DRAW_START_S)  # fmt: skip
                    if started.status_code != 200:
                        return started
                    info = await self._video_info(name, model)
            if "image" in looked and isinstance(info, dict) \
                    and not video_inputs(info)["first_frame"]:  # fmt: skip
                return _error(400, "This video model starts from text alone; it cannot take a "
                              "first picture.", "invalid_request")
            if "last_frame" in looked and not video_inputs(None if info is ... else info)[
                    "last_frame"]:  # fmt: skip
                return _error(400, "This video model starts from one picture; it cannot take an "
                              "end picture.", "invalid_request")  # fmt: skip
            if not size:
                canvases = _canvases_of(info)
                shape = looked.get("image")
                if shape is not None:
                    size = _nearest_canvas(canvases, shape.width, shape.height)
                elif canvases and _video_canvas(DEFAULT_VIDEO_SIZE) not in canvases:
                    size = _nearest_canvas(canvases, *_video_canvas(DEFAULT_VIDEO_SIZE))
                if (canvas := _video_canvas(size or DEFAULT_VIDEO_SIZE)) is None:
                    return _error(400, "size is WxH, both multiples of 16, at most 1344x768 in "
                                  "area", "invalid_request")  # fmt: skip
            size = size or DEFAULT_VIDEO_SIZE
            body = {"model": model, "prompt": prompt, "size": size, "seconds": seconds,
                    **({"seed": seed} if seed is not None else {}), **pictures}  # fmt: skip
            film = await self._film(name, model, body, canvas, began + timeout_s, timeout_s,
                                    poll_s, poll_tries, person, front=guest is not None,
                                    info=info)  # fmt: skip
            if not scored or film.status_code != 200 or SOUND_TRACK.search(film.body):
                return film  # music would replace the clip's own sound
            style = music.strip() if isinstance(music, str) and music.strip() else MUSIC_STYLE
            added = None
            try:
                async with asyncio.timeout(music_timeout_s):  # the wait for the slot included
                    if before is None:
                        raise ValueError("what ran before it is not known")
                    free = await self.slot(box, guest is not None, person=person)
                    # Chosen during the film: it comes back even when the music pushes it out.
                    now = await self._read_running(box)
                    before = {m: True for m, chats in now.items()
                              if chats and m not in before and m != model} or before
                    added = await self._scored(film.body, box, model, music_model, style, seconds,
                                               music_timeout_s)  # fmt: skip
            except (httpx.HTTPError, TimeoutError, ValueError, AttributeError, OSError) as exc:
                logger.warning("%s: a video stays silent: %s %s", name, type(exc).__name__, exc)
            return Response(added or film.body, status_code=200, media_type="video/mp4",
                            headers={MUSIC_HEADER: "added" if added else "failed"})  # fmt: skip
        finally:
            made = film is not None and film.status_code == 200
            if before is not None and not self._closing and (scored or (stopped and not made)):
                used = {model, music_model} if scored else {model}
                task = asyncio.create_task(self._tidy(box, used, before, free, lock, person))
                self._tidying.add(task)
                task.add_done_callback(self._tidying.discard)
            else:
                if free is not None:
                    free()
                lock.release()
            release()

    @staticmethod
    async def _film_turn(lock: asyncio.Lock, request: Request, wait_s: float) -> bool:
        """Takes `lock` for a caller nothing is sent to while he waits: False once he hung up.
        Raises TimeoutError past `wait_s`."""
        deadline, got = time.monotonic() + wait_s, False
        turn = asyncio.ensure_future(lock.acquire())
        try:
            while not turn.done():
                if (left := deadline - time.monotonic()) <= 0:
                    raise TimeoutError
                await asyncio.wait({turn}, timeout=min(HUNG_UP_POLL_S, left))
                if await request.is_disconnected():
                    return False
            got = True
            return True
        finally:
            if not got and not turn.cancel():
                lock.release()  # it came at the same moment

    async def _scored(self, film: bytes, box: Box, film_model: str, model: str, style: str,
                      seconds: float, timeout_s: float) -> bytes:  # fmt: skip
        """`film` with music under it, inside the box's slot: the film's model is stopped to make
        room for `model`, which composes. Raises when there is no music to add."""
        await self._stop(box, film_model)
        if not await self._run(box, model, timeout_s):
            raise ValueError(f"{model} did not start")
        made = await self._client.post(box.url + MUSIC_PATH, json={
            "model": model, "config": {
                "caption": f"{style}, instrumental, no vocals, polished mix",
                "lyrics": "[instrumental]", "seconds_total": MUSIC_SECONDS,
                "seed": random.randrange(2**31)},
        }, headers=self.headers(box), timeout=timeout_s, auth=None)  # fmt: skip
        if made.status_code != 200 or made.content[:4] != b"RIFF":
            raise ValueError(f"the box answered {made.status_code} with no music")
        added = await with_music(film, made.content, seconds)
        if added is None:
            raise ValueError("ffmpeg could not lay it under the film")
        return added

    async def _read_running(self, box: Box) -> dict[str, bool]:
        """Every model running on the box, and whether it chats. One slow answer is asked again;
        raises when the box cannot be read."""
        for left in reversed(range(BOX_TRIES)):
            try:
                return {r["id"]: r["chat"] for r in await self._instances(box)}
            except httpx.HTTPError:
                if not left:
                    raise
                await asyncio.sleep(LOAD_POLL_S)
        return {}

    async def _stop(self, box: Box, model: str) -> None:
        for left in reversed(range(BOX_TRIES)):
            try:
                said = await self._post(box, f"/api/v1/models/{quote(model, safe='')}/stop", {})
                if said.status_code >= 400:
                    logger.warning("%s: %s was not stopped: %s", box.name, model, said.status_code)
                return
            except httpx.HTTPError:
                if not left:
                    raise
                await asyncio.sleep(LOAD_POLL_S)

    async def _run(self, box: Box, model: str, within_s: float) -> bool:
        """Starts `model` on the box and waits until it is listed as running; False when it is
        not within `within_s`, or when the box refuses it each time."""
        deadline, refused = time.monotonic() + within_s, 0
        while model not in await self._running_ids(box.name):
            if time.monotonic() > deadline or refused >= BOX_TRIES:
                return False
            # Asked again each time: tiiny drops a launch sent while another model loads.
            with contextlib.suppress(httpx.HTTPError):  # a slow answer: the listing says the rest
                refused = refused + 1 if (await self._start(box, model)).status_code >= 400 else 0
            await asyncio.sleep(LOAD_POLL_S)
        return True

    async def _tidy(self, box: Box, used: set[str], before: dict[str, bool],
                    free: Callable | None, lock: asyncio.Lock, person: bool) -> None:  # fmt: skip
        """Stops the models a video `used` and starts again what ran `before` it, the chat model
        first; holds the box's slot meanwhile, so the next request finds its model there, and
        lets the next video begin. A chat model chosen during the video stays, alone."""
        try:
            free = free or await self.slot(box, front=True, person=person)
            for model in used - before.keys():  # one still loading is not listed
                try:
                    await self._stop(box, model)
                except httpx.HTTPError as exc:  # the others still come back
                    logger.warning("%s: %s was not stopped: %s", box.name, model, exc)
            now = await self._read_running(box)
            if any(chats and m not in before and m not in used for m, chats in now.items()):
                logger.info("%s: its chat model changed during a video; left as it is", box.name)
                return
            for model in sorted(before.keys() - now.keys(), key=lambda m: not before[m]):
                if not await self._run(box, model, LOAD_SECONDS):
                    logger.warning("%s: %s did not come back after a video", box.name, model)
        except (httpx.HTTPError, ValueError, AttributeError) as exc:
            logger.warning("%s: its models did not all come back: %s", box.name, exc)
        finally:
            if free is not None:
                free()
            lock.release()

    def tidying(self) -> bool:
        """Whether a box is getting its models back after a video."""
        return bool(self._tidying)

    async def close(self) -> None:
        """Ends the put-backs under way, before the client they use is closed: a model left
        stopped starts again at its next request."""
        self._closing = True  # a video cut by the stop begins no new one
        for task in (tasks := list(self._tidying)):
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    def _info_probe(self, model: str) -> Callable:
        """A `send` for `_voice`: the video info of `model`, answered as a model not loaded
        (404) while it is not running, so `_voice` starts it and asks again."""
        async def send(box: Box) -> httpx.Response:
            found = await self._get(box, f"{VIDEO_INFO_PATH}?model={quote(model, safe='')}")
            if found.status_code == 503 and "running" in found.text:
                return httpx.Response(404, text=f'"{model}" is not loaded.')
            return found

        return send

    async def _film(self, name: str, model: str, body: dict, canvas: tuple[int, int],
                    deadline: float, timeout_s: float, poll_s: float, poll_tries: int,
                    person: bool, front: bool, info: object = ...) -> Response:
        """The job itself, inside the gate: submit (starting the model when the box says it is
        not running), poll, download, delete. `deadline` is a `time.monotonic()` instant."""
        # `...`: the info was not asked for yet (a request with no picture).
        if info is ...:
            info = await self._video_info(name, model)
        listed = _canvases_of(info)
        if listed is not None and canvas not in listed:
            sizes = ", ".join(f"{w}x{h}" for w, h in sorted(listed))
            return _error(400, f"the box makes videos at {sizes}", "invalid_request")
        longest = _max_seconds(info)
        if longest is not None and body["seconds"] > longest:
            return _error(400, f"the box makes videos of at most {longest:g} seconds",
                          "invalid_request")  # fmt: skip

        async def submit(box: Box) -> httpx.Response:
            sent = await self._client.post(box.url + VIDEO_PATH, json=body,
                                           headers=self.headers(box), timeout=VIDEO_CALL_TIMEOUT,
                                           auth=None)  # fmt: skip
            if sent.status_code in (201, 202):
                return httpx.Response(200, content=sent.content)
            if sent.status_code == 503 and "running" in sent.text:
                # "No suitable video model is running" is the box's way of saying `not loaded`.
                return httpx.Response(404, text=f'"{model}" is not loaded.')
            return sent

        box = read_boxes().get(name)  # kept: the job is deleted there whatever boxes.json says
        answer = await self._voice(name, model, person, submit, front=front,
                                   start_s=DRAW_START_S)  # fmt: skip
        if answer.status_code != 200:
            return answer
        try:
            job = json.loads(answer.body)["id"]
            if not isinstance(job, str) or not job:
                raise TypeError(job)
        except (ValueError, KeyError, TypeError):
            return _error(502, f"{name} accepted the video but named no job", "box_error")
        path = f"{VIDEO_PATH}/{quote(job, safe='')}"

        async def ask(suffix: str = "") -> httpx.Response:
            return await self._client.get(box.url + path + suffix, headers=self.headers(box),
                                          timeout=VIDEO_CALL_TIMEOUT, auth=None)  # fmt: skip

        timeout = _error(504, f"the video took more than {timeout_s:g} s on {name}; "
                         "try a shorter or smaller one", "video_timeout")  # fmt: skip
        try:
            failures = 0
            while True:
                try:
                    polled = await ask()
                except httpx.HTTPError:
                    polled = None
                if polled is None or polled.status_code >= 500:
                    # A passing failure (a busy box, a dropped connection) is not the job's end.
                    failures += 1
                    if failures >= poll_tries:
                        if polled is None:
                            return _error(502, f"{name} did not answer; is it plugged in?",
                                          "video_lost")  # fmt: skip
                        return _error(502, f"{name} answered {polled.status_code} for the video "
                                      "job", "box_error")  # fmt: skip
                    if time.monotonic() >= deadline:
                        return timeout
                    await asyncio.sleep(poll_s)
                    continue
                failures = 0
                if polled.status_code == 404:
                    return _error(502, f"{name} lost the video job (it restarted?); try again",
                                  "video_lost")  # fmt: skip
                if polled.status_code != 200:
                    return _error(502, f"{name} answered {polled.status_code} for the video job",
                                  "box_error")  # fmt: skip
                try:
                    state = polled.json()
                    status = state["status"]
                except (ValueError, KeyError, TypeError):
                    return _error(502, f"{name} sent no status for the video job", "box_error")
                if status == "completed":
                    break
                if status not in VIDEO_RUNNING:
                    # `failed`, or a status this does not know (cancelled, expired...): the job
                    # is over, and waiting for it to turn `completed` would only burn the budget.
                    failure = state.get("error")
                    why = failure.get("message") if isinstance(failure, dict) else None
                    return _error(502, f"{name} could not make the video ({status}): "
                                  f"{why or 'no reason given'}", "video_failed")  # fmt: skip
                if time.monotonic() >= deadline:
                    return timeout
                await asyncio.sleep(poll_s)
            clip = await ask("/content")
            if clip.status_code != 200 or clip.content[4:8] != b"ftyp":
                return _error(502, f"{name} answered with no video", "box_error")
            whole = await with_length(clip.content)
            return Response(whole, status_code=200, media_type="video/mp4")
        except httpx.HTTPError:
            return _error(502, f"{name} did not answer; is it plugged in?", "video_lost")
        finally:
            # Frees the box's memory, and stops a job still running when this gave up on it;
            # on every way out, a client that hung up (CancelledError) included.
            with contextlib.suppress(httpx.HTTPError):
                await self._delete(box, path)

    async def _video_info(self, name: str, model: str) -> dict | None:
        """What the box says `model` takes and makes (`/v1/video/info`), or None when it does
        not answer in a shape this can read (the model not running yet, a locked box): the
        door's own limits then stand alone."""
        box = read_boxes().get(name)
        if box is None or box.kind == "openai" or not box_key(name):
            return None
        try:
            info = await self._get(box, f"{VIDEO_INFO_PATH}?model={quote(model, safe='')}")
            found = info.json() if info.status_code == 200 else None
        except (httpx.HTTPError, ValueError):
            return None
        if not isinstance(found, dict):
            return None
        self._video_infos[(name, model)] = found
        return found

    async def media(self, image: tuple[str, str, bool], video: tuple[str, str, bool],
                    video_elsewhere: bool = False, cache_s: float = 0.0,
                    edit_model: str = "", music_model: str = "") -> dict:  # fmt: skip
        """What the listing says of pictures and videos: for each, `(box, model, available to
        this caller)` in, `{"model", "running", "available"}` out. `running` is asked of the
        box now; a box that is locked or unplugged runs nothing. `video_elsewhere` says another
        node of the owner holds the video box, which the route reaches too. A catalogue that
        cannot be read (locked box) leaves the model last resolved in place, so a locked box
        still lists the model it will film with. `edit_model` is the one that draws from
        pictures, "" for a caller who may not: `image` says `references` while it is installed.
        `video` says `music` while `music_model` is, and a clip gets some.
        The reads run together, and the answer is
        reused `cache_s` seconds for the same arguments: the listing is polled, and a box that
        hangs costs each read 3 s."""
        key = (image, video, video_elsewhere, edit_model, music_model)
        kept = self._media_kept.get(key)
        if kept is not None and time.monotonic() - kept[0] < cache_s:
            return kept[1]
        # A set model is known before the catalogue answers, so its info is read alongside.
        early = bool(video[1] and video[2])
        edits = image[2] and bool(edit_model)
        reads = [self._running_ids(image[0]), self._catalogue(video[0]),
                 self._catalogue(image[0]) if edits and image[0] != video[0] else _nothing()]
        if early:
            reads.append(self._video_info(video[0], video[1]))
        running, catalogue, drawers, *info = await asyncio.gather(*reads)
        if image[0] == video[0]:
            drawers = catalogue
        found = {"image": {"model": image[1], "running": image[1] in running,
                           "available": image[2],
                           **({"references": True} if edits and _holds(drawers, edit_model)
                              else {})}}  # fmt: skip
        model, status = _video_choice(catalogue, video[1])
        if model:
            self._video_models[video[0]] = model
        elif catalogue is None:
            # Unreadable (locked): the remembered model stands. A readable catalogue with no
            # video model means it was uninstalled, so the memory goes with it.
            if not video[1]:
                model = self._video_models.get(video[0], "")
        else:
            self._video_models.pop(video[0], None)
        if not early and video[2] and model:
            info = [await self._video_info(video[0], model)]
        # Only a caller who may film is shown what the box's model takes.
        known = None
        if video[2] and model:
            known = info[0] if info else None
            if known is None and status != "running":  # a cold model: what it said last
                known = self._video_infos.get((video[0], model))
        found["video"] = {"model": model, "running": status == "running",
                          "available": video[2] and (bool(model) or video_elsewhere),
                          "inputs": video_inputs(known),
                          **({"music": True} if video[2] and _holds(catalogue, music_model)
                             and shutil.which(FFMPEG) else {}),
                          **({"limits": limits} if (limits := video_limits(known)) else {})}
        if cache_s > 0:
            self._media_kept = {k: v for k, v in self._media_kept.items()
                                if time.monotonic() - v[0] < cache_s}  # fmt: skip
            self._media_kept[key] = (time.monotonic(), found)
        return found

    async def _catalogue(self, name: str) -> list | None:
        """The box's catalogue rows (`GET /api/v1/models/`), or None when it cannot be read: no
        such box, a bare server, no key, locked, unplugged, or not a model list."""
        box = read_boxes().get(name)
        if box is None or box.kind == "openai" or not box_key(name):
            return None
        try:
            found = await self._get(box, "/api/v1/models/?including_downloading=false")
            rows = found.json().get("data") if found.status_code == 200 else None
        except (httpx.HTTPError, ValueError, AttributeError):
            return None
        return rows if isinstance(rows, list) else None

    async def _running_ids(self, name: str) -> set[str]:
        box = read_boxes().get(name)
        if box is None or box.kind == "openai" or not box_key(name):
            return set()
        try:
            return {r["id"] for r in await self._instances(box)}
        except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError):
            return set()

    async def transcribe(self, request: Request, *, name: str | None, model: str,
                         person: bool, gpu: bool = False) -> Response:
        """`POST /v1/audio/transcriptions`: the caller's clip heard by this machine's GPU when
        `gpu`, else (or when it fails with a server error or no answer) by box `name`, the owner's
        model; plain JSON back with the box's glued partials taken out (`unglued`). `name` is None
        when no box is available to this caller."""
        if int(request.headers.get("content-length") or 0) > MAX_AUDIO_BYTES:
            return _error(413, f"the clip is over {MAX_AUDIO_BYTES} bytes", "too_large")
        raw = await request.body()
        if len(raw) > MAX_AUDIO_BYTES:
            return _error(413, f"the clip is over {MAX_AUDIO_BYTES} bytes", "too_large")
        upload = _upload(request.headers.get("content-type", ""), raw)
        if upload is None:
            return _error(400, "expected a multipart form with the clip as `file`",
                          "invalid_request")  # fmt: skip
        try:
            wav = await as_wav(upload[1])
        except AudioError as exc:
            return _error(exc.status, str(exc), "unsupported_audio")
        language = upload[3]
        if language and not _LANGUAGE.fullmatch(language):
            return _error(400, "`language` is a language code such as nl", "invalid_request")
        upload = (Path(upload[0]).stem + ".wav", wav, "audio/wav")
        # tiiny: `verbose_json` is a 400; `json` is the only shape with the text alone.
        form = {"model": model, "response_format": "json"}
        if language:  # left out, the box guesses the language from the clip
            form["language"] = language

        def send(box: Box):
            headers = {k: v for k, v in self.headers(box).items() if k != "content-type"}
            return self._client.post(box.url + TRANSCRIBE_PATH, data=form,
                                     files={"file": upload}, headers=headers,
                                     timeout=SPEECH_TIMEOUT, auth=None)  # fmt: skip

        answer, target = None, name
        if gpu and self.gpu is not None:
            answer, target = await self._on_gpu(form, upload), "gpu"
            if answer.status_code >= 500 and name and read_boxes().get(name) and box_key(name):
                logger.warning("gpu transcription failed (%s); falling back to %s",
                               answer.status_code, name)  # fmt: skip
                answer = None
        if answer is None:
            if name is None:
                return _error(404, "no box is plugged in here", "box_unknown")
            answer, target = await self._voice(name, model, person, send), name
        if answer.status_code != 200:
            return answer
        logger.info("transcription answered by %s", target)
        try:
            text = json.loads(answer.body)["text"]
        except (ValueError, KeyError, TypeError):
            return _error(502, f"{target} answered with something that is not a transcript",
                          "box_error")  # fmt: skip
        return JSONResponse({"text": unglued(text if isinstance(text, str) else "")})

    async def _on_gpu(self, form: dict, upload: tuple) -> Response:
        """The clip to the worker on this card: its 200 or its 4xx as it came, any failure
        to answer a 5xx that says why."""
        try:
            response = await self.gpu.send(form, upload)
        except httpx.TimeoutException:
            return _error(504, "the GPU transcriber did not answer in time", "gpu_timeout")
        except httpx.HTTPError:
            return _error(502, "the GPU transcriber is not running (pronis-whisper)",
                          "gpu_unreachable")  # fmt: skip
        if response.status_code >= 500:
            return _error(502, f"the GPU transcriber failed: {response.text[:200]}", "gpu_error")
        return Response(response.content, status_code=response.status_code,
                        media_type=response.headers.get("content-type"))  # fmt: skip

    async def _voice(self, name: str, model: str, person: bool, send: Callable,
                     front: bool = False, start_s: float = VOICE_START_S) -> Response:  # fmt: skip
        """One speech call to the box, starting its model first (at most `start_s`) when the box
        says it is not running. Not behind the box's gate: a clip takes a second or two, and the
        box queues a request beside a running chat instead of refusing it (seen 2026-11-08);
        `image`, which takes ten seconds and more, holds the gate itself around this. It does wait
        for the box's slot, as every request that makes the box work does."""
        box = read_boxes().get(name)
        if box is None:
            return _error(404, f"no box named {name!r} in boxes.json", "box_unknown")
        if box.kind == "openai":
            return _error(400, f"{name} is a bare model server: it makes no speech, "
                          "transcript or image", "box_kind")  # fmt: skip
        if not box_key(name):
            return _error(503, f"{name} has no key yet; paste it in Setup", "box_key")
        free = await self.slot(box, front, person=person)
        try:
            return await self._voice_once(box, model, send, start_s)
        finally:
            free()

    async def _voice_once(self, box: Box, model: str, send: Callable, start_s: float) -> Response:
        name = box.name
        deadline: float | None = None
        try:
            while True:
                response = await send(box)
                if response.status_code != 404 or "not loaded" not in response.text:
                    break
                if deadline is None:
                    deadline = time.monotonic() + start_s
                    started = await self._start(box, model)
                    if started.status_code >= 400:
                        return await self.refusal(box, started, started.content)
                elif time.monotonic() > deadline:
                    return _error(504, f"{model} did not start on {name}", "box_load_timeout")
                else:  # asked again: tiiny drops a launch sent while another model loads
                    with contextlib.suppress(httpx.HTTPError):
                        await self._start(box, model)
                await asyncio.sleep(LOAD_POLL_S)
        except httpx.HTTPError:
            return _error(502, f"{name} did not answer; is it plugged in?", "box_unreachable")
        if response.status_code != 200:
            return await self.refusal(box, response, response.content)
        return Response(response.content, status_code=200,
                        media_type=response.headers.get("content-type"))  # fmt: skip

    async def _post(self, box: Box, path: str, body: dict) -> httpx.Response:
        return await self._client.post(box.url + path, json=body, headers=self.headers(box),
                                       timeout=LIST_TIMEOUT, auth=None)  # fmt: skip

    async def _delete(self, box: Box, path: str) -> httpx.Response:
        return await self._client.delete(box.url + path, headers=self.headers(box),
                                         timeout=LIST_TIMEOUT, auth=None)  # fmt: skip


async def _nothing() -> None:
    return None


def _holds(rows: object, model: str) -> bool:
    """tiiny: whether the catalogue `rows` list `model` as installed, its download finished."""
    return any(isinstance(r, dict) and r.get("id") == model and not _download_failed(r)
               for r in rows or [])  # fmt: skip


def _installed_chat(rows: object) -> list[str]:
    """tiiny: the catalogue's chat models, or every model when none says it chats."""
    installed = [r for r in rows if isinstance(r, dict) and isinstance(r.get("id"), str)] \
        if isinstance(rows, list) else []
    return [r["id"] for r in installed if _chats(r)] or [r["id"] for r in installed]


def _is_video(row: dict) -> bool:
    """tiiny: a catalogue row whose model makes videos (`type` Text-to-Video, `output` Video)."""
    kinds = [row.get("type"), row.get("output"), *(row.get("capabilities") or [])] \
        if isinstance(row.get("capabilities"), list) else [row.get("type"), row.get("output")]
    return any(isinstance(k, str) and (k.lower() == "video" or k.lower().endswith("-to-video"))
               for k in kinds)  # fmt: skip


def _video_choice(rows: object, configured: str) -> tuple[str, str | None]:
    """The video model to use and its catalogue status: `configured` when set (its status as
    the catalogue lists it, else None), else the installed one best placed in
    `VIDEO_STATUS_ORDER`; ("", None) when none is installed."""
    listed = {r["id"]: r.get("status") for r in rows if isinstance(r, dict)
              and isinstance(r.get("id"), str)} if isinstance(rows, list) else {}  # fmt: skip
    if configured:
        return configured, listed.get(configured)
    found = {r["id"]: r.get("status") for r in rows if isinstance(r, dict)
             and isinstance(r.get("id"), str) and _is_video(r)
             and not _download_failed(r)} if isinstance(rows, list) else {}
    ranked = sorted((m for m, st in found.items() if st in VIDEO_STATUS_ORDER),
                    key=lambda m: VIDEO_STATUS_ORDER.index(found[m]))  # fmt: skip
    return (ranked[0], found[ranked[0]]) if ranked else ("", None)


def _download_failed(row: dict) -> bool:
    """tiiny: `error` below 100% is a download that stopped, not a model that may recover
    once launched; an installed row reads 100."""
    progress = row.get("progress")
    return row.get("status") == "error" and isinstance(progress, (int, float)) and progress < 100


def _chats(row: dict) -> bool:
    """tiiny: a catalogue row or running instance whose type says it chats."""
    kinds = [row.get("type"), *(row.get("capabilities") or [])] if isinstance(
        row.get("capabilities"), list) else [row.get("type")]
    return any(isinstance(k, str) and k.lower() in CHAT_TYPES for k in kinds)


__all__ = [
    "PREFIX", "SPEECH_PATH", "SYNTHESIZE_PATH", "TRANSCRIBE_PATH", "AudioError", "Box",
    "BoxLane", "as_wav", "box_target", "guest_name",
    "read_boxes", "unglued", "usb_url",
]  # fmt: skip
