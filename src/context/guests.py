"""The guest door: a second, narrow listener that lends the local model to people the owner
named in `sharing.json`, and does nothing else for them.

A guest is not a principal of this proxy. The door never touches the scroll, the transcripts,
identity injection or the cloud ledger (those hold text or money); it keeps token counts per
login and day, and nothing else. It shares one `Gate` with the owner's app so the owner's own
work to the local model comes first.
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import logging
import os
import re
import sqlite3
import sys
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, parse_qsl, urlencode, urlparse

import anyio
import httpx
from starlette.applications import Starlette
from starlette.requests import ClientDisconnect, Request
from starlette.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    Response,
    StreamingResponse,
)
from starlette.routing import Route, WebSocketRoute
from starlette.types import Receive, Scope, Send
from starlette.websockets import WebSocket, WebSocketDisconnect
from websockets.asyncio.client import connect as surface_connect
from websockets.exceptions import ConnectionClosed

from context import guest_engines, guest_pages, guest_research, pronis
from context.cloud import usage_of, usage_of_answer
from context.config import Config, reviews_path
from context.gate import (
    PRIORITY_STRICT,
    PRIORITY_TURNS,
    WAIT_ABSOLUTE,
    WAIT_TURNS,
    YIELD_EVERYONE,
    YIELD_NOBODY,
    YIELD_OWNER,
    Gate,
    Ticket,
)
from context.instructions import stamp_system
from context.memory.memoryfield import MemoryField, field_from_env
from context.name import NAME
from context.reviews import Reviews, valid
from context.web_devices import (
    PAGE_HEADERS,
    TOKEN_PREFIX,
    Devices,
    Unreadable,
    consent_page,
    invalid_page,
    parse_link,
    redirect_to,
)
from context.wire import both

if TYPE_CHECKING:
    from context.boxes import BoxLane
    from context.own import OwnerDoor

logger = logging.getLogger(__name__)

DEFAULT_SHARING_FILE = "~/.config/pronis/sharing.json"
LOGIN_HEADER = "tailscale-user-login"
# What the owner's phone may send to surface through `/talk`; surface's `phone`
# principal enforces the same list, and the door drops the rest before they leave.
# The `prospects.` kinds are the app's Events and news page: the prospects addon marks
# them TALK, and a box without it refuses them (surface answers `refused`).
TALK_KINDS = frozenset(
    {
        "approval", "chat", "chat.regenerate", "chat.stop", "resync",
        "talk.delete", "talk.list", "talk.new", "talk.open",
        "prospects.suggestions", "prospects.answer", "prospects.news",
        "prospects.star",
    }  # fmt: skip
)
TALK_FRAME_BYTES = 256 * 1024
POLICY_FINISH = "finish"
POLICY_STOP = "stop"
# A client that must get the model it named (a box using this one through its shared lane)
# sends this; the door then refuses any other name instead of serving whatever is loaded.
STRICT_HEADER = "x-pronis-model-strict"


def _strict(request) -> bool:
    """A friend's box older than the rename sends only `x-hai-model-strict`; ignoring it would serve
    that guest another model without a word, so the door reads both spellings here."""
    return any(request.headers.get(name, "").strip() == "1" for name in both(STRICT_HEADER, "1"))


# The door's limits, each overridable in `sharing.json`. The most one answer may generate:
# under the `finish` policy the owner waits for it, so it bounds how long a guest holds the
# model.
DEFAULT_MAX_TOKENS = 4096
# A whole 128k-token conversation is well under 1 MB of JSON; past this the body is refused
# before it is held in memory.
DEFAULT_MAX_BODY_BYTES = 4 * 1024 * 1024
# Requests one login may have running or queued: the cap is checked before a request runs,
# so requests sent at once would all pass it.
DEFAULT_REQUESTS_PER_LOGIN = 1
# Web searches one login may run a day through the host's SearXNG (`GET /v1/search`).
DEFAULT_DAILY_SEARCHES = 200
# Speech and image calls one login may make a day: they spend no tokens, so the token cap
# cannot bound them (`POST /v1/audio/*`, `/v1/images/generations`, `/v1/videos/generations`).
DEFAULT_DAILY_MEDIA = 50
# Under `priority: turns`, owner requests started while a guest waits before the guest goes.
DEFAULT_GUEST_TURN_AFTER = 3
# A guest still queued after this long is told so, rather than left waiting.
# Long enough that a friend behind a few videos (up to 15 minutes each) still gets his answer; a
# caller who hangs up leaves the line at once.
DEFAULT_QUEUE_WAIT_S = 4 * 3600
# A streaming guest that waits hears its place this often, which keeps its connection alive.
QUEUED_EVERY_S = 5.0
# Longer than any question a person types; past it a body is being smuggled in a query.
MAX_QUERY_CHARS = 500
# A link the owner mails a guest names one of these and outlives the release it was sent in:
# each resolves to the installer the current manifest names (manifest, platform or None). The
# names that start with NAME are the ones to send; the older ones stay, since links already
# sent must keep resolving (a rename of the product adds the old name here in full).
STABLE_UPDATES = {
    f"{NAME}_latest_amd64.AppImage": ("latest.json", "linux-x86_64"),
    f"{NAME}_latest_amd64.deb": ("latest.json", "linux-x86_64-deb"),
    f"{NAME}_latest_x64-setup.exe": ("latest.json", "windows-x86_64"),
    f"{NAME}_latest.apk": ("android.json", None),
    "OpenJarvis_latest_amd64.AppImage": ("latest.json", "linux-x86_64"),
    "OpenJarvis_latest_amd64.deb": ("latest.json", "linux-x86_64-deb"),
    "OpenJarvis_latest_x64-setup.exe": ("latest.json", "windows-x86_64"),
    "HAI-OS_latest.apk": ("android.json", None),
}


def _current_installer(folder: Path, stable: str) -> str:
    """The file name the manifest behind a stable name points at, or "" when it names none."""
    manifest, platform = STABLE_UPDATES[stable]
    try:
        named = json.loads((folder / manifest).read_text())
        url = named["platforms"][platform]["url"] if platform else named["url"]
    except (OSError, ValueError, KeyError, TypeError):
        return ""
    return url.rsplit("/", 1)[-1] if isinstance(url, str) else ""


def _refusal_code(answer: Response) -> str:
    try:
        return str(json.loads(answer.body)["error"]["code"])
    except (ValueError, KeyError, TypeError):
        return "unknown"


SEARCH_PAGES = 10
# One JSON-RPC message to the pages tools; a search query or a page id, never a document.
MAX_MCP_BYTES = 64 * 1024
# Guest routes the owner's own phone engine needs too; `OwnerDoor` has none of them.
OWNER_LENT = frozenset({("POST", "/mcp"), ("GET", "/v1/search"), ("POST", "/v1/audio/speech"),
                         ("POST", "/v1/images/generations"),
                         ("POST", "/v1/videos/generations")})
_LANGUAGE = re.compile(r"all|auto|[a-z]{2,3}(-[a-z]{2,4})?", re.IGNORECASE)

# Everything else a llama-server body can carry (id_slot, lora, cache_prompt, grammar,
# n_probs, samplers, ...) steers the host's server, not the model's answer: dropped.
ALLOWED_FIELDS = (
    "messages", "model", "tools", "tool_choice", "parallel_tool_calls", "temperature", "top_p",
    "top_k", "min_p", "presence_penalty", "frequency_penalty", "repeat_penalty", "seed", "stop",
    "max_tokens", "max_completion_tokens", "stream", "stream_options", "response_format",
    "chat_template_kwargs", "reasoning_effort",
)  # fmt: skip
# Added to the system message of a chat that offers `web_search`: a guest build's own prompt says
# the model runs locally, and the model then denies having internet or blames a failed search on
# its connection. shortcut: a constant, not a `sharing.json` key; make it one if an owner wants
# other words.
WEB_SEARCH_NOTE = (
    "You reach the internet through your web_search tool (and research, when offered). "
    "For anything current (news, prices, weather, today's facts) call web_search before "
    "answering. Asked whether you have internet access, say yes, through web search. If a "
    "search fails or finds nothing, say that the search failed or found nothing and try other "
    "words; never say you have no internet access. Cite the source URLs you used."
)
# Appended, in French as the guests are, to an answer that used web results and cites none.
SOURCES_LABEL = "\n\nSources :"
MAX_SOURCES = 5
SOURCE_LINE = re.compile(r"^Source:[ \t]*(\S+)", re.M)
# How often a running guest answer looks for another program on the card, under `stop`.
GPU_POLL_S = 5.0
# The NVIDIA device itself: a program drawing or computing on the card holds it. A Chromium or
# Electron app's GPU probe opens only `nvidiactl` and the render node, so it never counts.
_NVIDIA_DEVICE = re.compile(r"/dev/nvidia\d+")
# The model's server units, stopped when a game starts; the socket stays, so the next request
# loads the model again. The same names as surface's `models.UNIT` and `models.PROXY`.
MODEL_UNITS = ("pronis-llama-proxy.service", "pronis-llama-server.service")
QUEUE_TIMEOUT_ERROR = {
    "error": {
        "message": "the shared model stayed busy too long; try again later",
        "type": "queue_timeout",
    }
}
OWNER_PRIORITY_ERROR = {
    "error": {
        "message": "the owner needs the model now; retry shortly",
        "type": "owner_priority",
    }
}


DEFAULT_SWAP_IDLE_S = 600
# Uncensored builds stay the owner's: a friend's request reaches a model with its refusals
# intact. `"withheld_models": []` in sharing.json lends them too.
DEFAULT_WITHHELD = ("uncensored", "abliterated")
DEFAULT_SWAP_RESTORE_S = 300


@dataclass(frozen=True)
class Sharing:
    """The owner's switchboard. The default is the safe state: off, nobody named."""

    on: bool = False
    policy: str = POLICY_FINISH
    models: tuple[str, ...] = ()
    # The owner's boxes (boxes.py) whose loaded model is lent too, beside this card's.
    boxes: tuple[str, ...] = ()
    # lowercased login -> daily tokens; None is the owner's explicit `null`: no daily cap
    guests: dict[str, int | None] = field(default_factory=dict)
    # Every login the file names, a broken entry's too: only a login absent from it was removed.
    named: frozenset[str] = frozenset()
    # Guests the owner lets pick any chat model installed on a lent box (`"pick_models": true`
    # on their entry); their pick swaps the box's model only while the owner leaves it alone
    # `swap_idle_s`, and his models are put back after their `swap_restore_s` quiet seconds.
    pickers: frozenset[str] = frozenset()
    # Guests who may make videos (`POST /v1/videos/generations`) on `video_box`: those whose
    # entry says `"videos": true`, and every picker (`pick_models` implies it).
    videoers: frozenset[str] = frozenset()
    # The one model every guest who is not a picker gets (`"guest_model"`: its id on the lent
    # box, or its listed name); it is started the way a picker's pick is. Empty lends what the
    # box has loaded, as before.
    guest_model: str = ""
    # A box model whose name holds one of these (any case) is never lent, loaded or installed.
    withheld: tuple[str, ...] = DEFAULT_WITHHELD
    swap_idle_s: int = DEFAULT_SWAP_IDLE_S
    swap_restore_s: int = DEFAULT_SWAP_RESTORE_S
    max_tokens: int = DEFAULT_MAX_TOKENS  # per answer, whatever the guest asked for
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES
    requests_per_login: int = DEFAULT_REQUESTS_PER_LOGIN
    gpu_yield: bool = True  # another program on the card holds guests back
    gpu_unload: bool = True  # another program taking the card unloads the model, once
    gpu_ignore: tuple[str, ...] = ()  # programs the owner knows are fine on the card
    daily_searches: int = DEFAULT_DAILY_SEARCHES  # per login, through `GET /v1/search`
    daily_media: int = DEFAULT_DAILY_MEDIA  # per login, speech and image calls together
    # Memoryfield categories lent read-only at `POST /mcp`; `[]` lends none.
    pages: tuple[str, ...] = guest_pages.DEFAULT_PAGES
    # The owner's research lent as the `research` tool at `POST /mcp` (`guest_research`).
    research: bool = True
    # The owner lends transcription (`POST /v1/audio/transcriptions`), by the GPU worker or a
    # lent box, whatever else is lent.
    speech: bool = True
    # Image generation (`POST /v1/images/generations`) on `image_box`; off unless he asks.
    images: bool = False
    # A picture sent where no box is lent goes to the card's model; off, 4xx `no_vision`.
    card_reads_images: bool = False
    # When a guest goes while the owner works (`gate.py`): `strict`, or `turns`.
    priority: str = PRIORITY_STRICT
    guest_turn_after: int = DEFAULT_GUEST_TURN_AFTER
    queue_wait_s: int = DEFAULT_QUEUE_WAIT_S
    # Behind whom the owner's background jobs wait for the model (`gate.py`).
    background_yield: str = YIELD_EVERYONE
    # How background work yields while the owner uses the model: `turns` slips between an owner
    # job's requests, `absolute` waits until he has been quiet for `gate.OWNER_HOLD_S`.
    background_wait: str = WAIT_TURNS
    # An owner request cuts a running background one on a box (D.166); off unless he asks.
    owner_first: bool = False
    # An owner request swaps out whatever model a box runs for his, put back once he is quiet
    # `swap_restore_s`; on unless he turns it off: nothing outranks his request.
    owner_swap: bool = True
    # The Sharing panel's "friends too" (`private_talks`, D.129): a conversation holding the
    # owner's private material goes to a friend's model without a card; never to a cloud.
    private_to_friends: bool = False


def gpu_users(proc: str | Path = "/proc", ignore: tuple[str, ...] = ()) -> list[str]:
    """Programs other than llama-server that hold the NVIDIA device, read from `/proc` only:
    opening the device, NVML or `nvidia-smi` would wake a suspended card. A process that exits
    mid-scan, or belongs to someone else, is skipped.

    shortcut: NVIDIA only; an AMD or Intel card would need DRM fdinfo engine counters."""
    found = []
    for entry in Path(proc).iterdir():
        if not entry.name.isdigit():
            continue
        try:
            targets = (os.readlink(fd) for fd in (entry / "fd").iterdir())
            if not any(_NVIDIA_DEVICE.fullmatch(t) for t in targets):
                continue
            comm = (entry / "comm").read_text().strip()
        except (PermissionError, FileNotFoundError, ProcessLookupError, NotADirectoryError):
            continue
        # The model itself and the embedder (also a llama-server) are the owner's own composition.
        # `comm` is cut at 15 characters, so a name the owner gives matches as a prefix.
        # The Whisper worker shares the card by design (`gpu_speech.py`); a voice addon pinned
        # before the rename still names it `hai-whisper`.
        if not comm.startswith(("llama-server", "hai-whisper", "pronis-whisper", *ignore)):
            found.append(comm)
    return sorted(set(found))


async def _card_users(sharing: Sharing) -> list[str]:
    return await asyncio.to_thread(gpu_users, ignore=sharing.gpu_ignore)


async def unload_model(units: tuple[str, ...] = MODEL_UNITS) -> None:
    """Stop the model's server units (or `units`); a failure is logged, never raised into the
    watch."""
    try:
        proc = await asyncio.create_subprocess_exec(
            "systemctl", "--user", "stop", *units,
            stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE,
        )
    except OSError as exc:  # a box without systemd
        logger.warning("unloading the model for the card failed: %s", exc)
        return
    _, err = await proc.communicate()
    if proc.returncode:
        logger.warning("unloading the model for the card failed: %s", err.decode().strip())
    else:
        logger.info("another program took the card; the model is unloaded")


def left_today(settings: Sharing, login: str, spent: int) -> int | None:
    """Tokens `login` may still use today; None when the owner set no daily cap."""
    cap = settings.guests[login]
    return None if cap is None else cap - spent


def sharing_path() -> Path:
    return Path(pronis.env("PRONIS_SHARING_FILE", DEFAULT_SHARING_FILE)).expanduser()


def read_sharing(path: Path | None = None) -> Sharing:
    """`sharing.json` as far as it is usable, read on every call like `cloud-caps.json`.

    Whatever is wrong — no file, not JSON, a field of the wrong type — can only take access
    away: the file as a whole means off, a malformed guest entry means that guest is absent,
    a malformed policy falls back to the default.
    """
    try:
        raw = json.loads((path or sharing_path()).read_text())
    except (OSError, ValueError):
        return Sharing()
    if not isinstance(raw, dict):
        return Sharing()
    models = raw.get("models")
    guests: dict[str, int | None] = {}
    pickers: set[str] = set()
    videoers: set[str] = set()
    named = frozenset(str(k).strip().lower() for k in raw["guests"]) \
        if isinstance(raw.get("guests"), dict) else frozenset()
    if isinstance(raw.get("guests"), dict):
        for login, entry in raw["guests"].items():
            if not isinstance(entry, dict) or "daily_tokens" not in entry:
                continue
            cap = entry["daily_tokens"]
            # Only an explicit null is unlimited; a missing or malformed cap leaves the guest out.
            if cap is None or (isinstance(cap, int) and not isinstance(cap, bool) and cap > 0):
                guests[str(login).strip().lower()] = cap
                if entry.get("pick_models") is True:
                    pickers.add(str(login).strip().lower())
                if entry.get("pick_models") is True or entry.get("videos") is True:
                    videoers.add(str(login).strip().lower())
    return Sharing(
        on=raw.get("on") is True,
        policy=POLICY_STOP if raw.get("policy") == POLICY_STOP else POLICY_FINISH,
        models=tuple(m for m in models if isinstance(m, str)) if isinstance(models, list) else (),
        boxes=tuple(b for b in raw["boxes"] if isinstance(b, str))
        if isinstance(raw.get("boxes"), list) else (),
        guests=guests,
        named=named,
        pickers=frozenset(pickers),
        videoers=frozenset(videoers),
        guest_model=raw["guest_model"].strip()
        if isinstance(raw.get("guest_model"), str) else "",
        withheld=tuple(w.strip().lower() for w in raw["withheld_models"]
                       if isinstance(w, str) and w.strip())
        if isinstance(raw.get("withheld_models"), list) else DEFAULT_WITHHELD,
        swap_idle_s=_positive(raw.get("swap_idle_s")) or DEFAULT_SWAP_IDLE_S,
        swap_restore_s=_positive(raw.get("swap_restore_s")) or DEFAULT_SWAP_RESTORE_S,
        max_tokens=_positive(raw.get("max_tokens")) or DEFAULT_MAX_TOKENS,
        max_body_bytes=_positive(raw.get("max_body_bytes")) or DEFAULT_MAX_BODY_BYTES,
        requests_per_login=_positive(raw.get("requests_per_login")) or DEFAULT_REQUESTS_PER_LOGIN,
        daily_searches=_positive(raw.get("daily_searches")) or DEFAULT_DAILY_SEARCHES,
        daily_media=_positive(raw.get("daily_media")) or DEFAULT_DAILY_MEDIA,
        pages=guest_pages.categories_of(raw.get("pages")),
        research=raw.get("research") is not False,
        speech=raw.get("speech") is not False,
        images=raw.get("images") is True,
        card_reads_images=raw.get("card_reads_images") is True,
        gpu_yield=raw.get("gpu_yield") is not False,
        gpu_unload=raw.get("gpu_unload") is not False,
        gpu_ignore=tuple(
            n for n in raw.get("gpu_ignore", []) if isinstance(n, str) and n.strip()
        ) if isinstance(raw.get("gpu_ignore"), list) else (),
        priority=PRIORITY_TURNS if raw.get("priority") == PRIORITY_TURNS else PRIORITY_STRICT,
        guest_turn_after=_positive(raw.get("guest_turn_after")) or DEFAULT_GUEST_TURN_AFTER,
        queue_wait_s=_positive(raw.get("queue_wait_s")) or DEFAULT_QUEUE_WAIT_S,
        background_yield=raw["background_yield"]
        if raw.get("background_yield") in (YIELD_OWNER, YIELD_NOBODY) else YIELD_EVERYONE,
        background_wait=WAIT_ABSOLUTE
        if raw.get("background_wait") == WAIT_ABSOLUTE else WAIT_TURNS,
        owner_first=raw.get("owner_first") is True,
        owner_swap=raw.get("owner_swap") is not False,
        private_to_friends=raw.get("private_talks") == "friends",
    )


def _positive(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def cuttable(read: Awaitable[Any]) -> tuple[asyncio.Future, anyio.CancelScope]:
    """`read` in a task that `stop_read` stops through an anyio scope, never `Task.cancel()`:
    httpcore shields the close that hands a connection back to the pool from anyio
    cancellation only, and a plain task cancel landing mid-read left it checked out for good
    (app.py `cut_off`, 2026-11-19; a guest's coding agent on the Tiiny, 2026-11-20)."""
    scope = anyio.CancelScope()

    async def run() -> Any:
        with scope:
            return await read
        raise asyncio.CancelledError  # cut: `with scope` swallowed its own cancel

    return asyncio.ensure_future(run()), scope


async def stop_read(task: asyncio.Future | None, scope: anyio.CancelScope | None) -> None:
    """Stop a `cuttable` read and wait for it. Shielded: a reader that left cancels this
    wait, and a cancelled `gather` passes a plain task cancel on to the read."""
    if task is None or scope is None or task.done():
        return
    scope.cancel()
    with anyio.CancelScope(shield=True):
        await asyncio.gather(task, return_exceptions=True)


class ReleasingStream(StreamingResponse):
    """A streaming response that runs `release` however it ends.

    A generator's own `finally` runs only once it has started. Starlette sends the response
    start before the first `__anext__`, so a client that left while queued at the gate fails
    that send and the generator never starts: its release would never run, and the gate
    would stay held. `release` must be idempotent and must not await.
    """

    def __init__(self, content, *, release: Callable[[], None], **kwargs) -> None:
        super().__init__(content, **kwargs)
        self._release = release

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._release()


class GuestUsage:
    """Token counts per login and day, in the proxy's database file. Counts only, never text."""

    def __init__(self, path: Path) -> None:
        if str(path) != ":memory:":
            path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS guest_usage (day TEXT NOT NULL, at TEXT NOT NULL,"
            " login TEXT NOT NULL, model TEXT NOT NULL, prompt_tokens INTEGER NOT NULL,"
            " completion_tokens INTEGER NOT NULL)"
        )
        # One row per search: the day and the login, never the query.
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS guest_searches (day TEXT NOT NULL, login TEXT NOT NULL)"
        )
        # One row per speech or image call: the day and the login, never the content.
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS guest_media (day TEXT NOT NULL, login TEXT NOT NULL)"
        )
        self._db.commit()

    def close(self) -> None:
        self._db.close()

    def add(
        self, login: str, model: str, prompt: int, completion: int, now: datetime | None = None
    ) -> None:
        now = now or datetime.now(UTC)
        self._db.execute(
            "INSERT INTO guest_usage VALUES (?, ?, ?, ?, ?, ?)",
            (now.date().isoformat(), now.isoformat(), login, model, prompt, completion),
        )
        self._db.commit()

    def spent_today(self, login: str, now: datetime | None = None) -> int:
        day = (now or datetime.now(UTC)).date().isoformat()
        (total,) = self._db.execute(
            "SELECT COALESCE(SUM(prompt_tokens + completion_tokens), 0) FROM guest_usage"
            " WHERE day = ? AND login = ?",
            (day, login),
        ).fetchone()
        return int(total)

    def add_search(self, login: str, now: datetime | None = None) -> None:
        day = (now or datetime.now(UTC)).date().isoformat()
        self._db.execute("INSERT INTO guest_searches VALUES (?, ?)", (day, login))
        self._db.commit()

    def searches_today(self, login: str, now: datetime | None = None) -> int:
        day = (now or datetime.now(UTC)).date().isoformat()
        (count,) = self._db.execute(
            "SELECT COUNT(*) FROM guest_searches WHERE day = ? AND login = ?", (day, login)
        ).fetchone()
        return int(count)

    def add_media(self, login: str, now: datetime | None = None) -> None:
        day = (now or datetime.now(UTC)).date().isoformat()
        self._db.execute("INSERT INTO guest_media VALUES (?, ?)", (day, login))
        self._db.commit()

    def media_today(self, login: str, now: datetime | None = None) -> int:
        day = (now or datetime.now(UTC)).date().isoformat()
        (count,) = self._db.execute(
            "SELECT COUNT(*) FROM guest_media WHERE day = ? AND login = ?", (day, login)
        ).fetchone()
        return int(count)

    def report(self, days: int = 30, now: datetime | None = None) -> dict[str, dict[str, dict]]:
        """Per login, today and the last `days` days (today included): prompt tokens,
        completion tokens, requests and searches. The day is the UTC day the caps count by."""
        today = (now or datetime.now(UTC)).date()
        since = (today - timedelta(days=days - 1)).isoformat()
        out: dict[str, dict[str, dict]] = {}
        for login, day, prompt, completion, requests in self._db.execute(
            "SELECT login, day, SUM(prompt_tokens), SUM(completion_tokens), COUNT(*)"
            " FROM guest_usage WHERE day >= ? AND day <= ? GROUP BY login, day",
            (since, today.isoformat()),
        ):
            entry = out.setdefault(login, {"today": dict(USAGE_ZERO), "window": dict(USAGE_ZERO)})
            for key, value in (("prompt_tokens", prompt), ("completion_tokens", completion),
                               ("requests", requests)):  # fmt: skip
                entry["window"][key] += value
                if day == today.isoformat():
                    entry["today"][key] += value
        for login, day, searches in self._db.execute(
            "SELECT login, day, COUNT(*) FROM guest_searches WHERE day >= ? AND day <= ?"
            " GROUP BY login, day",
            (since, today.isoformat()),
        ):
            entry = out.setdefault(login, {"today": dict(USAGE_ZERO), "window": dict(USAGE_ZERO)})
            entry["window"]["searches"] += searches
            if day == today.isoformat():
                entry["today"]["searches"] += searches
        return out


USAGE_ZERO = {"prompt_tokens": 0, "completion_tokens": 0, "requests": 0, "searches": 0}


# What the owner's phone engine may ask of the main engine's memory, through `/as/<key>`.
OWNER_MEMORY = frozenset({
    ("GET", "v1/memory/facts"), ("POST", "v1/memory/facts"),
    ("POST", "v1/memory/facts/forget"), ("POST", "v1/memory/facts/clear"),
    ("POST", "v1/memory/lessons/settle"),
})  # fmt: skip
MEMORY_BODY_BYTES = 64 * 1024
# The mark an engine puts on the short call that reads a message for lessons: it runs beside
# the login's chat, one at a time, with an answer no longer than this.
LESSON_HEADER = "x-pronis-lesson"
LESSON_MAX_TOKENS = 700
LESSON_BODY_BYTES = 64 * 1024


def guest_body(raw: bytes, max_tokens: int = DEFAULT_MAX_TOKENS) -> dict | None:
    """The guest's request rebuilt from the allowlist, or None if it is not a chat request.

    `n` is not allowed, so one request is one generation on the one slot. The answer's length
    is the guest's own limit or `max_tokens`, whichever is lower. A streamed answer always
    carries a usage frame, because the door counts from it."""
    try:
        parsed = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(parsed, dict) or not isinstance(parsed.get("messages"), list):
        return None
    body = {key: parsed[key] for key in ALLOWED_FIELDS if key in parsed}
    asked = [_positive(body.pop(key, None)) for key in ("max_tokens", "max_completion_tokens")]
    body["max_tokens"] = min([n for n in asked if n] + [max_tokens])
    body.pop("stream_options", None)
    body["stream"] = parsed.get("stream") is True
    if body["stream"]:
        body["stream_options"] = {"include_usage": True}
    _note_web_search(body)
    return body


def _note_web_search(body: dict) -> None:
    """Adds `WEB_SEARCH_NOTE` to the first system message, or a new one, if web_search is on."""
    tools = body.get("tools")
    if not isinstance(tools, list) or not any(
        isinstance(t, dict) and isinstance(t.get("function"), dict)
        and t["function"].get("name") == "web_search"
        for t in tools
    ):
        return
    messages = body["messages"]
    first = next((m for m in messages if isinstance(m, dict) and m.get("role") == "system"), None)
    if first is None:
        messages.insert(0, {"role": "system", "content": WEB_SEARCH_NOTE})
    elif isinstance(first.get("content"), str):
        first["content"] += "\n\n" + WEB_SEARCH_NOTE
    elif isinstance(first.get("content"), list):
        first["content"] = [*first["content"], {"type": "text", "text": WEB_SEARCH_NOTE}]


def _text_of(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
    return ""


def tool_sources(messages: list) -> list[str]:
    """The `Source: <url>` lines of the tool results after the last user message, in order of
    first appearance. Earlier turns' sources belong to earlier answers."""
    users = [i for i, m in enumerate(messages) if isinstance(m, dict) and m.get("role") == "user"]
    last = users[-1] if users else -1
    urls: list[str] = []
    for m in messages[last + 1 :]:
        if isinstance(m, dict) and m.get("role") == "tool":
            urls += SOURCE_LINE.findall(_text_of(m.get("content")))
    return list(dict.fromkeys(urls))


def sources_tail(urls: list[str], answer: str) -> str:
    """The list to append to `answer`, or "" when it already cites one of `urls`. The model
    ignores the note's request to cite (0 of 3 news answers on the 35B did), so the door does."""
    if not urls or any(u in answer for u in urls):
        return ""
    return SOURCES_LABEL + "".join(f"\n- {u}" for u in urls[:MAX_SOURCES])


def _with_sources(raw: bytes, urls: list[str]) -> bytes:
    """A non-streamed chat answer with the sources list appended, or `raw` unchanged."""
    try:
        answer = json.loads(raw)
        message = answer["choices"][0]["message"]
    except (ValueError, KeyError, IndexError, TypeError):
        return raw
    if not isinstance(message, dict) or message.get("tool_calls"):
        return raw
    text = message.get("content")
    tail = sources_tail(urls, text if isinstance(text, str) else "")
    if not tail or not isinstance(text, str):
        return raw
    message["content"] = text + tail
    return json.dumps(answer).encode()


def named(raw: bytes, model: str) -> bytes:
    """A non-streamed chat answer whose `model` is the one that answered, or `raw` unchanged."""
    try:
        answer = json.loads(raw)
    except ValueError:
        return raw
    if not isinstance(answer, dict) or "choices" not in answer:
        return raw
    return json.dumps({**answer, "model": model}, separators=(",", ":")).encode()


async def named_frames(source: AsyncIterator[bytes], model: str) -> AsyncIterator[bytes]:
    """Streamed twin of `named`: each complete SSE data frame gets `model` set as it passes;
    only the unfinished tail of a frame is held."""
    pending = b""
    async for chunk in source:
        head, sep, pending = (pending + chunk).rpartition(b"\n\n")
        if not sep:
            continue
        out = []
        for frame in head.split(b"\n\n"):
            if frame.startswith(b"data: {"):
                try:
                    body = json.loads(frame[6:])
                except ValueError:
                    body = None
                if isinstance(body, dict) and "choices" in body:
                    dumped = json.dumps({**body, "model": model}, separators=(",", ":"))
                    frame = b"data: " + dumped.encode()
            out.append(frame)
        yield b"\n\n".join(out) + sep
    if pending:
        yield pending


class SourcesInjector:
    """Streamed twin of `_with_sources`: watches complete SSE events and puts one extra content
    chunk with the list before the event that finishes a tool-free answer. Nothing is held back."""

    def __init__(self, urls: list[str]) -> None:
        self.urls, self.text, self.tools, self.done = urls, "", False, False

    def feed(self, events: bytes) -> bytes:
        out: list[bytes] = []
        for event in events.split(b"\n\n"):
            for line in event.splitlines():
                if not line.startswith(b"data:"):
                    continue
                try:
                    chunk = json.loads(line[len(b"data:") :])
                    choice = chunk["choices"][0]
                except (ValueError, KeyError, IndexError, TypeError):
                    continue
                delta = choice.get("delta") or {}
                self.text += delta.get("content") or ""
                self.tools = self.tools or bool(delta.get("tool_calls"))
                if choice.get("finish_reason") and not self.done:
                    self.done = True
                    tail = "" if self.tools else sources_tail(self.urls, self.text)
                    if tail:
                        extra = {**chunk, "choices": [{"index": choice.get("index", 0),
                                 "delta": {"content": tail}, "finish_reason": None}]}  # fmt: skip
                        out.append(f"data: {json.dumps(extra)}\n\n".encode())
            if event.strip():
                out.append(event + b"\n\n")
        return b"".join(out)


def asked_usage(raw: bytes) -> bool:
    """Whether the guest itself asked for the streamed usage frame the door always requests."""
    try:
        options = json.loads(raw).get("stream_options")
    except (ValueError, AttributeError):
        return False
    return isinstance(options, dict) and options.get("include_usage") is True


def _usage_only(event: bytes) -> bool:
    for line in event.splitlines():
        if line.startswith(b"data:"):
            try:
                parsed = json.loads(line[len(b"data:") :])
            except ValueError:
                return False
            return isinstance(parsed, dict) and parsed.get("choices") == []
    return False


def drop_usage_frames(buffer: bytes) -> tuple[bytes, bytes]:
    """The complete SSE events in `buffer` minus usage-only frames, and the incomplete rest.

    llama-server's usage frame carries `"choices": []` (as OpenAI's does), and a client that
    never asked for it may index `choices[0]` and fail: the desktop app's "list index out of
    range" after every answer. The door asked for it only to count tokens."""
    # shortcut: events end with a blank line written as \n\n, as llama-server writes them.
    head, sep, rest = buffer.rpartition(b"\n\n")
    if not sep:
        return b"", buffer
    kept = [event + sep for event in head.split(sep) if not _usage_only(event)]
    return b"".join(kept), rest


def _calls(message: object, tool: str) -> bool:
    """A JSON-RPC `tools/call` of `tool`."""
    return (
        isinstance(message, dict)
        and "id" in message
        and message.get("method") == "tools/call"
        and isinstance(message.get("params"), dict)
        and message["params"].get("name") == tool
    )


GOOGLE_STAND_IN = guest_engines.GOOGLE_STAND_IN
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
#: A token call is a short form; anything longer is not one.
GOOGLE_FORM_BYTES = 16 * 1024


class HourlyCalls:
    """Per login, the times of its calls in the last hour: `allow` counts one more unless the login
    already made `limit` (0 or less: none allowed)."""

    def __init__(self) -> None:
        self._times: dict[str, list[float]] = {}

    def allow(self, login: str, limit: int) -> bool:
        now = time.monotonic()
        recent = [t for t in self._times.get(login, []) if now - t < 3600.0]
        if len(recent) >= limit:
            self._times[login] = recent
            return False
        self._times[login] = [*recent, now]
        return True


async def google_token(request: Request, config: Config, client: httpx.AsyncClient) -> Response:
    """`POST /as/<key>/google/token`: a friend's engine's call to Google's token endpoint
    (`OPENJARVIS_GOOGLE_TOKEN_URL`). The door sends on only a refresh, or the exchange of a code
    whose sign-in came back to the site's own callback, with the web client's id and its secret,
    read from its file now: the engine holds only a stand-in. Google's answer comes back as is."""
    body = b""
    async for chunk in request.stream():
        body += chunk
        if len(body) > GOOGLE_FORM_BYTES:
            return _error(413, "not a token call", "too_large")
    form = parse_qs(body.decode("utf-8", "replace"))

    def one(name: str) -> str:
        return (form.get(name) or [""])[0]

    grant = one("grant_type")
    callback = config.web_origin + guest_engines.GOOGLE_CALLBACK
    if grant == "refresh_token" and one("refresh_token"):
        data = {"grant_type": grant, "refresh_token": one("refresh_token")}
    elif grant == "authorization_code" and one("code") and one("redirect_uri") == callback:
        data = {"grant_type": grant, "code": one("code"), "redirect_uri": callback}
    else:
        return _error(400, "only a refresh or a sign-in that came back to the site", "bad_grant")
    try:
        secret = Path(config.web_google_secret_file).expanduser().read_text().strip()
    except OSError:
        secret = ""
    if not secret:
        logger.warning("google token call refused: no secret in %s", config.web_google_secret_file)
        return _error(503, "Google is not set up on this box", "google_not_set_up")
    data |= {"client_id": config.web_google_client_id, "client_secret": secret}
    try:
        # shortcut: one try; the engine's own call fails and its connector says to try again.
        answer = await client.post(GOOGLE_TOKEN_URL, data=data)
    except httpx.HTTPError as exc:
        logger.warning("google token call failed: %s", type(exc).__name__)
        return _error(502, "Google could not be reached; try again shortly", "google_unreachable")
    return Response(answer.content, status_code=answer.status_code,
                    media_type=answer.headers.get("content-type", "application/json"))  # fmt: skip


def _error(status: int, message: str, kind: str) -> JSONResponse:
    return JSONResponse(
        {"error": {"message": message, "type": kind, "code": kind}}, status_code=status
    )


@dataclass(frozen=True)
class Loaded:
    """The model the server has loaded: the name guests see, and the id the server answers to."""

    name: str
    upstream_id: str
    window: int | None = None  # tokens the server holds (llama-server's `n_ctx`), when it says


def _shared_loaded(
    upstream_ids: list[str], model_path: str, shared: tuple[str, ...]
) -> Loaded | None:
    """The loaded model if the owner shares it, else None.

    The server answers to an alias (`hai-local` on every box), which says nothing about which
    weights are loaded, so the file from `/props` decides: a `sharing.json` entry names the
    GGUF file or its stem. Only a server that names no file is matched by its id. Guests see
    the stem, so a host that switches models shows a new name rather than the same alias.
    """
    if not upstream_ids:
        return None
    # shortcut: one loaded model, as llama-server with -m serves; a router-mode server with
    # several would need /props per model.
    upstream_id = upstream_ids[0]
    wanted = {name.lower() for name in shared}
    file = Path(model_path).name
    names = {file, Path(file).stem} if file else {upstream_id}
    if not {n.lower() for n in names} & wanted:
        return None
    return Loaded(Path(file).stem if file else upstream_id, upstream_id)


def where_line(model: str, on_box: bool) -> str:
    """The line that tells a guest's model what it is and where it runs."""
    host = "a separate AI box the host owns" if on_box else "the host's computer"
    return (
        f"Where you run: your model is {model}, running on {host}, not a cloud service. "
        f"You are the host's {NAME} assistant (built on OpenJarvis), which the host shares with "
        "this friend. The friend talks to you through the host's website in a browser, or "
        f"through the {NAME} app on a computer or a phone; when they say \"this website\" or "
        "\"this app\", they mean that interface, and you cannot see their screen. In the "
        "computer app your tools run on the friend's own computer; on the website and in the "
        "phone app they run on the host's computer. Before answering any question about this "
        f"website or app, OpenJarvis, {NAME}, or the model and where it runs, read the guide "
        "with pages_read (page_id guide-guest-app, or guide-borrowed-ai for how borrowing a "
        "model works) and answer from it."
    )


def stamp_where(messages: Any, model: str, on_box: bool) -> Any:
    """`messages` with the where-line at the end of the first system message."""
    return stamp_system(messages, where_line(model, on_box))


def door_load(lane, loaded: bool) -> dict:
    """What a guest's model list says about one model's lane: `loaded` is true while this
    model is the one running on its box or card now (false does not mean absent or broken);
    `waiting` is the requests ahead of a new one at that lane's gate (the owner's, a friend's
    in flight, friends queued), a count and never who; `busy_until` (ISO-8601 UTC) is there only
    while a long job on the lane has declared its end and it is still ahead, and its absence
    means none was declared, not that the lane is free."""
    seen = lane.counts()
    row: dict = {"loaded": loaded,
                 "waiting": seen["owner_requests"] + int(seen["friend_answered"])
                 + seen["friends_ahead"]}  # fmt: skip
    if "busy_until" in seen:
        row["busy_until"] = datetime.fromtimestamp(seen["busy_until"], UTC).isoformat(
            timespec="seconds").replace("+00:00", "Z")
    return row


def fixed_model(settings: Sharing, login: str) -> bool:
    """`login` is a listed guest who does not pick and so gets the `guest_model`."""
    return bool(settings.guest_model) and login in settings.guests \
        and login not in settings.pickers  # fmt: skip


def card_serves(settings: Sharing, login: str, name: str) -> bool:
    """The card's model `name` may answer `login`: anyone but a fixed friend, whose one model
    is `guest_model`, so the card answers for them only when it runs that."""
    return not fixed_model(settings, login) or name.lower() == _stem(settings.guest_model).lower()


async def lent_offers(boxes, settings: Sharing, login: str) -> dict:
    """What `login` may be served on the lent boxes: every model for a picker, the loaded ones
    for anyone else, or, when the owner names a `guest_model`, only that one for a listed guest
    who does not pick (the owner is on no guest list and is not narrowed)."""
    if boxes is None or not settings.boxes:
        return {}
    fixed = fixed_model(settings, login)
    offers = await boxes.offered(settings.boxes, fixed or login in settings.pickers,
                                 settings.withheld)  # fmt: skip
    if not fixed:
        return offers
    want = _stem(settings.guest_model).lower()
    return {k: v for k, v in offers.items() if want in (_stem(k), _stem(v[1]).lower())}


def swaps(settings: Sharing, login: str) -> bool:
    """A guest whose request may swap a lent box's model (while the owner leaves it alone)."""
    return login in settings.pickers or (bool(settings.guest_model) and login in settings.guests)


def pick_box(offers: dict, settings: Sharing, wanted: str, strict: bool, image: bool = False):
    """The lent box a chat for `wanted` is served on, or None for the card. A placeholder name
    (not one the owner lists for this card, and not asked strictly) goes to the box lent to
    this guest when it runs a chat model; a picture goes there whatever the name, because the
    card's model may not see it. The card is the fallback."""
    on_box = offers.get(wanted)
    listed = {m.lower() for m in settings.models} | {_stem(m).lower() for m in settings.models}
    if on_box is None and offers and (image or (not strict and wanted not in listed)):
        on_box = next(iter(offers.values()))
    return on_box


def _stem(name: str) -> str:
    return name[: -len(".gguf")] if name.lower().endswith(".gguf") else name


DEFAULT_WINDOW_FILE = "~/.local/state/pronis/door-windows.json"


def window_path() -> Path:
    return Path(pronis.env("PRONIS_DOOR_WINDOW_FILE", DEFAULT_WINDOW_FILE)).expanduser()


def read_windows() -> dict[str, int]:
    """model name -> the `n_ctx` llama-server reported for it when it last ran, so a listing
    made while it sleeps still says the window; {} when none was seen or the file is bad."""
    try:
        raw = json.loads(window_path().read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        logger.warning("%s is unreadable; a sleeping model is listed without its window until "
                       "it runs again", window_path())  # fmt: skip
        return {}
    return {k: v for k, v in raw.items() if isinstance(v, int) and v > 0} \
        if isinstance(raw, dict) else {}  # fmt: skip


def _remember_window(name: str, window: int) -> None:
    known = read_windows()
    if known.get(name) == window:
        return
    path = window_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({**known, name: window}), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        # A listing is never refused over a cache it could not write.
        logger.warning("could not write %s", path, exc_info=True)


# A guest may send their whole earlier history once (P6 backfill), one review per pair.
REVIEWS_PER_HOUR = 600
# Two 32 000-character texts at up to 4 bytes each, JSON escapes and the short fields.
REVIEW_BODY_BYTES = 600_000


async def _read_capped(request: Request, limit: int) -> bytes | None:
    """The body, or None once it passes `limit` bytes, without holding more than that."""
    chunks: list[bytes] = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > limit:
            return None
        chunks.append(chunk)
    return b"".join(chunks)


async def read_body(request: Request, limit: int) -> bytes | Response:
    """The body, or the 400 or 413 to answer with: a `content-length` that is no number, or one
    over `limit`, is refused before a byte is read, and a body with none (chunked) stops being
    read at `limit`. The bytes are kept on the request, so a second reader (the route asking
    the owner's next node) gets them again."""
    try:
        declared = int(request.headers.get("content-length") or 0)
    except ValueError:
        return _error(400, "content-length is not a number", "invalid_request")
    raw = None if declared > limit else await _read_capped(request, limit)
    if raw is None:
        return _error(413, f"the request is over {limit} bytes", "too_large")
    request._body = raw  # starlette's own cache: `body()` and `stream()` both replay it
    return raw


async def _asleep(backend: str) -> bool:
    """True when llama-server's own port refuses: stopped until the next request loads it."""
    if not backend:
        return False
    host, _, port = backend.rpartition(":")
    try:
        _, writer = await asyncio.wait_for(asyncio.open_connection(host, int(port)), 0.5)
    except (OSError, TimeoutError, ValueError):
        return True
    writer.close()
    return False


def search_params(query: dict[str, str]) -> dict[str, str] | None:
    """What a guest search passes on to SearXNG: the query, and the language and page when they
    are well formed, else None. Every other parameter (engines, categories, a time range, a
    result format) stays the host's, so a guest cannot steer the service."""
    q = query.get("q", "").strip()
    if not q or len(q) > MAX_QUERY_CHARS:
        return None
    # `!g`, `!!w` or `!!!w` at a word's start would route the search to an engine they picked.
    q = " ".join(re.sub(r"(?<!\S)!+\w\S*", " ", q).split())
    if not q:
        return None
    params = {"q": q, "format": "json"}
    language = query.get("language", "")
    if _LANGUAGE.fullmatch(language):
        params["language"] = language
    page = query.get("pageno", "")
    if page.isdigit() and 1 <= int(page) <= SEARCH_PAGES:
        params["pageno"] = page
    return params


def search_results(payload: object) -> list[dict[str, str]]:
    """SearXNG's answer cut to what a reader cites: title, address and summary of each web
    result. Infoboxes, engine names and the instance's own fields stay on the host."""
    results = payload.get("results") if isinstance(payload, dict) else None
    out = []
    for item in results if isinstance(results, list) else []:
        url = item.get("url") if isinstance(item, dict) else None
        if isinstance(url, str) and url.startswith(("http://", "https://")):
            out.append({
                "title": str(item.get("title") or ""),
                "url": url,
                "content": str(item.get("content") or ""),
            })  # fmt: skip
    return out


def create_guest_app(
    config: Config,
    gate: Gate,
    client: httpx.AsyncClient,
    search_client: httpx.AsyncClient | None = None,
    pages_field: Callable[[], MemoryField | None] = field_from_env,
    researcher: guest_research.Researcher | None = None,
    boxes: BoxLane | None = None,
    owner: OwnerDoor | None = None,
    memory_client: httpx.AsyncClient | None = None,
) -> Starlette:
    """`client` is the owner app's, so the llama key is added by its `BackendKey`; the guest's
    own headers are never forwarded. `search_client` reaches SearXNG and carries no key.
    `pages_field` opens the memoryfield the pages tools read, on their first call. `boxes` is
    the owner app's box lane: its gates and keys, for a box model the owner lends. `owner`
    answers the owner himself, coming from another of his boxes (own.py)."""
    usage = GuestUsage(config.db_path)
    engines = guest_engines.GuestEngines(config)
    opened: list[MemoryField | None] = []
    searcher = search_client or httpx.AsyncClient(timeout=httpx.Timeout(15.0))
    busy: dict[str, set[object]] = {}  # login -> the marks of its requests running or queued
    steps_busy: dict[str, set[object]] = {}  # the same for a lent research's own steps
    lesson_busy: dict[str, set[object]] = {}  # and for the calls marked as lesson calls
    memory_http = memory_client or httpx.AsyncClient(timeout=10.0, trust_env=False)
    # A lent research's model calls come back through this door as the guest who asked.
    lent_research = researcher or guest_research.Researcher(
        f"http://127.0.0.1:{config.confined_port}", LOGIN_HEADER,
        searxng=config.searxng,
        sources=config.research_sources,
    )

    async def loaded(shared: tuple[str, ...]) -> Loaded | None:
        response = await client.get(config.upstream + "/v1/models")
        response.raise_for_status()
        ids = [m["id"] for m in response.json().get("data", []) if isinstance(m.get("id"), str)]
        props = await client.get(config.upstream + "/props")
        said = props.json() if props.status_code == 200 else {}
        model_path = said.get("model_path")
        found = _shared_loaded(ids, model_path if isinstance(model_path, str) else "", shared)
        settings = said.get("default_generation_settings")
        n_ctx = settings.get("n_ctx") if isinstance(settings, dict) else None
        if found and isinstance(n_ctx, int) and n_ctx > 0:
            found = replace(found, window=n_ctx)
            _remember_window(found.name, n_ctx)
        return found

    def media_over(settings: Sharing, login: str) -> Response | None:
        """The 429 once a login's media calls of the day are spent, else None."""
        if usage.media_today(login) >= settings.daily_media:
            return _error(429, "daily speech, image and video cap reached", "daily_media_cap")
        return None

    def media_capped(settings: Sharing, login: str) -> Response | None:
        """Speech and images spend no tokens, so each login has a count of their own. Counted
        before the call runs, like a search: a failing box cannot be retried into a flood."""
        if (over := media_over(settings, login)) is not None:
            return over
        usage.add_media(login)
        return None

    async def speech(request: Request, settings: Sharing, login: str) -> Response:
        """The owner's box speaks and transcribes for a guest he lends that box to. Counted
        against `daily_media`, not the daily tokens beyond refusing a spent token cap."""
        if boxes is None:
            return _error(403, "the owner does not lend speech", "speech_not_shared")
        lent_box = config.speech_box in settings.boxes
        hearing = request.url.path != "/v1/audio/speech"
        gpu = hearing and settings.speech and config.transcribe_box == "gpu"
        if not (lent_box or gpu) or (hearing and not settings.speech):
            return _error(403, "the owner does not lend speech", "speech_not_shared")
        left = left_today(settings, login, usage.spent_today(login))
        if left is not None and left <= 0:
            return _error(429, "daily token cap reached", "daily_cap")
        if (capped := media_capped(settings, login)) is not None:
            return capped
        if request.url.path == "/v1/audio/speech":
            return await boxes.speak(request, name=config.speech_box, model=config.speech_model,
                                     voice=config.speech_voice, person=True)  # fmt: skip
        # shortcut: a guest whose transcribe_box is a box and who is lent another box hears
        # through `speech_box` only; one setting names one box.
        return await boxes.transcribe(request, name=config.speech_box if lent_box else None,
                                      model=config.transcribe_model, person=True,
                                      gpu=gpu)  # fmt: skip

    async def images(request: Request, settings: Sharing, login: str, *,
                     is_owner: bool = False) -> Response:
        """The owner's Tiiny draws for a guest he lends images and that box to; never any cloud
        model. The box's gate is held for the whole image (`BoxLane.image`)."""
        if boxes is None or not settings.images or config.image_box not in settings.boxes:
            return _error(403, "the owner does not lend images", "images_not_shared")
        left = left_today(settings, login, usage.spent_today(login))
        if left is not None and left <= 0:
            return _error(429, "daily token cap reached", "daily_cap")
        if (capped := media_capped(settings, login)) is not None:
            return capped
        # Drawing from pictures takes the box for minutes and pushes the owner's chat model out,
        # as a video does, so it goes with the same tick.
        return await boxes.image(request, name=config.image_box, model=config.image_model,
                                 edit_model=config.image_edit_model,
                                 may_edit=login in settings.videoers,
                                 guest=None if is_owner else login,
                                 wait_s=settings.queue_wait_s, person=True,
                                 image_max_bytes=config.video_image_max_bytes,
                                 image_max_side=config.video_image_max_side)  # fmt: skip

    async def media(settings: Sharing, login: str) -> dict:
        """The listing's `media` block: the model that draws pictures and the one that makes
        videos, whether each runs on its box now, and whether this login may ask for it."""
        pictures = boxes is not None and settings.images and config.image_box in settings.boxes
        films = boxes is not None and login in settings.videoers \
            and config.video_box in settings.boxes  # fmt: skip
        if boxes is None:
            return {"image": {"model": config.image_model, "running": False, "available": False},
                    "video": {"model": config.video_model, "running": False, "available": False}}
        return await boxes.media((config.image_box, config.image_model, pictures),
                                 (config.video_box, config.video_model, films),
                                 cache_s=config.video_media_cache_s,
                                 music_model=config.video_music_model,
                                 edit_model=config.image_edit_model
                                 if login in settings.videoers else "")  # fmt: skip

    async def videos(request: Request, settings: Sharing, login: str, *,
                     is_owner: bool = False) -> Response:
        """The owner's Tiiny makes a video for a guest whose entry ticks `videos` or
        `pick_models`, when that box is lent; never any cloud model. The box's gate is held for
        the whole job (`BoxLane.video`); a video counts as one `daily_media` call, like a
        picture."""
        if boxes is None or login not in settings.videoers \
                or config.video_box not in settings.boxes:  # fmt: skip
            return _error(403, "the owner does not lend videos to this login", "videos_not_shared")
        left = left_today(settings, login, usage.spent_today(login))
        if left is not None and left <= 0:
            return _error(429, "daily token cap reached", "daily_cap")
        if (over := media_over(settings, login)) is not None:
            return over
        # Counted once the request is valid and about to go to the box (`count`): a refusal the
        # caller can fix costs no call, and a failing box still cannot be retried into a flood.
        answer = await boxes.video(request, count=lambda: usage.add_media(login),
                                 name=config.video_box, model=config.video_model,
                                 timeout_s=config.video_timeout_s, poll_s=config.video_poll_s,
                                 poll_tries=config.video_poll_tries,
                                 guest=None if is_owner else login,
                                 wait_s=settings.queue_wait_s, person=True,
                                 image_model=config.image_model,
                                 edit_model=config.image_edit_model,
                                 music_model=config.video_music_model,
                                 music_timeout_s=config.video_music_timeout_s,
                                 image_max_bytes=config.video_image_max_bytes,
                                 image_max_side=config.video_image_max_side)  # fmt: skip
        if answer.status_code != 200:
            # The door keeps no access log, so a refusal left no trace. The code only: never
            # the login, and never a message that may repeat the prompt.
            logger.warning("video refused: %s %s", answer.status_code, _refusal_code(answer))
        return answer

    def update_file(request: Request, login: str, is_owner: bool = False) -> Response:
        """The guest app's updater: `latest.json` and the signed installer it names, read from
        the owner's updates folder. Only a file directly in that folder is served, and the
        owner's own build (`-owner` in its name, as `guest-updates.py` writes it) only to him."""
        folder = Path(config.guest_updates).resolve() if config.guest_updates else None
        name = request.url.path.removeprefix("/updates/")
        if folder and name in STABLE_UPDATES:
            name = _current_installer(folder, name)
        path = folder / name if folder and name else None
        if path is None or path.resolve().parent != folder or not path.is_file():
            return _error(404, "no such update", "not_found")
        if "-owner" in path.name and not is_owner:
            return _error(404, "no such update", "not_found")
        if path.name == "latest.json":
            # The app sends its own version, so this line is how the owner sees an update land.
            logger.info("guest app check: %s runs %s", guest_engines.login_tag(login),
                        request.query_params.get("current", "unknown")[:32])  # fmt: skip
        if path.suffix == ".json":
            # A manifest's URL never changes: without this, an app's cache hides a new release.
            return FileResponse(path, headers={"cache-control": "no-cache"})
        return FileResponse(path)

    def app_readable(request: Request, response: Response) -> Response:
        """The phone app's WebView reads `android.json` from another origin; no website may."""
        origin = request.headers.get("origin", "")
        if origin in guest_engines.APP_ORIGINS:
            response.headers["access-control-allow-origin"] = origin
            response.headers["vary"] = "Origin"
        return response

    def refused(login: str) -> tuple[Sharing, Response | None]:
        """The checks every guest request passes: sharing on, an identity, a listed login."""
        settings = read_sharing()
        if not settings.on:
            return settings, _error(503, "the owner is not sharing the model right now",
                                    "sharing_off")  # fmt: skip
        if not login:
            return settings, _error(401, "no Tailscale identity on the request", "unauthenticated")
        if login not in settings.guests:
            return settings, _error(403, "this login is not on the owner's guest list",
                                    "not_a_guest")  # fmt: skip
        return settings, None

    async def owner_lent(request: Request, login: str) -> Response | None:
        """What the door lends a guest, for the owner's phone engine calling back as him: his
        pages and research (`/mcp`), web search and spoken replies, every switch on and no cap.
        `OwnerDoor` answers everything else; None hands the request to it."""
        if (request.method, request.url.path) not in OWNER_LENT:
            return None
        own = replace(read_sharing(), research=True, speech=True, images=True,
                      videoers=frozenset({login}),
                      boxes=(config.speech_box, config.image_box, config.video_box),
                      guests={login: sys.maxsize}, daily_searches=sys.maxsize,
                      daily_media=sys.maxsize)  # fmt: skip
        if request.url.path == "/mcp":
            return await pages(request, own, login)
        if request.url.path == "/v1/search":
            return await search(request, own, login)
        if request.url.path == "/v1/images/generations":
            return await images(request, own, login, is_owner=True)
        if request.url.path == "/v1/videos/generations":
            return await videos(request, own, login, is_owner=True)
        return await speech(request, own, login)

    async def owner_memory(request: Request, path: str) -> Response:
        """The owner's phone engine's facts are the main engine's (its `door` fact store)."""
        if (request.method, path) not in OWNER_MEMORY:
            return _error(404, "not found", "not_found")
        token = config.tokens.get("phone")
        if not token:
            return _error(503, "the phone token is not set up; re-run install.sh", "no_token")
        try:
            raw = await _read_capped(request, MEMORY_BODY_BYTES)
        except ClientDisconnect:
            return Response(status_code=499)
        if raw is None:
            return _error(413, f"the request is over {MEMORY_BODY_BYTES} bytes", "too_large")
        headers = {"authorization": f"Bearer {token}", "content-type": "application/json"}
        try:
            answer = await memory_http.request(
                request.method, f"{config.openjarvis_url}/{path}", headers=headers, content=raw)
        except httpx.HTTPError as exc:
            return _error(502, f"the engine did not answer: {type(exc).__name__}", "upstream")
        return Response(answer.content, status_code=answer.status_code,
                        media_type="application/json")  # fmt: skip

    async def agent_call(request: Request, path: str) -> Response:
        who = request.headers.get(LOGIN_HEADER, "").strip().lower()
        is_owner = owner is not None and bool(who) and await owner.is_owner(who)
        if not is_owner:
            _, refusal = refused(who)
            if refusal is not None:
                return refusal
            if not guest_engines.guest_may(request.method, path.removeprefix("/agent") or "/"):
                return _error(403, "a guest may chat, not change the assistant",
                              "owner_only")  # fmt: skip
        return await engines.proxy(request, who, owner=is_owner)

    async def talk(phone: WebSocket) -> None:
        """The owner's phone, relayed to the cockpit's Talk socket. Refused before the socket is
        accepted: a web page would carry the viewer's identity, and a guest never gets Talk.
        Nothing here logs a frame's content or the login."""
        origin = phone.headers.get("origin")
        who = phone.headers.get(LOGIN_HEADER, "").strip().lower()
        if (origin is not None and origin not in guest_engines.APP_ORIGINS) or not (
            owner is not None and who and await owner.is_owner(who)
        ):
            await phone.close(1008)
            return
        await phone.accept()
        token = config.tokens.get("phone")
        if not token:
            await phone.close(1011, "the phone token is not set up; re-run install.sh")
            return
        logger.info("talk: phone connected")
        try:
            async with surface_connect(config.surface_url, max_size=None) as surface:
                await surface.send(json.dumps({"token": token}))

                async def down() -> None:
                    async for frame in surface:
                        if isinstance(frame, bytes):
                            await phone.send_bytes(frame)
                        else:
                            await phone.send_text(frame)

                async def up() -> None:
                    while True:
                        message = await phone.receive()
                        if message["type"] == "websocket.disconnect":
                            return
                        raw = message.get("text")
                        if raw is None:
                            raw = (message.get("bytes") or b"").decode("utf-8", "replace")
                        if len(raw.encode()) > TALK_FRAME_BYTES:
                            await phone.close(1009)
                            return
                        try:
                            frame = json.loads(raw)
                        except ValueError:
                            frame = None
                        kind = frame.get("type") if isinstance(frame, dict) else None
                        if isinstance(kind, str) and kind in TALK_KINDS:
                            await surface.send(raw)
                        else:
                            logger.debug("talk: dropped a phone frame of kind %r", str(kind)[:40])

                tasks = [asyncio.ensure_future(down()), asyncio.ensure_future(up())]
                try:
                    await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    for task in tasks:
                        task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
        except (OSError, ConnectionClosed, WebSocketDisconnect, RuntimeError) as exc:
            logger.info("talk: relay ended (%s)", type(exc).__name__)
        try:
            await phone.close()
        except (RuntimeError, WebSocketDisconnect):
            pass  # already closed by either side
        logger.info("talk: phone disconnected")

    # login -> (hour, POSTs this hour). Memory only: never written, gone with the process.
    posted: dict[str, tuple[str, int]] = {}
    opened_reviews: list[Reviews] = []

    async def review_call(request: Request) -> Response:
        """`POST /reviews` and `GET /reviews/owner`, for the guest app. Nothing here logs: a
        review is kept without its login, and a log line would put the two side by side."""
        origin = request.headers.get("origin")
        if origin is not None and origin not in guest_engines.APP_ORIGINS:
            return _error(403, f"only the {NAME} app may send a review", "bad_origin")
        if request.method == "OPTIONS":
            return engines.preflight(request)
        route = (request.method, request.url.path)
        if route not in (("POST", "/reviews"), ("GET", "/reviews/owner")):
            return app_readable(request, _error(404, "not found", "not_found"))
        who = request.headers.get(LOGIN_HEADER, "").strip().lower()
        if not (owner is not None and who and await owner.is_owner(who)):
            _, refusal = refused(who)
            if refusal is not None:
                return app_readable(request, refusal)
        if route[0] == "GET":
            name = await owner.name() if owner is not None else ""
            return app_readable(request, JSONResponse({"owner": name}))
        hour = datetime.now(UTC).strftime("%Y%m%d%H")
        seen_hour, count = posted.get(who, (hour, 0))
        count = count + 1 if seen_hour == hour else 1
        if count > REVIEWS_PER_HOUR:
            return app_readable(request, _error(429, "too many reviews this hour", "rate_limited"))
        posted[who] = (hour, count)
        for other in [k for k, (h, _) in posted.items() if h != hour]:
            del posted[other]
        try:
            raw = await _read_capped(request, REVIEW_BODY_BYTES)
        except ClientDisconnect:
            return Response(status_code=499)
        try:
            review = valid(json.loads(raw)) if raw is not None else None
        except ValueError:
            review = None
        if review is None:
            return app_readable(request, _error(400, "expected the four review strings or a chat",
                                                "invalid_request"))  # fmt: skip
        if not opened_reviews:
            opened_reviews.append(Reviews(reviews_path(config)))
        opened_reviews[0].add(review)
        return app_readable(request, Response(status_code=204))

    async def queue_call(request: Request) -> Response:
        """`GET /queue?model=<id>`, for the guest app: how busy the lane that model is served
        on is, as counts. Same identity check as a review; nothing here logs or names a login."""
        origin = request.headers.get("origin")
        if origin is not None and origin not in guest_engines.APP_ORIGINS:
            return _error(403, f"only the {NAME} app may ask", "bad_origin")
        if request.method == "OPTIONS":
            return engines.preflight(request)
        if request.method != "GET":
            return app_readable(request, _error(404, "not found", "not_found"))
        who = request.headers.get(LOGIN_HEADER, "").strip().lower()
        settings, refusal = refused(who)
        if refusal is not None and not (owner is not None and who and await owner.is_owner(who)):
            return app_readable(request, refusal)
        offers = await lent_offers(boxes, settings, who)
        strict = _strict(request)
        on_box = pick_box(offers, settings, request.query_params.get("model", "").lower(), strict)
        lane = boxes.gate(on_box[0].name) if on_box is not None and boxes is not None else gate
        seen = lane.counts()
        return app_readable(request, JSONResponse({
            "busy": bool(seen["owner_requests"] or seen["friend_answered"]
                         or seen["friends_ahead"]),  # fmt: skip
            "owner_requests": seen["owner_requests"],
            "friend_answered": seen["friend_answered"],
            "friends_waiting": seen["friends_ahead"]}))

    async def owner_call(request: Request) -> Response:
        """`GET /owner`, for the app: whether the login on the request is this box's owner, which
        decides only whether the app shows Talk and owner approvals; every owner route checks the
        login again itself. Every non-owner gets the same `false`, so it tells a guest list from
        nothing nowhere. Answered with sharing off too: the owner stays the owner."""
        origin = request.headers.get("origin")
        if origin is not None and origin not in guest_engines.APP_ORIGINS:
            return _error(403, f"only the {NAME} app may ask", "bad_origin")
        if request.method == "OPTIONS":
            return engines.preflight(request)
        if request.method != "GET":
            return app_readable(request, _error(404, "not found", "not_found"))
        who = request.headers.get(LOGIN_HEADER, "").strip().lower()
        is_owner = owner is not None and bool(who) and await owner.is_owner(who)
        response = JSONResponse({"owner": is_owner}, headers={"cache-control": "no-store"})
        return app_readable(request, response)

    async def door(request: Request) -> Response:
        path = request.url.path
        if path.startswith("/as/"):
            # An engine's call back to the door: the key stands for its login, which wins over
            # any header the call carries. It may not name another key or reach `/agent`.
            key, _, rest = path[4:].partition("/")
            who = engines.login_for(key) or lent_research.login_for(key)
            if who is None or rest.split("/")[0] in ("as", "agent"):
                return _error(404, "not found", "not_found")
            if rest == "google/token":
                # Only a friend's engine, never a lent research, and only while Google is on.
                if engines.login_for(key) is None or not config.google_on \
                        or request.method != "POST":  # fmt: skip
                    return _error(404, "not found", "not_found")
                login = engines.login_for(key)
                if not app.state.google_calls.allow(login, config.web_google_token_calls_per_hour):
                    return _error(429, "too many Google token calls from this assistant; it"
                                  " tries again later", "google_limit")  # fmt: skip
                return await google_token(request, config, app.state.google_http)
            if rest.startswith("v1/memory/"):
                if not engines.is_owners(key):
                    return _error(404, "not found", "not_found")
                return await owner_memory(request, rest)
            scope = dict(request.scope, path="/" + rest, raw_path=("/" + rest).encode(),
                         headers=[(k, v) for k, v in request.scope["headers"]
                                  if k != LOGIN_HEADER.encode()] + [(LOGIN_HEADER.encode(),
                                                                     who.encode())])  # fmt: skip
            return await door(Request(scope, request.receive))
        if path == "/agent" or path.startswith("/agent/"):
            if request.method == "OPTIONS":
                return engines.preflight(request)
            # A web page the viewer opens would carry their Tailscale identity here; only the
            # app's own WebView may call, and a call with no Origin is not a browser's.
            origin = request.headers.get("origin")
            if origin is not None and origin not in guest_engines.APP_ORIGINS:
                return _error(403, f"only the {NAME} app may call the assistant", "bad_origin")
            response = await agent_call(request, path)
            # The app reads an error only when it may: without this, a refusal or an engine
            # that did not start reads in the WebView as a bare "Failed to fetch".
            if origin is not None and "access-control-allow-origin" not in response.headers:
                response.headers["access-control-allow-origin"] = origin
                response.headers["vary"] = "Origin"
            return response
        if path in ("/reviews", "/reviews/owner"):
            return await review_call(request)
        if path == "/queue":
            return await queue_call(request)
        if path == "/owner":
            return await owner_call(request)
        # Tailscale Serve sets this header and strips a client's copy; the listener is loopback
        # only, so nothing else can. The guest's Authorization header is never read.
        login = request.headers.get(LOGIN_HEADER, "").strip().lower()
        origin = request.headers.get("origin", "")
        page = origin if owner is not None and await owner.page(origin) else ""
        if page and request.method == "OPTIONS":
            # A preflight carries no identity to check; the answer that follows is opened to
            # the page only when it is the owner's.
            allowed = {"access-control-allow-origin": page, "vary": "Origin",
                       "access-control-allow-methods": "GET, POST",
                       "access-control-allow-headers": "content-type",
                       "access-control-max-age": "600"}  # fmt: skip
            if request.headers.get("access-control-request-private-network") == "true":
                allowed["access-control-allow-private-network"] = "true"
            return Response(status_code=204, headers=allowed)
        update = request.method == "GET" and request.url.path.startswith("/updates/")
        if update and owner is not None and login and await owner.is_owner(login):
            # The owner's own phone app updates from here too; he is on no guest list.
            return app_readable(request, update_file(request, login, is_owner=True))
        if owner is not None and login and await owner.is_owner(login):
            response = await owner_lent(request, login) or await owner.handle(request, login)
            if page:
                response.headers["access-control-allow-origin"] = page
                response.headers["vary"] = "Origin"
            return response
        route = (request.method, request.url.path)
        if not update and route not in DEVICE_CORE_ROUTES:
            return _error(404, "not found", "not_found")
        settings, refusal = refused(login)
        if refusal is not None:
            return refusal
        if update:
            return app_readable(request, update_file(request, login))
        if request.url.path == "/v1/search":
            return await search(request, settings, login)
        if request.url.path == "/mcp":
            return await pages(request, settings, login)
        if request.url.path.startswith("/v1/audio/"):
            return await speech(request, settings, login)
        if request.url.path == "/v1/images/generations":
            return await images(request, settings, login)
        if request.url.path == "/v1/videos/generations":
            return await videos(request, settings, login)
        # A box the owner lends answers for itself; one unplugged or locked lends nothing.
        offers = await lent_offers(boxes, settings, login)
        if request.method == "GET":
            if await _asleep(config.llama_backend):
                # Unloaded until needed: the owner's list names what the next request loads,
                # and the chat that follows checks the loaded weights as always.
                names = [_stem(m) for m in settings.models]
                shared = None
            else:
                try:
                    shared = await loaded(settings.models)
                except (httpx.HTTPError, ValueError, AttributeError) as exc:
                    if not offers:
                        return _error(502, f"the model server did not answer: {type(exc).__name__}",
                                      "upstream")  # fmt: skip
                    shared = None
                names = [shared.name] if shared else []
            # `context_length` (OpenRouter's field) when the server says it, or said it the
            # last time it ran: the guest app sizes its reading of long documents by it.
            windows = {shared.name: shared.window} if shared else {
                n: w for n, w in read_windows().items() if n in names}
            # Lent boxes first: the guest app takes the first listed model when it has none
            # set, so a lent box answers by default and the card is the fallback.
            card, names = names, []
            loads = {n: door_load(gate, bool(shared) and n == shared.name) for n in card}
            for key, (box, m) in offers.items():
                if key not in {n.lower() for n in card}:
                    names.append(boxes.guest_name(m))
                    windows[names[-1]] = boxes.window(box.name, m)
                    loads[names[-1]] = door_load(boxes.gate(box.name),
                                                 boxes.is_running(box.name, m))
            # The one model a friend gets: the card's own is listed only when it is that one.
            names += [n for n in card if card_serves(settings, login, n)]
            return JSONResponse({"object": "list", "data": [
                {"id": n, "object": "model", **({"context_length": windows[n]}
                                                if windows.get(n) else {}),
                 "pronis_load": loads[n]}
                for n in names], "media": await media(settings, login)})  # fmt: skip
        left = left_today(settings, login, usage.spent_today(login))
        if left is not None and left <= 0:
            return _error(429, "daily token cap reached", "daily_cap")
        lesson = request.headers.get(LESSON_HEADER, "").strip() == "1"
        most = settings.max_body_bytes
        if lesson:
            most = min(most, LESSON_BODY_BYTES)
        try:
            raw = await _read_capped(request, most)
        except ClientDisconnect:
            return Response(status_code=499)
        if raw is None:
            return _error(413, f"the request is over {most} bytes", "too_large")
        # The answer may not run past what is left of the day; the prompt still can, once.
        cap = settings.max_tokens if left is None else min(settings.max_tokens, left)
        if lesson:
            cap = min(cap, LESSON_MAX_TOKENS)
        body = guest_body(raw, cap)
        forward_usage = asked_usage(raw)
        if body is None:
            return _error(400, "expected a JSON chat body with messages", "invalid_request")
        if lesson:  # it reads one message: the mark is no second slot for an agent's step
            body.pop("tools", None)
            body.pop("tool_choice", None)
        wanted = str(body.get("model", "")).lower()
        strict = _strict(request)
        from context.boxes import image_count  # boxes.py imports this module

        pictured = image_count(body) > 0
        on_box = pick_box(offers, settings, wanted, strict, pictured)
        if on_box is None and fixed_model(settings, login) and not any(
                card_serves(settings, login, _stem(m)) for m in settings.models):
            # Never the card for a friend whose one model is not on it: not installed on the
            # box, withheld, or the box unplugged all end here, not in someone else's model.
            return _error(503, "the model for guests is not available now; retry later",
                          "model_not_shared")  # fmt: skip
        if on_box is None and pictured and not settings.card_reads_images:
            return _error(400, "this model cannot read pictures", "no_vision")
        if on_box is None:
            # Before anything asks the model server, which could load the model onto the card.
            # The program is not named: what the owner runs is not the guest's to know.
            if await gate.gpu_busy():
                return _error(503, "the owner is using the graphics card; retry later",
                              "owner_busy")  # fmt: skip
            try:
                shared = await loaded(settings.models)
            except (httpx.HTTPError, ValueError, AttributeError) as exc:
                return _error(502, f"the model server did not answer: {type(exc).__name__}",
                              "upstream")  # fmt: skip
            listed = {m.lower() for m in settings.models}
            if shared is not None and not card_serves(settings, login, shared.name):
                return _error(503, "the model for guests is not available now; retry later",
                              "model_not_shared")  # fmt: skip
            if shared is None:
                return _error(403, "the loaded model is not one the owner shares",
                              "model_not_shared")  # fmt: skip
            # A model the owner lists but has not loaded comes from a picker that still shows
            # the one shared before: say which one is shared now. Any other name is a client's
            # placeholder (llama-server ignores the field) and gets the loaded model, unless the
            # client asked to be strict: then a swapped model must not answer in silence.
            elif wanted != shared.name.lower() and (strict or wanted in listed):
                return _error(
                    404,
                    f"the owner now shares {shared.name}, not {body.get('model', '')}",
                    "model_not_found",
                )
        aim: Callable[[], str | None] | None = None
        if on_box is not None and boxes is not None:
            box, wanted_id = on_box
            model, holder = boxes.guest_name(wanted_id), boxes.gate(box.name)
            body["model"] = wanted_id
            if swaps(settings, login):
                lent = {m for b, m in offers.values() if b.name == box.name}

                def aim() -> str | None:
                    """The box's model that answers this friend if his turn came now, None while
                    he waits for the owner to leave the box. Asked again until his turn: the
                    owner, or a friend before him, may have changed the box's model by then."""
                    running = boxes.running_on(box.name)
                    if not running or wanted_id in running \
                            or boxes.owner_idle(box.name, settings.swap_idle_s):
                        return wanted_id
                    # The owner uses the box, so its model stays: a friend who may have that one
                    # is answered by it (owner, 2026-12-29); anyone else, and a client that
                    # asked strictly, waits in line for the swap.
                    return None if strict else min(running & lent, default=None)

                with contextlib.suppress(httpx.HTTPError, ValueError, AttributeError):
                    await boxes.loaded(box)  # a failure is `wake`'s to tell
        else:
            model, holder = shared.name, gate
            body["model"] = shared.upstream_id
        # What an answer that never reports its usage (cut, or left by the guest) is charged
        # for its prompt: the prefill was spent all the same. About four bytes a token.
        estimate = len(json.dumps(body["messages"])) // 4
        urls = tool_sources(body["messages"])

        # A lent research's steps come back as the guest who asked, one after another, and must
        # neither be refused for that guest's chat nor refuse it; the research itself runs one
        # at a time for everyone, so this adds at most one request to a login. The steps are
        # counted among themselves, so the key lifts them from the login's count, not from all.
        step = hmac.compare_digest(
            request.headers.get(guest_research.KEY_HEADER, "").encode(),
            lent_research.key.encode(),
        )
        # A lesson call never takes the slot the login's next message needs.
        counts = lesson_busy if lesson else steps_busy if step else busy
        limit = 1 if lesson else settings.requests_per_login
        marks = counts.setdefault(login, set())
        if len(marks) >= limit:
            return _error(
                429,
                f"this login may run {limit} at a time; wait for one to end",
                "busy",
            )
        mark = object()
        marks.add(mark)

        def unmark() -> None:
            # Only this request's mark: a late release must not free the login's next one.
            marks.discard(mark)
            if not marks and counts.get(login) is marks:
                del counts[login]

        async def answer(cancel: asyncio.Event) -> Response | None:
            """The model's answer once the guest holds it, and the box's slot (`Pace`) while
            the box works on it; None when the owner took the box back just before, and the
            friend goes back in line. A `ReleasingStream` takes over the hold, the slot and the
            login's mark; any other response leaves the hold and the mark to the caller."""
            if on_box is None or boxes is None:
                return await answer_held(cancel, lambda: None)
            free = await boxes.slot(on_box[0], front=True, person=True)
            reply: Response | None = None
            try:
                reply = await answer_held(cancel, free)
                return reply
            finally:
                if not isinstance(reply, ReleasingStream):
                    free()

        async def answer_held(
            cancel: asyncio.Event, free: Callable[[], None]
        ) -> Response | None:
            nonlocal model

            def stamp() -> None:
                # The guest's own assistant asked "what are you running on?" answered OpenRouter.
                if not step:
                    body["messages"] = stamp_where(body["messages"], model, on_box is not None)

            if on_box is not None and boxes is not None:
                if aim is not None:
                    with contextlib.suppress(httpx.HTTPError, ValueError, AttributeError):
                        await boxes.loaded(box)  # as the box is now, not when he joined the line
                    if (now := aim()) is None:
                        return None
                    body["model"], model = now, boxes.guest_name(now)
                # An idle box lends the model it last ran; the guest's turn starts it.
                refused = await boxes.wake(
                    on_box[0], body["model"], (settings.swap_idle_s, settings.swap_restore_s)
                    if swaps(settings, login) else None)  # fmt: skip
                if refused is not None:
                    # Only an owner who came back this very moment is told `owner_busy` here.
                    return None if _refusal_code(refused) == "owner_busy" else refused
                stamp()
                try:
                    sent = await boxes.one_image_each(on_box[0], body["model"], body)
                except boxes.ImageError as exc:
                    return exc.response
                upstream_request = boxes.request(on_box[0], boxes.wire(sent))
            else:
                stamp()
                upstream_request = client.build_request(
                    "POST",
                    config.upstream + "/v1/chat/completions",
                    content=json.dumps(body).encode(),
                    headers={"content-type": "application/json"},
                )
            try:
                response = await client.send(upstream_request, stream=True)
            except httpx.HTTPError as exc:
                return _error(502, f"model server unreachable: {type(exc).__name__}", "upstream")
            content_type = response.headers.get("content-type", "")
            if on_box is not None and response.status_code == 200 and "json" in content_type:
                raw = await response.aread()
                if boxes.busy(raw):
                    await response.aclose()
                    return _error(503, "the model is busy; retry shortly", "owner_busy")
            if response.status_code != 200:
                raw = await response.aread()
                await response.aclose()
                return Response(raw, status_code=response.status_code, media_type=content_type)
            if not body["stream"]:
                return await whole(response, cancel, login, model, estimate, urls)
            held = cancel

            def release() -> None:
                free()
                holder.release_guest(held)
                unmark()
                # Never started, the generator never closes the upstream answer either; a
                # task, since this may run under a cancelled disconnect where await raises.
                if not response.is_closed:
                    asyncio.get_running_loop().create_task(response.aclose())

            return ReleasingStream(
                stream(response, cancel, login, model, estimate, forward_usage, holder, urls),
                release=release,
                media_type=content_type,
            )

        def owner_wait() -> float:
            if aim is None or aim() is not None:
                return 0.0
            return max(boxes.owner_wait(box.name, settings.swap_idle_s), 0.1)

        def swap() -> bool:
            running = boxes.running_on(box.name) if aim is not None else None
            return bool(running) and aim() in (None, wanted_id) and wanted_id not in running

        def join() -> Ticket:
            return holder.enqueue_guest(login, swap, owner_wait)

        ticket = join()
        # A swap waits for the gap between a job's cells, however long the cell (run U's ran
        # up to 46 min): no `queue_timeout` for it, the stream's comments keep it alive. Without
        # a stream nothing does.
        wait_s = None if swap() and body["stream"] else settings.queue_wait_s
        if not ticket.ready.done() and body["stream"]:
            return queued(holder, ticket, join, wait_s, unmark, answer)
        cancel: asyncio.Event | None = None
        handed_off = False
        try:
            deadline = time.monotonic() + (float("inf") if wait_s is None else wait_s)
            while True:
                left = deadline - time.monotonic()
                try:
                    cancel = await holder.admitted(ticket, None if left == float("inf") else left)
                except TimeoutError:
                    return JSONResponse(QUEUE_TIMEOUT_ERROR, status_code=503)
                if await request.is_disconnected():
                    # Left while queued: a generation now would run for nobody.
                    return Response(status_code=499)
                reply = await answer(cancel)
                if reply is not None:
                    break
                holder.release_guest(cancel)
                cancel = None
                ticket = join()
                if body["stream"]:
                    reply = queued(holder, ticket, join, wait_s, unmark, answer)
                    break
            handed_off = isinstance(reply, ReleasingStream)
            return reply
        finally:
            if not handed_off:
                unmark()
                if cancel is not None:
                    holder.release_guest(cancel)

    def queued(
        holder: Gate,
        ticket: Ticket,
        join: Callable[[], Ticket],
        wait_s: float | None,
        unmark: Callable[[], None],
        answer: Callable[[asyncio.Event], Awaitable[Response | None]],
    ) -> ReleasingStream:
        """A streaming guest who must wait: the stream opens now and says its place every
        few seconds as an SSE comment, which clients skip and which keeps the connection
        alive; then the answer, or its refusal as an error frame. An `answer` of None sends him
        back in line (`join`)."""
        held: dict[str, object] = {}

        def release() -> None:
            if held.setdefault("released", False):
                return
            held["released"] = True
            inner = held.pop("inner", None)
            if isinstance(inner, ReleasingStream):
                inner._release()
                # Its generator counts the guest's usage in its `finally`; never awaited here.
                asyncio.get_running_loop().create_task(inner.body_iterator.aclose())
                return
            holder.leave(ticket)
            unmark()

        async def frames() -> AsyncIterator[bytes]:
            nonlocal ticket
            loop = asyncio.get_running_loop()
            deadline = loop.time() + (float("inf") if wait_s is None else wait_s)
            inner = None
            while inner is None:
                while not ticket.ready.done():
                    left = deadline - loop.time()
                    if left <= 0:
                        error = json.dumps(QUEUE_TIMEOUT_ERROR)
                        yield f"data: {error}\n\ndata: [DONE]\n\n".encode()
                        return
                    yield f": queue-detail {json.dumps(holder.counts(ticket))}\n\n".encode()
                    yield f": queued {holder.ahead(ticket)}\n\n".encode()
                    await asyncio.wait({ticket.ready}, timeout=min(QUEUED_EVERY_S, left))
                inner = held["inner"] = await answer(ticket.cancel)
                if inner is None:
                    holder.leave(ticket)
                    ticket = join()
            if isinstance(inner, ReleasingStream):
                async for chunk in inner.body_iterator:
                    yield chunk if isinstance(chunk, bytes) else str(chunk).encode()
            else:
                yield b"data: " + bytes(inner.body) + b"\n\ndata: [DONE]\n\n"

        return ReleasingStream(frames(), release=release, media_type="text/event-stream")

    async def search(request: Request, settings: Sharing, login: str) -> Response:
        """A web search through the host's SearXNG. Not the model: no gate, no card check.
        The query is passed on and forgotten: only the day's count per login is kept."""
        if not config.searxng:
            return _error(503, "the owner offers no web search", "search_off")
        params = search_params(dict(request.query_params))
        if params is None:
            return _error(
                400, f"expected a query `q` of 1 to {MAX_QUERY_CHARS} characters", "invalid_request"
            )
        if usage.searches_today(login) >= settings.daily_searches:
            return _error(429, "daily search cap reached", "daily_search_cap")
        # Counted before it runs, so a failing search still uses one: a guest cannot retry a
        # broken service into a flood of upstream queries.
        usage.add_search(login)
        failed = ""
        try:
            # A form body rather than a query string: no URL carrying the words reaches a log.
            response = await searcher.post(config.searxng + "/search", data=params)
            response.raise_for_status()
            results = search_results(response.json())
        except (httpx.HTTPError, ValueError) as exc:
            failed, results = type(exc).__name__, []
        # SearXNG down, or every engine it asks refused it: research's chain, which is ddgs.
        # An empty later page is the end of the results, not a failure.
        if not results and params.get("pageno", "1") == "1":
            results = search_results(await lent_research.search(params["q"]))
            logger.info("guest search fell back to research: %d results", len(results))
        if not results and failed:
            return _error(502, f"the search service did not answer: {failed}", "upstream")
        return JSONResponse({"query": params["q"], "results": results})

    async def pages(request: Request, settings: Sharing, login: str) -> Response:
        """The owner's pages, read-only (`guest_pages`), and his research (`guest_research`).
        The pages are not the model: no gate, no tally. A research run's model calls are.
        The app's guides are always readable, so nothing lent is no refusal."""
        try:
            raw = await _read_capped(request, MAX_MCP_BYTES)
        except ClientDisconnect:
            return Response(status_code=499)
        if raw is None:
            return _error(413, f"the request is over {MAX_MCP_BYTES} bytes", "too_large")
        try:
            message = json.loads(raw)
        except ValueError:
            return JSONResponse(
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}}
            )
        if _calls(message, guest_research.TOOL["name"]):
            meta = message["params"].get("_meta")
            token = meta.get("progressToken") if isinstance(meta, dict) else None
            if isinstance(token, (str, int)) and not isinstance(token, bool):
                return StreamingResponse(
                    research_steps(message, settings, login, token),
                    media_type="text/event-stream", headers={"cache-control": "no-store"},
                )
            return JSONResponse(await research(message, settings, login))
        field = opened[0] if opened else None
        if not opened:
            try:
                field = await asyncio.to_thread(pages_field)
                opened.append(field)
            # Not kept: the embedder may be back on the next call. The tools say "no pages".
            except Exception as exc:  # noqa: BLE001
                logger.warning("the guest pages could not open the memoryfield: %s", exc)
        plugins = field.shared_root / "plugins" if field and field.shared_root else None
        reply = await asyncio.to_thread(guest_pages.handle, field, settings.pages, plugins, message)
        if reply is None:  # a notification
            return Response(status_code=202)
        if message.get("method") == "tools/list" and "result" in reply:
            # With no pages lent, reading still serves the app's guides.
            tools = reply["result"]["tools"]
            lent = [t for t in tools if settings.pages or t["name"] == "pages_read"]
            reply["result"]["tools"] = lent + ([guest_research.TOOL] if settings.research else [])
        return JSONResponse(reply)

    async def research_steps(
        message: dict, settings: Sharing, login: str, token: str | int
    ) -> AsyncIterator[str]:
        """MCP Streamable HTTP: each step of the run as a `notifications/progress` event,
        then the result. A guest who leaves cancels this, and so the run."""
        steps: asyncio.Queue[str] = asyncio.Queue()
        run = asyncio.ensure_future(research(message, settings, login, steps.put))
        try:
            count = 0
            while not run.done() or not steps.empty():
                get = asyncio.ensure_future(steps.get())
                await asyncio.wait({get, run}, return_when=asyncio.FIRST_COMPLETED)
                if not get.done():
                    get.cancel()
                    continue
                count += 1
                note = {"jsonrpc": "2.0", "method": "notifications/progress", "params": {
                    "progressToken": token, "progress": count, "message": get.result(),
                }}
                yield f"event: message\ndata: {json.dumps(note)}\n\n"
            yield f"event: message\ndata: {json.dumps(run.result())}\n\n"
        finally:
            run.cancel()

    async def research(
        message: dict, settings: Sharing, login: str,
        on_progress: guest_research.Progress | None = None,
    ) -> dict:
        args = message["params"].get("arguments") or {}
        if not settings.research:
            text, is_error = "the owner does not lend his research right now", True
        elif not isinstance(args, dict):
            text, is_error = "arguments must be an object", True
        else:
            try:
                text, is_error = await lent_research.run(args, login, on_progress)
            except ValueError as failure:
                text, is_error = str(failure), True
        result = {"content": [{"type": "text", "text": text}], "isError": is_error}
        return {"jsonrpc": "2.0", "id": message["id"], "result": result}

    async def whole(
        response: httpx.Response,
        cancel: asyncio.Event,
        login: str,
        model: str,
        estimate: int,
        urls: list[str] | None = None,
    ) -> Response:
        """A non-streamed answer, read whole unless the owner takes the model back first."""
        content_type = response.headers.get("content-type", "")
        read, reading = cuttable(response.aread())
        cut = asyncio.ensure_future(cancel.wait())
        prompt, completion = estimate, 0
        try:
            await asyncio.wait({read, cut}, return_when=asyncio.FIRST_COMPLETED)
            if not read.done():
                return JSONResponse(OWNER_PRIORITY_ERROR, status_code=503)
            raw = read.result()
            counted = usage_of(usage_of_answer(raw, content_type))
            if counted[0] or counted[1]:
                prompt, completion = counted[0], counted[1]
            return Response(_with_sources(named(raw, model), urls or []), status_code=200,
                            media_type=content_type)  # fmt: skip
        finally:
            # Counted before any await, as in `stream`: a guest that left cancels this.
            usage.add(login, model, prompt, completion)
            cut.cancel()
            await stop_read(read, reading)
            await response.aclose()

    async def stream(
        response: httpx.Response,
        cancel: asyncio.Event,
        login: str,
        model: str,
        estimate: int,
        forward_usage: bool = False,
        holder: Gate | None = None,
        urls: list[str] | None = None,
    ) -> AsyncIterator[bytes]:
        chunks: list[bytes] = []
        pending = b""
        sources = SourcesInjector(urls) if urls else None
        cut = asyncio.ensure_future(cancel.wait())
        step: asyncio.Future | None = None
        reading: anyio.CancelScope | None = None
        chunk_source = named_frames(response.aiter_raw(), model).__aiter__()
        try:
            while True:
                step, reading = cuttable(chunk_source.__anext__())
                await asyncio.wait({step, cut}, return_when=asyncio.FIRST_COMPLETED)
                if cut.done():
                    yield f"data: {json.dumps(OWNER_PRIORITY_ERROR)}\n\ndata: [DONE]\n\n".encode()
                    return
                try:
                    chunk = step.result()
                except StopAsyncIteration:
                    if pending:
                        yield pending
                    return
                chunks.append(chunk)
                if forward_usage and sources is None:
                    yield chunk
                    continue
                if forward_usage:
                    head, sep, pending = (pending + chunk).rpartition(b"\n\n")
                    out = head + sep
                else:
                    out, pending = drop_usage_frames(pending + chunk)
                if sources is not None:
                    out = sources.feed(out)
                if out:
                    yield out
        finally:
            # Counted and released before any await: a client that left cancels this
            # generator, and an await here would be cancelled with it.
            raw = b"".join(chunks)
            prompt, completion, _ = usage_of(usage_of_answer(raw, "text/event-stream"))
            if not prompt and not completion:
                # shortcut: a cut stream never reaches its final usage frame, so the prompt is
                # the byte estimate and the completion the content frames seen (about one token
                # each); upgrade by tokenizing the request through llama-server's /tokenize.
                prompt, completion = estimate, raw.count(b'"content"')
            usage.add(login, model, prompt, completion)
            (holder or gate).release_guest(cancel)
            cut.cancel()
            await stop_read(step, reading)
            await response.aclose()

    @asynccontextmanager
    async def lifespan(_: Starlette) -> AsyncIterator[None]:
        # Looked up when called, so a test's stand-in replaces the real systemctl.
        watch = asyncio.ensure_future(app.state.gate.watch_card(lambda: unload_model()))
        try:
            yield
        finally:
            watch.cancel()
            await engines.close()
            usage.close()
            if search_client is None:
                await searcher.aclose()
            if memory_client is None:
                await memory_http.aclose()

    app = Starlette(
        # One catch-all, so a wrong method or path is a 404 and not a 405 that names a route.
        routes=[
            WebSocketRoute("/talk", talk),
            Route(
                "/{rest:path}",
                door,
                methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"],
            )
        ],
        lifespan=lifespan,
    )
    app.state.usage = usage
    app.state.refused = refused  # the web door judges a device token's login by it
    app.state.engines = engines
    app.state.gate = gate
    # Only Google's token endpoint, for a friend's engine (google_token).
    app.state.google_http = httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=10.0))
    app.state.google_calls = HourlyCalls()
    return app


#: The verified email oauth2-proxy passes on (`--pass-user-headers`); it replaces a client's copy.
WEB_LOGIN_HEADER = b"x-forwarded-email"
#: All the site calls; oauth2-proxy sends nothing else here (pronis-web-auth.service upstreams).
_SITE_ROUTES = r"/agent(/.*)?|/reviews|/reviews/owner|/queue"
#: `/app/link` is the consent page the app opens in the browser.
WEB_ROUTES = re.compile(_SITE_ROUTES + r"|/app/link", re.DOTALL)
#: What a device token reaches: the site's calls, and what a tailnet guest's app calls.
DEVICE_ROUTES = re.compile(_SITE_ROUTES, re.DOTALL)
DEVICE_CORE_ROUTES = (
    ("GET", "/v1/models"), ("POST", "/v1/chat/completions"), ("GET", "/v1/search"),
    ("POST", "/mcp"), ("POST", "/v1/audio/speech"), ("POST", "/v1/audio/transcriptions"),
    ("POST", "/v1/images/generations"), ("POST", "/v1/videos/generations"),
)  # fmt: skip
#: The body of `/app/link`'s form and `/app/token`'s JSON: a few hundred bytes.
APP_BODY_BYTES = 4096
#: What a browser says of a request's source: the site itself, or an address typed in.
WEB_SOURCES = (None, b"same-origin", b"none")
#: What Caddy adds to every request it forwards, after dropping a visitor's copy: any other
#: local program can reach the loopback port, but does not hold the secret.
WEB_DOOR_HEADER = b"x-door-secret"
#: The engine's connector sign-in (`/v1/connectors/<id>/oauth/...`): on the web port only
#: Google's start is served, while the site offers Google; the sign-in comes back on the site's
#: one callback (`guest_engines.GOOGLE_CALLBACK`), never on the engine's own path.
WEB_CONNECTOR_OAUTH = re.compile(r"/agent/v1/connectors/[^/]+/oauth(/.*)?", re.DOTALL)
WEB_GOOGLE_START = re.compile(
    r"/agent/v1/connectors/(gcalendar|gdrive|gmail|gcontacts)/oauth/start"
)
#: How long a sign-in started on the site may take to come back: the engine's own limit.
OAUTH_STATE_TTL_S = 600.0
#: The engine's answer to a sign-in start is a short JSON address; anything longer is refused.
START_BODY_BYTES = 64 * 1024


class SignIns:
    """The Google sign-ins started on the site and not yet back: state -> (login, connector,
    started at). Each login holds at most `per_login`, its own oldest dropped past it, so one
    friend's starts never push out another's; a state already open is refused, never replaced."""

    def __init__(self, per_login: int) -> None:
        self.per_login = max(1, per_login)
        self._open: dict[str, tuple[str, str, float]] = {}

    def add(self, state: str, login: str, connector: str) -> bool:
        now = time.monotonic()
        for old, (_, _, at) in list(self._open.items()):
            if now - at > OAUTH_STATE_TTL_S:
                del self._open[old]
        if state in self._open:
            return False
        mine = [s for s, (who, _, _) in self._open.items() if who == login]
        for old in mine[: max(0, len(mine) - self.per_login + 1)]:
            del self._open[old]
        self._open[state] = (login, connector, now)
        return True

    def get(self, state: str) -> tuple[str, str, float] | None:
        entry = self._open.get(state)
        if entry is None or time.monotonic() - entry[2] > OAUTH_STATE_TTL_S:
            return None
        return entry

    def take(self, state: str) -> tuple[str, str, float] | None:
        entry = self.get(state)
        self._open.pop(state, None)
        return entry


def _remember_sign_in(send: Send, record: Callable[[dict, bytes], bool]) -> Send:
    """`send`, holding the response back until its body is whole, so `record` reads the consent
    page's address (a JSON `auth_url`, or a redirect's Location) before it goes on as it came.
    An answer past START_BODY_BYTES, or one `record` refuses, reaches the page as a 502."""
    held: dict | None = None
    body = bytearray()

    async def refuse() -> None:
        await send({"type": "http.response.start", "status": 502,
                    "headers": [(b"content-type", b"application/json")]})  # fmt: skip
        await send({"type": "http.response.body", "body": json.dumps({"error": {
            "message": "Google sign-in could not start; try again", "type": "bad_start",
            "code": "bad_start"}}).encode()})  # fmt: skip

    async def wrapped(message: dict) -> None:
        nonlocal held
        if message["type"] == "http.response.start":
            held = message
            return
        if message["type"] == "http.response.body" and held is not None:
            if held.get("status") == 0:  # already refused: drop the rest of the body
                return
            body.extend(message.get("body", b""))
            if len(body) > START_BODY_BYTES:
                held = {"status": 0}
                return await refuse()
            if message.get("more_body"):
                return
            if not record(held, bytes(body)):
                return await refuse()
            await send(held)
            await send({"type": "http.response.body", "body": bytes(body)})
            return
        await send(message)

    return wrapped


def web_door(app: Starlette, web_port: int, site_origin: str, owner: OwnerDoor | None,
             secret: str = "", google: bool = False, sign_ins_per_login: int = 8,
             devices: Devices | None = None, body_seconds: float = 10.0):
    """The guest door for a browser (D.209), on its own loopback port, which only oauth2-proxy
    calls. There the signed-in email is the login, checked against the same Sharing list and
    limits as a Tailscale login; the tailnet's header is dropped, and the site's own page counts
    as the app. The owner is never signed in this way: his door would be one Google password
    from the internet. Requests on any other port pass through unchanged.

    Every request there must carry `secret` as `X-Door-Secret`; with no secret set none does.

    With `google` (`Config.google_on`), a friend connects Google from the site: their start is
    asked for with their signed-in address as Google's `login_hint`, its one-time state is kept
    with their login, and Google's return to the site's callback reaches that login's engine
    only, signed in as the same address, once, within OAUTH_STATE_TTL_S.

    With `devices` (D.212), the app signs in through the site: `/app/link` (consent page, then a
    one-time code), `/app/token` (the code and the app's PKCE verifier for a device token), and
    any request carrying `Authorization: Bearer pdt_...` is that token's login, on the routes a
    tailnet guest's app calls. That path comes by Caddy without oauth2-proxy, so a bearer is
    never sent on with an email; the Authorization header never reaches the door or an engine."""
    sign_ins = SignIns(sign_ins_per_login)

    def started(login: str, connector: str) -> Callable[[dict, bytes], bool]:
        def record(start: dict, body: bytes) -> bool:
            url = ""
            if start["status"] == 200:
                try:
                    url = str(json.loads(body).get("auth_url", ""))
                except (ValueError, AttributeError):
                    url = ""
            elif 300 <= start["status"] < 400:
                url = dict(start.get("headers", [])).get(b"location", b"").decode("latin-1")
            try:
                state = (parse_qs(urlparse(url).query).get("state") or [""])[0]
            except ValueError:  # an address no browser could open: a bad start, like any other
                return False
            # An answer with no state (an engine error) goes on as it came; it starts nothing.
            return sign_ins.add(state, login, connector) if state else True

        return record

    async def came_back(scope, receive, send, email: str) -> None:
        """Google's return to the site: sent on to the engine of the login that started it."""
        if scope["method"] != "GET":
            return await _error(404, "not found", "not_found")(scope, receive, send)
        query = parse_qs(scope["query_string"].decode("latin-1"))
        state = (query.get("state") or [""])[0]
        # Looked at first, taken only by its own login: another account's return cancels nothing.
        entry = sign_ins.get(state)
        if entry is None:
            return await _error(400, "this Google sign-in is unknown or expired; start it again"
                                " from Settings", "bad_state")(scope, receive, send)  # fmt: skip
        login, connector, _ = entry
        if login != email:
            return await _error(403, "this Google sign-in was started by another account",
                                "other_login")(scope, receive, send)  # fmt: skip
        sign_ins.take(state)
        path = f"/agent/v1/connectors/{connector}/oauth/callback"
        drop = (LOGIN_HEADER.encode(), WEB_LOGIN_HEADER, WEB_DOOR_HEADER, b"origin",
                b"authorization")
        headers = [(k, v) for k, v in scope["headers"] if k not in drop]
        headers.append((LOGIN_HEADER.encode(), email.encode()))
        await app(dict(scope, path=path, raw_path=path.encode(), headers=headers), receive, send)

    if not secret:
        logger.warning("PRONIS_WEB_DOOR_SECRET is empty: every request to the web door is refused")
    wanted = secret.encode()

    def with_cors(send: Send, origin: bytes | None) -> Send:
        """The app's WebView reads an answer only with its own origin allowed, errors too; the
        core sets it for `/agent` alone. Never another origin, never `*`."""
        if origin is None or origin.decode("latin-1") not in guest_engines.APP_ORIGINS:
            return send

        async def wrapped(message: dict) -> None:
            if message["type"] == "http.response.start":
                names = {k.lower() for k, _ in message.get("headers", [])}
                extra = [] if b"access-control-allow-origin" in names else [
                    (b"access-control-allow-origin", origin), (b"vary", b"Origin")]
                message = dict(message, headers=[*message.get("headers", []), *extra])
            await send(message)

        return wrapped

    async def call_core(scope, receive, send, email: str, *, google_start=None,
                        keep_origin: bool = False) -> None:
        # Authorization never goes on: the door does not read it and an engine must not hold it.
        drop = (LOGIN_HEADER.encode(), WEB_LOGIN_HEADER, WEB_DOOR_HEADER, b"authorization")
        headers = [(k, v) for k, v in scope["headers"] if k not in drop]
        if not keep_origin:
            # The site is the app: same origin, so the door's app-only check would refuse it.
            headers = [(k, v) for k, v in headers if k != b"origin"]
        if email:
            headers.append((LOGIN_HEADER.encode(), email.encode()))
        if google_start and email and scope["method"] == "GET":
            # Google preselects the account signed in on the site; a hint the page sent is not it.
            query = [(k, v) for k, v in parse_qsl(scope["query_string"].decode("latin-1"))
                     if k != "login_hint"] + [("login_hint", email)]  # fmt: skip
            scope = dict(scope, query_string=urlencode(query).encode())
            send = _remember_sign_in(send, started(email, google_start.group(1)))
        await app(dict(scope, headers=headers), receive, send)

    def closing(response: Response) -> Response:
        """A refused body is left unread: the connection ends with the answer."""
        response.headers["connection"] = "close"
        return response

    async def app_body(scope, receive, given: dict) -> bytes | Response:
        """The small body of `/app/link` or `/app/token`, or the refusal: 411 with no length,
        413 past APP_BODY_BYTES (neither read), 408 when it is not all in within `body_seconds`
        (a stranger may call `/app/token`, so a slow body must not hold a connection)."""
        length = given.get(b"content-length", b"")
        if not length.isdigit():
            return closing(_error(411, "send the body with a Content-Length", "length_required"))
        if int(length) > APP_BODY_BYTES:
            return closing(_error(413, "that body is too large", "body_too_large"))
        try:
            raw = await asyncio.wait_for(
                _read_capped(Request(scope, receive), APP_BODY_BYTES), body_seconds)
        except TimeoutError:
            return closing(_error(408, "the body did not arrive in time", "body_timeout"))
        except ClientDisconnect:
            return b""
        return _error(413, "that body is too large", "body_too_large") if raw is None else raw

    def same_site(given: dict) -> bool:
        origin = given.get(b"origin")
        return (origin is None or origin == site_origin.encode()) \
            and given.get(b"sec-fetch-site") in WEB_SOURCES  # fmt: skip

    async def link(scope, receive, send, given: dict, email: str) -> None:
        """The consent page (GET) and its Allow (POST), reached through oauth2-proxy."""
        method = scope["method"]
        if method not in ("GET", "POST"):
            return await _error(404, "not found", "not_found")(scope, receive, send)
        if not email:
            return await _error(401, "sign in first", "unauthenticated")(scope, receive, send)
        if method == "POST" and not same_site(given):
            return await _error(403, "only the site itself may call", "bad_origin")(
                scope, receive, send)
        if method == "GET":
            fields = parse_qs(scope["query_string"].decode("latin-1"), keep_blank_values=True)
        else:
            raw = await app_body(scope, receive, given)
            if isinstance(raw, Response):
                return await raw(scope, receive, send)
            fields = parse_qs(raw.decode("latin-1"), keep_blank_values=True)
        chosen = parse_link(fields)
        if chosen is None:  # no redirect to an address nobody checked
            return await HTMLResponse(invalid_page(), 400, PAGE_HEADERS)(scope, receive, send)
        if owner is not None and await owner.is_owner(email):
            return await _error(403, "the owner uses the tailnet, not the website",
                                "owner_on_web")(scope, receive, send)  # fmt: skip
        _, refusal = app.state.refused(email)
        if refusal is not None:
            return await refusal(scope, receive, send)
        if method == "GET":
            return await HTMLResponse(consent_page(email, chosen), 200, PAGE_HEADERS)(
                scope, receive, send)
        code = devices.new_code(email, chosen)
        await Response(status_code=303, headers={
            **PAGE_HEADERS, "location": redirect_to(chosen["redirect"], code=code,
                                                    state=chosen["state"])})(scope, receive, send)

    def bad_code() -> JSONResponse:
        return _error(400, "this sign-in code is unknown, used or expired; sign in again",
                      "bad_code")

    def signed_out() -> JSONResponse:
        out = _error(401, "this device is signed out; sign in again", "signed_out")
        out.headers["www-authenticate"] = "Bearer"
        return out

    def unreadable() -> JSONResponse:
        return _error(503, "device sign-in is unavailable on this box right now",
                      "devices_unreadable")

    async def exchange(scope, receive, send, given: dict) -> None:
        """`POST /app/token`: the code and the app's verifier for a device token."""
        raw = await app_body(scope, receive, given)
        if isinstance(raw, Response):
            return await raw(scope, receive, send)
        try:
            body = json.loads(raw) if raw else None
            code, verifier = body["code"], body["verifier"]
        except (ValueError, KeyError, TypeError):
            code = verifier = None
        if not devices.readable():
            return await unreadable()(scope, receive, send)
        entry = devices.take_code(code, verifier) if isinstance(code, str) and isinstance(
            verifier, str) else None  # fmt: skip
        if entry is not None:
            login = entry["login"]
            _, refusal = app.state.refused(login)
            if refusal is not None or (owner is not None and await owner.is_owner(login)):
                entry = None
        if entry is None:
            return await bad_code()(scope, receive, send)
        try:
            token = devices.add(login, entry["device"])
        except (Unreadable, OSError):
            return await unreadable()(scope, receive, send)
        await JSONResponse({"token": token, "login": login, "device": entry["device"],
                            "idle_days": devices.idle_days},
                           headers={"cache-control": "no-store"})(scope, receive, send)  # fmt: skip

    async def by_device(scope, receive, send, given: dict, token: str | None) -> None:
        """A request carrying a device token, or `DELETE /app/token`."""
        origin = given.get(b"origin")
        send = with_cors(send, origin)
        if given.get(WEB_LOGIN_HEADER, b"").strip():
            return await _error(400, "one identity only: the site's or a device's",
                                "both_identities")(scope, receive, send)  # fmt: skip
        try:
            found = devices.lookup(token) if token else None
        except Unreadable:
            return await unreadable()(scope, receive, send)
        if found is None:
            return await signed_out()(scope, receive, send)
        key, entry = found
        login, path, method = entry["login"], scope["path"], scope["method"]
        if owner is not None and await owner.is_owner(login):
            return await _error(403, "the owner uses the tailnet, not the website",
                                "owner_on_web")(scope, receive, send)  # fmt: skip
        if path == "/app/token" and method == "DELETE":
            try:
                devices.remove(key)
            except (Unreadable, OSError):
                return await unreadable()(scope, receive, send)
            return await Response(status_code=204)(scope, receive, send)
        settings, refusal = app.state.refused(login)
        if refusal is not None:
            # off the list: only removal ends a device's tokens, never a broken or zeroed entry
            if refusal.status_code == 403 and login not in settings.named:
                try:
                    devices.remove_login(login)
                except (Unreadable, OSError):
                    return await unreadable()(scope, receive, send)
            return await refusal(scope, receive, send)
        devices.used(key)
        google_start = WEB_GOOGLE_START.fullmatch(path) if google else None
        if not ((DEVICE_ROUTES.fullmatch(path) and path != guest_engines.GOOGLE_CALLBACK
                 and not (WEB_CONNECTOR_OAUTH.fullmatch(path) and not google_start))
                or (method, path) in DEVICE_CORE_ROUTES):  # fmt: skip
            return await _error(404, "not found", "not_found")(scope, receive, send)
        if origin is not None and origin.decode("latin-1") not in guest_engines.APP_ORIGINS:
            return await _error(403, f"only the {NAME} app may call", "bad_origin")(
                scope, receive, send)
        # No Sec-Fetch-Site check: a bearer is not ambient, so another site cannot ride it.
        await call_core(scope, receive, send, login, google_start=google_start, keep_origin=True)

    def bearer_of(given: dict) -> str | None:
        scheme, _, value = given.get(b"authorization", b"").decode("latin-1").partition(" ")
        value = value.strip()
        return value if scheme.lower() == "bearer" and value.startswith(TOKEN_PREFIX) else None

    async def asgi(scope, receive, send) -> None:
        if scope["type"] == "lifespan" or (scope.get("server") or (None, None))[1] != web_port:
            return await app(scope, receive, send)
        if scope["type"] != "http":  # `/talk` is the owner's phone
            return await send({"type": "websocket.close", "code": 1008})
        given = dict(scope["headers"])
        if not wanted or not hmac.compare_digest(given.get(WEB_DOOR_HEADER, b""), wanted):
            return await _error(403, "not through the site", "no_door_secret")(
                scope, receive, send)
        # Caddy routes on any Authorization value matching, this listener reads one: never both.
        if sum(name == b"authorization" for name, _ in scope["headers"]) > 1:
            return await _error(400, "one Authorization header only", "invalid_request")(
                scope, receive, send)
        email = given.get(WEB_LOGIN_HEADER, b"").decode("latin-1").strip().lower()
        path = scope["path"]
        if devices is not None:
            token = bearer_of(given)
            if path == "/app/link":
                return await link(scope, receive, send, given, email)
            if path == "/app/token" and scope["method"] == "POST":
                return await exchange(scope, receive, with_cors(send, given.get(b"origin")),
                                      given)
            if path == "/app/token" and scope["method"] == "OPTIONS":
                return await guest_engines.GuestEngines.preflight(Request(scope))(
                    scope, receive, send)
            if path == "/app/token" and scope["method"] == "DELETE" or token:
                return await by_device(scope, receive, send, given, token)
            if scope["method"] == "OPTIONS" and not email and (
                    DEVICE_ROUTES.fullmatch(path) or any(path == p for _, p in DEVICE_CORE_ROUTES)
                    or path == "/owner"):  # the app's owner check, answered 404 to a device
                return await guest_engines.GuestEngines.preflight(Request(scope))(
                    scope, receive, send)
        if not email:  # oauth2-proxy always names one; without it the request skipped the sign-in
            # The app without a key, routed here by its origin, must read this to start a sign-in.
            return await _error(401, "sign in through the site", "signed_out")(
                scope, receive, with_cors(send, given.get(b"origin")))
        if google and email and path == guest_engines.GOOGLE_CALLBACK:
            return await came_back(scope, receive, send, email)
        google_start = WEB_GOOGLE_START.fullmatch(path) if google else None
        refusal = None
        origin = given.get(b"origin")
        if not WEB_ROUTES.fullmatch(path) or path == \
                guest_engines.GOOGLE_CALLBACK or (WEB_CONNECTOR_OAUTH.fullmatch(path)
                                                  and not google_start):  # fmt: skip
            refusal = _error(404, "not found", "not_found")
        elif (origin is not None and origin != site_origin.encode()) or given.get(
            b"sec-fetch-site"
        ) not in WEB_SOURCES:
            # Another site's link or form carries the sign-in cookie (SameSite=Lax) with no Origin.
            refusal = _error(403, "only the site itself may call", "bad_origin")
        elif owner is not None and email and await owner.is_owner(email):
            refusal = _error(403, "the owner uses the tailnet, not the website", "owner_on_web")
        if refusal is not None:
            return await refusal(scope, receive, send)
        await call_core(scope, receive, send, email, google_start=google_start)

    asgi.state = app.state  # type: ignore[attr-defined]
    return asgi


def confined_door(app: Starlette, port: int):
    """The listener a guest's sandboxed engine and research reach, on its own loopback port. A
    program in that sandbox can send any header, so there only `/as/<key>` is served: the key
    stands for the login, and no login it names reaches the owner's routes or another guest's.
    Requests on any other port pass through unchanged."""

    async def asgi(scope, receive, send) -> None:
        if scope["type"] == "lifespan" or (scope.get("server") or (None, None))[1] != port:
            return await app(scope, receive, send)
        if scope["type"] != "http":
            return await send({"type": "websocket.close", "code": 1008})
        if not scope["path"].startswith("/as/"):
            return await _error(404, "not found", "not_found")(scope, receive, send)
        await app(scope, receive, send)

    asgi.state = app.state  # type: ignore[attr-defined]
    return asgi


__all__ = [
    "confined_door",
    "STRICT_HEADER",
    "USAGE_ZERO",
    "Gate",
    "GuestUsage",
    "ReleasingStream",
    "Sharing",
    "create_guest_app",
    "WEB_SEARCH_NOTE",
    "guest_body",
    "read_sharing",
    "search_params",
    "search_results",
    "web_door",
]
