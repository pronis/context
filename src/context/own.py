"""The owner's own boxes on the tailnet: each one uses every other one's local models.

Who the owner is comes from Tailscale alone, never from a config: the user that owns this node
(`tailscale status --json`, `Self.UserID`). On the box that serves, a guest-door request whose
`Tailscale-User-Login` is that user's is the owner's (`OwnerDoor`): no daily cap, no guest
count, the owner's priority over guests, sharing on or off. On the box that uses, every online
node the same user owns is `shared/<node>/<model>` as a friend's box is, except that it counts
as local (`OwnLane`): stored, never redacted, no egress row, privacy mode lets it through, since
the link is WireGuard between two of the owner's own machines (D.105, amended 2026-11-02).
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import httpx
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse, Response

from context.boxes import (
    DEFAULT_VIDEO_IMAGE_MAX_BYTES,
    DRAW_START_S,
    IMAGE_EDIT_TIMEOUT,
    MUSIC_HEADER,
    box_target,
    guest_name,
    read_boxes,
    read_image_request,
    video_body_cap,
)
from context.gate import BACKGROUND, PRIORITY_HEADER, is_background
from context.guests import (
    ReleasingStream,
    _asleep,
    _read_capped,
    _stem,
    named,
    named_frames,
    read_body,
)
from context.modeltier import cleared
from context.remotes import NAME, PREFIX, TAILNET_HOST, _refusal_of, valid_load
from context.wire import both

if TYPE_CHECKING:
    from context.boxes import BoxLane
    from context.config import Config
    from context.guests import Gate

CHAT = "/v1/chat/completions"
LOAD = "/v1/load"
TRANSCRIBE = "/v1/audio/transcriptions"
IMAGES = "/v1/images/generations"
VIDEOS = "/v1/videos/generations"
# An Android app's bundled assets (WebViewAssetLoader's domain) or a server on the machine itself.
LOCAL_PAGE = re.compile(
    r"https://appassets\.androidplatform\.net|http://(localhost|127\.0\.0\.1)(:\d+)?"
)
# A page one of the owner's nodes serves over `tailscale serve`; the node is checked by name.
TAILNET_PAGE = re.compile(r"https://([a-z0-9-]+\.[a-z0-9-]+\.ts\.net)(:\d+)?")
# This card's model, as the owner's other boxes name it: llama-server answers whatever is
# loaded, so the name is only a handle.
LOCAL = "local"
STATUS_SECONDS = 3.0
STATUS_TTL_S = 30.0
LIST_SECONDS = 3.0
# An agent's whole conversation, tool output included, may be large; this only stops a runaway.
MAX_OWNER_BODY = 64 * 1024 * 1024
CALL_TIMEOUT = httpx.Timeout(None, connect=5.0)
# Past the box lane's own wait for a model to start (boxes.LOAD_SECONDS).
LOAD_TIMEOUT = httpx.Timeout(300.0, connect=5.0)
# Past the door's own wait for its box to start the model (boxes.DRAW_START_S) and draw.
IMAGE_TIMEOUT = httpx.Timeout(450.0, connect=5.0)
# A video's door waits up to `video_timeout_s` and the queue before it answers; this is the extra
# the other node's door may take on top of that.
VIDEO_SLACK_S = 120.0


async def tailscale_status() -> dict:
    """`tailscale status --json`, or {} when Tailscale is absent, down or slow."""
    try:
        process = await asyncio.create_subprocess_exec(
            "tailscale", "status", "--json",
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
        )  # fmt: skip
    except OSError:
        return {}
    try:
        out, _ = await asyncio.wait_for(process.communicate(), STATUS_SECONDS)
    except TimeoutError:
        process.kill()
        await process.wait()
        return {}
    try:
        status = json.loads(out)
    except ValueError:
        return {}
    return status if isinstance(status, dict) else {}


class Tailnet:
    """This node's owner and the other nodes that owner has, from Tailscale, kept a short while."""

    def __init__(self, status: Callable[[], Awaitable[dict]] | None = None) -> None:
        self._status = status
        self._cached: tuple[float, dict] | None = None

    async def status(self) -> dict:
        if self._cached is None or time.monotonic() - self._cached[0] > STATUS_TTL_S:
            # Looked up when called, so the suite's stand-in replaces the real Tailscale.
            fresh = await (self._status or tailscale_status)()
            self._cached = (time.monotonic(), fresh)
        return self._cached[1]

    @staticmethod
    def _owner(node: object) -> object:
        """The user that owns a node, or None for a tagged node: tagged nodes share one
        `tagged-devices` user, which says nothing about who runs them."""
        if not isinstance(node, dict) or node.get("Tags"):
            return None
        return node.get("UserID") or None

    async def own_login(self) -> str:
        """The login of this node's own user, lowercased as the door reads the header."""
        status = await self.status()
        me = self._owner(status.get("Self"))
        users = status.get("User")
        user = users.get(str(me)) if me is not None and isinstance(users, dict) else None
        login = user.get("LoginName") if isinstance(user, dict) else None
        return login.strip().lower() if isinstance(login, str) else ""

    async def own_name(self) -> str:
        """The first word of this node's own user's Tailscale display name, or ""."""
        status = await self.status()
        me = self._owner(status.get("Self"))
        users = status.get("User")
        user = users.get(str(me)) if me is not None and isinstance(users, dict) else None
        name = user.get("DisplayName") if isinstance(user, dict) else None
        words = name.split() if isinstance(name, str) else []
        return words[0] if words else ""

    async def own_nodes(self) -> list[str]:
        """The DNS names of the other online nodes this node's own user owns."""
        status = await self.status()
        me = self._owner(status.get("Self"))
        peers = status.get("Peer")
        if me is None or not isinstance(peers, dict):
            return []
        return [
            peer["DNSName"]
            for peer in peers.values()
            if self._owner(peer) == me and peer.get("Online") is True
            and isinstance(peer.get("DNSName"), str)
        ]  # fmt: skip

    async def own_names(self) -> set[str]:
        """This node's DNS name and those of the owner's other online nodes, lowercased."""
        here = (await self.status()).get("Self")
        names = set(await self.own_nodes())
        if isinstance(here, dict) and self._owner(here) is not None \
                and isinstance(here.get("DNSName"), str):  # fmt: skip
            names.add(here["DNSName"])
        return {n.lower() for n in names}


def _error(status: int, message: str, code: str) -> JSONResponse:
    return JSONResponse(
        {"error": {"message": message, "type": "invalid_request_error", "code": code}},
        status_code=status,
    )


async def _json_body(request: Request) -> dict | Response:
    try:
        raw = await _read_capped(request, MAX_OWNER_BODY)
    except ClientDisconnect:
        return Response(status_code=499)
    if raw is None:
        return _error(413, f"the request is over {MAX_OWNER_BODY} bytes", "too_large")
    try:
        body = json.loads(raw)
    except ValueError:
        body = None
    return body if isinstance(body, dict) else _error(400, "expected a JSON object",
                                                      "invalid_request")  # fmt: skip


async def _once(raw: bytes):
    yield raw


#: What another box's door answers when its model box is gone (404), unreachable (502) or busy
#: (503): `any-local` and the phone's `local` fall through to this card instead.
FALL_THROUGH = (404, 502, 503)


async def any_local(boxes: BoxLane | None, own: OwnLane | None, restore: bool = True,
                    kind: str | None = None) -> tuple[str, str, str] | None:  # fmt: skip
    """Where "whichever local model" goes: ("box", box, model) for a box plugged in here, ("own",
    node, `box/<box>/<model>`) for one another of the owner's boxes holds, None for this card.
    A box running a chat model first, here then elsewhere (D.120); then an idle box's last
    model, here then elsewhere, which its lane starts (the owner, 2026-11-11). The engine's
    `any-local` and the phone's `local` both go here. `restore=False` only reads where it would
    go: a question about the window must not undo a guest's swap. A `kind` of work passes over
    a model not cleared for it (D.150) and takes the next in this order."""
    if restore and boxes is not None and read_boxes():
        await boxes.restore_all()  # a guest's swap never serves the owner's job

    def fits(found: tuple[str, str] | None) -> bool:
        return found is not None and (kind is None or cleared(found[1], kind))

    if boxes is not None and read_boxes() and fits(found := await boxes.running()):
        return "box", *found
    if own is not None and fits(found := await own.running()):
        return "own", *found
    if boxes is not None and read_boxes() and fits(found := await boxes.idle()):
        return "box", *found
    if own is not None and fits(found := await own.idle()):
        return "own", *found
    return None


async def card_name(client: httpx.AsyncClient, config: Config) -> str:
    """The GGUF stem the card has loaded; "" when it sleeps (never woken to say so)."""
    if await _asleep(config.llama_backend):
        return ""
    try:
        props = await client.get(config.upstream + "/props")
        path = props.json().get("model_path") if props.status_code == 200 else None
        return _stem(path.rsplit("/", 1)[-1]) if isinstance(path, str) else ""
    except (httpx.HTTPError, ValueError, AttributeError):
        return ""


class OwnerDoor:
    """The guest door's answer to the owner coming from another of his boxes: this card's model
    and every box plugged in here, as if he sat at this box."""

    def __init__(
        self, config: Config, gate: Gate, client: httpx.AsyncClient, boxes: BoxLane | None,
        tailnet: Tailnet, own: OwnLane | None = None,
    ) -> None:  # fmt: skip
        self._config = config
        self._gate = gate
        self._client = client
        self._boxes = boxes
        self._tailnet = tailnet
        self._own = own

    async def is_owner(self, login: str) -> bool:
        own = await self._tailnet.own_login()
        return bool(own) and login == own

    async def name(self) -> str:
        return await self._tailnet.own_name()

    async def page(self, origin: str) -> bool:
        """Whether a browser page from `origin` may read the door's answers to the owner: only
        a page that is code on one of his own machines, which could reach the door without a
        browser anyway. A website never may: opened on any of his devices, it would carry his
        Tailscale identity to his models."""
        if LOCAL_PAGE.fullmatch(origin):
            return True
        served = TAILNET_PAGE.fullmatch(origin)
        return served is not None and served[1] + "." in await self._tailnet.own_names()

    async def handle(self, request: Request, login: str) -> Response:
        route = (request.method, request.url.path)
        if route == ("GET", "/v1/models"):
            return await self.models()
        if route == ("POST", CHAT):
            return await self.chat(request, login)
        if route == ("POST", LOAD):
            return await self.load(request)
        if route == ("POST", TRANSCRIBE):
            return await self.transcribe(request)
        return _error(404, "not found", "not_found")

    async def models(self) -> JSONResponse:
        """This card's model, named by its file when it is loaded (never woken to say so), and
        every chat model installed on each box plugged in here."""
        # `local` is named for what would answer it now: a box model here, running or the one
        # an idle box would start, else the card. Another box's is not asked for a label.
        on_box = (await self._boxes.running() or await self._boxes.idle()) \
            if self._boxes is not None and read_boxes() else None  # fmt: skip
        name = guest_name(on_box[1]) if on_box else await self._card_name()
        listed: list[dict] = [{"id": LOCAL, "object": "model", "pronis_own": {"name": name},
                               "pronis_load": self._gate.load()}]  # fmt: skip
        if self._boxes is not None and read_boxes():
            for row in await self._boxes.models():
                box = row.get("pronis_box")
                listed.append({**row, "pronis_load": self._boxes.gate(box["box"]).load()}
                              if isinstance(box, dict) else row)  # fmt: skip
        # The owner asks for both on a box plugged in here; one on another node of his is asked
        # of that node's door.
        c, plugged = self._config, read_boxes()
        pair = ((c.image_box, c.image_model, c.image_box in plugged),
                (c.video_box, c.video_model, c.video_box in plugged))  # fmt: skip
        media = await self._boxes.media(
            *pair, cache_s=c.video_media_cache_s, music_model=c.video_music_model,
            edit_model=c.image_edit_model) if self._boxes is not None else {
            kind: {"model": m, "running": False, "available": False}
            for kind, (_, m, _) in zip(("image", "video"), pair, strict=True)}  # fmt: skip
        return JSONResponse({"object": "list", "data": listed, "media": media})

    async def _card_name(self) -> str:
        return await card_name(self._client, self._config)

    async def chat(self, request: Request, login: str) -> Response:
        body = await _json_body(request)
        if isinstance(body, Response):
            return body
        who = f"tailnet:{login}"
        background = is_background(request.headers, who)  # his jobs, from his other box
        if (target := box_target(body.get("model"))) is not None:
            if self._boxes is None:
                return _error(404, "no box is plugged in here", "box_unknown")
            return await self._boxes.chat(name=target[0], model=target[1], payload=body,
                                          path=CHAT, who=who, background=background,
                                          left=request.is_disconnected)  # fmt: skip
        # The phone's `local` goes where the engine's `any-local` does (`any_local`), and to
        # this card when no box anywhere can answer. Only this door: the engine's own `local`
        # on :18701 stays on the card.
        if body.get("model") == LOCAL and (found := await any_local(self._boxes, self._own)):
            lane, name, model = found
            if lane == "own" and self._own is not None:
                answer = await self._own.chat(name=name, model=model, payload=body, path=CHAT,
                                              who=who, background=background)  # fmt: skip
                if answer.status_code not in FALL_THROUGH:
                    return answer
            elif self._boxes is not None:
                return await self._boxes.chat(name=name, model=model, payload=body, path=CHAT,
                                              who=who, shown=guest_name(model),
                                              background=background,
                                              left=request.is_disconnected)  # fmt: skip
        # This card's model, held as any owner request holds it: guests wait.
        if background:
            release_owner, _ = await self._gate.background_start()
        else:
            await self._gate.clear()  # a transcription holds the card
            release_owner = self._gate.owner_start()
        handed_off = False
        try:
            if await request.is_disconnected():
                return Response(status_code=499)  # left while queued: it would run for nobody
            upstream = self._client.build_request(
                "POST", self._config.upstream + CHAT, content=json.dumps(body).encode(),
                headers={"content-type": "application/json"},
            )  # fmt: skip
            try:
                response = await self._client.send(upstream, stream=True)
            except httpx.HTTPError as exc:
                return _error(502, f"the model server did not answer: {type(exc).__name__}",
                              "upstream")  # fmt: skip
            content_type = response.headers.get("content-type", "")
            if response.status_code != 200:
                raw = await response.aread()
                await response.aclose()
                return Response(raw, status_code=response.status_code, media_type=content_type)
            # The answer names the file that answered, not llama-server's alias.
            card = await self._card_name()
            if card and "event-stream" in content_type:
                source = named_frames(response.aiter_raw(), card)
            else:
                source = response.aiter_raw()
                if card and "json" in content_type:
                    raw = await response.aread()
                    source = _once(named(raw, card))

            def release() -> None:
                release_owner()
                if not response.is_closed:
                    asyncio.get_running_loop().create_task(response.aclose())

            async def stream():
                try:
                    async for chunk in source:
                        yield chunk
                finally:
                    release_owner()
                    await response.aclose()

            handed_off = True
            return ReleasingStream(stream(), release=release, media_type=content_type or None)
        finally:
            if not handed_off:
                release_owner()

    async def load(self, request: Request) -> Response:
        body = await _json_body(request)
        if isinstance(body, Response):
            return body
        target = box_target(body.get("model"))
        if target is None or self._boxes is None:
            return _error(400, "only a model on a box plugged in here is loaded; this card's "
                          "model loads when asked", "invalid_request")  # fmt: skip
        return await self._boxes.load(*target)

    async def transcribe(self, request: Request) -> Response:
        """The owner's recording, heard by the box plugged in here with this box's own speech
        model, as a guest he lends the box to already is; sharing on or off."""
        if self._boxes is None:
            return _error(404, "no box is plugged in here", "box_unknown")
        return await self._boxes.transcribe(request, name=self._config.speech_box,
                                            model=self._config.transcribe_model, person=True,
                                            gpu=self._config.transcribe_box == "gpu")  # fmt: skip


def _friend_words(raw: object, loaded: bool) -> dict | None:
    """The owner door's `pronis_load` (`running`, `queued`, `busy_until` in epoch seconds) in the
    words a friend's door uses (`guests.door_load`), so one panel line reads both: `waiting`
    is everyone at that gate, the request running included. None when the door sent none."""
    if not isinstance(raw, dict):
        return None
    try:
        words: dict = {"loaded": loaded, "waiting": int(raw["running"]) + int(raw["queued"])}
    except (KeyError, TypeError, ValueError):
        return None
    until = raw.get("busy_until")
    if isinstance(until, int | float) and not isinstance(until, bool):
        try:
            words["busy_until"] = datetime.fromtimestamp(until, UTC).isoformat(
                timespec="seconds").replace("+00:00", "Z")
        except (OverflowError, OSError, ValueError):
            pass
    return words


class OwnLane:
    """The using side: the owner's other boxes, reached through their guest doors."""

    def __init__(self, client: httpx.AsyncClient, store, tailnet: Tailnet, port: int,
                 load_s: float = 1.0) -> None:  # fmt: skip
        self._client = client
        self._load_s = load_s
        self._store = store
        self._tailnet = tailnet
        self._port = port
        # Every (node, model) at each tier, in listing order; a pick among them is made per call.
        self._running: list[tuple[str, str]] = []
        self._idle: list[tuple[str, str]] = []
        self._running_at = float("-inf")
        # (node, `box/<box>/<model>`) -> its window, as that node's door last listed it.
        self._windows: dict[tuple[str, str], int] = {}
        self._drawers: set[str] = set()  # nodes whose box draws from pictures, as last listed

    def window(self, node: str, model: str) -> int | None:
        """The tokens a box model on another of the owner's boxes holds; None when not listed."""
        return self._windows.get((node, model))

    async def running(self) -> tuple[str, str] | None:
        """(node, `box/<box>/<model>`) of a chat model loaded on a model box another of the
        owner's boxes holds, else None: where `any-local` goes when no box of this one runs a
        model. Kept for STATUS_TTL_S, so an agent's every step does not ask each door again."""
        await self._refresh()
        return await self._least_busy(self._running)

    async def idle(self) -> tuple[str, str] | None:
        """(node, `box/<box>/<model>`) of the model an idle box on another of the owner's boxes
        last ran, else None: where `any-local` goes when no box anywhere runs one. That box's
        door starts it (`BoxLane.chat`). Listed with `running`, under the same STATUS_TTL_S."""
        await self._refresh()
        return await self._least_busy(self._idle)

    async def _refresh(self) -> None:
        now = time.monotonic()
        if now - self._running_at < STATUS_TTL_S:
            return
        found: list[tuple[str, str]] = []
        idle: list[tuple[str, str]] = []
        for entry in await self.models():
            shared = entry.get("pronis_shared")
            ident = entry["id"].removeprefix(f"{PREFIX}{shared['remote']}/")
            if box_target(ident) is None:
                continue
            if shared.get("loaded"):
                found.append((shared["remote"], ident))
            elif shared.get("last"):
                idle.append((shared["remote"], ident))
        self._running, self._idle, self._running_at = found, idle, now

    async def _least_busy(self, candidates: list[tuple[str, str]]) -> tuple[str, str] | None:
        """The candidate whose door says it is least busy, read now (the listing is cached,
        load is not); ties keep the listing's order. One candidate is not asked. If any door
        does not answer in time the order is kept whole: silence is not evidence of idleness."""
        if len(candidates) < 2:
            return candidates[0] if candidates else None
        urls = await self.nodes()
        loads = await asyncio.gather(*(self._load(urls.get(n), m) for n, m in candidates))
        if any(load is None for load in loads):
            return candidates[0]
        return candidates[loads.index(min(loads))]

    async def _load(self, url: str | None, model: str) -> int | None:
        """running + queued the node's door reports for `model`, else None."""
        if url is None:
            return None
        try:
            response = await asyncio.wait_for(
                self._client.get(url + "/v1/models", timeout=self._load_s, auth=None),
                self._load_s,
            )
            rows = response.json().get("data") if response.status_code == 200 else None
            row = next(r for r in rows if isinstance(r, dict) and r.get("id") == model)
            seen = row.get("pronis_load")
            return int(seen["running"]) + int(seen["queued"])
        except (httpx.HTTPError, TimeoutError, ValueError, AttributeError, TypeError,
                StopIteration, KeyError):  # fmt: skip
            return None

    async def nodes(self) -> dict[str, str]:
        """name -> door URL of each online node the owner owns. The name is the node's first
        DNS label; its door is on the port this box's own door uses."""
        found: dict[str, str] = {}
        for dns in await self._tailnet.own_nodes():
            host = dns.rstrip(".").lower()
            name = host.split(".", 1)[0]
            if NAME.match(name) and TAILNET_HOST.match(host):
                found.setdefault(name, f"https://{host}:{self._port}")
        return found

    async def models(self) -> list[dict]:
        """Each own node's models as `shared/<node>/<model>`; a node whose door does not answer
        the owner (a phone, a box without the composition) is left out rather than greyed."""
        nodes = await self.nodes()
        groups = await asyncio.gather(*(self._listing(n, u) for n, u in nodes.items()))
        return [entry for group in groups for entry in group]

    def references(self, listed: list[dict]) -> bool:
        """Whether a node that lent something in `listed` said its box draws from pictures."""
        return any(row.get("owned_by") in self._drawers for row in listed)

    async def _listing(self, name: str, url: str) -> list[dict]:
        try:
            response = await asyncio.wait_for(
                self._client.get(url + "/v1/models", timeout=LIST_SECONDS, auth=None),
                LIST_SECONDS,
            )
            said = response.json() if response.status_code == 200 else {}
            rows = said.get("data")
        except (httpx.HTTPError, TimeoutError, ValueError, AttributeError):
            return []
        media = said.get("media")
        image = media.get("image") if isinstance(media, dict) else None
        if isinstance(image, dict) and image.get("references") is True:
            self._drawers.add(name)
        else:
            self._drawers.discard(name)
        out = []
        for row in rows if isinstance(rows, list) else []:
            ident = row.get("id") if isinstance(row, dict) else None
            if not isinstance(ident, str):
                continue
            box, own = row.get("pronis_box"), row.get("pronis_own")
            if isinstance(box, dict):
                info: dict[str, object] = {
                    "available": bool(box.get("available")),
                    "loaded": bool(box.get("loaded")),
                }
                if box.get("last") is True:
                    info["last"] = True
                if box.get("reason"):
                    info["reason"] = str(box["reason"])[:120]
                if isinstance(size := box.get("window"), int) and size > 0:
                    self._windows[name, ident] = size
            elif ident == LOCAL and isinstance(own, dict):
                info = {
                    "available": True,
                    "loaded": True,
                    "label": str(own.get("name") or "")[:120],
                }
            else:
                continue  # a door that lists for a guest: not the owner's answer
            load = valid_load(_friend_words(row.get("pronis_load"), bool(info["loaded"])))
            out.append({"id": f"{PREFIX}{name}/{ident}", "object": "model", "owned_by": name,
                        "pronis_shared": {"remote": name, "own": True, **info},
                        **({"pronis_load": load} if load else {})})  # fmt: skip
        return out

    async def chat(self, *, name: str, model: str, payload: dict, path: str, who: str,
                   background: bool = False):  # fmt: skip
        url = (await self.nodes()).get(name)
        if url is None:
            return _error(404, f"{name} is not one of your boxes online", "remote_unknown")
        wire = json.dumps({**payload, "model": model}).encode()
        exchange_id = self._store.begin(
            method="POST", path=path, upstream=f"{url}{CHAT}#{model}",
            headers={"content-type": "application/json"}, body=wire, principal=who,
        )  # fmt: skip
        # No Authorization of any kind: the door knows the owner by the login Tailscale adds.
        request = self._client.build_request(
            "POST", url + CHAT, content=wire,
            headers={"content-type": "application/json",
                     **(both(PRIORITY_HEADER, BACKGROUND) if background else {})},
            timeout=CALL_TIMEOUT,
        )  # fmt: skip
        try:
            response = await self._client.send(request, stream=True, auth=None)
        except httpx.HTTPError as exc:
            self._store.finish(exchange_id, status=None, error=f"{type(exc).__name__}: {exc}")
            return _error(502, f"{name}: not reachable ({type(exc).__name__})",
                          "remote_unreachable")  # fmt: skip
        content_type = response.headers.get("content-type", "")
        if response.status_code != 200:
            raw = await response.aread()
            await response.aclose()
            self._store.finish(exchange_id, status=response.status_code, body=raw)
            message, code = _refusal_of(raw, response.status_code)
            return _error(response.status_code, f"{name}: {message}", code)
        chunks: list[bytes] = []
        state = {"error": None, "settled": False}

        def settle() -> None:
            if state["settled"]:
                return
            state["settled"] = True
            self._store.finish(exchange_id, status=200, headers={"content-type": content_type},
                               body=b"".join(chunks), error=state["error"])  # fmt: skip

        def release() -> None:
            settle()
            if not response.is_closed:
                asyncio.get_running_loop().create_task(response.aclose())

        async def stream():
            try:
                async for chunk in response.aiter_bytes():
                    chunks.append(chunk)
                    yield chunk
            except httpx.HTTPError as exc:
                state["error"] = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                settle()
                await response.aclose()

        return ReleasingStream(stream(), release=release, media_type=content_type or None)

    async def load(self, name: str, model: str) -> Response:
        url = (await self.nodes()).get(name)
        if url is None:
            return _error(404, f"{name} is not one of your boxes online", "remote_unknown")
        try:
            response = await self._client.post(url + LOAD, json={"model": model},
                                               timeout=LOAD_TIMEOUT, auth=None)  # fmt: skip
        except httpx.HTTPError as exc:
            return _error(502, f"{name}: not reachable ({type(exc).__name__})",
                          "remote_unreachable")  # fmt: skip
        if response.status_code != 200:
            message, code = _refusal_of(response.content, response.status_code)
            return _error(response.status_code, f"{name}: {message}", code)
        return JSONResponse({"remote": name, "loaded": model})

    async def image(self, request: Request, box: str,
                    image_max_bytes: int = DEFAULT_VIDEO_IMAGE_MAX_BYTES) -> Response:
        """A picture drawn by model box `box` on another of the owner's nodes, through that
        node's door, which draws for him first (`owner_lent`). The body goes as it came and the
        door's answer comes back whole; not stored, as `BoxLane.image` stores none."""
        if isinstance(read := await read_image_request(request, image_max_bytes), Response):
            return read
        raw, asked = read
        holder = next((e["owned_by"] for e in await self.models()
                       if (e.get("pronis_shared") or {}).get("available") and e["id"].startswith(
                           f"{PREFIX}{e['owned_by']}/box/{box}/")), None)  # fmt: skip
        url = (await self.nodes()).get(holder) if holder else None
        if url is None:
            return _error(404, f"no AI box that draws pictures is reachable: {box} is not "
                          "plugged in here or in another of your computers online", "no_image_box")
        timeout = IMAGE_TIMEOUT
        if asked.get("images"):  # that door waits for its box and starts the model first
            timeout = httpx.Timeout(
                DRAW_START_S + IMAGE_EDIT_TIMEOUT.read + VIDEO_SLACK_S, connect=5.0)
        try:
            response = await self._client.post(
                url + IMAGES, content=raw, headers={"content-type": "application/json"},
                timeout=timeout, auth=None)
        except httpx.HTTPError as exc:
            return _error(502, f"{holder}: not reachable ({type(exc).__name__})",
                          "remote_unreachable")  # fmt: skip
        if response.status_code != 200:
            message, code = _refusal_of(response.content, response.status_code)
            return _error(response.status_code, f"{holder}: {message}", code)
        return Response(response.content, status_code=200, media_type="application/json")

    async def video(self, request: Request, box: str, timeout_s: float,
                    image_max_bytes: int = DEFAULT_VIDEO_IMAGE_MAX_BYTES) -> Response:
        """A video made by model box `box` on another of the owner's nodes, through that node's
        door, which makes it for him first (`owner_lent`) and answers the MP4 whole. The door
        waits for the box's gate and then up to `timeout_s`, so this waits that and a margin. The
        body, pictures (`image`, `last_frame`) too, goes on unchanged: that door checks them."""
        cap = video_body_cap(image_max_bytes)
        if isinstance(raw := await read_body(request, cap), Response):
            return raw
        holder = next((e["owned_by"] for e in await self.models()
                       if (e.get("pronis_shared") or {}).get("available") and e["id"].startswith(
                           f"{PREFIX}{e['owned_by']}/box/{box}/")), None)  # fmt: skip
        url = (await self.nodes()).get(holder) if holder else None
        if url is None:
            return _error(404, f"no AI box that makes videos is reachable: {box} is not "
                          "plugged in here or in another of your computers online", "no_video_box")
        try:
            response = await self._client.post(
                url + VIDEOS, content=raw, headers={"content-type": "application/json"},
                timeout=httpx.Timeout(timeout_s + VIDEO_SLACK_S, connect=5.0), auth=None,
            )  # fmt: skip
        except httpx.HTTPError as exc:
            return _error(502, f"{holder}: not reachable ({type(exc).__name__})",
                          "remote_unreachable")  # fmt: skip
        if response.status_code != 200:
            message, code = _refusal_of(response.content, response.status_code)
            return _error(response.status_code, f"{holder}: {message}", code)
        music = response.headers.get(MUSIC_HEADER)
        return Response(response.content, status_code=200, media_type="video/mp4",
                        headers={MUSIC_HEADER: music} if music else None)  # fmt: skip


__all__ = ["LOCAL", "OwnLane", "OwnerDoor", "Tailnet", "tailscale_status"]
