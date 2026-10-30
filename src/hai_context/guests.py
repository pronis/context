"""The guest door: a second, narrow listener that lends the local model to people the owner
named in `sharing.json`, and does nothing else for them.

A guest is not a principal of this proxy. The door never touches the scroll, the transcripts,
identity injection or the cloud ledger (those hold text or money); it keeps token counts per
login and day, and nothing else. It shares one `Gate` with the owner's app so the owner's own
work to the local model comes first.
"""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from hai_context.cloud import usage_of, usage_of_answer
from hai_context.config import Config

DEFAULT_SHARING_FILE = "~/.config/hai/sharing.json"
LOGIN_HEADER = "tailscale-user-login"
POLICY_FINISH = "finish"
POLICY_STOP = "stop"

# Everything else a llama-server body can carry (id_slot, lora, cache_prompt, grammar,
# n_probs, samplers, ...) steers the host's server, not the model's answer: dropped.
ALLOWED_FIELDS = (
    "messages", "model", "tools", "tool_choice", "parallel_tool_calls", "temperature", "top_p",
    "top_k", "min_p", "presence_penalty", "frequency_penalty", "repeat_penalty", "seed", "stop",
    "max_tokens", "max_completion_tokens", "stream", "stream_options", "response_format",
    "chat_template_kwargs", "reasoning_effort",
)  # fmt: skip
OWNER_PRIORITY_ERROR = {
    "error": {
        "message": "the owner needs the model now; retry shortly",
        "type": "owner_priority",
    }
}


@dataclass(frozen=True)
class Sharing:
    """The owner's switchboard. The default is the safe state: off, nobody named."""

    on: bool = False
    policy: str = POLICY_FINISH
    models: tuple[str, ...] = ()
    guests: dict[str, int] = field(default_factory=dict)  # lowercased login -> daily tokens


def sharing_path() -> Path:
    return Path(os.environ.get("HAI_SHARING_FILE", DEFAULT_SHARING_FILE)).expanduser()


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
    guests: dict[str, int] = {}
    if isinstance(raw.get("guests"), dict):
        for login, entry in raw["guests"].items():
            cap = entry.get("daily_tokens") if isinstance(entry, dict) else None
            if isinstance(cap, int) and not isinstance(cap, bool) and cap > 0:
                guests[str(login).strip().lower()] = cap
    return Sharing(
        on=raw.get("on") is True,
        policy=POLICY_STOP if raw.get("policy") == POLICY_STOP else POLICY_FINISH,
        models=tuple(m for m in models if isinstance(m, str)) if isinstance(models, list) else (),
        guests=guests,
    )


class Gate:
    """Who holds the local model: owner requests in flight, or one guest request.

    Shared by both apps. Release never awaits: it runs in a stream's `finally`, where a
    cancelled client disconnect would raise at any await and leak the mark forever.
    """

    def __init__(self) -> None:
        self._owners = 0
        self._cancel: asyncio.Event | None = None  # set while a guest request holds the model
        self._waiters: list[asyncio.Future[None]] = []

    def _wake(self) -> None:
        for waiter in self._waiters:
            if not waiter.done():
                waiter.set_result(None)

    def owner_start(self) -> Callable[[], None]:
        """Mark an owner request to the local model in flight; the release is idempotent."""
        self._owners += 1
        if self._cancel is not None and read_sharing().policy == POLICY_STOP:
            self._cancel.set()
        released = False

        def release() -> None:
            nonlocal released
            if released:
                return
            released = True
            self._owners -= 1
            self._wake()

        return release

    @asynccontextmanager
    async def owner(self) -> AsyncIterator[None]:
        release = self.owner_start()
        try:
            yield
        finally:
            release()

    async def admit_guest(self) -> asyncio.Event:
        """Wait until no owner request is in flight and no other guest runs, then hold the
        model. The returned event fires when the owner needs it back under the `stop` policy.
        """
        while self._owners or self._cancel is not None:
            waiter = asyncio.get_running_loop().create_future()
            self._waiters.append(waiter)
            try:
                await waiter
            finally:
                self._waiters.remove(waiter)
        self._cancel = asyncio.Event()
        return self._cancel

    def release_guest(self) -> None:
        self._cancel = None
        self._wake()

    @asynccontextmanager
    async def guest(self) -> AsyncIterator[asyncio.Event]:
        cancel = await self.admit_guest()
        try:
            yield cancel
        finally:
            self.release_guest()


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


def guest_body(raw: bytes) -> dict | None:
    """The guest's request rebuilt from the allowlist, or None if it is not a chat request.

    `n` is not allowed, so one request is one generation on the one slot. A streamed answer
    always carries a usage frame, because the door counts from it."""
    try:
        parsed = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(parsed, dict) or not isinstance(parsed.get("messages"), list):
        return None
    body = {key: parsed[key] for key in ALLOWED_FIELDS if key in parsed}
    body.pop("stream_options", None)
    body["stream"] = parsed.get("stream") is True
    if body["stream"]:
        body["stream_options"] = {"include_usage": True}
    return body


def _error(status: int, message: str, kind: str) -> JSONResponse:
    return JSONResponse(
        {"error": {"message": message, "type": kind, "code": kind}}, status_code=status
    )


def _loaded_shared(upstream_ids: list[str], shared: tuple[str, ...]) -> list[str]:
    """The upstream's model ids the owner shares. An entry names the id, the GGUF file name
    or its stem, so `sharing.json` can say `nemotron-3-nano` for `nemotron-3-nano.gguf`."""
    wanted = {name.lower() for name in shared}
    return [
        model
        for model in upstream_ids
        if {model.lower(), Path(model).name.lower(), Path(model).stem.lower()} & wanted
    ]


def create_guest_app(config: Config, gate: Gate, client: httpx.AsyncClient) -> Starlette:
    """`client` is the owner app's, so the llama key is added by its `BackendKey`; the guest's
    own headers are never forwarded."""
    usage = GuestUsage(config.db_path)

    async def loaded_models() -> list[str]:
        response = await client.get(config.upstream + "/v1/models")
        response.raise_for_status()
        return [m["id"] for m in response.json().get("data", []) if isinstance(m.get("id"), str)]

    async def door(request: Request) -> Response:
        route = (request.method, request.url.path)
        if route not in (("GET", "/v1/models"), ("POST", "/v1/chat/completions")):
            return _error(404, "not found", "not_found")
        settings = read_sharing()
        if not settings.on:
            return _error(503, "the owner is not sharing the model right now", "sharing_off")
        # Tailscale Serve sets this header and strips a client's copy; the listener is loopback
        # only, so nothing else can. The guest's Authorization header is never read.
        login = request.headers.get(LOGIN_HEADER, "").strip().lower()
        if not login:
            return _error(401, "no Tailscale identity on the request", "unauthenticated")
        if login not in settings.guests:
            return _error(403, "this login is not on the owner's guest list", "not_a_guest")
        try:
            shared = _loaded_shared(await loaded_models(), settings.models)
        except (httpx.HTTPError, ValueError, AttributeError) as exc:
            return _error(502, f"the model server did not answer: {type(exc).__name__}", "upstream")
        if request.method == "GET":
            return JSONResponse(
                {"object": "list", "data": [{"id": m, "object": "model"} for m in shared]}
            )
        if not shared:
            return _error(403, "the loaded model is not one the owner shares", "model_not_shared")
        if usage.spent_today(login) >= settings.guests[login]:
            return _error(429, "daily token cap reached", "daily_cap")
        body = guest_body(await request.body())
        if body is None:
            return _error(400, "expected a JSON chat body with messages", "invalid_request")
        # The model server serves the one model it loaded; naming it keeps a router-mode
        # backend from honouring a model the owner did not share.
        model = body["model"] if body.get("model") in shared else shared[0]
        body["model"] = model

        cancel = await gate.admit_guest()
        handed_off = False
        try:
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
            if response.status_code != 200 or not body["stream"]:
                raw = await response.aread()
                await response.aclose()
                if response.status_code == 200:
                    prompt, completion, _ = usage_of(usage_of_answer(raw, content_type))
                    usage.add(login, model, prompt, completion)
                return Response(raw, status_code=response.status_code, media_type=content_type)
            handed_off = True
            return StreamingResponse(
                stream(response, cancel, login, model), media_type=content_type
            )
        finally:
            if not handed_off:
                gate.release_guest()

    async def stream(
        response: httpx.Response, cancel: asyncio.Event, login: str, model: str
    ) -> AsyncIterator[bytes]:
        chunks: list[bytes] = []
        cut = asyncio.ensure_future(cancel.wait())
        step: asyncio.Future | None = None
        chunk_source = response.aiter_raw().__aiter__()
        try:
            while True:
                step = asyncio.ensure_future(chunk_source.__anext__())
                await asyncio.wait({step, cut}, return_when=asyncio.FIRST_COMPLETED)
                if cut.done():
                    yield f"data: {json.dumps(OWNER_PRIORITY_ERROR)}\n\ndata: [DONE]\n\n".encode()
                    return
                try:
                    chunk = step.result()
                except StopAsyncIteration:
                    return
                chunks.append(chunk)
                yield chunk
        finally:
            # Counted and released before any await: a client that left cancels this
            # generator, and an await here would be cancelled with it.
            raw = b"".join(chunks)
            prompt, completion, _ = usage_of(usage_of_answer(raw, "text/event-stream"))
            if not prompt and not completion:
                # shortcut: a cut stream never reaches its final usage frame, so the prompt is
                # counted as 0 and the completion as the content frames seen (about one token
                # each); upgrade by tokenizing the request through llama-server's /tokenize.
                completion = raw.count(b'"content"')
            usage.add(login, model, prompt, completion)
            gate.release_guest()
            cut.cancel()
            if step is not None and not step.done():
                step.cancel()
                await asyncio.gather(step, return_exceptions=True)
            await response.aclose()

    @asynccontextmanager
    async def lifespan(_: Starlette) -> AsyncIterator[None]:
        try:
            yield
        finally:
            usage.close()

    app = Starlette(
        # One catch-all, so a wrong method or path is a 404 and not a 405 that names a route.
        routes=[
            Route(
                "/{rest:path}",
                door,
                methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"],
            )
        ],
        lifespan=lifespan,
    )
    app.state.usage = usage
    return app


__all__ = ["Gate", "GuestUsage", "Sharing", "create_guest_app", "guest_body", "read_sharing"]
