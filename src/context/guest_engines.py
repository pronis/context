"""One OpenJarvis engine per guest login, run on the owner's box for the phone app.

Staff on a laptop run their own engine and point it at the door. A phone cannot, so the door
starts that login's engine here (`GuestEngines.ensure`), proxies the app's `/agent/*` requests
to it, and stops it when idle. The engine calls the door back for its model, search and pages
as `/as/<key>/...`, where `<key>` is a random per-engine secret that stands for the login: the
door then answers as that login, caps and queue included, so the engine is never trusted to
say who it is.

Each engine has its own HOME and OPENJARVIS_HOME under `guest_engine_root`, so one login's
conversations, memory and credentials never meet another's. It runs inside the composition's
bwrap (`guest_confine`): that folder is the only thing it can write, the engine's code is
mounted read-only, nothing else of the owner's home exists inside, and it reaches the door
and the internet, nothing else of this box. A box that cannot confine it starts none.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import os
import re
import secrets
import shlex
import signal
import socket
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote

import httpx
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse

from context import guest_confine
from context.config import Config

logger = logging.getLogger(__name__)

DEFAULT_COMMAND = "../engine/.venv/bin/jarvis"
DEFAULT_ROOT = "~/.local/state/pronis/guest-engines"
# Where the engine sees its own folder: the host's path sits under the box user's home, and
# the user name would reach the engine's environment, working folder and mount table.
GUEST_HOME = "/home/guest"
# The phone app's WebView origins. A website never is one: it would carry the viewer's
# Tailscale identity to the owner's engine.
APP_ORIGINS = ("http://tauri.localhost", "https://tauri.localhost", "tauri://localhost")
# What the guest's engine may use.
TOOLS = ("think", "read_document", "compare_documents", "calculator", "web_search",
         "image_generate", "video_generate", "document_write", "pages_search", "pages_read",
         "research")  # fmt: skip
# Added while the site offers Google (`Config.google_on`): Google's sign-in comes back to the
# site, which only a browser signed in there reaches. The desktop guest app's own list
# (EvolveJarvis `GUEST_TOOLS`): reads, plus writes that cannot delete.
GOOGLE_TOOLS = ("gmail_search_emails", "gmail_get_thread", "gmail_list_unread", "gmail_move",
                "gmail_draft", "gdrive_search_files", "gdrive_get_document", "gdrive_list_recent",
                "gdrive_save", "gdrive_bin", "gdocs_append", "gdocs_replace",
                "calendar_get_events_today", "calendar_search_events", "calendar_next_meeting",
                "calendar_add_event", "contacts_find", "contacts_get_info")  # fmt: skip
# What a friend's engine holds in place of the web client's secret; the door swaps in the real
# one on each token call (`guests.google_token`), so no friend's folder or program holds it.
GOOGLE_STAND_IN = "added-by-the-door"
# The one address Google sends a person back to, on the site; the door routes it by its state.
GOOGLE_CALLBACK = "/agent/oauth/google/callback"
# What a guest may change on its engine: chat, its approvals, speech, attaching a document and
# deep research. Everything else that writes stays the owner's: the engine's managed agents take
# any registered tool (shell_exec, file_write) whatever `[tools] enabled` says, and its MCP,
# connector, model and channel routes reach past the guest's own folder.
GUEST_WRITES = re.compile(
    r"/v1/chat/(completions|stop)|/v1/approvals/[^/]+/(approve|deny|withdraw)"
    r"|/v1/speech/(synthesize|transcribe)|/v1/connectors/upload/extract|/api/research"
)
PAGES_TOOLS = ("pages_search", "pages_read", "research")
# A lent research runs up to 1500 s at the door; a minute more lets its own message arrive.
MCP_TIMEOUT_S = 1560
STOP_GRACE_S = 10.0
# What one `/agent` request may send: a document upload, not a disk's worth (the edge caps 64 MB).
AGENT_BODY_BYTES = 64 * 1024 * 1024
# Hop-by-hop headers, and the engine's own CORS and identity, are never relayed.
_DROPPED = frozenset({
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailer",
    "transfer-encoding", "upgrade", "server", "date", "set-cookie",
})  # fmt: skip


class _TooLarge(Exception):
    """A body that went past AGENT_BODY_BYTES while it streamed."""


class EngineError(Exception):
    """An engine that cannot be had: the door answers `status` with `kind`."""

    def __init__(self, status: int, kind: str, message: str) -> None:
        super().__init__(message)
        self.status, self.kind, self.message = status, kind, message


@dataclass(eq=False)
class Engine:
    login: str
    key: str  # the door-side secret standing for the login in `/as/<key>`
    api_key: str  # the bearer the engine demands of the door
    port: int
    home: Path
    proc: asyncio.subprocess.Process | None = None
    confined: guest_confine.Confined | None = None
    busy: int = 1  # requests holding it; born held by the request that starts it
    owner: bool = False  # the owner's own engine: outside the guests' limit, never stopped for one
    last_used: float = field(default_factory=time.monotonic)

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.returncode is None


def guest_may(method: str, path: str) -> bool:
    """Whether a guest's `/agent` request may pass: reading anything on its own engine, and
    writing only through GUEST_WRITES. `path` is the engine-side path, `/agent` removed."""
    return method in ("GET", "HEAD") or GUEST_WRITES.fullmatch(path) is not None


def login_tag(login: str) -> str:
    """What a log line says in place of a friend's email: ten hex digits of its hash, stable, so
    the owner can follow one friend through the log without the log spelling out who it is.
    Unsalted: whoever holds a candidate email can find its tag, so it hides a friend only from a
    log reader with no list of friends."""
    return hashlib.sha256(login.strip().lower().encode()).hexdigest()[:10]


def login_dir(login: str) -> str:
    """A folder name for a login that cannot climb out of the root or collide with another."""
    safe = re.sub(r"\.{2,}", "_", re.sub(r"[^a-z0-9._@-]", "_", login.lower())).lstrip(".")
    return f"{safe or '_'}-{hashlib.sha256(login.lower().encode()).hexdigest()[:8]}"


def toml_config(*, base: str, api_key: str, google: bool = False, owner: bool = False) -> str:
    """The engine's `config.toml`, owned by the door and rewritten at every start. It mirrors the
    desktop guest build's seed (the door as inference, search, pages and speech) plus a bearer
    so only the door reaches the engine. `json.dumps` of a string is a valid TOML basic string.

    The owner's own engine remembers in his main engine, through the door; a friend's has no
    memory."""
    q = json.dumps
    servers = json.dumps([{
        "name": "owner-pages", "url": f"{base}/mcp",
        "include_tools": list(PAGES_TOOLS), "timeout": MCP_TIMEOUT_S,
    }])  # fmt: skip
    tools = [*TOOLS, *(GOOGLE_TOOLS if google else ())]
    memory = ""
    if owner:
        tools.append("remember")
        # `extract` off: what is remembered is asked for or said yes to.
        memory = f"""
[memory]
enabled = true
extract = false
lessons = true
backend = "door"
facts_path = {q(base + "/v1/memory")}
"""
    return f"""[engine]
default = "lmstudio"

[engine.lmstudio]
host = {q(base)}

[server.auth]
api_key = {q(api_key)}

[tools]
enabled = {q(tools)}

[tools.web_search]
engine = "searxng"
searxng_url = {q(base + "/v1")}
reading = "pages"

[tools.mcp]
servers = {q(servers)}

[deep_research]
tool = "research"

[speech]
backend = "openai"
tts_backend = "openai_tts"
voice_id = ""
api_base = {q(base + "/v1")}

[security]
taint_tracking = true
pii_scanner = false
sink_policy_asks = true
# A friend's mail is full of addresses: the built-in patterns made every later search ask.
taint_generic_patterns = false

[analytics]
enabled = false
{memory}"""


def google_env(config: Config, base: str) -> dict[str, str]:
    """What a friend's engine needs to connect Google from the site: the web client's id with a
    stand-in for its secret, token calls through the door (`base` is the engine's `/as/<key>`),
    and the site's one callback address."""
    return {"OPENJARVIS_GOOGLE_CLIENT_ID": config.web_google_client_id,
            "OPENJARVIS_GOOGLE_CLIENT_SECRET": GOOGLE_STAND_IN,
            "OPENJARVIS_GOOGLE_TOKEN_URL": f"{base}/google/token",
            "OPENJARVIS_OAUTH_REDIRECT_URI": config.web_origin + GOOGLE_CALLBACK}  # fmt: skip


def _free_port() -> int:
    # shortcut: the port is free when probed, not when the engine binds; a lost race fails the
    # start with 503 and the next request picks another.
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _write_private(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


class GuestEngines:
    def __init__(self, config: Config) -> None:
        self._config = config
        self._engines: dict[str, Engine] = {}
        self._by_key: dict[str, str] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._spawn = asyncio.Lock()
        self._reaper: asyncio.Task | None = None
        # Plain client: the owner app's one carries the llama key, which must never reach an
        # engine. No read timeout: an agent run streams for minutes.
        self._http = httpx.AsyncClient(timeout=httpx.Timeout(None, connect=5.0))

    # -- who a key stands for -------------------------------------------------------------

    def login_for(self, key: str) -> str | None:
        return self._by_key.get(key)

    def is_owners(self, key: str) -> bool:
        """Whether `key` is that of the owner's own engine."""
        engine = self._engines.get(self._by_key.get(key, ""))
        return engine is not None and engine.owner and engine.key == key

    # -- lifecycle ------------------------------------------------------------------------

    def _argv(self, port: int) -> list[str]:
        argv = shlex.split(self._config.guest_engine_command or DEFAULT_COMMAND)
        if argv and not Path(argv[0]).is_absolute():
            argv[0] = os.path.normpath(Path(__file__).resolve().parents[2] / argv[0])
        # 0.0.0.0 inside the sandbox's own network: pasta delivers the door's connection from
        # its own address, never from loopback, and forwards the port to the host's loopback only.
        return [*argv, "serve", "--host", "0.0.0.0", "--port", str(port),
                "--engine", "lmstudio", "--agent", "orchestrator"]  # fmt: skip

    async def _acquire(self, login: str, owner: bool = False) -> Engine:
        """The login's engine, started if need be, with `busy` raised for the caller."""
        self._ensure_reaper()
        async with self._locks.setdefault(login, asyncio.Lock()):
            engine = self._engines.get(login)
            if engine is not None and engine.alive:
                engine.busy += 1
                engine.last_used = time.monotonic()
                return engine
            if engine is not None:
                self._forget(engine)
            engine = await self._start(login, owner)
            try:
                await self._await_ready(engine)
            except BaseException:
                self._forget(engine)
                await self._stop(engine)
                raise
            return engine

    async def _start(self, login: str, owner: bool = False) -> Engine:
        # Checked at every start, never remembered: a pasta upgraded or removed since the last
        # one changes the answer.
        # A friend's program also needs its limits; his own engine runs outside every limit.
        reason = await asyncio.to_thread(guest_confine.problem if owner
                                         else guest_confine.friend_problem)
        if reason:
            message = guest_confine.REFUSAL.format(reason=reason)
            logger.warning("guest engine for %s not started: %s", login_tag(login), message)
            raise EngineError(503, "unsafe_box", message)
        async with self._spawn:
            # The limit is the friends': four of them streaming never keep the owner out.
            while not owner and len(guests := [e for e in self._engines.values() if not e.owner]) \
                    >= max(1, self._config.guest_engines_max):  # fmt: skip
                idle = [e for e in guests if e.busy == 0]
                if not idle:
                    raise EngineError(
                        503, "engines_busy", "too many assistants are running; try again shortly"
                    )
                oldest = min(idle, key=lambda e: e.last_used)
                self._forget(oldest)
                await self._stop(oldest)
            root = Path(self._config.guest_engine_root or DEFAULT_ROOT).expanduser()
            home = root / login_dir(login)
            engine = Engine(login, secrets.token_urlsafe(24), secrets.token_urlsafe(32),
                            _free_port(), home, owner=owner)  # fmt: skip
            base = f"http://127.0.0.1:{self._config.confined_port}/as/{engine.key}"
            config_home = home / ".openjarvis"
            _write_private(config_home / "config.toml",
                           toml_config(base=base, api_key=engine.api_key,
                                       google=self._config.google_on and not owner,
                                       owner=owner))  # fmt: skip
            # No XDG_* here: the engine resolves its folder as OPENJARVIS_HOME first, and an
            # inherited XDG_DATA_HOME would otherwise move it into the owner's own data. The
            # sandbox's PATH is its own; nothing of the owner's environment goes in.
            env = {"LANG": os.environ.get("LANG", "C.UTF-8"), "HOME": GUEST_HOME,
                   "OPENJARVIS_HOME": f"{GUEST_HOME}/.openjarvis"}  # fmt: skip
            if self._config.google_on and not owner:  # the owner's engine keeps its own client
                env |= google_env(self._config, base)
            argv = self._argv(engine.port)
            try:
                # The folder the door wrote the config into, mounted at the neutral path.
                engine.confined = await guest_confine.confine_off_loop(
                    argv, writable=home, mount_at=GUEST_HOME, env=env,
                    ro_binds=guest_confine.runtime_binds(argv[0]),
                    ports=[self._config.confined_port], listen=engine.port,
                    etc=None if owner else guest_confine.GUEST_ETC,
                    etc_dir=None if owner else root / ".etc" / login_dir(login),
                )  # fmt: skip
            except guest_confine.Refused as exc:
                logger.warning("guest engine for %s not started: %s", login_tag(login), exc)
                raise EngineError(503, "unsafe_box", str(exc)) from exc
            try:
                # Truncated at each start: the log is for the last run's failure, not a history.
                # The owner's own engine is his box's: only a friend's runs under limits.
                argv, run_env = (engine.confined.argv, engine.confined.env) if owner else \
                    await engine.confined.limited()  # fmt: skip
                with open(home / "engine.log", "wb") as log:
                    engine.proc = await asyncio.create_subprocess_exec(
                        *argv, env=run_env, cwd=home,
                        stdin=asyncio.subprocess.DEVNULL, stdout=log, stderr=log,
                        start_new_session=True,
                    )  # fmt: skip
            except BaseException as exc:  # a cancelled start too: the bridge goes with it
                engine.confined.close()
                if isinstance(exc, guest_confine.Refused):
                    logger.warning("guest engine for %s not started: %s", login_tag(login), exc)
                    raise EngineError(503, "unsafe_box", str(exc)) from exc
                if not isinstance(exc, OSError):
                    raise
                logger.warning("guest engine for %s did not start: %s", login_tag(login), exc)
                raise EngineError(503, "engine_failed",
                                  "the assistant could not start") from exc  # fmt: skip
            self._engines[login] = engine
            self._by_key[engine.key] = login
            return engine

    async def _await_ready(self, engine: Engine) -> None:
        deadline = time.monotonic() + self._config.guest_engine_start_s
        url = f"http://127.0.0.1:{engine.port}/health"
        auth = {"authorization": f"Bearer {engine.api_key}"}
        while engine.alive and time.monotonic() < deadline:
            try:
                if (await self._http.get(url, headers=auth, timeout=2.0)).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.1)
        tail = self._log_tail(engine)
        logger.warning("guest engine for %s failed (exit %s); log tail:\n%s",
                       login_tag(engine.login),
                       engine.proc.returncode if engine.proc else None, tail)  # fmt: skip
        raise EngineError(503, "engine_failed", "the assistant did not start; try again shortly")

    @staticmethod
    def _log_tail(engine: Engine, lines: int = 20) -> str:
        try:
            text = (engine.home / "engine.log").read_text(errors="replace")
        except OSError:
            return ""
        return "\n".join(text.splitlines()[-lines:])

    def _forget(self, engine: Engine) -> None:
        if self._engines.get(engine.login) is engine:
            del self._engines[engine.login]
        self._by_key.pop(engine.key, None)

    async def _stop(self, engine: Engine) -> None:
        proc = engine.proc
        try:
            if proc is None:
                return
            # pasta, bwrap and the engine's children share this group, and go with it. The
            # SIGKILL goes even once pasta has exited: bwrap ignores SIGTERM, and an older pasta
            # (Debian's 2025-05) leaves it running; bwrap's own child goes with it
            # (--die-with-parent), and the engine's port with them.
            for sig, wait in ((signal.SIGTERM, STOP_GRACE_S), (signal.SIGKILL, 5.0)):
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, sig)
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(proc.wait(), wait)
        finally:
            if engine.confined is not None:
                engine.confined.close()

    def _ensure_reaper(self) -> None:
        if self._reaper is None or self._reaper.done():
            self._reaper = asyncio.ensure_future(self._reap())

    async def _reap(self) -> None:
        idle_s = self._config.guest_engine_idle_s
        while True:
            await asyncio.sleep(max(0.05, min(30.0, idle_s / 2)))
            now = time.monotonic()
            for engine in list(self._engines.values()):
                gone = not engine.alive and engine.proc is not None
                if gone or (engine.busy == 0 and now - engine.last_used > idle_s):
                    self._forget(engine)
                    await self._stop(engine)

    async def close(self) -> None:
        if self._reaper is not None:
            self._reaper.cancel()
            await asyncio.gather(self._reaper, return_exceptions=True)
        engines = list(self._engines.values())
        for engine in engines:
            self._forget(engine)
        await asyncio.gather(*(self._stop(e) for e in engines))
        await self._http.aclose()

    # -- the app's side ---------------------------------------------------------------------

    @staticmethod
    def preflight(request: Request) -> Response:
        """The app's CORS preflight, which carries no identity to check."""
        origin = request.headers.get("origin", "")
        if origin not in APP_ORIGINS:
            return Response(status_code=204)
        return Response(status_code=204, headers={
            "access-control-allow-origin": origin, "vary": "Origin",
            "access-control-allow-methods": "GET, POST, PUT, PATCH, DELETE, OPTIONS",
            "access-control-allow-headers":
                "content-type, authorization, accept, x-openjarvis-timezone",
            "access-control-max-age": "600",
        })  # fmt: skip

    async def proxy(self, request: Request, login: str, owner: bool = False) -> Response:
        """`/agent/<rest>` to the login's engine, streamed both ways. The caller is already
        judged (owner, or a listed guest with sharing on)."""
        too_large = JSONResponse({"error": {"type": "too_large",
                                            "message": f"over {AGENT_BODY_BYTES} bytes"}},
                                 status_code=413)  # fmt: skip
        if int(request.headers.get("content-length", "0") or "0") > AGENT_BODY_BYTES:
            return too_large
        if {"", ".", ".."} & set(request.url.path.split("/")[1:-1]) or request.url.path.endswith(
            ("/.", "/..")
        ):
            # The doors judge the path as written; the engine's client would collapse the dots
            # and its router may fold an empty segment.
            return JSONResponse({"error": {"type": "not_found", "message": "not found"}},
                                status_code=404)  # fmt: skip
        try:
            engine = await self._acquire(login, owner)
        except EngineError as exc:
            return JSONResponse({"error": {"message": exc.message, "type": exc.kind}},
                                status_code=exc.status)  # fmt: skip
        released = False

        def release() -> None:
            nonlocal released
            if not released:
                released = True
                engine.busy -= 1
                engine.last_used = time.monotonic()

        path = quote(request.url.path.removeprefix("/agent") or "/")
        query = f"?{request.url.query}" if request.url.query else ""
        # Only these cross: the phone's Authorization, Cookie, Host and identity stay here, and
        # the engine hears the door's bearer instead.
        headers = {"authorization": f"Bearer {engine.api_key}", "accept-encoding": "identity"}
        for name in ("content-type", "content-length", "accept"):
            if name in request.headers:
                headers[name] = request.headers[name]
        has_body = "content-length" in request.headers or "transfer-encoding" in request.headers

        over = False

        async def capped() -> AsyncIterator[bytes]:
            nonlocal over
            seen = 0
            async for chunk in request.stream():
                seen += len(chunk)
                if seen > AGENT_BODY_BYTES:
                    over = True  # httpx may wrap what this raises
                    raise _TooLarge
                yield chunk

        try:
            upstream = await self._http.send(
                self._http.build_request(
                    request.method, f"http://127.0.0.1:{engine.port}{path}{query}",
                    headers=headers, content=capped() if has_body else None,
                ),
                stream=True,
            )  # fmt: skip
        except (_TooLarge, httpx.HTTPError, OSError) as exc:
            release()
            if over:
                return too_large
            logger.warning("guest engine for %s: %s", login_tag(login), type(exc).__name__)
            return JSONResponse(
                {
                    "error": {
                        "message": "the assistant did not answer",
                        "type": "engine_unreachable",
                    }
                },
                status_code=502,
            )
        except BaseException:
            release()  # a client that left mid-upload cancels the send
            raise

        async def body() -> AsyncIterator[bytes]:
            try:
                async for chunk in upstream.aiter_raw():
                    yield chunk
            finally:
                release()
                with contextlib.suppress(Exception):
                    await upstream.aclose()

        out = {
            k: v for k, v in upstream.headers.items()
            if k.lower() not in _DROPPED and not k.lower().startswith("access-control-")
        }  # fmt: skip
        origin = request.headers.get("origin", "")
        if origin in APP_ORIGINS:
            out["access-control-allow-origin"] = origin
            out["vary"] = "Origin"
        return StreamingResponse(body(), status_code=upstream.status_code, headers=out)


__all__ = ["APP_ORIGINS", "EngineError", "GuestEngines", "guest_may", "login_dir", "login_tag",
           "toml_config"]
