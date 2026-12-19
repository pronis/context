"""The shared lane: a model a friend lends this box, reached through his guest door.

A chat naming `shared/<name>/<model>` is forwarded to the remote `<name>` in `remotes.json`,
after everything this proxy does for any request (scroll, identity, tool rewrites), so the
owner's whole configuration runs on someone else's GPU. The remote is a tailnet peer, never
an arbitrary host, and the call carries nothing that authenticates this box: no local token,
no llama key — the peer identifies the caller by the Tailscale login its own serve adds.

The body is egress, so it is redacted, described and ledgered as an egress row before the
send and resolved after it, as the cloud pass-through lane does (`egress.announce_egress`).
There is no money to cap and no provenance to filter: the body is the owner's own agent's
(the composition D.43), and the friend's box is a machine the owner chose to send it to.
"""

from __future__ import annotations

import asyncio
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

import anyio
import httpx
from starlette.responses import JSONResponse, Response
from starlette.types import Receive

from context import pronis, thinking
from context.auth import redact
from context.egress import (
    LocalOnlyError,
    Privacy,
    announce_egress,
    redact_messages,
    service_of,
    settle_egress,
)
from context.guests import STRICT_HEADER, ReleasingStream, cuttable
from context.wire import both

DEFAULT_REMOTES_FILE = "~/.config/pronis/remotes.json"
PREFIX = "shared/"
#: The first model any remote lends right now, resolved per call (`RemoteLane.first`): a
#: name a tier can carry without naming a friend (background/tiers.toml `any-shared`).
ANY_SHARED = "any-shared"
#: The menu's "any shared": one of the owner's own boxes or a friend's, picked per call
#: (`lent_first`). Matched whole, so a remote named `any` still answers `shared/any/<model>`.
ANY_LENT = PREFIX + "any"
SHARED_PURPOSE = "shared"
NAME = re.compile(r"^[a-z0-9][a-z0-9-]{0,31}$")
# A remote is a node on a tailnet: a lowercase DNS name under .ts.net, nothing else.
TAILNET_HOST = re.compile(r"^[a-z0-9-]+(\.[a-z0-9-]+)*\.ts\.net$")
# Leave room inside the engine's 600 s read timeout to report a silent door. Each
# queue heartbeat starts the read budget afresh on interactive streams.
TALK_TIMEOUT = httpx.Timeout(570.0, connect=5.0)
JOB_TIMEOUT = httpx.Timeout(None, connect=5.0)
LIST_SECONDS = 3.0


def remotes_path() -> Path:
    return Path(pronis.env("PRONIS_REMOTES_FILE", DEFAULT_REMOTES_FILE)).expanduser()


def tailnet_url(raw: object) -> str | None:
    """The URL rebuilt from its host and port, or None if it is not an https tailnet node.

    Rebuilt rather than checked and kept, so userinfo, a path or a query can never ride on a
    URL whose host looks right to one parser and different to another."""
    if not isinstance(raw, str):
        return None
    try:
        parts = urlsplit(raw.strip())
        port = parts.port
    except ValueError:
        return None
    host = parts.hostname or ""
    if parts.scheme != "https" or parts.username or parts.password or not TAILNET_HOST.match(host):
        return None
    if parts.path not in ("", "/") or parts.query or parts.fragment:
        return None
    return f"https://{host}" + (f":{port}" if port else "")


def read_remotes(path: Path | None = None) -> dict[str, str]:
    """name -> URL, as far as `remotes.json` is usable, read on every call.

    Anything wrong can only remove a remote: no file or bad JSON means none, a bad entry is
    skipped. Nothing here is a credential; the file names peers."""
    try:
        raw = json.loads((path or remotes_path()).read_text())
    except (OSError, ValueError):
        return {}
    entries = raw.get("remotes") if isinstance(raw, dict) else None
    if not isinstance(entries, dict):
        return {}
    found: dict[str, str] = {}
    for name, entry in entries.items():
        url = tailnet_url(entry.get("url") if isinstance(entry, dict) else None)
        if isinstance(name, str) and NAME.match(name) and url:
            found[name] = url
    return found


def valid_load(raw: object) -> dict | None:
    """A friend door's `pronis_load`, kept only as far as it checks out: `loaded` a bool and
    `waiting` a non-negative int, else None (the whole field dropped, never zeros); `busy_until`
    only as an ISO-8601 time still ahead, else left out. An older door sends none: no field."""
    if not isinstance(raw, dict):
        return None
    loaded, waiting = raw.get("loaded"), raw.get("waiting")
    if not isinstance(loaded, bool) or isinstance(waiting, bool) or \
            not isinstance(waiting, int) or waiting < 0:  # fmt: skip
        return None
    kept: dict = {"loaded": loaded, "waiting": waiting}
    until = raw.get("busy_until")
    if isinstance(until, str):
        try:
            end = datetime.fromisoformat(until)
        except ValueError:
            end = None
        if end is not None and end.tzinfo is not None and end > datetime.now(UTC):
            kept["busy_until"] = until
    return kept


def shared_target(model: str | None) -> tuple[str, str] | None:
    """`shared/<name>/<model>` as (name, model); `shared/<name>` has an empty model, which
    the remote refuses by naming what it shares now."""
    if not model or not model.startswith(PREFIX):
        return None
    name, _, rest = model[len(PREFIX) :].partition("/")
    return (name, rest) if name else None


def lent_first(listed: list[dict]) -> dict | None:
    """Where `shared/any` goes, from the shared listing (`?shared=only`): an own box free now,
    else a friend's model free now, else an own box, else a friend's (owner, 2026-11-26). An own
    box is its `local`, whichever model it answers with. A box is busy while anyone waits on it
    or a declared end is ahead, read over all its rows: one gate serves its every model. None
    when nothing lends."""

    def own(entry: dict) -> bool:
        return bool(entry.get("pronis_shared").get("own"))

    def busy(entry: dict) -> bool:
        rows = [r for r in listed if own(r) and r["owned_by"] == entry["owned_by"]] \
            if own(entry) else [entry]  # fmt: skip
        return any((load := r.get("pronis_load") or {}).get("waiting") or "busy_until" in load
                   for r in rows)  # fmt: skip

    lent = [e for e in listed if isinstance(e.get("pronis_shared"), dict)
            and e.get("pronis_shared").get("available")]  # fmt: skip
    mine = [e for e in lent if own(e) and e["id"] == f"{PREFIX}{e['owned_by']}/local"]
    friends = [e for e in lent if not own(e)]
    for group in ([e for e in mine if not busy(e)], [e for e in friends if not busy(e)],
                  mine, friends):  # fmt: skip
        if group:
            return group[0]
    return None


def _error(status: int, message: str, code: str) -> JSONResponse:
    return JSONResponse(
        {"error": {"message": message, "type": "invalid_request_error", "code": code}},
        status_code=status,
    )


def _refusal_of(raw: bytes, status: int) -> tuple[str, str]:
    """The remote's own message and code from an error body, or a plain fallback."""
    try:
        error = json.loads(raw)["error"]
        return str(error["message"]), str(error.get("code") or error.get("type") or "remote_error")
    except (ValueError, KeyError, TypeError, AttributeError):
        return f"HTTP {status}", "remote_error"


def _reported_error(detail: object) -> tuple[int, str]:
    """An error inside HTTP 200: retain the door's machine reason, not its prose."""
    if not isinstance(detail, dict):
        return 502, "remote_error"
    status = detail.get("status")
    code = detail.get("code") or detail.get("type")
    return (
        status if isinstance(status, int) and 400 <= status <= 599 else 502,
        code if isinstance(code, str) and re.fullmatch(r"[a-z][a-z0-9_]{0,63}", code)
        else "remote_error",
    )


def _choice(frame: dict) -> dict:
    choices = frame.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        return choices[0]
    return {}


def _has_answer(message: object) -> bool:
    return isinstance(message, dict) and any(
        message.get(key) for key in ("content", "tool_calls", "function_call")
    )


async def _join_cleanup(*tasks: asyncio.Future) -> None:
    """Drain even raced errors; the caller checks the results it needs.

    AnyIO shielding alone cannot stop raw Task.cancel() propagating through
    gather into httpcore's pool release. Rejoin after each such cancellation.
    """
    cancelled = None
    with anyio.CancelScope(shield=True):
        joined = asyncio.gather(*tasks, return_exceptions=True)
        while not joined.done():
            try:
                await asyncio.shield(joined)
            except asyncio.CancelledError as exc:
                cancelled = exc
    if cancelled is not None:
        raise cancelled


class RemoteLane:
    def __init__(self, client: httpx.AsyncClient, ledger, events, store, privacy: Privacy) -> None:
        self._client = client
        self._ledger = ledger
        self._events = events
        self._store = store
        self._privacy = privacy
        # (remote, model) -> the tokens it holds, as the friend's door last listed it.
        self._windows: dict[tuple[str, str], int] = {}

    def window(self, name: str, model: str) -> int | None:
        """A lent model's window (`context_length` in its door's list); None when never said."""
        return self._windows.get((name, model))

    def _barred(self, url: str) -> str | None:
        """Strict privacy mode refuses a friend's box unless it is named in the exemptions;
        privacy mode for the cloud only lets it through (a person the owner chose)."""
        if not self._privacy.strict:
            return None
        try:
            self._privacy.refuse(service_of(url), "remotes.json")
        except LocalOnlyError as exc:
            return str(exc)
        return None

    async def chat(
        self,
        *,
        name: str,
        model: str,
        payload: dict,
        path: str,
        key: str,
        task: str,
        reason: str,
        who: str,
        receive: Receive,
        interactive: bool = False,
    ) -> Response:
        url = read_remotes().get(name)
        if url is None:
            return _error(404, f"no remote named {name!r} in remotes.json", "remote_unknown")
        if (barred := self._barred(url)) is not None:
            return _error(403, barred, "privacy_mode")
        asked = f"{PREFIX}{name}/{model}"
        payload = {**payload, "model": model}
        redact_messages(payload)
        wire = json.dumps(payload).encode()
        event_id = announce_egress(
            self._ledger,
            self._events,
            key=key,
            task=task,
            purpose=SHARED_PURPOSE,
            service=service_of(url),
            model=asked,
            reason=reason,
        )
        # The only headers that cross: no Authorization of any kind. `auth=None` below also
        # stops the shared client's own backend-key auth from ever applying to this URL.
        headers = {"content-type": "application/json", **both(STRICT_HEADER, "1")}
        exchange_id = self._store.begin(
            method="POST",
            path=path,
            upstream=f"{url}/v1/chat/completions#{model}",
            headers=redact(headers),
            body=wire,
            principal=who,
        )

        def failed(status: int | None, detail: str) -> None:
            self._store.finish(exchange_id, status=status, error=detail)
            settle_egress(
                self._ledger,
                self._events,
                event_id,
                requested=asked,
                answered=None,
                status=status or 502,
            )

        # A whole reply can be silent until generation finishes. A header or read
        # deadline would cap the entire turn; keep watching for disconnects instead.
        timeout = TALK_TIMEOUT if interactive and payload.get("stream") else JOB_TIMEOUT
        request = self._client.build_request(
            "POST",
            url + "/v1/chat/completions",
            content=wire,
            headers=headers,
            timeout=timeout,
        )
        opened: httpx.Response | None = None
        handed_off = False
        sse = False

        async def open_remote() -> httpx.Response:
            nonlocal opened, sse
            # For interactive streams, bound the entire wait for headers.
            # Once the stream starts only the per-read idle timeout applies.
            with anyio.fail_after(timeout.read):
                opened = await self._client.send(request, stream=True, auth=None)
            # A door may return JSON even when asked to stream. Read whole replies
            # before committing the status, still watching for the caller leaving.
            mime = opened.headers.get("content-type", "").lower()
            sse = bool(payload.get("stream")) and "json" not in mime
            if opened.status_code != 200 or not sse:
                await opened.aread()
            return opened

        async def close_remote() -> None:
            if opened is not None and not opened.is_closed:
                closing = asyncio.create_task(opened.aclose())
                await _join_cleanup(closing)
                closing.result()

        # The request body is consumed. Until StreamingResponse takes over, nobody
        # else reads the disconnect. Cut the HTTP read through its anyio scope so
        # httpcore can return the connection even if the caller itself is cancelled.
        sending, sending_scope = cuttable(open_remote())
        left, left_scope = cuttable(receive())
        try:
            try:
                await asyncio.wait({sending, left}, return_when=asyncio.FIRST_COMPLETED)
            finally:
                left_scope.cancel()
                sending_scope.cancel()
                await _join_cleanup(left, sending)
            if not left.cancelled() and left.result()["type"] == "http.disconnect":
                failed(499, "client disconnected")
                return Response(status_code=499)
            response: httpx.Response = sending.result()
            handed_off = True
        except asyncio.CancelledError:
            failed(499, "client cancelled")
            raise
        except (httpx.ReadTimeout, TimeoutError):
            failed(504, "read_timeout")
            return _error(504, "timed out waiting for the shared model", "read_timeout")
        except httpx.HTTPError as exc:
            failed(None, f"{type(exc).__name__}: {exc}")
            return _error(
                502, f"{name}: not reachable ({type(exc).__name__})", "remote_unreachable"
            )
        finally:
            if not handed_off:
                await close_remote()  # a response can arrive as our caller is cancelled
        if response.status_code != 200:
            message, code = _refusal_of(response.content, response.status_code)
            failed(response.status_code, f"{code}: {message}")
            return _error(response.status_code, f"{name}: {message}", code)
        if not sse:
            try:
                body = response.json()
            except ValueError:
                body = None
            if isinstance(body, dict) and body.get("error"):
                status, code = _reported_error(body["error"])
                failed(status, code)
                return _error(status, "the shared model reported an error", code)
            if not isinstance(body, dict) or not _has_answer(_choice(body).get("message")):
                failed(502, "empty_response")
                return _error(502, "the shared model returned no answer", "empty_response")

        content_type = response.headers.get("content-type", "")
        chunks: list[bytes] = []
        status = 499  # the client left, unless the stream itself reports an outcome
        error: str | None = "client disconnected"
        settled = False

        def settle() -> None:
            """Idempotent and without an await: it also runs when the stream never started."""
            nonlocal settled
            if settled:
                return
            settled = True
            self._store.finish(
                exchange_id,
                status=status,
                headers={"content-type": content_type},
                body=b"".join(chunks),
                error=error,
            )
            # The door answers in its own upstream's alias, so the reply cannot name the
            # model; a 200 under the strict header is the host's word that it is this one.
            settle_egress(
                self._ledger,
                self._events,
                event_id,
                requested=asked,
                answered=asked if status == 200 else None,
                status=status,
            )

        def release() -> None:
            settle()
            if not response.is_closed:
                asyncio.get_running_loop().create_task(close_remote())

        def stream_error() -> bytes:
            # HTTP 200 has already gone out. Report the failure like queue_timeout.
            frame = {"error": {"code": error, "type": error, "status": status}}
            return f"\n\ndata: {json.dumps(frame)}\n\ndata: [DONE]\n\n".encode()

        async def events():
            """The door sends one JSON value per data line. A TCP EOF isn't a finish."""
            nonlocal status, error
            answered = finished = named_error = False
            # sse_lines reassembles split UTF-8 and CRLF, including across reads. Pass
            # comments through immediately; a queued caller needs every heartbeat.
            async for line in thinking.sse_lines(response):
                if line.startswith("event:") and line[6:].strip() == "error":
                    named_error = True
                    continue
                if line.startswith("data:"):
                    data = line[5:].strip()
                    if data == "[DONE]" and not named_error:
                        if not answered:
                            break  # send an error *before* the client's stop marker
                        status, error = 200, None
                        yield b"data: [DONE]\n\n"
                        return
                    try:
                        frame = json.loads(data)
                    except ValueError:
                        frame = None
                    if named_error or (isinstance(frame, dict) and frame.get("error")):
                        # Stop before a possible text fallback or second DONE.
                        detail = frame.get("error", frame) if isinstance(frame, dict) else None
                        status, error = _reported_error(detail)
                        yield stream_error()
                        return
                    if not isinstance(frame, dict):
                        continue
                    choice = _choice(frame)
                    if _has_answer(choice.get("delta")):
                        answered = True
                    if choice.get("finish_reason"):
                        finished = True
                yield (line + "\n").encode()
            if answered and finished:  # older servers may omit [DONE]
                status, error = 200, None
            else:
                status, error = 502, "incomplete_response" if answered else "empty_response"
                yield stream_error()

        async def stream():
            nonlocal status, error
            try:
                if sse:
                    async for chunk in events():
                        chunks.append(chunk)
                        yield chunk
                    return
                chunks.append(response.content)
                yield response.content
                status, error = 200, None
            except httpx.ReadTimeout:
                status, error = 504, "read_timeout"
                yield stream_error()
            except httpx.HTTPError as exc:
                status, error = 502, f"{type(exc).__name__}: {exc}"
                raise
            finally:
                settle()
                await close_remote()

        return ReleasingStream(stream(), release=release, media_type=content_type or None)

    async def models(self) -> list[dict]:
        """One entry per model each remote shares, else one greyed entry saying why not."""
        remotes = read_remotes()
        groups = await asyncio.gather(*(self._listing(n, u) for n, u in remotes.items()))
        return [entry for group in groups for entry in group]

    async def first(self) -> str | None:
        """`any-shared`: the first model a remote lends now, as `shared/<name>/<model>`, in
        `remotes.json` order; None when none answers with one."""
        for entry in await self.models():
            if entry.get("pronis_shared")["available"]:
                return entry["id"]
        return None

    async def _listing(self, name: str, url: str) -> list[dict]:
        try:
            ids, reason, loads = await asyncio.wait_for(self._ask(url, name), LIST_SECONDS)
        except TimeoutError:
            ids, reason, loads = [], "did not answer in time", {}
        if ids:
            return [
                {
                    "id": f"{PREFIX}{name}/{model}",
                    "object": "model",
                    "owned_by": name,
                    "pronis_shared": {"remote": name, "available": True},
                    **({"pronis_load": loads[model]} if model in loads else {}),
                }
                for model in ids
            ]
        return [
            {
                "id": f"{PREFIX}{name}",
                "object": "model",
                "owned_by": name,
                "pronis_shared": {"remote": name, "available": False, "reason": reason},
            }
        ]

    async def _ask(self, url: str, name: str) -> tuple[list[str], str, dict[str, dict]]:
        """The models the remote lends, or why none, and each one's validated `pronis_load`
        (`valid_load`) when its door sent one. No body and no credential go with it."""
        if self._barred(url) is not None:
            return [], "blocked by privacy mode", {}
        try:
            response = await self._client.get(url + "/v1/models", timeout=LIST_SECONDS, auth=None)
        except httpx.HTTPError:
            # A ts.net name with Tailscale down here fails the same way as a box that is off.
            return [], "offline (that box is off, or Tailscale is off on this one)", {}
        if response.status_code != 200:
            message, _ = _refusal_of(response.content, response.status_code)
            return [], message[:120], {}
        try:
            listed = response.json()["data"]
            ids = [m["id"] for m in listed if isinstance(m.get("id"), str)]
            loads = {m["id"]: seen for m in listed
                     if isinstance(m.get("id"), str)
                     and (seen := valid_load(m.get("pronis_load")))}
            for m in listed:
                if isinstance(size := m.get("context_length"), int) and size > 0 and m["id"] in ids:
                    self._windows[name, m["id"]] = size
        except (ValueError, KeyError, TypeError, AttributeError):
            return [], "answered with something that is not a model list", {}
        return ids, "" if ids else "shares no model right now", loads


__all__ = ["ANY_LENT", "PREFIX", "RemoteLane", "lent_first", "read_remotes", "shared_target"]
