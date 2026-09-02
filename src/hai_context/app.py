"""The proxy itself: authenticate, forward to the upstream, stream through, record verbatim."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse
from starlette.routing import Route

from hai_context.auth import CREDENTIAL_HEADERS, is_authorized, redact
from hai_context.config import Config
from hai_context.policy import HISTORY, RETRIEVED
from hai_context.scroll import ScrollStore, Turn, session_key
from hai_context.slots import SlotClient, slot_filename
from hai_context.store import TranscriptStore
from hai_context.tokenjuice import JuiceStash, parse_range, squeeze
from hai_context.tokens import TokenCounter

# Headers that describe this hop only; the ones below are re-derived by the next hop.
HOP_BY_HOP = {
    "connection",
    "content-encoding",
    "content-length",
    "host",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}


def chat_messages(request: Request, body: bytes) -> list[dict] | None:
    """The `messages` of a chat request; None for anything else crossing the port."""
    if request.method != "POST" or not request.url.path.endswith("/chat/completions"):
        return None
    try:
        payload = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        return None
    messages = payload.get("messages") if isinstance(payload, dict) else None
    if not isinstance(messages, list):
        return None
    return [m for m in messages if isinstance(m, dict)]


def assistant_reply(body: bytes, content_type: str) -> str:
    """The answer as the caller received it — streamed deltas rejoined, or the whole message."""
    text = body.decode("utf-8", "replace")
    if "text/event-stream" in content_type:
        parts = []
        for line in text.splitlines():
            if not line.startswith("data:"):
                continue
            data = line[len("data:") :].strip()
            if not data or data == "[DONE]":
                continue
            try:
                choices = json.loads(data).get("choices") or []
            except ValueError:
                continue
            for choice in choices:
                parts.append((choice.get("delta") or {}).get("content") or "")
        return "".join(parts)
    try:
        choices = json.loads(text).get("choices") or []
    except (ValueError, AttributeError):
        return ""
    if not choices:
        return ""
    return (choices[0].get("message") or {}).get("content") or ""


def _error(status: int, message: str, code: str) -> JSONResponse:
    return JSONResponse(
        {"error": {"message": message, "type": "invalid_request_error", "code": code}},
        status_code=status,
    )


def _forwarded_request_headers(request: Request) -> list[tuple[str, str]]:
    # The local token authenticates the client to us and stops here; the upstream key
    # (this port fronts it) is the upstream's own business, never the caller's.
    return [
        (k, v)
        for k, v in request.headers.items()
        if k.lower() not in HOP_BY_HOP and k.lower() not in CREDENTIAL_HEADERS
    ]


def _returned_response_headers(response: httpx.Response) -> dict[str, str]:
    return {k: v for k, v in response.headers.items() if k.lower() not in HOP_BY_HOP}


def create_app(config: Config, upstream_client: httpx.AsyncClient | None = None) -> Starlette:
    store = TranscriptStore(config.db_path)
    scroll = ScrollStore(config.db_path, window_tokens=config.window_tokens)
    juice = JuiceStash(config.db_path)
    client = upstream_client or httpx.AsyncClient(timeout=httpx.Timeout(None, connect=10.0))
    counter = TokenCounter(client, config.upstream)
    slots = SlotClient(client, config.upstream, n_parallel=config.slot_parallel)

    async def health(_: Request) -> PlainTextResponse:
        return PlainTextResponse("ok")

    async def record(key: str, role: str, content: str, section: str = HISTORY) -> None:
        # Pre-prune: a retrieved (tool-output) turn is squeezed before it is counted or
        # stored, so the token budget it lands in is the preview's, not the raw output's.
        # `unrecorded` below still dedups on what the client actually sent, so resending
        # the same tool output across turns (every OpenAI-style client does) is not
        # mistaken for a new one just because its stored form shrank.
        dedup_content = None
        if section == RETRIEVED:
            dedup_content = content
            content = squeeze(content, juice)
        tokens, source = await counter.count(content)
        scroll.append(key, Turn(role, content, tokens, source, section, dedup_content))

    def turn_json(row) -> dict:
        return {
            "seq": row["seq"],
            "role": row["role"],
            "section": row["section"],
            "content": row["content"],
            "tokens": row["tokens"],
            "token_source": row["token_source"],
        }

    def compaction_json(row) -> dict:
        """The marker and everything it stands for, verbatim."""
        return {
            "compaction": dict(row),
            "spans": [dict(span) for span in scroll.compaction_spans(row["id"])],
            "turns": [turn_json(turn) for turn in scroll.compaction_turns(row["id"])],
        }

    async def compaction(request: Request) -> JSONResponse:
        if not is_authorized(request.headers, config.token):
            return _error(401, "shared local token missing or wrong", "invalid_api_key")
        row = scroll.compaction(int(request.path_params["compaction_id"]))
        if row is None:
            return _error(404, "no such compaction", "not_found")
        return JSONResponse(compaction_json(row))

    async def restore(request: Request) -> JSONResponse:
        """Undo a compaction: its headlines return to the view, its marker stays on record."""
        if not is_authorized(request.headers, config.token):
            return _error(401, "shared local token missing or wrong", "invalid_api_key")
        row = scroll.restore_compaction(int(request.path_params["compaction_id"]))
        if row is None:
            return _error(404, "no such compaction", "not_found")
        await slots.restore(row["session_key"], slot_filename(row["session_key"], row["id"]))
        return JSONResponse(compaction_json(row))

    async def recall(request: Request) -> JSONResponse:
        """Expand an evicted span back: the turns it holds, verbatim, in sequence order."""
        if not is_authorized(request.headers, config.token):
            return _error(401, "shared local token missing or wrong", "invalid_api_key")
        span = scroll.span(int(request.path_params["span_id"]))
        if span is None:
            return _error(404, "no such span", "not_found")
        return JSONResponse(
            {"span": dict(span), "turns": [turn_json(row) for row in scroll.span_turns(span["id"])]}
        )

    async def session_view(request: Request) -> JSONResponse:
        """The scroll as the window sees it: live turns, and one headline per evicted span."""
        if not is_authorized(request.headers, config.token):
            return _error(401, "shared local token missing or wrong", "invalid_api_key")
        key = request.path_params["session"]
        sections = scroll.section_tokens(key)
        policy = scroll.policy
        return JSONResponse(
            {
                "session": key,
                "window_tokens": scroll.window_tokens,
                "evict_above": scroll.evict_above,
                "live_tokens": scroll.live_tokens(key),
                "sections": sections,
                "budgets": scroll.budgets,
                "over_budget": policy.over_budget(sections, scroll.window_tokens),
                "policy": {
                    "pinned": sorted(policy.pinned),
                    "evict_order": list(policy.evict_order),
                    "evict_at": policy.evict_at,
                    "compact_after": policy.compact_after,
                },
                "entries": scroll.view(key),
            }
        )

    async def search(request: Request) -> JSONResponse:
        if not is_authorized(request.headers, config.token):
            return _error(401, "shared local token missing or wrong", "invalid_api_key")
        query = request.query_params.get("q", "").strip()
        if not query:
            return _error(400, "search needs a ?q= query", "missing_query")
        hits = scroll.search(query, session_key=request.query_params.get("session"))
        return JSONResponse({"query": query, "hits": hits})

    async def juice_retrieve(request: Request) -> Response:
        """The verbatim original a ⟦tj:<hash>⟧ marker points at — whole, or a byte range."""
        if not is_authorized(request.headers, config.token):
            return _error(401, "shared local token missing or wrong", "invalid_api_key")
        digest = request.path_params["digest"]
        length = juice.length(digest)
        if length is None:
            return _error(404, "no such stash", "not_found")
        range_header = request.headers.get("range")
        start, end, status = 0, length, 200
        if range_header:
            parsed = parse_range(range_header, length)
            if parsed is None:
                return PlainTextResponse(
                    "range not satisfiable",
                    status_code=416,
                    headers={"Content-Range": f"bytes */{length}"},
                )
            start, end = parsed
            status = 206
        content = juice.get(digest, start, end)
        headers = {"Accept-Ranges": "bytes"}
        if status == 206:
            headers["Content-Range"] = f"bytes {start}-{end - 1}/{length}"
        return Response(
            content, status_code=status, media_type="application/octet-stream", headers=headers
        )

    async def proxy(request: Request) -> StreamingResponse | JSONResponse:
        body = await request.body()
        path = request.url.path
        recorded_headers = redact(request.headers)

        if not is_authorized(request.headers, config.token):
            exchange_id = store.begin(
                method=request.method,
                path=path,
                upstream=config.upstream,
                headers=recorded_headers,
                body=body,
            )
            store.finish(exchange_id, status=401, error="unauthenticated")
            return _error(401, "shared local token missing or wrong", "invalid_api_key")

        messages = chat_messages(request, body)
        key = None
        if messages is not None:
            key = session_key(request.headers, messages)
            for turn in scroll.unrecorded(key, messages):
                await record(key, turn.role, turn.content, turn.section)

        query = request.url.query
        url = httpx.URL(config.upstream + path + (f"?{query}" if query else ""))
        exchange_id = store.begin(
            method=request.method,
            path=path,
            upstream=str(url),
            headers=recorded_headers,
            body=body,
        )

        upstream_request = client.build_request(
            request.method, url, content=body, headers=_forwarded_request_headers(request)
        )
        try:
            response = await client.send(upstream_request, stream=True)
        except httpx.HTTPError as exc:
            store.finish(exchange_id, status=None, error=f"{type(exc).__name__}: {exc}")
            return _error(502, f"upstream {config.upstream} unreachable: {exc}", "upstream_error")

        response_headers = _returned_response_headers(response)

        async def stream() -> AsyncIterator[bytes]:
            chunks: list[bytes] = []
            error: str | None = None
            try:
                async for chunk in response.aiter_raw():
                    chunks.append(chunk)
                    yield chunk
            except httpx.HTTPError as exc:
                error = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                await response.aclose()
                answer = b"".join(chunks)
                store.finish(
                    exchange_id,
                    status=response.status_code,
                    headers=response_headers,
                    body=answer,
                    error=error,
                )
                if key is not None and response.status_code == 200:
                    reply = assistant_reply(answer, response_headers.get("content-type", ""))
                    if reply:
                        await record(key, "assistant", reply)
                    before = scroll.active_compaction(key)
                    scroll.evict_to_budget(key)
                    after = scroll.active_compaction(key)
                    if after is not None and (before is None or after["id"] != before["id"]):
                        await slots.save(key, slot_filename(key, after["id"]))

        return StreamingResponse(
            stream(),
            status_code=response.status_code,
            headers=response_headers,
            media_type=response.headers.get("content-type"),
        )

    @asynccontextmanager
    async def lifespan(_: Starlette) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await client.aclose()
            store.close()
            scroll.close()
            juice.close()

    app = Starlette(
        routes=[
            Route("/healthz", health),
            Route("/v1/context/spans/{span_id:int}", recall),
            Route("/v1/context/compactions/{compaction_id:int}", compaction),
            Route("/v1/context/compactions/{compaction_id:int}/restore", restore, methods=["POST"]),
            Route("/v1/context/search", search),
            Route("/v1/context/sessions/{session}", session_view),
            Route("/v1/context/juice/{digest}", juice_retrieve),
            Route("/v1/{rest:path}", proxy, methods=["GET", "POST", "DELETE"]),
        ],
        lifespan=lifespan,
    )
    app.state.config = config
    app.state.store = store
    app.state.scroll = scroll
    app.state.juice = juice
    app.state.slots = slots
    return app


def app_from_env() -> Starlette:
    return create_app(Config.from_env())


__all__ = ["create_app", "app_from_env"]
