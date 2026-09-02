"""The proxy itself: authenticate, forward to the upstream, stream through, record verbatim."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse, StreamingResponse
from starlette.routing import Route

from hai_context.auth import CREDENTIAL_HEADERS, is_authorized, redact
from hai_context.config import Config
from hai_context.store import TranscriptStore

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
    client = upstream_client or httpx.AsyncClient(timeout=httpx.Timeout(None, connect=10.0))

    async def health(_: Request) -> PlainTextResponse:
        return PlainTextResponse("ok")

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
                store.finish(
                    exchange_id,
                    status=response.status_code,
                    headers=response_headers,
                    body=b"".join(chunks),
                    error=error,
                )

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

    app = Starlette(
        routes=[
            Route("/healthz", health),
            Route("/v1/{rest:path}", proxy, methods=["GET", "POST", "DELETE"]),
        ],
        lifespan=lifespan,
    )
    app.state.config = config
    app.state.store = store
    return app


def app_from_env() -> Starlette:
    return create_app(Config.from_env())


__all__ = ["create_app", "app_from_env"]
