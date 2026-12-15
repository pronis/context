"""The port's contract: authenticated, forwarding, streaming, recorded."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace

import httpx
import pytest

from context.app import BUDGET_HEADER, BackendKey, create_app
from context.tokens import estimate
from tests.conftest import TOKEN

CHAT = "/v1/chat/completions"
PAYLOAD = {"model": "qwen3", "messages": [{"role": "user", "content": "hi"}], "stream": True}


async def test_unauthenticated_request_is_refused(client, upstream, app):
    response = await client.post(CHAT, json=PAYLOAD)

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "invalid_api_key"
    assert upstream.requests == []
    (recorded,) = app.state.store.exchanges()
    assert recorded["status"] == 401
    assert recorded["error"] == "unauthenticated"


@pytest.mark.parametrize(
    "headers",
    [
        {"authorization": f"Bearer {TOKEN}x"},
        {"authorization": TOKEN},
        {"api-key": ""},
        {"x-pronis-token": "guessed"},
        {},
    ],
)
async def test_wrong_or_missing_credential_is_refused(client, upstream, headers):
    response = await client.post(CHAT, json=PAYLOAD, headers=headers)

    assert response.status_code == 401
    assert upstream.requests == []


@pytest.mark.parametrize(
    "headers",
    [
        {"authorization": f"Bearer {TOKEN}"},
        {"api-key": TOKEN},
        {"x-api-key": TOKEN},
        {"x-pronis-token": TOKEN},
    ],
)
async def test_shared_local_token_accepted_as_api_key_or_bearer(client, upstream, headers):
    response = await client.post(CHAT, json=PAYLOAD, headers=headers)

    assert response.status_code == 200
    assert len(upstream.requests) == 1


async def test_request_is_forwarded_verbatim_without_the_local_credential(client, upstream):
    body = json.dumps(PAYLOAD).encode()
    await client.post(
        CHAT,
        content=body,
        headers={"authorization": f"Bearer {TOKEN}", "content-type": "application/json"},
    )

    (forwarded,) = upstream.requests
    assert str(forwarded.url) == "http://upstream.invalid:8080/v1/chat/completions"
    assert forwarded.content == body
    assert "authorization" not in forwarded.headers
    assert forwarded.headers["content-type"] == "application/json"


async def test_the_backend_key_replaces_the_callers_credential_upstream(
    client, upstream, backend_key_file
):
    # llama-server asks this key of every caller (the composition machine/boot/llama-key.sh); the
    # proxy presents it, never the caller's own token.
    backend_key_file.parent.mkdir()
    backend_key_file.write_text("backend-secret\n")
    await client.post(
        CHAT, content=json.dumps(PAYLOAD), headers={"authorization": f"Bearer {TOKEN}"}
    )

    (forwarded,) = upstream.requests
    assert forwarded.headers["authorization"] == "Bearer backend-secret"


async def test_the_backend_key_never_reaches_another_host(config, upstream, backend_key_file):
    backend_key_file.parent.mkdir()
    backend_key_file.write_text("backend-secret")
    flow = BackendKey(config.upstream)
    for url, keyed in (
        (config.upstream + "/v1/chat/completions", True),
        (config.upstream + "9/v1/chat/completions", False),
        ("https://openrouter.ai/api/v1/chat/completions", False),
    ):
        request = next(flow.auth_flow(httpx.Request("POST", url)))
        assert ("authorization" in request.headers) is keyed, url


async def test_upstream_response_is_returned_unchanged(client, upstream):
    upstream.chunks = [b'data: {"a":1}\n\n', b"data: [DONE]\n\n"]

    response = await client.post(CHAT, json=PAYLOAD, headers={"x-pronis-token": TOKEN})

    assert response.status_code == 200
    assert response.headers["content-type"] == "text/event-stream"
    assert response.content == b"".join(upstream.chunks)


async def test_stream_is_passed_through_chunk_by_chunk(app, upstream):
    """Not buffered: every upstream chunk leaves the port as its own body message."""
    upstream.chunks = [b"data: one\n\n", b"data: two\n\n", b"data: [DONE]\n\n"]
    sent: list[dict] = []
    request_body = json.dumps(PAYLOAD).encode()
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "path": CHAT,
        "raw_path": CHAT.encode(),
        "query_string": b"",
        "root_path": "",
        "scheme": "http",
        "headers": [(b"x-pronis-token", TOKEN.encode()), (b"content-type", b"application/json")],
        "client": ("127.0.0.1", 40000),
        "server": ("127.0.0.1", 18701),
    }

    delivered = False

    async def receive():
        # After the body, a real server blocks until the client goes away; returning
        # anything here would spin starlette's disconnect listener.
        nonlocal delivered
        if delivered:
            await asyncio.Event().wait()
        delivered = True
        return {"type": "http.request", "body": request_body, "more_body": False}

    async def send(message):
        sent.append(message)

    await app(scope, receive, send)

    bodies = [m["body"] for m in sent if m["type"] == "http.response.body" and m["body"]]
    assert bodies == upstream.chunks


async def test_exchange_is_recorded_verbatim_with_the_credential_redacted(client, upstream, app):
    upstream.chunks = [b"data: one\n\n", b"data: [DONE]\n\n"]
    body = json.dumps(PAYLOAD).encode()

    await client.post(CHAT, content=body, headers={"authorization": f"Bearer {TOKEN}"})

    (recorded,) = app.state.store.exchanges()
    assert recorded["method"] == "POST"
    assert recorded["path"] == CHAT
    assert recorded["request_body"] == body
    assert recorded["response_body"] == b"".join(upstream.chunks)
    assert recorded["status"] == 200
    assert recorded["error"] is None
    assert recorded["finished_at"] is not None
    assert json.loads(recorded["request_headers"])["authorization"] == "<redacted>"
    assert json.loads(recorded["response_headers"])["content-type"] == "text/event-stream"


async def test_upstream_failure_is_reported_and_recorded(client, upstream, app):
    upstream.error = httpx.ConnectError("connection refused")

    response = await client.post(CHAT, json=PAYLOAD, headers={"x-pronis-token": TOKEN})

    assert response.status_code == 502
    (recorded,) = app.state.store.exchanges()
    assert recorded["status"] is None
    assert "ConnectError" in recorded["error"]


async def test_upstream_status_and_error_body_are_preserved(client, upstream):
    upstream.status = 400
    upstream.headers = {"content-type": "application/json"}
    upstream.chunks = [b'{"error":"bad model"}']

    response = await client.post(CHAT, json=PAYLOAD, headers={"x-pronis-token": TOKEN})

    assert response.status_code == 400
    assert response.json() == {"error": "bad model"}


async def test_any_v1_path_is_proxied_so_a_core_can_just_point_its_base_url_here(client, upstream):
    upstream.headers = {"content-type": "application/json"}
    upstream.chunks = [b'{"data":[]}']

    response = await client.get("/v1/models", headers={"x-pronis-token": TOKEN})

    assert response.status_code == 200
    assert str(upstream.requests[0].url) == "http://upstream.invalid:8080/v1/models"


async def test_healthz_needs_no_token(client):
    response = await client.get("/healthz")

    assert response.status_code == 200


async def _client_for(config, upstream) -> httpx.AsyncClient:
    app = create_app(config, httpx.AsyncClient(transport=upstream))
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://ctx")


async def test_over_budget_forwarded_response_carries_the_warning_header(config, upstream):
    """REPORTED-ONLY: the proxy never refuses or edits the body over budget (its own count
    can lag the real upstream window) — it only tells a caller who reads headers that its
    own tracking already disagreed with what shipped."""
    long_content = "x" * 400
    tracked = estimate(long_content)
    tiny = replace(config, window_tokens=tracked - 1)
    upstream.headers = {"content-type": "application/json"}
    upstream.chunks = [json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()]

    async with await _client_for(tiny, upstream) as client:
        response = await client.post(
            CHAT,
            json={"model": "qwen3", "messages": [{"role": "user", "content": long_content}]},
            headers={"x-pronis-token": TOKEN},
        )

    assert response.status_code == 200
    assert response.headers[BUDGET_HEADER] == f"tracked={tracked} configured={tiny.window_tokens}"


async def test_under_budget_forwarded_response_carries_no_warning_header(config, upstream):
    roomy = replace(config, window_tokens=estimate("hi") + 1)
    upstream.headers = {"content-type": "application/json"}
    upstream.chunks = [json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()]

    async with await _client_for(roomy, upstream) as client:
        response = await client.post(
            CHAT,
            json={"model": "qwen3", "messages": [{"role": "user", "content": "hi"}]},
            headers={"x-pronis-token": TOKEN},
        )

    assert response.status_code == 200
    assert BUDGET_HEADER not in response.headers
