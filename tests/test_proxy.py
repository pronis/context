"""The port's contract: authenticated, forwarding, streaming, recorded."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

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
        {"x-hai-token": "guessed"},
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
        {"x-hai-token": TOKEN},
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


async def test_upstream_response_is_returned_unchanged(client, upstream):
    upstream.chunks = [b'data: {"a":1}\n\n', b"data: [DONE]\n\n"]

    response = await client.post(CHAT, json=PAYLOAD, headers={"x-hai-token": TOKEN})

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
        "headers": [(b"x-hai-token", TOKEN.encode()), (b"content-type", b"application/json")],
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

    response = await client.post(CHAT, json=PAYLOAD, headers={"x-hai-token": TOKEN})

    assert response.status_code == 502
    (recorded,) = app.state.store.exchanges()
    assert recorded["status"] is None
    assert "ConnectError" in recorded["error"]


async def test_upstream_status_and_error_body_are_preserved(client, upstream):
    upstream.status = 400
    upstream.headers = {"content-type": "application/json"}
    upstream.chunks = [b'{"error":"bad model"}']

    response = await client.post(CHAT, json=PAYLOAD, headers={"x-hai-token": TOKEN})

    assert response.status_code == 400
    assert response.json() == {"error": "bad model"}


async def test_any_v1_path_is_proxied_so_a_core_can_just_point_its_base_url_here(client, upstream):
    upstream.headers = {"content-type": "application/json"}
    upstream.chunks = [b'{"data":[]}']

    response = await client.get("/v1/models", headers={"x-hai-token": TOKEN})

    assert response.status_code == 200
    assert str(upstream.requests[0].url) == "http://upstream.invalid:8080/v1/models"


async def test_healthz_needs_no_token(client):
    response = await client.get("/healthz")

    assert response.status_code == 200
