"""The ranged-retrieve endpoint: `GET /v1/context/juice/{digest}` gives a stashed
original back, whole or by byte range, and needs the shared local token like every
other `/v1/context/*` route."""

from __future__ import annotations

from tests.conftest import TOKEN

AUTH = {"x-pronis-token": TOKEN}


async def test_a_stashed_original_round_trips_through_the_endpoint(app, client):
    content = b"tool output line\n" * 300
    digest = app.state.juice.put(content)

    response = await client.get(f"/v1/context/juice/{digest}", headers=AUTH)

    assert response.status_code == 200
    assert response.content == content


async def test_a_range_header_returns_a_206_and_the_requested_slice(app, client):
    content = bytes(range(256)) * 20
    digest = app.state.juice.put(content)

    response = await client.get(
        f"/v1/context/juice/{digest}", headers={**AUTH, "range": "bytes=10-19"}
    )

    assert response.status_code == 206
    assert response.content == content[10:20]
    assert response.headers["content-range"] == f"bytes 10-19/{len(content)}"


async def test_an_unsatisfiable_range_is_416(app, client):
    digest = app.state.juice.put(b"short")

    response = await client.get(
        f"/v1/context/juice/{digest}", headers={**AUTH, "range": "bytes=999-1000"}
    )

    assert response.status_code == 416


async def test_an_unknown_digest_is_404(client):
    response = await client.get(f"/v1/context/juice/{'0' * 64}", headers=AUTH)

    assert response.status_code == 404


async def test_retrieval_needs_the_shared_local_token(app, client):
    digest = app.state.juice.put(b"secret tool output")

    response = await client.get(f"/v1/context/juice/{digest}")

    assert response.status_code == 401
