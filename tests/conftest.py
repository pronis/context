"""In-process fixtures only: a task's sandbox cannot reach a server started outside its own
call, so the fake upstream is an httpx transport in this very process (hai-os RULES)."""

from __future__ import annotations

from collections.abc import AsyncIterator

import httpx
import pytest

from hai_context.app import create_app
from hai_context.config import Config

TOKEN = "test-shared-local-token"


class FakeUpstream(httpx.AsyncBaseTransport):
    """Answers like llama-server would, one chunk at a time."""

    def __init__(self) -> None:
        self.chunks: list[bytes] = [b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n']
        self.status = 200
        self.headers = {"content-type": "text/event-stream"}
        self.error: Exception | None = None
        self.requests: list[httpx.Request] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        request.read()
        self.requests.append(request)
        if self.error is not None:
            raise self.error

        async def body() -> AsyncIterator[bytes]:
            for chunk in self.chunks:
                yield chunk

        return httpx.Response(self.status, headers=self.headers, content=body())


@pytest.fixture
def upstream() -> FakeUpstream:
    return FakeUpstream()


@pytest.fixture
def config(tmp_path) -> Config:
    token_file = tmp_path / "token"
    token_file.write_text(TOKEN + "\n")
    return Config(
        upstream="http://upstream.invalid:8080",
        token=TOKEN,
        db_path=tmp_path / "transcripts.sqlite3",
    )


@pytest.fixture
def app(config: Config, upstream: FakeUpstream):
    return create_app(config, httpx.AsyncClient(transport=upstream))


@pytest.fixture
async def client(app) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://ctx") as c:
        yield c
