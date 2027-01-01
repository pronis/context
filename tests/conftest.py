"""In-process fixtures only: a task's sandbox cannot reach a server started outside its own
call, so the fake upstream is an httpx transport in this very process (the composition RULES)."""

from __future__ import annotations

import asyncio
import functools
import gzip
import json
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest

from context import cloud as cloud_module
from context import config as config_module
from context import guest_confine, pronis
from context.app import create_app
from context.auth import GATEWAY
from context.cloud import CloudConfig
from context.config import Config

# Every httpx client reads the whole certificate bundle (6 ms) as it is built, and the tests
# build thousands that never open a TLS connection: they share one.
_httpx = httpx._transports.default
_httpx.create_ssl_context = functools.lru_cache(_httpx.create_ssl_context)

TOKEN = "test-shared-local-token"
# A fake key against a fake upstream: no real credential is ever needed to test the lane.
CLOUD_KEY = "sk-or-v1-fake0000000000000000000000000000"


async def _chunks(parts: list[bytes]) -> AsyncIterator[bytes]:
    for part in parts:
        yield part


class FakeUpstream(httpx.AsyncBaseTransport):
    """Answers like llama-server would, one chunk at a time."""

    def __init__(self) -> None:
        self.chunks: list[bytes] = [b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n']
        self.status = 200
        self.headers = {"content-type": "text/event-stream"}
        self.error: Exception | None = None
        self.requests: list[httpx.Request] = []
        # llama-server has /tokenize; ollama and the cloud do not, so it is off by default.
        self.tokenizer = False
        self.tokenize_requests: list[httpx.Request] = []
        # Raised on the next /tokenize call only, then cleared — a dropped connection on
        # a single request, not a permanently missing tokenizer (that's `tokenizer = False`).
        self.tokenize_error: Exception | None = None
        # llama-server has /props with the real n_ctx; ollama and the cloud do not, so
        # None (404, like /tokenize's off-by-default) is the default here too.
        self.props: dict | None = None
        self.props_requests: list[httpx.Request] = []
        self.slot_requests: list[httpx.Request] = []
        # A queue of (status, content[, headers]) for chat/completions calls in order — the last
        # entry repeats once exhausted. Unset (None), the fixed status/chunks above answer
        # every call, which is what every test but the context-length retry ones need.
        self.chat_queue: list[tuple[int, bytes]] | None = None
        # The cloud lane's upstream, answered here so the key and the wire stay fake.
        self.cloud_requests: list[httpx.Request] = []
        self.cloud_status = 200
        self.cloud_error: Exception | None = None
        # The model the cloud says answered; None echoes the one that was asked for, which
        # is what a pinned route expects to get back.
        self.cloud_model: str | None = None
        # An SSE answer for the pass-through lane, used instead of the JSON one when set:
        # a streaming agent gets its usage on a late chunk, not in a whole body.
        # A list is one chunk per item.
        self.cloud_stream: bytes | list[bytes] | None = None
        # OpenRouter gzips a whole answer; True makes this fake do the same.
        self.cloud_gzip = False
        # Seconds a cloud answer takes, so concurrent calls are all in flight together.
        self.cloud_delay = 0.0
        self.cloud_usage: dict | None = {
            "prompt_tokens": 120,
            "completion_tokens": 30,
            "cost": 0.0123,
        }

    def cloud_bodies(self) -> list[dict]:
        return [json.loads(request.content) for request in self.cloud_requests]

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        request.read()
        if request.url.host == "openrouter.ai":
            self.cloud_requests.append(request)
            if self.cloud_delay:
                await asyncio.sleep(self.cloud_delay)
            if self.cloud_error is not None:
                raise self.cloud_error
            if self.cloud_stream is not None:
                stream = self.cloud_stream
                return httpx.Response(
                    self.cloud_status,
                    headers={"content-type": "text/event-stream"},
                    content=_chunks(stream if isinstance(stream, list) else [stream]),
                )
            payload = {
                "model": self.cloud_model or json.loads(request.content).get("model"),
                "choices": [{"message": {"role": "assistant", "content": "escalated answer"}}],
            }
            if self.cloud_usage is not None:
                payload["usage"] = self.cloud_usage
            # A body the caller may either read whole (an escalation) or stream through
            # (the pass-through lane); a materialised one cannot be streamed twice.
            content = json.dumps(payload).encode()
            headers = {"content-type": "application/json"}
            if self.cloud_gzip:
                content = gzip.compress(content)
                headers["content-encoding"] = "gzip"
            return httpx.Response(self.cloud_status, headers=headers, content=_chunks([content]))
        if request.url.path == "/tokenize":
            self.tokenize_requests.append(request)
            if self.tokenize_error is not None:
                error, self.tokenize_error = self.tokenize_error, None
                raise error
            if not self.tokenizer:
                return httpx.Response(404, json={"error": "not found"})
            text = json.loads(request.content)["content"]
            return httpx.Response(200, json={"tokens": list(range(len(text.split())))})
        if request.url.path == "/props":
            self.props_requests.append(request)
            if self.props is None:
                return httpx.Response(404, json={"error": "not found"})
            return httpx.Response(200, json=self.props)
        if request.url.path.startswith("/slots/"):
            self.slot_requests.append(request)
            action = httpx.QueryParams(request.url.query)["action"]
            return httpx.Response(200, json={"id_slot": 0, "filename": "x", "action": action})
        self.requests.append(request)
        if self.error is not None:
            raise self.error

        if self.chat_queue is not None:
            index = min(len(self.requests), len(self.chat_queue)) - 1
            status, content, *headers = self.chat_queue[index]
            return httpx.Response(
                status, headers=headers[0] if headers else self.headers,
                content=_chunks([content]),
            )

        async def body() -> AsyncIterator[bytes]:
            for chunk in self.chunks:
                yield chunk

        return httpx.Response(self.status, headers=self.headers, content=body())


@pytest.fixture
def upstream() -> FakeUpstream:
    return FakeUpstream()


@pytest.fixture
def cloud() -> CloudConfig:
    return CloudConfig(api_key=CLOUD_KEY)


@pytest.fixture
def config(tmp_path, cloud: CloudConfig) -> Config:
    token_file = tmp_path / "token"
    token_file.write_text(TOKEN + "\n")
    return Config(
        upstream="http://upstream.invalid:8080",
        tokens={GATEWAY: TOKEN},
        db_path=tmp_path / "transcripts.sqlite3",
        cloud=cloud,
        transcribe_box="tiiny",  # the box path; the GPU tests choose `gpu` themselves
    )


@pytest.fixture(autouse=True)
def caps_file(tmp_path, monkeypatch) -> Path:
    """No test ever reads the owner's real `cloud-caps.json`.

    `published_caps` looks at a path outside the repo, so without this every
    cap assertion in this suite would depend on what the trust dial on this
    box happens to be set to.
    """
    path = tmp_path / "cloud-caps.json"
    monkeypatch.setattr(cloud_module, "CAPS_FILE", path)
    return path


@pytest.fixture(autouse=True)
def spend_dir(tmp_path, monkeypatch) -> Path:
    """No test writes this box's spend into the folder the owner's other boxes read."""
    path = tmp_path / "shared" / "spend"
    monkeypatch.setattr(config_module, "shared_spend_dir", lambda: path)
    return path


@pytest.fixture(autouse=True)
def memoryfield_elsewhere(tmp_path, monkeypatch) -> None:
    """No test opens the box's real memoryfield index or commits into its shared checkout.

    `field_from_env` defaults the index to `~/.local/state/pronis/memoryfield`, and
    opening a field heals that index against the test's empty pages directory,
    deleting the real rows; a set `PRONIS_MEMORYFIELD_SHARED_ROOT` would commit
    test pages into the real shared repository — and unset, it defaults to
    that repository's checkout, so it is pointed at a directory that is not one.
    """
    monkeypatch.setenv("PRONIS_MEMORYFIELD_INDEX_ROOT", str(tmp_path / "memoryfield-index"))
    monkeypatch.setenv("PRONIS_MEMORYFIELD_SHARED_ROOT", str(tmp_path / "no-shared-memoryfield"))
    # The owner's private-words list would otherwise decide which test pages may be shared.
    monkeypatch.setenv("PRONIS_PRIVATE_WORDS", str(tmp_path / "no-private-words.txt"))
    # Nor may the owner's own Shared memory switch.
    monkeypatch.setattr(pronis, "addon_off", lambda addon: False)


@pytest.fixture(autouse=True)
def backend_key_file(tmp_path, monkeypatch) -> Path:
    """No test reads, or forwards to a fake upstream, the box's real llama-server key.

    Absent by default, so a forward carries no Authorization; a test writes it to opt in.
    """
    path = tmp_path / "credentials" / "llama"
    monkeypatch.setenv("PRONIS_LLAMA_KEY_FILE", str(path))
    return path


@pytest.fixture
def app(config: Config, upstream: FakeUpstream):
    return create_app(config, httpx.AsyncClient(transport=upstream))


@pytest.fixture
async def client(app) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://ctx") as c:
        yield c


@pytest.fixture(autouse=True)
def no_gpu_users(monkeypatch) -> None:
    """No test reads this box's `/proc` for programs on the card: a game left running would
    hold every guest test back. A test that wants one patches `guests.gpu_users` itself."""
    monkeypatch.setattr("context.guests.gpu_users", lambda **_: [])


@pytest.fixture(autouse=True)
def sharing_file(tmp_path, monkeypatch) -> Path:
    """No test reads the owner's real `sharing.json`; absent by default, which means off."""
    path = tmp_path / "sharing.json"
    monkeypatch.setenv("PRONIS_SHARING_FILE", str(path))
    return path


@pytest.fixture(autouse=True)
def capabilities_file(tmp_path, monkeypatch) -> Path:
    """No test reads the owner's real `capabilities.json`; absent means the table's defaults."""
    path = tmp_path / "capabilities.json"
    monkeypatch.setenv("PRONIS_CAPABILITIES_FILE", str(path))
    return path


@pytest.fixture(autouse=True)
def thinking_file(tmp_path, monkeypatch) -> Path:
    """No test reads the owner's real `thinking.json`; absent by default, which means off."""
    path = tmp_path / "thinking.json"
    monkeypatch.setenv("PRONIS_THINKING_FILE", str(path))
    return path


@pytest.fixture(autouse=True)
def talk_ceiling_file(tmp_path, monkeypatch) -> Path:
    """No test reads the owner's real `talk-ceiling.json`: absent here, which means no limit."""
    path = tmp_path / "talk-ceiling.json"
    monkeypatch.setenv("PRONIS_TALK_CEILING_FILE", str(path))
    return path


@pytest.fixture(autouse=True)
def remotes_file(tmp_path, monkeypatch) -> Path:
    """No test reads the owner's real `remotes.json`; absent by default, which means none."""
    path = tmp_path / "remotes.json"
    monkeypatch.setenv("PRONIS_REMOTES_FILE", str(path))
    return path


@pytest.fixture(autouse=True)
def boxes_file(tmp_path, monkeypatch) -> Path:
    """No test reads the owner's real `boxes.json`, a box's real key or the model it last
    ran; absent means none."""
    monkeypatch.setenv("PRONIS_BOX_KEY_DIR", str(tmp_path / "credentials"))
    path = tmp_path / "boxes.json"
    monkeypatch.setenv("PRONIS_BOXES_FILE", str(path))
    monkeypatch.setenv("PRONIS_BOX_LAST_FILE", str(tmp_path / "box-last.json"))
    monkeypatch.setenv("PRONIS_BOX_SWAP_FILE", str(tmp_path / "box-swapped.json"))
    monkeypatch.setenv("PRONIS_DOOR_WINDOW_FILE", str(tmp_path / "door-windows.json"))
    monkeypatch.setenv("PRONIS_BUSY_FILE", str(tmp_path / "busy.json"))
    monkeypatch.setenv("PRONIS_BOX_REST_FILE", str(tmp_path / "box-rest.json"))
    return path


@pytest.fixture(autouse=True)
def tailnet_status(monkeypatch) -> dict:
    """No test asks this box's real Tailscale who owns it: an empty status means no owner and
    no own boxes. A test fills the dict it gets back."""
    status: dict = {}

    async def fake() -> dict:
        return status

    monkeypatch.setattr("context.own.tailscale_status", fake)
    return status


@pytest.fixture(autouse=True)
def proposals_elsewhere(tmp_path, monkeypatch) -> Path:
    """No test writes into the box's real `.pronis-shared/proposals`, the owner's evening review."""
    path = tmp_path / "proposals"
    monkeypatch.setenv("PRONIS_PROPOSALS_DIR", str(path))
    return path


@pytest.fixture(autouse=True)
def no_real_unload(monkeypatch) -> None:
    """Unloading stops the box's real model server; no test may reach systemctl."""

    async def refuse() -> None:
        raise AssertionError("a test reached the real model unload")

    monkeypatch.setattr("context.guests.unload_model", refuse, raising=False)


@pytest.fixture(autouse=True)
def guest_programs_unconfined(request, monkeypatch) -> None:
    """A guest's engine and research run as plain processes here, so the suite needs neither
    bwrap nor pasta. `tests/test_guest_confine.py` marks itself `confined` to get the real one."""
    if request.node.get_closest_marker("confined"):
        return
    monkeypatch.setattr("context.guest_confine.problem", lambda: None)
    monkeypatch.setattr("context.guest_confine.limits_problem", lambda: None)

    def unconfined(cmd, *, env, writable=None, mount_at=None, **_):
        # What the sandbox's mount does: the folder the door wrote is where the program looks.
        if mount_at:
            env = {k: v.replace(mount_at, str(writable)) for k, v in env.items()}
        return guest_confine.Confined(list(cmd), dict(env))

    monkeypatch.setattr("context.guest_confine.confine", unconfined)

    async def as_is(self):
        as_is.friends.append(self.argv)
        return self.argv, self.env

    as_is.friends = []
    monkeypatch.setattr("context.guest_confine.Confined.limited", as_is)
