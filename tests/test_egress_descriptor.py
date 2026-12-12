"""The two field-survey P0 mechanisms: nothing leaves unannounced, and privacy mode refuses
to construct.

Both run against `conftest.FakeUpstream` in this process — no network, no credential.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace

import httpx
import pytest

from context.app import create_app
from context.cloud import AUTO_MODEL, CloudConfig
from context.config import Config
from context.egress import (
    EXEMPT_ENV,
    LOCAL_ONLY_ENV,
    OLD_LOCAL_ONLY_ENV,
    LocalOnlyError,
    Privacy,
    describe,
)
from context.ledger import MATCH, MISMATCH, PENDING, UNREPORTED
from tests.conftest import CLOUD_KEY, TOKEN

CHAT = "/v1/chat/completions"
AUTH = {"authorization": f"Bearer {TOKEN}"}
ESCALATE = {**AUTH, "x-pronis-session": "s1", "x-pronis-escalate": "reason"}
PAYLOAD = {"model": "qwen3", "messages": [{"role": "user", "content": "prove this theorem"}]}


async def escalated(client, headers=None, payload=None):
    return await client.post(CHAT, json=payload or PAYLOAD, headers=headers or ESCALATE)


# ---- the descriptor: emitted before the request leaves --------------------------------


async def test_the_descriptor_is_on_the_ledger_before_the_upstream_is_called(
    client, app, upstream
):
    """The whole point of the mechanism: a descriptor that arrives after the send describes
    something that already left."""
    at_send: list[list[dict]] = []
    answer = upstream.handle_async_request

    async def watch(request: httpx.Request) -> httpx.Response:
        if request.url.host == "openrouter.ai":
            at_send.append(app.state.ledger.egress_entries())
        return await answer(request)

    upstream.handle_async_request = watch

    await escalated(client, {**ESCALATE, "x-pronis-escalate-reason": "3 tool failures"})

    assert at_send, "the cloud upstream was never called"
    (row,) = at_send[0]
    assert row["service"] == "openrouter.ai"
    assert row["model_requested"] == "deepseek/deepseek-v4-pro-0813"
    assert row["model_selection"] == "pinned"
    assert row["reason"] == "3 tool failures"
    assert row["risk"] == "medium"
    assert row["data_kinds"] == ["history"]
    # Still open at send time; the answer closes it.
    assert (row["model_match"], row["model_answered"]) == (PENDING, None)


async def test_the_descriptor_is_published_on_the_local_event_stream(client, app):
    async with app.state.events.subscribe() as stream:
        await escalated(client)
        event = await asyncio.wait_for(stream.get(), 2)
        result = await asyncio.wait_for(stream.get(), 2)

    assert event["event"] == "egress"
    assert event["data"]["service"] == "openrouter.ai"
    assert event["data"]["risk"] == "medium"
    assert result["event"] == "egress_result"
    assert result["data"]["model_match"] == MATCH


async def test_the_event_stream_frames_descriptors_as_sse(app):
    """Driven as raw ASGI: a cockpit holds this response open while other requests run, and
    an in-process test client cannot read one response while issuing another."""
    scope = {
        "type": "http",
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": "/v1/cloud/egress",
        "raw_path": b"/v1/cloud/egress",
        "query_string": b"",
        "root_path": "",
        "headers": [(b"authorization", f"Bearer {TOKEN}".encode())],
        "client": ("127.0.0.1", 33333),
        "server": ("127.0.0.1", 18701),
    }
    sent: asyncio.Queue = asyncio.Queue()

    async def receive() -> dict:
        await asyncio.sleep(60)
        return {"type": "http.disconnect"}

    async def send(message: dict) -> None:
        await sent.put(message)

    served = asyncio.create_task(app(scope, receive, send))
    try:
        start = await asyncio.wait_for(sent.get(), 2)
        assert start["status"] == 200
        assert dict(start["headers"])[b"content-type"].startswith(b"text/event-stream")
        while not app.state.events.subscribers:
            await asyncio.sleep(0)
        app.state.events.publish("egress", {"service": "openrouter.ai", "risk": "medium"})
        chunk = await asyncio.wait_for(sent.get(), 2)
    finally:
        served.cancel()

    assert chunk["body"].startswith(b"event: egress\ndata: ")
    assert json.loads(chunk["body"].split(b"data: ", 1)[1])["risk"] == "medium"


async def test_the_event_stream_needs_the_shared_local_token(client):
    assert (await client.get("/v1/cloud/egress")).status_code == 401


async def test_tool_output_in_the_body_raises_the_risk_and_shows_in_the_data_kinds(client, app):
    payload = {
        "model": "qwen3",
        "messages": [
            {"role": "system", "content": "you are an assistant"},
            {"role": "tool", "content": "42 rows from the vault index"},
            {"role": "user", "content": "summarise that"},
        ],
    }

    await escalated(client, payload=payload)

    (row,) = app.state.ledger.egress_entries()
    assert row["risk"] == "high"
    assert row["data_kinds"] == ["history", "identity", "retrieved"]


async def test_a_foreign_provenance_tag_is_named_in_the_descriptor(client, app):
    payload = {
        "model": "qwen3",
        "messages": [{"role": "user", "content": "what did I read", "provenance": "web:search"}],
    }

    await escalated(client, payload=payload)

    (row,) = app.state.ledger.egress_entries()
    assert row["data_kinds"] == ["history", "provenance:web:search"]
    assert row["risk"] == "high"


# ---- `auto`: named as such, and one level worse -----------------------------------------


@pytest.fixture
def auto_app(config: Config, upstream):
    return create_app(
        replace(config, cloud=replace(config.cloud, allow_auto=True)),
        httpx.AsyncClient(transport=upstream),
    )


@pytest.fixture
async def auto_client(auto_app):
    transport = httpx.ASGITransport(app=auto_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://ctx") as c:
        yield c


async def test_an_auto_route_says_so_and_carries_one_level_more_risk(auto_client, auto_app):
    await escalated(auto_client, {**ESCALATE, "x-pronis-escalate": "auto"})

    (row,) = auto_app.state.ledger.egress_entries()
    assert row["model_requested"] == AUTO_MODEL
    assert row["model_selection"] == "auto"
    # The same body is `medium` on a pinned route (test above).
    assert row["risk"] == "high"


# ---- what answered, against what was announced ------------------------------------------


async def test_the_model_that_answered_is_recorded_and_matched(client, app):
    await escalated(client)

    (row,) = app.state.ledger.egress_entries()
    assert row["model_answered"] == "deepseek/deepseek-v4-pro-0813"
    assert row["model_match"] == MATCH


async def test_a_different_model_answering_is_recorded_as_a_mismatch(client, app, upstream):
    upstream.cloud_model = "meta-llama/llama-3.1-8b"

    await escalated(client)

    (row,) = app.state.ledger.egress_entries()
    assert row["model_answered"] == "meta-llama/llama-3.1-8b"
    assert row["model_match"] == MISMATCH


async def test_an_upstream_that_never_answered_leaves_the_descriptor_unresolved_not_pending(
    client, app, upstream
):
    upstream.cloud_error = httpx.ConnectError("no route")

    response = await escalated(client)

    assert response.status_code == 502
    (row,) = app.state.ledger.egress_entries()
    assert (row["model_answered"], row["model_match"]) == (None, UNREPORTED)


async def test_the_ledger_endpoint_carries_the_descriptors_for_the_cockpit(client):
    await escalated(client)

    body = (await client.get("/v1/cloud/ledger", headers=AUTH)).json()

    assert body["local_only"] is False and body["strict"] is False
    (row,) = body["egress"]
    assert row["model_requested"] == "deepseek/deepseek-v4-pro-0813"


async def test_a_refused_call_never_gets_a_descriptor(client, app):
    """No send, no descriptor: the row means something is on the wire."""
    response = await escalated(client, {**ESCALATE, "x-pronis-escalate": "unknown-purpose"})

    assert response.status_code == 400
    assert app.state.ledger.egress_entries() == []


def test_describe_needs_no_proxy_to_be_read(tmp_path):
    descriptor = describe(
        service="openrouter.ai",
        model_requested="deepseek/deepseek-v4-pro-0813",
        auto=False,
        turns=[{"section": "identity", "provenance": "local"}],
        reason="unstated",
    )

    assert json.loads(json.dumps(descriptor.asdict()))["risk"] == "low"


# ---- privacy mode: refusal to construct -------------------------------------------------


def local_config(tmp_path, **overrides) -> Config:
    token_file = tmp_path / "token"
    token_file.write_text(TOKEN + "\n")
    fields = {
        "upstream": "http://127.0.0.1:8080",
        "tokens": {"gateway": TOKEN},
        "db_path": tmp_path / "transcripts.sqlite3",
        "privacy": Privacy(local_only=True),
    }
    return Config(**{**fields, **overrides})


async def test_local_only_with_a_cloud_key_boots_with_the_cloud_off(tmp_path, upstream, caplog):
    """Privacy mode on by default meets a key added later (pronis D.199): the box keeps
    answering locally, and both cloud lanes say why they are off instead of the service
    refusing to start."""
    from context.cloud import PASSTHROUGH_MODELS

    config = local_config(tmp_path, cloud=CloudConfig(api_key=CLOUD_KEY))
    with caplog.at_level("WARNING"):
        app = create_app(config, httpx.AsyncClient(transport=upstream))
    assert "openrouter.ai" in caplog.text and LOCAL_ONLY_ENV in caplog.text

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url="http://ctx") as client:
        local = await client.post(CHAT, json=PAYLOAD, headers=AUTH)
        escalated = await client.post(CHAT, json=PAYLOAD, headers=ESCALATE)
        passed = await client.post(CHAT, json={**PAYLOAD, "model": PASSTHROUGH_MODELS[0]},
                                   headers=AUTH)

    assert local.status_code == 200
    # `Privacy(local_only=True)`, as `=1` reads: the strict reading, said to the cockpit.
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url="http://ctx") as client:
        mode = (await client.get("/v1/cloud/ledger", headers=AUTH)).json()
    assert (mode["local_only"], mode["strict"]) == (True, True)
    for refused in (escalated, passed):
        assert refused.status_code == 503, refused.text
        assert refused.json()["error"]["code"] == "privacy_mode"
        # The way out is named: which variable, and the exemption for one service.
        assert LOCAL_ONLY_ENV in refused.json()["error"]["message"]
    assert upstream.cloud_requests == []


def test_local_only_refuses_a_non_local_forwarding_upstream_too(tmp_path, upstream):
    config = local_config(tmp_path, upstream="http://models.example.com:8080")

    with pytest.raises(LocalOnlyError) as raised:
        create_app(config, httpx.AsyncClient(transport=upstream))

    assert "models.example.com" in str(raised.value)
    assert "PRONIS_CONTEXT_UPSTREAM=http://models.example.com:8080" in str(raised.value)


def test_local_only_with_nothing_cloud_configured_boots(tmp_path, upstream):
    app = create_app(local_config(tmp_path), httpx.AsyncClient(transport=upstream))

    assert app.state.config.privacy.local_only is True


def test_an_explicit_exemption_lets_one_named_service_through(tmp_path, upstream):
    config = local_config(
        tmp_path,
        cloud=CloudConfig(api_key=CLOUD_KEY),
        privacy=Privacy(local_only=True, exempt=("openrouter.ai",)),
    )

    assert create_app(config, httpx.AsyncClient(transport=upstream)) is not None


@pytest.mark.parametrize("value, local_only, strict", [
    ("", False, False), ("0", False, False), ("cloud", True, False), ("1", True, True),
    ("strict", True, True), ("yes", True, True)])
def test_privacy_mode_reads_cloud_as_cloud_only_and_anything_else_set_as_strict(
        value, local_only, strict):  # fmt: skip
    """`1` keeps the meaning it always had (strict), so a box that set it sees no change;
    an unknown word is the stricter reading, never off."""
    privacy = Privacy.from_env({LOCAL_ONLY_ENV: value})
    assert (privacy.local_only, privacy.local_only and privacy.strict) == (local_only, strict)


def test_the_exemption_list_is_empty_unless_the_environment_names_a_service():
    assert Privacy.from_env({}) == Privacy(local_only=False, exempt=())
    assert Privacy.from_env({LOCAL_ONLY_ENV: "1"}).exempt == ()
    parsed = Privacy.from_env({LOCAL_ONLY_ENV: "1", EXEMPT_ENV: "openrouter.ai, api.deepl.com"})
    assert parsed == Privacy(local_only=True, exempt=("openrouter.ai", "api.deepl.com"))


def test_cloud_only_mode_boots_on_a_non_loopback_upstream_and_strict_still_refuses(
        tmp_path, config):  # fmt: skip
    """Cloud only fences the cloud, not the model box on the tailnet: choosing it must not
    crash-loop a box whose upstream is a LAN address."""
    lan = replace(config, upstream="http://192.168.1.20:8080", db_path=tmp_path / "lan.sqlite3")
    create_app(replace(lan, privacy=Privacy(local_only=True, strict=False)))
    with pytest.raises(LocalOnlyError):
        create_app(replace(lan, privacy=Privacy(local_only=True, strict=True)))


def test_the_refusal_names_the_mode_that_is_set():
    cloud = Privacy(local_only=True, strict=False).held("openrouter.ai", "the key")
    strict = Privacy(local_only=True, strict=True).held("openrouter.ai", "the key")
    assert f"({LOCAL_ONLY_ENV}=cloud)" in cloud and "=1" not in cloud
    assert f"({LOCAL_ONLY_ENV}=1)" in strict


def test_privacy_set_under_the_old_name_still_refuses_and_the_new_name_wins():
    """Privacy mode only refuses, so a box that set it before the rename keeps it."""
    assert Privacy.from_env({OLD_LOCAL_ONLY_ENV: "1"}) == Privacy(local_only=True, exempt=())
    assert Privacy.from_env({OLD_LOCAL_ONLY_ENV: "cloud"}).strict is False
    assert Privacy.from_env({LOCAL_ONLY_ENV: "0", OLD_LOCAL_ONLY_ENV: "1"}).local_only is False
