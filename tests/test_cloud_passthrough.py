"""The metered pass-through lane: an agent's own body, tools and stream included, going to
a cloud model under the same meter, fence and ledger as an escalation.

`escalate()` cannot carry an agent — it assembles the body itself from a provenance-filtered
retrieval, and an agent's body is its own. What this lane must keep is everything after that
assembly, and each property below is one of those: only a named model leaves, secrets are
taken out of what goes on the wire, the caps refuse rather than notice, and the ledger and
the egress descriptor are written whether the call left or not (the composition D.43).

Fake key, fake upstream, this process (`conftest.FakeUpstream`) — no network, no credential.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace

import httpx
import pytest

from context.app import create_app
from context.cloud import PASSTHROUGH_MODELS, PASSTHROUGH_RESERVE_USD
from context.ledger import BLOCKED, ESTIMATE, SENT, UPSTREAM, Caps
from tests.conftest import TOKEN

CHAT = "/v1/chat/completions"
AUTH = {"authorization": f"Bearer {TOKEN}", "x-pronis-session": "coder"}
MODEL = PASSTHROUGH_MODELS[0]
TOOLS = [{"type": "function", "function": {"name": "edit", "parameters": {"type": "object"}}}]
BODY = {
    "model": MODEL,
    "messages": [{"role": "user", "content": "fix the ledger CLI"}],
    "tools": TOOLS,
}


async def coded(client, payload=None, headers=None):
    return await client.post(CHAT, json=payload or BODY, headers={**AUTH, **(headers or {})})


async def test_the_agents_own_body_reaches_the_cloud_with_its_tools_and_its_stream(
    client, upstream
):
    """The whole point: `escalate()` drops both, and an agent's loop needs both."""
    await coded(client, {**BODY, "stream": True})

    (sent,) = upstream.cloud_bodies()
    assert sent["model"] == MODEL
    assert sent["tools"][0]["function"]["name"] == "edit"
    assert sent["stream"] is True
    # Asked for, so the ledger records what was charged rather than this table's arithmetic.
    assert sent["stream_options"]["include_usage"] is True
    assert sent["usage"] == {"include": True}
    # Transport only: the local model server is not consulted on this path.
    assert upstream.requests == []


async def test_a_long_agent_run_keeps_every_tool_whole(client, upstream):
    """The share is measured on the local model's window, which says nothing about a cloud
    model's: past it, a called tool lost its parameters and the agent's next call was `{}`."""
    tools = [{"type": "function", "function": {
        "name": "edit", "description": "Edit a file.\nDetail the agent relies on.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]
    messages = [
        {"role": "user", "content": "word " * 6000},  # past half the fixture's 8192 window
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function",
             "function": {"name": "edit", "arguments": '{"path": "a.py"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "done"},
    ]
    await coded(client, {**BODY, "messages": messages, "tools": tools})

    (sent,) = upstream.cloud_bodies()
    assert sent["tools"] == tools


async def test_a_model_the_lane_does_not_name_goes_to_the_local_upstream(client, upstream):
    """The allowlist is what keeps this from being a way out of the box for anything: a
    body naming any other model is forwarded locally, exactly as before."""
    await coded(client, {**BODY, "model": "hai-local"})

    assert upstream.cloud_requests == []
    assert [str(r.url) for r in upstream.requests] == ["http://upstream.invalid:8080" + CHAT]


async def test_a_secret_in_the_body_is_taken_out_before_it_leaves(client, upstream):
    # Built rather than written: `test_no_committed_file_carries_an_api_key` scans this
    # file's own text, and a literal key shape here would be an offender.
    leaked = "here is the key " + "sk-ant-" + "0123456789abcdefghij" + " and the fix"
    await coded(client, {**BODY, "messages": [{"role": "user", "content": leaked}]})

    (sent,) = upstream.cloud_bodies()
    assert "sk-ant-" not in json.dumps(sent)
    assert "[redacted:anthropic-key]" in sent["messages"][0]["content"]


async def test_the_call_is_ledgered_at_the_price_the_provider_reported(client, app, upstream):
    upstream.cloud_usage = {"prompt_tokens": 900, "completion_tokens": 40, "cost": 0.0021}

    await coded(
        client, headers={"x-pronis-task": "ledger-cli", "x-pronis-escalate-reason": "planned"}
    )

    (row,) = app.state.ledger.entries()
    assert (row["status"], row["model"], row["purpose"]) == (SENT, MODEL, "code")
    assert (row["task"], row["reason"]) == ("ledger-cli", "planned")
    assert (row["prompt_tokens"], row["completion_tokens"]) == (900, 40)
    assert (row["cost_usd"], row["cost_source"]) == (0.0021, UPSTREAM)


async def test_a_streamed_answer_is_ledgered_from_its_last_chunk(client, app, upstream):
    """Usage arrives on a late chunk of an SSE answer; a row written from the first one
    would record a call that cost nothing."""
    upstream.cloud_stream = (
        b'data: {"model":"' + MODEL.encode() + b'","choices":[{"delta":{"content":"ok"}}]}\n\n'
        b'data: {"model":"' + MODEL.encode() + b'","usage":{"prompt_tokens":700,'
        b'"completion_tokens":21,"cost":0.0009}}\n\n'
        b"data: [DONE]\n\n"
    )

    response = await coded(client, {**BODY, "stream": True})
    assert response.status_code == 200
    assert b"[DONE]" in response.content

    (row,) = app.state.ledger.entries()
    assert (row["prompt_tokens"], row["completion_tokens"]) == (700, 21)
    assert (row["cost_usd"], row["cost_source"]) == (0.0009, UPSTREAM)


async def test_the_descriptor_is_written_before_the_send_and_resolved_after(
    client, app, upstream
):
    upstream.cloud_model = "some/other-model"

    await coded(client)

    (row,) = app.state.ledger.egress_entries()
    assert row["service"] == "openrouter.ai"
    assert row["model_requested"] == MODEL
    assert row["model_selection"] == "pinned"
    # An agent's body carries whatever its tools read, which is the fence's `high`.
    assert row["risk"] == "high"
    # The promise is checked against what actually answered, not assumed.
    assert row["model_answered"] == "some/other-model"
    assert row["model_match"] == "mismatch"


async def test_an_exhausted_cap_refuses_the_call_and_still_writes_a_row(
    config, upstream, caps_file
):
    caps_file.write_text(json.dumps({"per_day_usd": PASSTHROUGH_RESERVE_USD / 2}))
    app = create_app(config, httpx.AsyncClient(transport=upstream))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://ctx") as client:
        response = await coded(client)

    assert response.status_code == 402
    assert response.json()["error"]["code"] == "budget_exhausted"
    assert upstream.cloud_requests == []
    (row,) = app.state.ledger.entries()
    assert row["status"] == BLOCKED
    assert "daily cloud budget exhausted" in row["detail"]


async def test_a_principal_that_may_not_escalate_may_not_drive_a_cloud_model(
    config, upstream
):
    """The 403 is the same one `escalate()` gives: a leaked token cannot buy cloud tokens
    just by naming a model instead of setting a header."""
    app = create_app(
        replace(config, tokens={**config.tokens, "scheduler": "scheduler-token"}),
        httpx.AsyncClient(transport=upstream),
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://ctx") as client:
        response = await client.post(
            CHAT,
            json=BODY,
            headers={"authorization": "Bearer scheduler-token", "x-pronis-session": "s"},
        )

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "principal_forbidden"
    assert upstream.cloud_requests == []


async def test_an_unconfigured_cloud_refuses_rather_than_forwarding_locally(config, upstream):
    """With no key there is no lane; the body must not quietly fall through to the local
    model, which would answer a coding agent as a 4B."""
    app = create_app(
        replace(config, cloud=replace(config.cloud, api_key="")),
        httpx.AsyncClient(transport=upstream),
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://ctx") as client:
        response = await coded(client)

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "cloud_unconfigured"
    assert upstream.cloud_requests == [] and upstream.requests == []


@pytest.mark.parametrize("model", PASSTHROUGH_MODELS)
def test_every_model_the_lane_names_is_one_the_coding_tiers_use(model, config):
    """The catalogue in `background/tiers.toml` and this allowlist drift apart silently;
    a tier naming a model this refuses reaches the local 4B instead of the cloud."""
    assert config.cloud.passes_through(model)


async def test_a_gzipped_answer_reaches_the_agent_decoded_and_is_ledgered(client, app, upstream):
    """OpenRouter gzips a whole answer, and `content-encoding` is hop-by-hop here, so the
    bytes must be decoded before they are forwarded: otherwise a non-streaming agent (a
    `ctx` tier) reads gzip as JSON and the ledger falls back to an estimate."""
    upstream.cloud_gzip = True
    upstream.cloud_usage = {"prompt_tokens": 900, "completion_tokens": 40, "cost": 0.0021}

    response = await coded(client)

    assert response.json()["choices"][0]["message"]["content"] == "escalated answer"
    (row,) = app.state.ledger.entries()
    assert (row["cost_usd"], row["cost_source"]) == (0.0021, UPSTREAM)


async def test_concurrent_calls_near_the_cap_are_judged_against_what_is_in_flight(
    config, upstream, caps_file
):
    """The caps judged settled rows only and the row is written after the answer, so ten
    calls started together all saw an empty ledger and all left. A call in flight counts
    at its reservation: $0.22 holds four of the $0.05 reservations and refuses six."""
    upstream.cloud_delay = 0.05
    caps_file.write_text(json.dumps({"per_day_usd": 0.22}))
    app = create_app(config, httpx.AsyncClient(transport=upstream))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://ctx") as client:
        responses = await asyncio.gather(*(coded(client) for _ in range(10)))

    assert sorted(r.status_code for r in responses) == [200] * 4 + [402] * 6
    assert len(upstream.cloud_requests) == 4
    # Settled, the reservations are gone: only the four real rows count.
    assert app.state.ledger.spent_today() == pytest.approx(4 * 0.0123)
    assert app.state.ledger.over_cap(Caps(0.22, 1.0, 5.0), "t", PASSTHROUGH_RESERVE_USD) is None


async def test_a_stream_cut_before_its_usage_chunk_is_recorded_at_an_estimate(
    client, app, upstream
):
    """A stream that ends before the provider's usage chunk reports no cost, and recording
    that as $0 let a whole run of cut streams spend nothing against the caps."""
    upstream.cloud_stream = (
        b'data: {"model":"' + MODEL.encode() + b'","choices":[{"delta":{"content":"half an"}}]}\n\n'
    )

    response = await coded(client, {**BODY, "stream": True})
    assert response.status_code == 200

    (row,) = app.state.ledger.entries()
    assert row["status"] == SENT
    # "half an" is 7 characters: two tokens by the proxy's own estimate.
    assert row["completion_tokens"] == 2
    assert (row["cost_usd"], row["cost_source"]) == (PASSTHROUGH_RESERVE_USD, ESTIMATE)


async def test_a_pass_through_call_has_a_read_timeout(client, upstream):
    await coded(client, {**BODY, "stream": True})

    (request,) = upstream.cloud_requests
    assert request.extensions["timeout"]["read"] == 120.0


@pytest.mark.parametrize("model", PASSTHROUGH_MODELS)
async def test_a_code_request_to_a_cloud_model_is_never_held_to_the_local_table(
    client, upstream, model
):
    """Coding is opt-in for local models only (2026-11-22): `qwen/qwen3.8-27b` is no row in
    the table, and a refusal here would cut the lane's way up to the cloud."""
    response = await coded(client, {**BODY, "model": model}, {"x-pronis-kind": "code"})
    assert response.status_code == 200
    assert [b["model"] for b in upstream.cloud_bodies()] == [model]


async def test_a_private_conversation_is_kept_from_the_cloud_without_the_owners_yes(
    client, upstream
):
    """The engine names what the conversation holds of the owner's."""
    refused = await coded(client, headers={"x-pronis-taint": "user_private"})
    assert refused.status_code == 403
    assert refused.json()["error"]["code"] == "private_context"
    assert upstream.cloud_bodies() == []

    await coded(client, headers={"x-pronis-taint": "user_private", "x-pronis-private-ok": "1"})
    assert len(upstream.cloud_bodies()) == 1


async def test_friends_too_still_keeps_a_private_conversation_from_the_cloud(
    client, upstream, sharing_file
):
    sharing_file.write_text(json.dumps({"private_talks": "friends"}))

    refused = await coded(client, headers={"x-pronis-taint": "user_private"})

    assert refused.json()["error"]["code"] == "private_context"
    assert upstream.cloud_bodies() == []
