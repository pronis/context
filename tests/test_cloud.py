"""The escalation lane's four properties: a ledgered exception, a fence, a cap, and a key
that is nowhere on disk.

Every test here runs a fake key against a fake upstream (`conftest.FakeUpstream`), in this
process — no network, no credential.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import sqlite3
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from context.app import create_app
from context.cloud import (
    DEFAULT_ROUTES,
    RESERVED_COMPLETION_TOKENS,
    CloudConfig,
    read_api_key,
)
from context.egress import CLOUD_EXCLUDED_PROVENANCE, redact_secrets
from context.ledger import BLOCKED, ESTIMATE, FAILED, SENT, UPSTREAM, local_today
from context.scroll import ScrollStore
from tests.conftest import CLOUD_KEY, TOKEN

CHAT = "/v1/chat/completions"
AUTH = {"authorization": f"Bearer {TOKEN}"}
ESCALATE = {**AUTH, "x-pronis-session": "s1", "x-pronis-escalate": "reason"}
PAYLOAD = {"model": "qwen3", "messages": [{"role": "user", "content": "prove this theorem"}]}


async def escalated(client, headers=None, payload=None):
    return await client.post(CHAT, json=payload or PAYLOAD, headers=headers or ESCALATE)


# ---- property 1: every cloud call is a logged exception -------------------------------


async def test_a_cloud_call_writes_one_ledger_row_with_model_tokens_cost_and_reason(
    client, app, upstream
):
    response = await escalated(
        client, {**ESCALATE, "x-pronis-escalate-reason": "3 consecutive tool failures"}
    )

    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "escalated answer"
    (row,) = app.state.ledger.entries()
    assert row["status"] == SENT
    assert row["model"] == "deepseek/deepseek-v4-pro-0813"
    assert row["purpose"] == "reason"
    assert row["reason"] == "3 consecutive tool failures"
    assert (row["prompt_tokens"], row["completion_tokens"]) == (120, 30)
    assert (row["cost_usd"], row["cost_source"]) == (0.0123, UPSTREAM)
    # Transport only: the local model server is not consulted on this path.
    assert upstream.requests == []


async def test_cost_falls_back_to_the_pinned_price_table_and_says_so(client, app, upstream):
    upstream.cloud_usage = {"prompt_tokens": 1_000_000, "completion_tokens": 0}

    await escalated(client)

    (row,) = app.state.ledger.entries()
    assert (row["cost_usd"], row["cost_source"]) == (1.98, ESTIMATE)


async def test_the_ledger_endpoint_reports_the_calls_the_caps_and_the_pinned_table(client):
    await escalated(client)

    body = (await client.get("/v1/cloud/ledger", headers=AUTH)).json()

    assert body["spent_today_usd"] == pytest.approx(0.0123)
    assert body["caps"]["per_day_usd"] > 0
    assert {"purpose": "reason", "model": "deepseek/deepseek-v4-pro-0813"} in body["routes"]
    assert len(body["calls"]) == 1


async def test_a_call_is_refused_on_what_the_owners_other_box_spent(config, upstream, tmp_path):
    spend = tmp_path / "spend"
    spend.mkdir()
    (spend / "other-box.json").write_text(json.dumps({
        "host": "other-box", "day": local_today().isoformat(),
        "spent_today_usd": 4.99, "spent_this_month_usd": 6.0}))
    app = create_app(replace(config, spend_dir=spend), httpx.AsyncClient(transport=upstream))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        refused = await escalated(client)
        body = (await client.get("/v1/cloud/ledger", headers=AUTH)).json()

    assert refused.status_code == 402
    assert "daily" in refused.json()["error"]["message"]
    assert body["spent_today_usd"] == pytest.approx(4.99)
    assert body["spent_this_month_usd"] == pytest.approx(6.0)
    assert body["other_boxes"] == [
        {"host": "other-box", "spent_today_usd": 4.99, "spent_this_month_usd": 6.0}]


async def test_the_ledger_endpoint_needs_the_shared_local_token(client):
    assert (await client.get("/v1/cloud/ledger")).status_code == 401


async def test_the_ledger_endpoint_reports_a_clean_chain(client):
    await escalated(client)

    body = (await client.get("/v1/cloud/ledger", headers=AUTH)).json()

    assert body["chain"] == {"tampered_id": None, "unchained": 0, "truncated": False}


async def test_the_ledger_endpoint_reports_a_tampered_row_and_the_call_still_succeeds(
    client, app, config, caplog
):
    await escalated(client)
    (row,) = app.state.ledger.entries()

    raw = sqlite3.connect(config.db_path)
    raw.execute("UPDATE cloud_calls SET reason = 'forged' WHERE id = ?", (row["id"],))
    raw.commit()
    raw.close()

    with caplog.at_level(logging.WARNING):
        body = (await client.get("/v1/cloud/ledger", headers=AUTH)).json()

    assert body["chain"] == {"tampered_id": row["id"], "unchained": 0, "truncated": False}
    assert any(str(row["id"]) in message for message in caplog.messages)
    # Report, not refuse: a tampered ledger never blocks a later cloud call (RULES,
    # "one escalation contract" — verify() is not R4's verdict).
    response = await escalated(client)
    assert response.status_code == 200


async def test_a_cloud_error_status_is_passed_back_and_still_ledgered(client, app, upstream):
    upstream.cloud_status = 500

    response = await escalated(client)

    assert response.status_code == 500
    (row,) = app.state.ledger.entries()
    assert row["status"] == FAILED


async def test_an_unreachable_cloud_is_a_502_and_still_a_ledger_row(client, app, upstream):
    upstream.cloud_error = httpx.ConnectError("no route")

    response = await escalated(client)

    assert response.status_code == 502
    (row,) = app.state.ledger.entries()
    assert (row["status"], row["cost_usd"]) == (FAILED, 0.0)
    assert "ConnectError" in row["detail"]


# ---- the model is ours, chosen before anything leaves ---------------------------------


async def test_the_caller_does_not_choose_the_model(client, upstream):
    await escalated(client, payload={**PAYLOAD, "model": "some/other-model"})

    assert upstream.cloud_bodies()[0]["model"] == "deepseek/deepseek-v4-pro-0813"


async def test_an_unknown_purpose_never_leaves_the_box(client, upstream, app):
    response = await escalated(client, {**ESCALATE, "x-pronis-escalate": "vibes"})

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "unknown_purpose"
    assert upstream.cloud_requests == []
    assert app.state.ledger.entries() == []


async def test_openrouter_auto_is_refused_unless_explicitly_opted_in(client, upstream):
    response = await escalated(client, {**ESCALATE, "x-pronis-escalate": "auto"})

    assert response.status_code == 400
    assert upstream.cloud_requests == []


@pytest.mark.parametrize("cloud", [CloudConfig(api_key=CLOUD_KEY, allow_auto=True)])
async def test_openrouter_auto_is_available_as_an_opt_in_entry(client, upstream):
    response = await escalated(client, {**ESCALATE, "x-pronis-escalate": "auto"})

    assert response.status_code == 200
    assert upstream.cloud_bodies()[0]["model"] == "openrouter/auto"


async def test_without_the_escalate_header_nothing_reaches_the_cloud(client, upstream):
    response = await client.post(CHAT, json=PAYLOAD, headers=AUTH)

    assert response.status_code == 200
    assert upstream.cloud_requests == []
    assert len(upstream.requests) == 1


@pytest.mark.parametrize("cloud", [CloudConfig()])
async def test_an_unconfigured_lane_fails_loudly(client, upstream):
    response = await escalated(client)

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "cloud_unconfigured"
    assert upstream.cloud_requests == []


# ---- property 2: the egress fence -----------------------------------------------------


def test_retrieval_cannot_be_called_without_the_provenance_filter():
    parameter = inspect.signature(ScrollStore.retrieve).parameters["exclude_provenance"]

    assert parameter.default is inspect.Parameter.empty
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY


async def test_the_cloud_path_takes_the_only_retrieval_and_takes_it_filtered(client, monkeypatch):
    calls = []
    original = ScrollStore.retrieve

    def spy(self, session_key, **kwargs):
        calls.append(kwargs)
        return original(self, session_key, **kwargs)

    monkeypatch.setattr(ScrollStore, "retrieve", spy)
    monkeypatch.setattr(
        ScrollStore,
        "search",
        lambda *a, **k: pytest.fail("the cloud path must not use unfiltered search"),
    )

    await escalated(client)

    assert calls == [{"exclude_provenance": CLOUD_EXCLUDED_PROVENANCE}]


@pytest.mark.parametrize("provenance", ["texting:whatsapp", "texting:discord", "vault:private"])
async def test_excluded_provenance_never_reaches_the_cloud(client, upstream, provenance):
    payload = {
        "model": "qwen3",
        "messages": [
            {"role": "user", "content": "what did we agree"},
            {
                "role": "tool",
                "name": "retrieved",
                "provenance": provenance,
                "content": "sam: meet me at the usual place",
            },
        ],
    }

    await escalated(client, payload=payload)

    sent = json.dumps(upstream.cloud_bodies()[0])
    assert "usual place" not in sent
    assert "what did we agree" in sent


@pytest.mark.parametrize("provenance", ["vault:Journal"])
async def test_vault_family_excluded_from_cloud(client, upstream, provenance):
    payload = {
        "model": "qwen3",
        "messages": [
            {"role": "user", "content": "what did we agree"},
            {
                "role": "tool",
                "name": "retrieved",
                "provenance": provenance,
                "content": "sam: meet me at the usual place",
            },
        ],
    }

    await escalated(client, payload=payload)

    sent = json.dumps(upstream.cloud_bodies()[0])
    assert "usual place" not in sent
    assert "what did we agree" in sent


async def test_local_provenance_still_goes(client, upstream):
    payload = {
        "model": "qwen3",
        "messages": [
            {"role": "user", "content": "summarise the design note"},
            {"role": "tool", "name": "retrieved", "content": "the note says the port is 18701"},
        ],
    }

    await escalated(client, payload=payload)

    assert "18701" in json.dumps(upstream.cloud_bodies()[0])


async def test_secrets_and_pii_are_redacted_at_the_exit_and_counted(client, upstream, app):
    payload = {
        "model": "qwen3",
        "messages": [
            {
                "role": "user",
                "content": "deploy with sk-or-v1-aaaaaaaaaaaaaaaaaaaaaaaaaaaa"
                " and mail alex@example.com",
            }
        ],
    }

    await escalated(client, payload=payload)

    sent = json.dumps(upstream.cloud_bodies()[0])
    assert "sk-or-v1-aaaa" not in sent
    assert "alex@example.com" not in sent
    assert "[redacted:openrouter-key]" in sent and "[redacted:email]" in sent
    assert app.state.ledger.entries()[0]["redactions"] == 2


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("AKIAIOSFODNN7EXAMPLE", "aws-key-id"),
        ("ghp_0123456789abcdefghij", "github-token"),
        ("+32 470 12 34 56", "phone"),
        ("4111 1111 1111 1111", "card-number"),
        ("-----BEGIN RSA PRIVATE KEY-----\nabc\n-----END RSA PRIVATE KEY-----", "private-key"),
    ],
)
def test_the_exit_regex_pass_catches_the_shapes_it_claims(text, kind):
    redacted, count = redact_secrets(f"before {text} after")

    assert count == 1
    assert redacted == f"before [redacted:{kind}] after"


def test_ordinary_prose_is_left_alone():
    assert redact_secrets("the proxy listens on 127.0.0.1 port 18701") == (
        "the proxy listens on 127.0.0.1 port 18701",
        0,
    )


# ---- property 3: budget caps, per day and per task -------------------------------------


@pytest.mark.parametrize("cloud", [CloudConfig(api_key=CLOUD_KEY, per_day_usd=0.0001)])
async def test_the_daily_cap_is_a_hard_stop_before_the_call_leaves(client, upstream, app):
    response = await escalated(client)

    assert response.status_code == 402
    assert response.json()["error"]["code"] == "budget_exhausted"
    assert upstream.cloud_requests == []
    (row,) = app.state.ledger.entries()
    assert (row["status"], row["cost_usd"]) == (BLOCKED, 0.0)
    assert "daily cloud budget exhausted" in row["detail"]


@pytest.mark.parametrize("cloud", [CloudConfig(api_key=CLOUD_KEY, per_month_usd=0.0001)])
async def test_the_monthly_cap_is_a_hard_stop_even_with_day_and_task_under_theirs(
    client, upstream, app
):
    # day (5.0 default) and task (1.0 default) both clear this $0.0123 call; only the
    # month cap, mirroring spent_today()'s window, is tight enough to refuse it.
    response = await escalated(client)

    assert response.status_code == 402
    assert response.json()["error"]["code"] == "budget_exhausted"
    assert upstream.cloud_requests == []
    (row,) = app.state.ledger.entries()
    assert (row["status"], row["cost_usd"]) == (BLOCKED, 0.0)
    assert "monthly cloud budget exhausted" in row["detail"]


@pytest.mark.parametrize("cloud", [CloudConfig(api_key=CLOUD_KEY, per_task_usd=0.0102)])
async def test_the_task_cap_stops_the_next_call_of_that_task_only(client, upstream, app):
    # `selfhost` reserves ~$0.0048 (1024 answer tokens); one answer then costs the fake
    # upstream's $0.01, which leaves the second call of T-77 over the cap and T-78 untouched.
    upstream.cloud_usage = {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.01}
    selfhost = {**ESCALATE, "x-pronis-escalate": "selfhost"}

    first = await escalated(client, {**selfhost, "x-pronis-task": "T-77"})
    second = await escalated(client, {**selfhost, "x-pronis-task": "T-77"})
    other = await escalated(client, {**selfhost, "x-pronis-task": "T-78"})

    assert (first.status_code, second.status_code, other.status_code) == (200, 402, 200)
    assert "task cloud budget exhausted" in second.json()["error"]["message"]
    assert len(upstream.cloud_requests) == 2
    assert app.state.ledger.spent_on_task("T-77") == pytest.approx(0.01)


async def test_a_published_cap_binds_this_call_without_a_restart(client, upstream, app, caps_file):
    """The trust dial is where caps are set, and moving it must bind the next
    call — not the next boot. Until 2026-09-17 they were read once at startup,
    so no UI could move them on a running box.
    """
    caps_file.write_text(json.dumps({"per_day_usd": 0.0001}))
    blocked = await escalated(client)
    assert blocked.status_code == 402
    assert blocked.json()["error"]["code"] == "budget_exhausted"
    assert upstream.cloud_requests == []

    # Raised in place: the same client, the same app, no restart between them.
    caps_file.write_text(json.dumps({"per_day_usd": 50.0}))
    assert (await escalated(client)).status_code == 200
    assert len(upstream.cloud_requests) == 1

    # And the ledger reports what is in force, so the panel shows the number
    # the call was actually judged against.
    body = (await client.get("/v1/cloud/ledger", headers=AUTH)).json()
    assert body["caps"]["per_day_usd"] == 50.0


@pytest.mark.parametrize("cloud", [CloudConfig(api_key=CLOUD_KEY, per_day_usd=0.0001)])
async def test_an_unusable_caps_file_never_loosens_the_configured_cap(client, upstream, caps_file):
    """Every way the file can be wrong leaves the configured cap standing: a
    malformed cap file must not be a way to spend."""
    for junk in ('{"per_day_usd": "lots"}', '{"per_day_usd": -1}', "[]", "not json at all"):
        caps_file.write_text(junk)
        assert (await escalated(client)).status_code == 402, junk
    caps_file.unlink()
    assert (await escalated(client)).status_code == 402
    assert upstream.cloud_requests == []


async def test_spend_accumulates_across_calls(client, app):
    await escalated(client)
    await escalated(client)

    assert app.state.ledger.spent_today() == pytest.approx(0.0246)


# ---- property 4: the key is never in a process or a committed file ---------------------


def test_the_key_comes_from_systemd_creds_first(tmp_path):
    (tmp_path / "openrouter").write_text("sk-or-v1-from-credentials\n")

    key = read_api_key(
        {"CREDENTIALS_DIRECTORY": str(tmp_path), "OPENROUTER_API_KEY": "sk-or-v1-from-env"}
    )

    assert key == "sk-or-v1-from-credentials"


def test_the_key_falls_back_to_the_environment_and_to_unconfigured(tmp_path):
    assert read_api_key({"OPENROUTER_API_KEY": "sk-or-v1-from-env"}) == "sk-or-v1-from-env"
    assert read_api_key({"CREDENTIALS_DIRECTORY": str(tmp_path)}) == ""
    assert CloudConfig.from_env({}).configured is False


def test_the_key_is_kept_out_of_every_repr():
    config = CloudConfig(api_key="sk-or-v1-supersecret")

    assert "supersecret" not in repr(config)
    assert "supersecret" not in str(replace(config, allow_auto=True))


async def test_the_key_is_never_forwarded_back_or_written_to_the_transcript(client, app):
    await escalated(client)

    (row,) = app.state.store.exchanges()
    assert json.loads(row["request_headers"])["authorization"] == "<redacted>"
    assert CLOUD_KEY not in row["request_body"].decode()
    assert CLOUD_KEY not in (row["response_body"] or b"").decode()


def test_no_committed_file_carries_an_api_key():
    """The lane's key shape must appear nowhere in the tree but in a test fixture."""
    root = Path(__file__).resolve().parents[1]
    skip = {".git", ".venv", "__pycache__", ".ruff_cache", ".pytest_cache"}
    offenders = []
    for path in root.rglob("*"):
        if not path.is_file() or skip & set(path.relative_to(root).parts):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        _, found = redact_secrets(text)
        if found and path.name not in {"conftest.py", "test_cloud.py", "egress.py"}:
            offenders.append(str(path.relative_to(root)))
    assert offenders == []


def test_the_pinned_table_names_one_model_per_purpose():
    purposes = [route.purpose for route in DEFAULT_ROUTES]

    assert len(purposes) == len(set(purposes))
    assert all(route.model for route in DEFAULT_ROUTES)


def test_a_model_can_be_repinned_by_environment():
    config = CloudConfig.from_env(
        {"PRONIS_CLOUD_MODEL_LONG_CONTEXT": "meta-llama/llama-4-maverick"}
    )

    assert config.route_for("long-context").model == "meta-llama/llama-4-maverick"
    assert config.route_for("code").model == "qwen/qwen3-coder"


def test_the_pinned_table_favors_cheap_models_over_the_prior_top_tier_pins():
    config = CloudConfig.from_env({})

    assert config.route_for("code").model == "qwen/qwen3-coder"
    assert config.route_for("reason").model == "deepseek/deepseek-v4-pro-0813"
    assert config.route_for("long-context").model == "z-ai/glm-5.3-flash"


def test_the_readme_table_matches_default_routes_so_the_two_cannot_drift():
    root = Path(__file__).resolve().parents[1]
    readme = (root / "README.md").read_text(encoding="utf-8")

    missing = [route.model for route in DEFAULT_ROUTES if route.model not in readme]
    assert missing == []


@pytest.mark.parametrize("cloud", [CloudConfig(api_key=CLOUD_KEY, per_day_usd=0.016)])
async def test_concurrent_escalations_near_the_cap_are_judged_against_what_is_in_flight(
    client, upstream, app
):
    """Ten escalations started together, each reserving ~$0.0048 of a $0.016 day: three
    fit. Judged on settled rows alone all ten saw an empty ledger and left."""
    upstream.cloud_delay = 0.05

    responses = await asyncio.gather(
        *(
            escalated(
                client, {**ESCALATE, "x-pronis-escalate": "selfhost", "x-pronis-session": f"s{i}"}
            )
            for i in range(10)
        )
    )

    assert sorted(r.status_code for r in responses) == [200] * 3 + [402] * 7
    assert len(upstream.cloud_requests) == 3


async def test_an_escalation_asks_for_no_more_completion_than_it_reserved(client, upstream):
    """The preflight prices RESERVED_COMPLETION_TOKENS of answer; a body with no limit let
    the model run past what the cap was judged against."""
    await escalated(client, {**ESCALATE, "x-pronis-escalate": "selfhost"})

    (sent,) = upstream.cloud_bodies()
    assert sent["max_tokens"] == RESERVED_COMPLETION_TOKENS == 1024


async def test_the_reasoning_route_leaves_room_to_answer_after_it_thinks(client, upstream):
    """deepseek-v4-pro counts its thinking against max_tokens: at 1024 the research critic
    spent 1095 tokens reasoning and came back with `content` null (2026-10-23)."""
    await escalated(client)

    (sent,) = upstream.cloud_bodies()
    assert sent["max_tokens"] == 8000


async def test_the_thinking_routes_ask_for_low_effort_thinking(client, upstream):
    """At its default (high) effort deepseek-v4-pro spent all 8000 tokens thinking and answered
    null twice on the model estimate's verdict, and once on a research step (2026-11-23). V4.1
    Flash (`cheap`) also thinks at high effort by default, and now judges the model estimate."""
    await escalated(client)
    await escalated(client, {**ESCALATE, "x-pronis-escalate": "cheap", "x-pronis-session": "other"})
    await escalated(client, {**ESCALATE, "x-pronis-escalate": "code", "x-pronis-session": "third"})

    reason, cheap, code = upstream.cloud_bodies()
    assert reason["reasoning"] == {"effort": "low"} and reason["max_tokens"] == 8000
    assert cheap["reasoning"] == {"effort": "low"} and cheap["max_tokens"] == 8000
    assert "reasoning" not in code


async def test_an_escalation_has_a_read_timeout_the_owner_can_set(config, upstream):
    """The shared client waits forever on a read; a hung cloud answer held the call and its
    reservation open for good. Default 120 s, `PRONIS_CLOUD_TIMEOUT_S` sets it."""
    assert CloudConfig.from_env({}).timeout_s == 120.0
    assert CloudConfig.from_env({"PRONIS_CLOUD_TIMEOUT_S": "7"}).timeout_s == 7.0
    app = create_app(
        replace(config, cloud=replace(config.cloud, timeout_s=7.0)),
        httpx.AsyncClient(transport=upstream),
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://ctx") as client:
        await escalated(client)

    (request,) = upstream.cloud_requests
    assert request.extensions["timeout"]["read"] == 7.0
