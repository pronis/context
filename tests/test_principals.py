"""One token per caller, and one rule that reads the caller's name.

The store answers *which* principal called; the cloud escalation lane is the
gateway's for any purpose, and another principal's only for the purposes
`cloud.PRINCIPAL_PURPOSES` names, so a leaked token spends on nothing wider than its job.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from context.app import create_app
from context.auth import GATEWAY, principal
from context.config import Config, ConfigError, read_tokens, token_for
from tests.conftest import TOKEN

CHAT = "/v1/chat/completions"
PAYLOAD = {"model": "qwen3", "messages": [{"role": "user", "content": "prove this theorem"}]}
SURFACE_TOKEN = "surface-only-secret"
SCHEDULER_TOKEN = "scheduler-only-secret"


def store(tmp_path: Path, **principals: str) -> Path:
    token_dir = tmp_path / "tokens"
    token_dir.mkdir()
    for name, secret in principals.items():
        (token_dir / name).write_text(secret, encoding="utf-8")
    return token_dir


# ---- the store ------------------------------------------------------------------------


def test_one_file_per_principal_becomes_one_entry_per_principal(tmp_path):
    token_dir = store(tmp_path, gateway="g\n", surface="s", doctor="d")

    assert read_tokens(token_dir, tmp_path / "absent") == {
        "gateway": "g", "surface": "s", "doctor": "d"
    }


def test_an_already_installed_box_keeps_working_off_the_shared_file(tmp_path):
    """No tokens/ directory yet: the one pre-migration secret is the gateway's, which is
    the authority every holder of that file already has. Nothing 401s on restart."""
    legacy = tmp_path / "token"
    legacy.write_text("shared\n", encoding="utf-8")

    tokens = read_tokens(tmp_path / "tokens", legacy)

    assert tokens == {GATEWAY: "shared"}
    # And every client presents it, whatever principal it calls itself.
    assert token_for(tokens, "surface") == "shared"
    assert token_for(tokens, "scheduler") == "shared"


def test_after_migration_an_unminted_principal_is_an_error_not_the_gateways_token(tmp_path):
    tokens = read_tokens(store(tmp_path, gateway="g", surface="s"), tmp_path / "absent")

    assert token_for(tokens, "surface") == "s"
    with pytest.raises(ConfigError):
        token_for(tokens, "scheduler")


def test_no_store_at_all_is_still_fatal(tmp_path):
    with pytest.raises(ConfigError):
        read_tokens(tmp_path / "tokens", tmp_path / "token")


def test_from_env_reads_the_directory(tmp_path):
    store(tmp_path, gateway="g", senses="n")

    config = Config.from_env(
        {"PRONIS_TOKEN_DIR": str(tmp_path / "tokens"), "PRONIS_CONTEXT_DB": str(tmp_path / "db")}
    )

    assert config.tokens == {"gateway": "g", "senses": "n"}


# ---- who is calling -------------------------------------------------------------------


def test_the_presented_token_names_its_principal():
    tokens = {"gateway": "g", "surface": "s"}

    assert principal({"authorization": "Bearer s"}, tokens) == "surface"
    assert principal({"x-pronis-token": "g"}, tokens) == "gateway"


def test_an_unknown_token_names_nobody():
    assert principal({"authorization": "Bearer nope"}, {"gateway": "g"}) is None
    assert principal({}, {"gateway": "g"}) is None


# ---- the rule that reads the name -----------------------------------------------------


@pytest.fixture
def two_principals(config: Config, upstream):
    """The gateway and one other caller, each with its own secret."""
    both = replace(config, tokens={GATEWAY: TOKEN, "surface": SURFACE_TOKEN})
    return create_app(both, httpx.AsyncClient(transport=upstream))


@pytest.fixture
async def peers(two_principals):
    transport = httpx.ASGITransport(app=two_principals)
    async with httpx.AsyncClient(transport=transport, base_url="http://ctx") as c:
        yield c


def escalation(token: str, purpose: str = "reason") -> dict:
    return {
        "authorization": f"Bearer {token}",
        "x-pronis-session": "s1",
        "x-pronis-escalate": purpose,
    }


@pytest.fixture
def with_scheduler(config: Config, upstream):
    tokens = {GATEWAY: TOKEN, "scheduler": SCHEDULER_TOKEN}
    return create_app(replace(config, tokens=tokens), httpx.AsyncClient(transport=upstream))


@pytest.fixture
async def scheduler(with_scheduler):
    transport = httpx.ASGITransport(app=with_scheduler)
    async with httpx.AsyncClient(transport=transport, base_url="http://ctx") as c:
        yield c


async def test_escalation_refuses_a_non_gateway_principal(peers, two_principals, upstream):
    response = await peers.post(CHAT, json=PAYLOAD, headers=escalation(SURFACE_TOKEN))

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "principal_forbidden"
    assert "surface" in response.json()["error"]["message"]
    # Refused at the door: nothing left the box and no ledger row was opened.
    assert two_principals.state.ledger.entries() == []
    assert upstream.requests == []


async def test_escalation_admits_the_gateway(peers, two_principals):
    response = await peers.post(CHAT, json=PAYLOAD, headers=escalation(TOKEN))

    assert response.status_code == 200
    (row,) = two_principals.state.ledger.entries()
    assert row["purpose"] == "reason"


async def test_the_scheduler_escalates_for_the_wrap_and_gets_its_pinned_model(
    scheduler, with_scheduler, upstream
):
    response = await scheduler.post(
        CHAT, json=PAYLOAD, headers=escalation(SCHEDULER_TOKEN, "wrap")
    )

    assert response.status_code == 200
    (row,) = with_scheduler.state.ledger.entries()
    assert row["purpose"] == "wrap"
    assert [body["model"] for body in upstream.cloud_bodies()] == ["google/gemma-4-31b-it"]


async def test_the_scheduler_drafts_meeting_notes_with_room_for_the_whole_note(
    scheduler, with_scheduler, upstream
):
    response = await scheduler.post(
        CHAT, json=PAYLOAD, headers=escalation(SCHEDULER_TOKEN, "meeting")
    )

    assert response.status_code == 200
    (row,) = with_scheduler.state.ledger.entries()
    assert row["purpose"] == "meeting"
    (body,) = upstream.cloud_bodies()
    assert (body["model"], body["max_tokens"]) == ("google/gemma-4-31b-it", 6000)


async def test_the_scheduler_may_not_escalate_for_any_other_purpose(
    scheduler, with_scheduler, upstream
):
    response = await scheduler.post(CHAT, json=PAYLOAD, headers=escalation(SCHEDULER_TOKEN))

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "principal_forbidden"
    assert with_scheduler.state.ledger.entries() == []
    assert upstream.cloud_requests == []


async def test_the_plain_proxy_path_stays_open_to_every_known_principal(peers, upstream):
    response = await peers.post(
        CHAT, json=PAYLOAD, headers={"authorization": f"Bearer {SURFACE_TOKEN}"}
    )

    assert response.status_code == 200
    assert upstream.requests, "the non-gateway principal's request was forwarded"


async def test_an_unknown_token_is_still_a_401_not_a_403(peers):
    response = await peers.post(CHAT, json=PAYLOAD, headers=escalation("not-a-token"))

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "invalid_api_key"


async def test_the_omp_agents_spend_on_the_code_lane_and_nothing_wider(config, upstream):
    """The agents' own token (`omp`): what a cloud coding tier calls through, and no
    escalation for any other purpose — it is a secret the agent can read."""
    from context.cloud import PASSTHROUGH_MODELS

    app = create_app(replace(config, tokens={GATEWAY: TOKEN, "omp": "omp-only-secret"}),
                     httpx.AsyncClient(transport=upstream))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url="http://ctx") as omp:
        coded = await omp.post(CHAT, json={**PAYLOAD, "model": PASSTHROUGH_MODELS[0]},
                               headers={"authorization": "Bearer omp-only-secret"})
        escalated = await omp.post(CHAT, json=PAYLOAD, headers=escalation("omp-only-secret"))

    assert coded.status_code == 200
    assert escalated.status_code == 403
    assert [row["purpose"] for row in app.state.ledger.entries()] == ["code"]


async def test_the_bench_token_measures_cloud_models_on_the_pass_through_lane(config, upstream):
    """`evals` (the routing battery, pronis D.200) reaches a pass-through model under the same
    caps and ledger, and still may not escalate: its spend is a measured arm, nothing wider."""
    from context.cloud import PASSTHROUGH_MODELS

    app = create_app(replace(config, tokens={GATEWAY: TOKEN, "evals": "evals-only-secret"}),
                     httpx.AsyncClient(transport=upstream))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url="http://ctx") as bench:
        measured = await bench.post(CHAT, json={**PAYLOAD, "model": PASSTHROUGH_MODELS[0]},
                                    headers={"authorization": "Bearer evals-only-secret"})
        escalated = await bench.post(CHAT, json=PAYLOAD, headers=escalation("evals-only-secret"))

    assert measured.status_code == 200
    assert escalated.status_code == 403
    assert [row["purpose"] for row in app.state.ledger.entries()] == ["code"]


async def test_the_bench_token_cannot_escalate_even_for_the_pass_through_purpose(config, upstream):
    """`evals` is for measured pass-through calls only: `code` is the lane's purpose, and the
    escalation lane (the gateway's) refuses it for this token whatever purpose it names."""
    app = create_app(replace(config, tokens={GATEWAY: TOKEN, "evals": "evals-only-secret"}),
                     httpx.AsyncClient(transport=upstream))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url="http://ctx") as bench:
        for purpose in ("code", "wrap", "cheap"):
            sent = await bench.post(CHAT, json=PAYLOAD,
                                    headers=escalation("evals-only-secret", purpose))
            assert sent.status_code == 403
    assert not app.state.ledger.entries()

async def test_the_redteam_scan_token_measures_cloud_models_on_the_pass_through_lane(config, upstream):
    """`redteam` (a scan's own token) reaches a pass-through model under the same caps and ledger,
    so a cloud scan is metered under its own name instead of borrowing `evals`, and still may not
    escalate: its spend is one measured arm, nothing wider."""
    from context.cloud import PASSTHROUGH_MODELS

    app = create_app(replace(config, tokens={GATEWAY: TOKEN, "redteam": "redteam-only-secret"}),
                     httpx.AsyncClient(transport=upstream))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url="http://ctx") as scan:
        measured = await scan.post(CHAT, json={**PAYLOAD, "model": PASSTHROUGH_MODELS[0]},
                                   headers={"authorization": "Bearer redteam-only-secret"})
        escalated = await scan.post(CHAT, json=PAYLOAD, headers=escalation("redteam-only-secret"))

    assert measured.status_code == 200
    assert escalated.status_code == 403
    assert [row["purpose"] for row in app.state.ledger.entries()] == ["code"]


async def test_the_redteam_scan_token_cannot_escalate_even_for_the_pass_through_purpose(config, upstream):
    """`redteam` is pass-through only, like `evals`: the escalation lane (the gateway's) refuses it
    whatever purpose it names, so a leaked scan token spends on nothing wider than a metered arm."""
    app = create_app(replace(config, tokens={GATEWAY: TOKEN, "redteam": "redteam-only-secret"}),
                     httpx.AsyncClient(transport=upstream))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url="http://ctx") as scan:
        for purpose in ("code", "wrap", "cheap"):
            sent = await scan.post(CHAT, json=PAYLOAD,
                                   headers=escalation("redteam-only-secret", purpose))
            assert sent.status_code == 403
    assert not app.state.ledger.entries()
