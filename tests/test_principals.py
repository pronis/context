"""One token per caller, and one rule that reads the caller's name.

The store answers *which* principal called; the cloud escalation lane is the
gateway's alone, so a leaked non-gateway token cannot spend the owner's budget.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from hai_context.app import create_app
from hai_context.auth import GATEWAY, principal
from hai_context.config import Config, ConfigError, read_tokens, token_for
from tests.conftest import TOKEN

CHAT = "/v1/chat/completions"
PAYLOAD = {"model": "qwen3", "messages": [{"role": "user", "content": "prove this theorem"}]}
SURFACE_TOKEN = "surface-only-secret"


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
        {"HAI_TOKEN_DIR": str(tmp_path / "tokens"), "HAI_CONTEXT_DB": str(tmp_path / "db")}
    )

    assert config.tokens == {"gateway": "g", "senses": "n"}


# ---- who is calling -------------------------------------------------------------------


def test_the_presented_token_names_its_principal():
    tokens = {"gateway": "g", "surface": "s"}

    assert principal({"authorization": "Bearer s"}, tokens) == "surface"
    assert principal({"x-hai-token": "g"}, tokens) == "gateway"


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


def escalation(token: str) -> dict:
    return {
        "authorization": f"Bearer {token}",
        "x-hai-session": "s1",
        "x-hai-escalate": "reason",
    }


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
