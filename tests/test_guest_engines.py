"""The phone app's per-login engines: started on first use, reused, proxied and stopped."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shlex
import sys
from dataclasses import replace
from pathlib import Path

import httpx
import pytest
from starlette.responses import JSONResponse

from context import guest_confine, guest_engines
from context.guest_engines import APP_ORIGINS, guest_may, login_dir
from context.guests import create_guest_app
from tests.test_guest_door import LOGIN, ModelServer, talk  # noqa: F401  (fixtures below)

FAKE = Path(__file__).parent / "support" / "fake_engine.py"
FRIEND = "friend@github"
OTHER = "other@github"
APP = APP_ORIGINS[0]
SHARING = {
    "on": True,
    "models": ["model-a"],
    "guests": {FRIEND: {"daily_tokens": 100}, OTHER: {"daily_tokens": 100}},
}


class StubOwner:
    """The owner's door in its smallest form: one login is the owner, and it answers `owned`."""

    def __init__(self) -> None:
        self.login = "boss@github"

    async def is_owner(self, login: str) -> bool:
        return login == self.login

    async def page(self, origin: str) -> bool:
        return False

    async def name(self) -> str:
        return "Boss"

    async def handle(self, request, login):
        return JSONResponse({"owned": login})


@pytest.fixture
def sharing(sharing_file):
    def write(**changes) -> None:
        sharing_file.write_text(json.dumps({**SHARING, **changes}))

    write()
    return write


@pytest.fixture
def engine_config(config, tmp_path):
    return replace(
        config,
        guest_engine_command=f"{shlex.quote(sys.executable)} {shlex.quote(str(FAKE))}",
        guest_engine_root=str(tmp_path / "engines"),
        guest_engine_start_s=20.0,
        guest_engine_idle_s=3600.0,
        guest_engines_max=4,
    )


@pytest.fixture
async def make_door(engine_config):
    """A guest door over the fake model server and the fake engine; every engine is stopped."""
    built = []

    def build(**changes):
        cfg = replace(engine_config, **changes)
        model = ModelServer()
        from context.app import create_app

        owner_app = create_app(cfg, httpx.AsyncClient(transport=model))
        app = create_guest_app(cfg, owner_app.state.gate, owner_app.state.client,
                               owner=StubOwner())  # fmt: skip
        built.append(app)
        return app

    yield build
    for app in built:
        await app.state.engines.close()


async def agent(app, method="GET", path="/agent/echo", login=FRIEND, **kw):
    headers = {**({"tailscale-user-login": login} if login else {}), **kw.pop("headers", {})}
    async with talk(app) as client:
        return await client.request(method, path, headers=headers, **kw)


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


async def gone(pid: int, within: float = 15.0) -> bool:
    for _ in range(int(within / 0.1)):
        if not alive(pid):
            return True
        await asyncio.sleep(0.1)
    return False


async def test_refusals_and_the_owner(make_door, sharing):
    app = make_door()
    anonymous = await agent(app, login=None)
    stranger = await agent(app, login="stranger@github")
    sharing(on=False)
    off = await agent(app)
    owner = await agent(app, login="boss@github")  # sharing off: the owner still gets one

    assert [r.status_code for r in (anonymous, stranger, off, owner)] == [401, 403, 503, 200]
    assert anonymous.json()["error"]["type"] == "unauthenticated"
    assert stranger.json()["error"]["type"] == "not_a_guest"
    assert off.json()["error"]["type"] == "sharing_off"
    assert set(app.state.engines._engines) == {"boss@github"}


async def test_preflight_answers_the_app_origins_only_and_needs_no_identity(make_door, sharing):
    app = make_door()
    answers = {
        origin: await agent(app, "OPTIONS", login=None, headers={"origin": origin})
        for origin in (*APP_ORIGINS, "https://evil.example")
    }

    for origin in APP_ORIGINS:
        r = answers[origin]
        assert r.status_code == 204
        assert r.headers["access-control-allow-origin"] == origin
        assert r.headers["vary"] == "Origin"
        assert r.headers["access-control-allow-headers"] == (
            "content-type, authorization, accept, x-openjarvis-timezone")
        assert r.headers["access-control-allow-methods"] == "GET, POST, PUT, PATCH, DELETE, OPTIONS"
        assert r.headers["access-control-max-age"] == "600"
    assert "access-control-allow-origin" not in answers["https://evil.example"].headers
    assert app.state.engines._engines == {}


async def test_first_request_spawns_the_second_reuses_and_the_phone_credentials_stay_out(
    make_door, sharing
):
    app = make_door()
    first = await agent(
        app, "POST", "/agent/echo?x=1", content=b'{"a":1}', login="boss@github",
        headers={"content-type": "application/json", "authorization": "Basic phone-credential",
                 "cookie": "c=1", "origin": APP, "x-extra": "no"},
    )  # fmt: skip
    second = await agent(app, login="boss@github")

    seen = first.json()
    assert first.status_code == 200
    assert (seen["method"], seen["path"], seen["body"]) == ("POST", "/echo?x=1", '{"a":1}')
    assert seen["headers"]["authorization"].startswith("Bearer ")
    assert "phone-credential" not in json.dumps(seen["headers"])
    assert seen["headers"].get("content-type") == "application/json"
    for dropped in ("cookie", "tailscale-user-login", "x-extra", "origin"):
        assert dropped not in seen["headers"]
    assert seen["headers"]["host"].startswith("127.0.0.1:")  # the engine's own, not the door's
    assert first.headers["access-control-allow-origin"] == APP  # the engine's `*` is replaced
    assert first.headers["vary"] == "Origin"
    assert "access-control-allow-origin" not in second.headers
    assert second.json()["pid"] == seen["pid"]


async def test_the_engine_streams_an_event_stream_through(make_door, sharing):
    app = make_door()
    r = await agent(app, path="/agent/sse")

    assert r.headers["content-type"] == "text/event-stream"
    assert r.text == "data: 0\n\ndata: 1\n\ndata: 2\n\n"


async def test_the_engine_gets_its_own_home_and_a_config_pointing_at_the_door(
    make_door, sharing, engine_config, monkeypatch
):
    monkeypatch.setenv("XDG_DATA_HOME", "/nowhere/xdg")
    monkeypatch.setenv("XDG_CONFIG_HOME", "/nowhere/xdg")
    app = make_door()
    seen = (await agent(app)).json()
    engine = app.state.engines._engines[FRIEND]
    home = Path(engine_config.guest_engine_root) / login_dir(FRIEND)
    text = (home / ".openjarvis" / "config.toml").read_text()

    # The unconfined stub maps the neutral path back to the door's folder, as the mount does.
    assert seen["env"]["OPENJARVIS_HOME"] == str(home / ".openjarvis")
    assert seen["env"]["HOME"] == str(home)
    assert not [k for k in seen["env"] if k.startswith("XDG_")]
    assert seen["argv"][:5] == ["serve", "--host", "0.0.0.0", "--port", str(engine.port)]
    assert seen["argv"][5:] == ["--engine", "lmstudio", "--agent", "orchestrator"]
    door = f"http://127.0.0.1:{engine_config.confined_port}/as/{engine.key}"
    assert f'host = "{door}"' in text
    assert f'searxng_url = "{door}/v1"' in text
    assert f'api_base = "{door}/v1"' in text
    assert f"{door}/mcp" in text.replace("\\", "")
    assert f'api_key = "{engine.api_key}"' in text
    # image_generate reaches the door through `[speech] api_base` (asserted above)
    assert "image_generate" in text and "image_generate" in guest_engines.TOOLS
    # video_generate goes the same way; the Video chip sends a turn only this tool can act on.
    assert "video_generate" in text and "video_generate" in guest_engines.TOOLS
    assert "gmail" not in text
    assert (home / "engine.log").is_file()
    assert (home / ".openjarvis" / "config.toml").stat().st_mode & 0o077 == 0


def test_login_dir_is_safe_and_distinct():
    names = [login_dir(x) for x in ("../..", "a b@x", "a_b@x", "A@X", "a@x", "")]

    assert len(set(names)) == 5  # `A@X` and `a@x` are one login
    for name in names:
        assert "/" not in name and ".." not in name and not name.startswith(".")
    assert login_dir("A@X") == login_dir("a@x")


async def test_a_wrong_key_is_404_and_the_right_key_is_its_login_whatever_the_header_says(
    make_door, sharing
):
    app = make_door()
    await agent(app)  # starts the friend's engine
    key = app.state.engines._engines[FRIEND].key
    async with talk(app) as client:
        wrong = await client.get("/as/not-a-key/v1/models", headers=LOGIN)
        nested = await client.get(f"/as/{key}/as/{key}/v1/models")
        agent_loop = await client.get(f"/as/{key}/agent/echo")
        keyed = await client.get(f"/as/{key}/v1/models",
                                 headers={"tailscale-user-login": "stranger@github"})  # fmt: skip
        sharing(guests={OTHER: {"daily_tokens": 100}})
        dropped = await client.get(f"/as/{key}/v1/models")

    assert wrong.status_code == 404 and wrong.json()["error"]["type"] == "not_found"
    assert nested.status_code == 404 and agent_loop.status_code == 404
    # `stranger` is not a guest: that this answers 200 proves the key's login was used.
    assert keyed.status_code == 200 and keyed.json()["object"] == "list"
    # The login is judged live: off the guest list, the key opens nothing.
    assert dropped.status_code == 403


def test_a_login_in_a_log_is_a_short_stable_hash():
    tag = guest_engines.login_tag("Friend@Github")

    assert tag == guest_engines.login_tag("friend@github")  # the same person, however typed
    assert re.fullmatch(r"[0-9a-f]{10}", tag)
    assert tag != guest_engines.login_tag(OTHER)
    assert "friend" not in tag


async def test_a_friends_email_is_in_no_engine_log_line(make_door, sharing, monkeypatch, caplog):
    caplog.set_level("DEBUG")
    app = make_door(
        guest_engine_command=f"{shlex.quote(sys.executable)} -c 'import sys; sys.exit(3)'"
    )
    failed = await agent(app)  # the engine exits: the failure is logged with its log tail
    monkeypatch.setattr("context.guest_confine.limits_problem", lambda: "no pids")
    sharing(guests={OTHER: {"daily_tokens": 100}})
    refused = await agent(app, login=OTHER)

    assert (failed.status_code, refused.status_code) == (503, 503)
    lines = [r.getMessage() for r in caplog.records if "guest engine for" in r.getMessage()]
    assert len(lines) >= 2, "the capture saw nothing, so its silence proves nothing"
    assert not [line for line in lines if FRIEND in line or OTHER in line], lines
    assert any(guest_engines.login_tag(FRIEND) in line for line in lines)
    assert any(guest_engines.login_tag(OTHER) in line for line in lines)


async def test_a_failed_start_is_503_engine_failed(make_door, sharing, tmp_path):
    app = make_door(
        guest_engine_command=f"{shlex.quote(sys.executable)} -c 'import sys; sys.exit(3)'"
    )
    r = await agent(app)

    assert r.status_code == 503 and r.json()["error"]["type"] == "engine_failed"
    assert app.state.engines._engines == {} and app.state.engines._by_key == {}


async def test_a_start_that_takes_too_long_is_killed(make_door, sharing):
    app = make_door(
        guest_engine_command=f"{shlex.quote(sys.executable)} -c 'import time; time.sleep(60)'",
        guest_engine_start_s=0.5,
    )  # fmt: skip
    r = await agent(app)

    assert r.status_code == 503 and r.json()["error"]["type"] == "engine_failed"
    assert app.state.engines._engines == {}


async def test_concurrent_first_requests_share_one_start(make_door, sharing):
    app = make_door()
    a, b = await asyncio.gather(agent(app), agent(app))

    assert a.json()["pid"] == b.json()["pid"]


async def test_an_idle_engine_stops_and_a_running_request_keeps_it(make_door, sharing):
    app = make_door(guest_engine_idle_s=0.3)
    pid = (await agent(app)).json()["pid"]
    assert await gone(pid)
    assert app.state.engines._engines == {}

    # A 1.5 s answer in flight outlasts idle_s several times over.
    pid = (await agent(app)).json()["pid"]
    await gone(pid)
    slow = asyncio.ensure_future(agent(app, path="/agent/slow"))
    await asyncio.sleep(1.0)
    engine = app.state.engines._engines[FRIEND]
    assert alive(engine.proc.pid) and engine.busy == 1
    assert (await slow).text == "data: 0\n\ndata: 1\n\ndata: 2\n\n"
    assert await gone(engine.proc.pid)


async def test_the_limit_stops_the_least_recently_used_idle_engine_else_503(make_door, sharing):
    third = "third@github"
    sharing(guests={FRIEND: {"daily_tokens": 1}, OTHER: {"daily_tokens": 1},
                    third: {"daily_tokens": 1}})  # fmt: skip
    app = make_door(guest_engines_max=2)
    engines = app.state.engines
    friend = (await agent(app)).json()["pid"]
    other = (await agent(app, login=OTHER)).json()["pid"]
    await agent(app)  # the friend is the most recent again
    newest = (await agent(app, login=third)).json()["pid"]

    assert await gone(other)
    assert alive(friend) and alive(newest)
    assert set(engines._engines) == {FRIEND, third}

    # Both running with an answer in flight: nothing is idle to stop.
    held = [asyncio.ensure_future(agent(app, path="/agent/slow", login=x)) for x in (FRIEND, third)]
    await asyncio.sleep(0.5)
    refused = await agent(app, login=OTHER, headers={"origin": APP})
    await asyncio.gather(*held)

    assert refused.status_code == 503 and refused.json()["error"]["type"] == "engines_busy"
    # Readable by the app, or its WebView shows only "Failed to fetch".
    assert refused.headers["access-control-allow-origin"] == APP


async def test_friends_filling_every_slot_never_keep_the_owner_from_his_assistant(
    make_door, sharing
):
    app = make_door(guest_engines_max=2)
    engines = app.state.engines
    owner_pid = (await agent(app, login="boss@github")).json()["pid"]
    held = [asyncio.ensure_future(agent(app, path="/agent/slow", login=x)) for x in (FRIEND, OTHER)]
    await asyncio.sleep(0.5)
    # Both friends started beside the owner's idle engine, and neither stopped it.
    assert alive(owner_pid) and set(engines._engines) == {"boss@github", FRIEND, OTHER}
    # His engine stopped (idle timeout, a crash): it starts again while both friends hold theirs.
    mine = engines._engines["boss@github"]
    engines._forget(mine)
    await engines._stop(mine)
    owner = await agent(app, login="boss@github")
    await asyncio.gather(*held)

    assert owner.status_code == 200, owner.text
    # Only the friends' engines went through the limits; his own never does.
    assert len(guest_confine.Confined.limited.friends) == 2


async def test_a_friend_is_refused_while_limits_cannot_be_set_and_the_owner_is_not(
    make_door, sharing, monkeypatch
):
    monkeypatch.setattr("context.guest_confine.limits_problem", lambda: "cpu is not delegated")
    app = make_door()
    friend = await agent(app)
    owner = await agent(app, login="boss@github")

    assert friend.status_code == 503 and friend.json()["error"]["type"] == "unsafe_box"
    assert "cpu is not delegated" in friend.json()["error"]["message"]
    assert owner.status_code == 200, owner.text
    assert FRIEND not in app.state.engines._engines


async def test_a_limited_that_refuses_after_the_check_is_still_a_503(
    make_door, sharing, monkeypatch
):
    async def refuse(self):
        raise guest_confine.Refused("the user manager did not answer")

    monkeypatch.setattr("context.guest_confine.Confined.limited", refuse)
    app = make_door()
    friend = await agent(app)

    assert friend.status_code == 503 and friend.json()["error"]["type"] == "unsafe_box"
    assert FRIEND not in app.state.engines._engines


async def test_an_upload_past_the_cap_is_refused_whether_or_not_it_says_its_length(
    make_door, sharing, monkeypatch
):
    monkeypatch.setattr("context.guest_engines.AGENT_BODY_BYTES", 1000)
    app = make_door()

    async def chunks(n: int):
        for _ in range(n):
            yield b"x" * 100

    said = await agent(app, "POST", "/agent/v1/chat/completions", content=b"x" * 1001)
    unsaid = await agent(app, "POST", "/agent/v1/chat/completions", content=chunks(11))
    fits = await agent(app, "POST", "/agent/v1/chat/completions", content=chunks(10))

    assert [said.status_code, unsaid.status_code, fits.status_code] == [413, 413, 200]
    assert said.json()["error"]["type"] == unsaid.json()["error"]["type"] == "too_large"


async def test_a_guest_writes_only_chat_and_a_web_page_never_calls(make_door, sharing):
    app = make_door()
    chat = await agent(app, "POST", "/agent/v1/chat/completions", content=b"{}",
                       headers={"content-type": "application/json", "origin": APP})  # fmt: skip
    read = await agent(app, "GET", "/agent/v1/managed-agents")
    denied = {
        path: await agent(app, "POST", path, content=b"{}")
        for path in ("/agent/v1/managed-agents", "/agent/v1/managed-agents/a/run",
                     "/agent/v1/mcp/servers", "/agent/v1/tools/x/credentials",
                     "/agent/v1/models/pull", "/agent/v1/chat/completions/x")
    }  # fmt: skip
    owner = await agent(app, "POST", "/agent/v1/managed-agents", content=b"{}",
                        login="boss@github")  # fmt: skip
    page = await agent(app, "GET", "/agent/echo", headers={"origin": "https://evil.example"})
    owner_page = await agent(app, "GET", "/agent/echo", login="boss@github",
                             headers={"origin": "https://evil.example"})  # fmt: skip

    assert denied  # the population is not empty
    assert (chat.status_code, read.status_code, owner.status_code) == (200, 200, 200)
    assert {p: r.status_code for p, r in denied.items()} == dict.fromkeys(denied, 403)
    assert {r.json()["error"]["type"] for r in denied.values()} == {"owner_only"}
    assert (page.status_code, owner_page.status_code) == (403, 403)
    assert page.json()["error"]["type"] == "bad_origin"


def test_a_guest_reads_a_picture_its_own_engine_saved_and_writes_nothing_beside_it():
    name = "0123456789abcdef0123456789abcdef.png"
    assert guest_may("GET", f"/v1/images/{name}")
    # generating happens inside the chat; the route itself takes no write
    assert not guest_may("POST", f"/v1/images/{name}")
    assert not guest_may("POST", "/v1/images/generations")


async def test_the_owners_phone_engine_gets_his_research_whatever_he_lends_guests(
    make_door, sharing
):
    # His phone's engine calls back as him; `OwnerDoor` alone answered /mcp with a 404, and Deep
    # Research said "the tool 'research' is not available right now" (2026-11-11).
    sharing(research=False)
    app = make_door()
    await agent(app, login="boss@github")  # starts the owner's engine
    key = app.state.engines._engines["boss@github"].key
    listing = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
    async with talk(app) as client:
        tools = await client.post(f"/as/{key}/mcp", json=listing)
        chat = await client.get(f"/as/{key}/v1/models")

    assert tools.status_code == 200
    assert "research" in [t["name"] for t in tools.json()["result"]["tools"]]
    assert chat.json() == {"owned": "boss@github"}  # the rest still goes to OwnerDoor


def test_a_mail_address_does_not_make_a_friends_web_search_ask():
    """A friend's mail is full of addresses: the built-in patterns tainted every search after
    reading it as PII, and each search waited ten minutes on an approval and expired (owner's
    report, 2026-12-22). The injection guard stays: tracking and the ask for a risky target."""
    import tomllib

    security = tomllib.loads(guest_engines.toml_config(base="http://x", api_key="k"))["security"]
    assert security["taint_generic_patterns"] is False
    assert security["taint_tracking"] is True and security["sink_policy_asks"] is True
