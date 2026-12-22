"""The listener a confined guest program reaches: only `/as/<key>`, never a login it names."""

from __future__ import annotations

import httpx
import pytest

from context import guest_confine, guest_research
from context.config import DEFAULT_CONFINED_PORT, DEFAULT_GUEST_PORT
from context.guests import LOGIN_HEADER, confined_door
from tests.test_guest_engines import (  # noqa: F401
    FRIEND,
    StubOwner,
    engine_config,
    make_door,
    sharing,
)

KEY = "engine-key"


async def call(app, path, port=DEFAULT_CONFINED_PORT, **headers):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url=f"http://door:{port}") as client:  # fmt: skip
        return await client.get(path, headers=headers)


@pytest.fixture
def confined(make_door, sharing):  # noqa: F811
    inner = make_door()
    inner.state.engines._by_key[KEY] = FRIEND
    return confined_door(inner, DEFAULT_CONFINED_PORT)


async def test_the_owners_login_without_a_key_is_refused(confined):
    owner = StubOwner().login
    for path in ("/v1/models", "/agent/echo", "/reviews/owner", "/"):
        answer = await call(confined, path, **{LOGIN_HEADER: owner})
        assert answer.status_code == 404, path


async def test_a_key_speaks_for_its_login_whatever_header_it_carries(confined):
    answer = await call(confined, f"/as/{KEY}/v1/models", **{LOGIN_HEADER: StubOwner().login})

    assert answer.status_code == 200
    assert "owned" not in answer.text


async def test_an_unknown_key_is_refused(confined):
    answer = await call(confined, "/as/guess/v1/models", **{LOGIN_HEADER: FRIEND})

    assert answer.status_code == 404


async def test_the_guest_port_still_takes_the_header(confined):
    answer = await call(confined, "/v1/models", port=DEFAULT_GUEST_PORT, **{LOGIN_HEADER: FRIEND})

    assert answer.status_code == 200


async def test_an_engine_bridges_the_confined_port_and_not_the_guest_door(
    make_door, sharing, monkeypatch  # noqa: F811
):
    seen = {}

    def confine(cmd, *, env, ports, writable, mount_at, **_):
        seen["ports"] = list(ports)
        env = {k: v.replace(mount_at, str(writable)) for k, v in env.items()}  # as the mount does
        return guest_confine.Confined(list(cmd), env)

    monkeypatch.setattr("context.guest_confine.confine", confine)
    app = make_door()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url="http://door") as client:  # fmt: skip
        await client.get("/agent/echo", headers={LOGIN_HEADER: FRIEND})

    assert seen["ports"] == [DEFAULT_CONFINED_PORT]
    engine = app.state.engines._engines[FRIEND]
    config_toml = (engine.home / ".openjarvis" / "config.toml").read_text()
    assert f":{DEFAULT_CONFINED_PORT}/as/{engine.key}" in config_toml


async def test_research_bridges_the_confined_port_and_speaks_as_a_run_key(monkeypatch):
    seen = {}

    async def spawn(cmd, *, env, ports, **_):
        seen["ports"], seen["env"] = list(ports), env
        seen["login"] = researcher.login_for(env["PRONIS_RESEARCH_PROXY"].rsplit("/", 1)[1])
        raise guest_confine.Refused("stop here")

    monkeypatch.setattr("context.guest_confine.spawn", spawn)
    researcher = guest_research.Researcher(f"http://127.0.0.1:{DEFAULT_CONFINED_PORT}",
                                           LOGIN_HEADER, ["/bin/true"])  # fmt: skip
    await researcher.run({"question": "bees"}, FRIEND)

    assert seen["ports"] == [DEFAULT_CONFINED_PORT]
    assert seen["env"]["PRONIS_RESEARCH_PROXY"].startswith(
        f"http://127.0.0.1:{DEFAULT_CONFINED_PORT}/as/")  # fmt: skip
    assert seen["login"] == FRIEND
    assert researcher.login_for(seen["env"]["PRONIS_RESEARCH_PROXY"].rsplit("/", 1)[1]) is None


def test_a_taken_port_costs_that_listener_and_not_context(caplog):
    import logging
    import socket

    from context.__main__ import listen

    with socket.create_server(("127.0.0.1", 0)) as held:
        port = held.getsockname()[1]
        with caplog.at_level(logging.WARNING, logger="context"):
            assert listen(port, "the web door") is None
    free = listen(0, "the web door")

    assert free is not None
    free.close()
    [warning] = [r for r in caplog.records if r.levelno == logging.WARNING]
    text = warning.getMessage()
    assert "the web door is not served" in text and str(port) in text


@pytest.mark.confined
def test_a_taken_confined_port_refuses_guest_programs_instead_of_bridging_it(monkeypatch):
    # Another program on that port would receive each engine's /as/<key> and its api key.
    import socket

    from context.__main__ import confined_listener

    monkeypatch.setattr(guest_confine, "door_missing", None)
    with socket.create_server(("127.0.0.1", 0)) as held:
        port = held.getsockname()[1]
        assert confined_listener(port) is None
        reason = guest_confine.problem()
    assert reason and str(port) in reason and "another program" in reason


@pytest.mark.confined
@pytest.mark.parametrize("port", [0, -1, 70000])
def test_a_confined_port_that_is_no_port_refuses_guest_programs(monkeypatch, port):
    # 0 would bind any free port while every engine's config still names :0.
    from context.__main__ import confined_listener

    monkeypatch.setattr(guest_confine, "door_missing", None)
    assert confined_listener(port) is None
    assert str(port) in guest_confine.door_missing
    assert "PRONIS_CONFINED_PORT" in guest_confine.problem()
