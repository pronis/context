"""Every owner-only door route refuses a stranger and a guest, and `GET /owner` tells the app
which of them it is talking as. The owner's login is the harness's forged one, never a real one.

The app shows Talk and owner approvals only on a positive `/owner`; the door stays the authority,
so each route here is probed with no login header, a listed guest, an unlisted stranger and the
owner, and the first three must never get what the fourth does.
"""

from __future__ import annotations

import json
from dataclasses import replace

import httpx
import pytest
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from context.guests import LOGIN_HEADER, Gate, create_guest_app, web_door
from context.name import NAME
from context.own import OwnerDoor
from tests.test_guest_engines import (  # noqa: F401
    APP,
    FRIEND,
    StubOwner,
    engine_config,
    make_door,
    sharing,
)

BOSS = StubOwner().login
STRANGER = "stranger@github"
WEB_PORT = 18717
SITE = "https://pronis.example"
SECRET = "door-secret-for-tests"
# who -> the headers a request from them carries
CALLERS = {"no-login": {}, "guest": {LOGIN_HEADER: FRIEND}, "stranger": {LOGIN_HEADER: STRANGER}}


def client(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://door")


async def test_the_owner_is_told_so_and_everyone_else_is_told_not(make_door, sharing):  # noqa: F811
    async with client(make_door()) as http:
        answers = {
            who: await http.get("/owner", headers={**headers, "origin": APP})
            for who, headers in {**CALLERS, "owner": {LOGIN_HEADER: BOSS}}.items()
        }
    assert {who: (r.status_code, r.json()) for who, r in answers.items()} == {
        "no-login": (200, {"owner": False}),
        "guest": (200, {"owner": False}),
        "stranger": (200, {"owner": False}),
        "owner": (200, {"owner": True}),
    }
    assert all(r.headers["cache-control"] == "no-store" for r in answers.values())
    assert answers["owner"].headers["access-control-allow-origin"] == APP


async def test_the_owner_is_told_so_while_sharing_is_off(make_door, sharing):  # noqa: F811
    sharing(on=False)
    async with client(make_door()) as http:
        owner = await http.get("/owner", headers={LOGIN_HEADER: BOSS})
    assert owner.json() == {"owner": True}


async def test_a_website_and_a_wrong_method_get_no_answer(make_door, sharing):  # noqa: F811
    async with client(make_door()) as http:
        site = await http.get("/owner", headers={LOGIN_HEADER: BOSS, "origin": "https://evil.example"})
        post = await http.post("/owner", headers={LOGIN_HEADER: BOSS})
    assert site.status_code == 403 and "owner" not in site.text.replace("owner_", "")
    assert post.status_code == 404


async def test_the_web_door_never_answers_owner(make_door, sharing):  # noqa: F811
    app = web_door(make_door(), WEB_PORT, SITE, StubOwner(), SECRET)
    headers = {"x-door-secret": SECRET, "origin": SITE, "sec-fetch-site": "same-origin"}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url=f"http://door:{WEB_PORT}") as http:  # fmt: skip
        guest = await http.get("/owner", headers={**headers, "x-forwarded-email": FRIEND})
        boss = await http.get("/owner", headers={**headers, "x-forwarded-email": BOSS})
    assert (guest.status_code, boss.status_code) == (404, 404)


def refused_talk(app, headers):
    with pytest.raises(WebSocketDisconnect) as refused, \
            TestClient(app).websocket_connect("/talk", headers=headers):  # fmt: skip
        pass
    return refused.value.code


@pytest.mark.parametrize("who", CALLERS)
async def test_talk_refuses_a_caller_who_is_not_the_owner(make_door, sharing, who):  # noqa: F811
    assert refused_talk(make_door(), {**CALLERS[who], "origin": APP}) == 1008


async def test_talk_accepts_the_owner(make_door, sharing):  # noqa: F811
    # The positive control of the refusals above: the owner's socket is accepted (the relay then
    # ends on its own, there being no surface here), so a refusal is not just a broken route.
    with TestClient(make_door()).websocket_connect(
            "/talk", headers={LOGIN_HEADER: BOSS, "origin": APP}) as socket:  # fmt: skip
        closing = socket.receive()
    assert closing["type"] == "websocket.close" and closing["code"] != 1008


async def test_the_web_door_closes_talk(make_door, sharing):  # noqa: F811
    app = web_door(make_door(), WEB_PORT, SITE, StubOwner(), SECRET)
    with pytest.raises(WebSocketDisconnect) as refused, \
            TestClient(app, base_url=f"http://door:{WEB_PORT}").websocket_connect(
                "/talk", headers={"x-door-secret": SECRET, "x-forwarded-email": BOSS}):  # fmt: skip
        pass
    assert refused.value.code == 1008


OWNER_FILES = ("android-owner.json", f"{NAME}-owner_1.0.31.apk")


@pytest.fixture
def updates(config, sharing, tmp_path):  # noqa: F811
    folder = tmp_path / "guest-updates"
    folder.mkdir()
    (folder / "android.json").write_text(json.dumps({"version": "1.0.9", "url": "u"}))
    (folder / OWNER_FILES[0]).write_text(json.dumps({"version": "1.0.31", "url": "o"}))
    (folder / OWNER_FILES[1]).write_bytes(b"PK owner")
    model = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: pytest.fail("model hit")))
    return create_guest_app(replace(config, guest_updates=str(folder)), Gate(), model,
                            owner=StubOwner())  # fmt: skip


@pytest.mark.parametrize("who", CALLERS)
@pytest.mark.parametrize("name", OWNER_FILES)
async def test_the_owner_build_files_are_refused_to_a_non_owner(updates, who, name):
    async with client(updates) as http:
        got = await http.get(f"/updates/{name}", headers=CALLERS[who])
        mine = await http.get(f"/updates/{name}", headers={LOGIN_HEADER: BOSS})
    assert mine.status_code == 200  # population first: the file is really served to the owner
    assert got.status_code in (401, 403, 404)
    assert b"PK owner" not in got.content and b"1.0.31" not in got.content


@pytest.mark.parametrize("who", ["no-login", "stranger"])
@pytest.mark.parametrize(
    ("method", "path"),
    [("GET", "/agent/v1/approvals"), ("POST", "/agent/v1/approvals/x/approve"),
     ("POST", "/agent/v1/agents"), ("DELETE", "/agent/v1/agents/x"), ("GET", "/agent/echo")],
)
async def test_agent_is_not_reached_off_the_guest_list(
    make_door, sharing, who, method, path  # noqa: F811
):
    async with client(make_door()) as http:
        got = await http.request(method, path, headers=CALLERS[who])
    assert got.status_code in (401, 403)


@pytest.mark.parametrize(
    ("method", "path"),
    [("POST", "/agent/v1/agents"), ("DELETE", "/agent/v1/agents/x"),
     ("POST", "/agent/v1/connectors/gmail/connect"), ("PUT", "/agent/v1/memory")],
)
async def test_a_guest_may_not_change_the_assistant(make_door, sharing, method, path):  # noqa: F811
    async with client(make_door()) as http:
        got = await http.request(method, path, headers={LOGIN_HEADER: FRIEND})
    assert got.status_code == 403
    assert got.json()["error"]["code"] == "owner_only"


@pytest.mark.parametrize("who", CALLERS)
@pytest.mark.parametrize(
    ("method", "path"),
    [("POST", "/v1/load"), ("GET", "/v1/anything-else"), ("GET", "/talk")],
)
async def test_the_owner_door_routes_are_not_served_to_a_non_owner(
    make_door, sharing, who, method, path  # noqa: F811
):
    async with client(make_door()) as http:
        got = await http.request(method, path, headers=CALLERS[who])
    assert got.status_code in (401, 403, 404)


class Tailnet:
    def __init__(self, login: str) -> None:
        self.login = login

    async def own_login(self) -> str:
        return self.login


async def test_an_unknown_owner_login_makes_nobody_the_owner():
    door = OwnerDoor(None, None, None, None, Tailnet(""))
    assert [await door.is_owner(who) for who in ("", BOSS, STRANGER)] == [False] * 3
    door = OwnerDoor(None, None, None, None, Tailnet(BOSS))
    assert [await door.is_owner(who) for who in ("", BOSS, STRANGER)] == [False, True, False]


async def test_the_apps_preflight_for_owner_is_answered(make_door, sharing):  # noqa: F811
    async with client(make_door()) as http:
        got = await http.options("/owner", headers={"origin": APP})
    assert got.status_code == 204 and got.headers["access-control-allow-origin"] == APP
