"""Google from the browser (D.209 chunk 6): a friend signed in on the site connects Google to
their own assistant. The consent page is asked for with their signed-in address, Google sends
them back to the site's one callback, the door finds their assistant by the sign-in's one-time
state, and the door adds the web client's secret to the token calls, so no friend's folder or
program ever holds it. Google itself is a fake here; no real token or secret is used."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlencode, urlparse

import httpx
import pytest

from context import guests
from context.guests import web_door
from tests.test_guest_engines import (  # noqa: F401
    FRIEND,
    OTHER,
    StubOwner,
    engine_config,
    make_door,
    sharing,
)
from tests.test_web_door import SECRET, SITE, WEB_PORT, call

CLIENT_ID = "1234-test.apps.googleusercontent.com"
CALLBACK = SITE + "/agent/oauth/google/callback"
START = "/agent/v1/connectors/gcalendar/oauth/start"


@pytest.fixture
def secret_file(tmp_path) -> Path:
    path = tmp_path / "google-client-secret"
    path.write_text("GOCSPX-test-only-secret\n")
    return path


@pytest.fixture
def site(make_door, secret_file):  # noqa: F811
    """The guest door behind the web listener, with Google on unless told otherwise."""

    def build(google: bool = True, sign_ins_per_login: int = 8, **more):
        changes = {"web_port": WEB_PORT, "web_origin": SITE, **more}
        if google:
            changes |= {"web_google_client_id": CLIENT_ID,
                        "web_google_secret_file": str(secret_file)}  # fmt: skip
        inner = make_door(**changes)
        return inner, web_door(inner, WEB_PORT, SITE, StubOwner(), SECRET, google=google,
                               sign_ins_per_login=sign_ins_per_login)  # fmt: skip

    return build


async def start(app, connector: str = "gcalendar", email: str = FRIEND) -> dict[str, list[str]]:
    resp = await call(app, f"/agent/v1/connectors/{connector}/oauth/start", email=email,
                      origin=SITE, accept="application/json")  # fmt: skip
    assert resp.status_code == 200, resp.text
    return parse_qs(urlparse(resp.json()["auth_url"]).query)


async def back(app, state: str, email: str = FRIEND, **params) -> httpx.Response:
    # Google's redirect is a top-level navigation from its own site: no Origin, cross-site.
    query = urlencode({"state": state, "code": "4/test-code", **params})
    return await call(app, f"/agent/oauth/google/callback?{query}", email=email,
                      **{"sec-fetch-site": "cross-site"})  # fmt: skip


async def test_a_friend_connects_google_and_comes_back_to_their_own_assistant(site, sharing):  # noqa: F811
    _, app = site()
    auth = await start(app)

    assert auth["login_hint"] == [FRIEND]
    assert auth["redirect_uri"] == [CALLBACK]
    returned = await back(app, auth["state"][0], scope="https://www.googleapis.com/auth/calendar")

    assert returned.status_code == 200, returned.text
    reached = returned.json()
    assert urlparse(reached["path"]).path == "/v1/connectors/gcalendar/oauth/callback"
    assert parse_qs(urlparse(reached["path"]).query)["state"] == auth["state"]
    assert (await back(app, auth["state"][0])).status_code == 400  # used once


async def test_a_return_is_refused_unless_its_state_is_this_friends_and_fresh(
    site, sharing, monkeypatch  # noqa: F811
):
    _, app = site()
    assert (await back(app, "never-minted")).status_code == 400

    theirs = (await start(app))["state"][0]
    stolen = await back(app, theirs, email=OTHER)
    assert stolen.status_code == 403, stolen.text
    assert (await back(app, theirs)).status_code == 200  # another's return cancelled nothing
    assert (await back(app, theirs)).status_code == 400  # used once, gone

    monkeypatch.setattr(guests, "OAUTH_STATE_TTL_S", -1.0)
    late = (await start(app))["state"][0]
    assert (await back(app, late)).status_code == 400


async def test_only_googles_sign_in_is_served_and_only_while_google_is_on(site, sharing):  # noqa: F811
    _, on = site()
    _, off = site(google=False)
    others = [await call(on, p, origin=SITE) for p in (
        "/agent/v1/connectors/strava/oauth/start",
        "/agent/v1/connectors/gcalendar/oauth/callback?code=x&state=y",
        "/agent/v1/connectors/gmail/oauth")]  # fmt: skip
    off_start = await call(off, START, origin=SITE)
    off_back = await back(off, "x")

    assert [r.status_code for r in others] == [404, 404, 404]
    assert [off_start.status_code, off_back.status_code] == [404, 404]
    for connector in ("gcalendar", "gdrive", "gmail", "gcontacts"):
        assert (await start(on, connector))["login_hint"] == [FRIEND]


async def test_a_friends_engine_gets_the_tools_and_a_stand_in_never_the_secret(
    site, sharing, secret_file  # noqa: F811
):
    _, app = site()
    env = (await call(app, "/agent/echo", origin=SITE)).json()["env"]
    home = Path(env["OPENJARVIS_HOME"])
    enabled = tomllib.loads((home / "config.toml").read_text())["tools"]["enabled"]
    secret = secret_file.read_text().strip()

    assert env["OPENJARVIS_GOOGLE_CLIENT_ID"] == CLIENT_ID
    assert env["OPENJARVIS_GOOGLE_CLIENT_SECRET"] == guests.GOOGLE_STAND_IN
    assert env["OPENJARVIS_OAUTH_REDIRECT_URI"] == CALLBACK
    assert env["OPENJARVIS_GOOGLE_TOKEN_URL"].startswith("http://127.0.0.1:")
    assert env["OPENJARVIS_GOOGLE_TOKEN_URL"].endswith("/google/token")
    assert {"gmail_search_emails", "gdrive_search_files", "calendar_get_events_today",
            "contacts_find"} <= set(enabled)  # fmt: skip
    assert secret not in json.dumps(env)
    files = [p for p in home.parent.rglob("*") if p.is_file()]
    assert files and not any(secret in p.read_text(errors="replace") for p in files)


async def test_without_google_a_friends_engine_has_neither_the_tools_nor_the_settings(
    site, sharing  # noqa: F811
):
    _, app = site(google=False)
    env = (await call(app, "/agent/echo", origin=SITE)).json()["env"]
    enabled = tomllib.loads((Path(env["OPENJARVIS_HOME"]) / "config.toml").read_text())[
        "tools"]["enabled"]  # fmt: skip

    assert not [k for k in env if "GOOGLE" in k or "OAUTH" in k]
    assert not [t for t in enabled if t.startswith(("gmail", "gdrive", "gdocs", "calendar",
                                                    "contacts"))]  # fmt: skip


# -- the token calls, through the door, which adds the secret ------------------------------------


class FakeGoogle:
    def __init__(self, fail: bool = False) -> None:
        self.forms: list[dict[str, list[str]]] = []
        self.fail = fail

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if self.fail:
            raise httpx.ConnectError("no route", request=request)
        assert str(request.url) == "https://oauth2.googleapis.com/token"
        self.forms.append(parse_qs(request.content.decode()))
        return httpx.Response(200, json={"access_token": "ya29.test", "expires_in": 3599})


async def token(inner, key: str, form: dict[str, str]) -> httpx.Response:
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=inner),
                                 base_url="http://door:18719") as client:  # fmt: skip
        return await client.post(f"/as/{key}/google/token", data=form)


@pytest.fixture
async def engine_key(site, sharing):  # noqa: F811
    async def make(google: bool = True, fake: FakeGoogle | None = None, **more):
        inner, app = site(google, **more)
        assert (await call(app, "/agent/echo", origin=SITE)).status_code == 200
        transport = httpx.MockTransport(fake or FakeGoogle())
        inner.state.google_http = httpx.AsyncClient(transport=transport)
        return inner, inner.state.engines._engines[FRIEND].key

    return make


async def test_the_door_adds_the_secret_to_a_friends_token_calls(engine_key, secret_file):
    fake = FakeGoogle()
    inner, key = await engine_key(fake=fake)
    stand_in = {"client_id": CLIENT_ID, "client_secret": guests.GOOGLE_STAND_IN}
    refreshed = await token(inner, key, {"grant_type": "refresh_token",
                                         "refresh_token": "1//test", **stand_in})  # fmt: skip
    exchanged = await token(inner, key, {"grant_type": "authorization_code", "code": "4/c",
                                         "redirect_uri": CALLBACK, **stand_in})  # fmt: skip

    assert [refreshed.status_code, exchanged.status_code] == [200, 200], exchanged.text
    assert refreshed.json()["access_token"] == "ya29.test"
    secret = secret_file.read_text().strip()
    assert [f["client_secret"] for f in fake.forms] == [[secret], [secret]]
    assert [f["client_id"] for f in fake.forms] == [[CLIENT_ID], [CLIENT_ID]]
    assert fake.forms[0]["refresh_token"] == ["1//test"]
    assert fake.forms[1]["redirect_uri"] == [CALLBACK]


async def test_a_token_call_the_site_did_not_start_never_reaches_google(engine_key):
    fake = FakeGoogle()
    inner, key = await engine_key(fake=fake)
    refused = [
        await token(inner, key, {"grant_type": "password", "username": "x"}),
        await token(inner, key, {"grant_type": "authorization_code", "code": "c",
                                 "redirect_uri": "https://evil.example/cb"}),  # fmt: skip
        await token(inner, key, {"grant_type": "refresh_token"}),
        await token(inner, "not-a-key", {"grant_type": "refresh_token", "refresh_token": "r"}),
    ]

    assert [r.status_code for r in refused] == [400, 400, 400, 404]
    assert fake.forms == []


async def test_a_token_call_says_why_when_google_is_off_unset_or_unreachable(
    engine_key, secret_file
):
    form = {"grant_type": "refresh_token", "refresh_token": "1//test"}
    inner, key = await engine_key(google=False)
    off = await token(inner, key, form)
    inner, key = await engine_key(fake=FakeGoogle(fail=True))
    down = await token(inner, key, form)
    secret_file.unlink()
    unset = await token(inner, key, form)

    assert off.status_code == 404
    assert down.status_code == 502 and down.json()["error"]["type"] == "google_unreachable"
    assert unset.status_code == 503 and unset.json()["error"]["type"] == "google_not_set_up"


async def test_the_owners_own_engine_keeps_its_own_google_client(site, sharing):  # noqa: F811
    from tests.test_guest_engines import agent

    inner, _ = site()
    env = (await agent(inner, login="boss@github", path="/agent/echo")).json()["env"]
    enabled = tomllib.loads((Path(env["OPENJARVIS_HOME"]) / "config.toml").read_text())[
        "tools"]["enabled"]  # fmt: skip

    assert not [k for k in env if "GOOGLE" in k or "OAUTH" in k]
    assert "gmail_search_emails" not in enabled


# -- what one friend may hold of the door's shared state -----------------------------------------


async def test_a_friend_starting_many_sign_ins_never_drops_another_friends(site, sharing):  # noqa: F811
    _, app = site(sign_ins_per_login=2)
    theirs = (await start(app))["state"][0]
    spam = [(await start(app, email=OTHER))["state"][0] for _ in range(3)]

    assert (await back(app, theirs)).status_code == 200
    assert (await back(app, spam[0], email=OTHER)).status_code == 400  # that login's oldest
    assert (await back(app, spam[-1], email=OTHER)).status_code == 200


def test_a_state_already_open_is_refused_not_overwritten():
    store = guests.SignIns(per_login=8)

    assert store.add("s1", FRIEND, "gcalendar")
    assert not store.add("s1", OTHER, "gmail")
    assert store.take("s1")[:2] == (FRIEND, "gcalendar")


async def test_a_start_answer_too_large_or_already_open_never_reaches_the_page():
    sent: list[dict] = []

    async def send(message):
        sent.append(message)

    big = guests._remember_sign_in(send, lambda start, body: True)
    await big({"type": "http.response.start", "status": 200, "headers": []})
    await big({"type": "http.response.body", "body": b"x" * (guests.START_BODY_BYTES + 1)})
    refused = guests._remember_sign_in(send, lambda start, body: False)
    await refused({"type": "http.response.start", "status": 200, "headers": []})
    await refused({"type": "http.response.body", "body": b'{"auth_url": "x"}'})

    statuses = [m["status"] for m in sent if m["type"] == "http.response.start"]
    assert statuses == [502, 502]
    assert not any(b"x" * 100 in m.get("body", b"") for m in sent)


async def test_a_friends_engine_has_a_limit_on_google_token_calls(engine_key):
    fake = FakeGoogle()
    inner, key = await engine_key(fake=fake, web_google_token_calls_per_hour=2)
    form = {"grant_type": "refresh_token", "refresh_token": "1//test"}
    answers = [await token(inner, key, form) for _ in range(3)]

    assert [a.status_code for a in answers] == [200, 200, 429]
    assert answers[2].json()["error"]["type"] == "google_limit"
    assert len(fake.forms) == 2


async def test_another_friends_return_with_my_state_never_cancels_my_sign_in(site, sharing):  # noqa: F811
    _, app = site()
    mine = (await start(app))["state"][0]

    assert (await back(app, mine, email=OTHER)).status_code == 403
    assert (await back(app, mine)).status_code == 200


def _site_over(answer):
    """The web door in front of an engine stand-in whose sign-in start answers `answer()`."""

    async def engine(scope, receive, send):
        status, headers, body = answer()
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": body})

    engine.state = SimpleNamespace()  # type: ignore[attr-defined]
    return guests.web_door(engine, WEB_PORT, SITE, StubOwner(), SECRET, google=True)


async def _start_status(app) -> int:
    resp = await call(app, "/agent/v1/connectors/gcalendar/oauth/start", email=FRIEND,
                      origin=SITE, accept="application/json")  # fmt: skip
    return resp.status_code


JSON = [(b"content-type", b"application/json")]


async def test_a_start_answer_the_door_cannot_keep_reaches_the_page_as_502():
    same = _site_over(lambda: (200, JSON, b'{"auth_url": "https://accounts.google.com/a?state=s1"}'))
    huge = _site_over(lambda: (200, JSON, b'{"auth_url": "' + b"x" * guests.START_BODY_BYTES
                                + b'"}'))  # fmt: skip
    # A state is in each address, so a return with it shows whether anything was kept.
    broken = [
        _site_over(lambda: (200, JSON, b'{"auth_url": "http://[?state=s2"}')),
        _site_over(lambda: (302, [(b"location", b"http://[?state=s3")], b"")),
    ]

    assert [await _start_status(same) for _ in range(2)] == [200, 502]
    assert await _start_status(huge) == 502
    assert [await _start_status(app) for app in broken] == [502, 502]
    assert [(await back(app, state)).status_code
            for app, state in zip(broken, ("s2", "s3"), strict=True)] == [400, 400]  # fmt: skip


def test_the_token_limit_is_per_login_and_over_an_hour(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(guests.time, "monotonic", lambda: now[0])
    calls = guests.HourlyCalls()

    assert [calls.allow(FRIEND, 2) for _ in range(3)] == [True, True, False]
    assert calls.allow(OTHER, 2)
    now[0] += 3599.0
    assert not calls.allow(FRIEND, 2)
    now[0] += 2.0
    assert calls.allow(FRIEND, 2)
    assert not calls.allow(FRIEND, 0)
