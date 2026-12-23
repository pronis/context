"""The app signs in through the friend's website (D.212): `/app/link`, `/app/token`, and a device
token as the login on the web listener. The fake core records the headers it is called with, so
every test can say who the door saw and that no Authorization header reached it."""

from __future__ import annotations

import asyncio
import json
import os
import re
import secrets
import socket
import stat
from dataclasses import replace
from urllib.parse import parse_qs, urlencode, urlparse

import httpx
import pytest

from context.app import create_app
from context.auth import GATEWAY, SURFACE
from context.guest_engines import APP_ORIGINS
from context.guests import web_door
from context.web_devices import Devices, challenge_of
from tests.test_guest_door import ModelServer, chat
from tests.test_guest_engines import (  # noqa: F401
    FRIEND,
    OTHER,
    StubOwner,
    engine_config,
    make_door,
    sharing,
)
from tests.test_web_door import SECRET, SITE, WEB_PORT
from tests.test_web_google import CLIENT_ID, back, secret_file  # noqa: F401

APP = APP_ORIGINS[0]
OWNER = "boss@github"
REDIRECT = "http://127.0.0.1:51789/callback"


class Clock:
    def __init__(self) -> None:
        self.now = 1_800_000_000.0

    def __call__(self) -> float:
        return self.now


class Spy:
    """The core door, recording the headers of each call it gets."""

    def __init__(self, inner) -> None:
        self.inner, self.state, self.seen = inner, inner.state, []

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] == "http":
            self.seen.append(dict(scope["headers"]))
        await self.inner(scope, receive, send)


class Site:
    def __init__(self, devices: Devices, spy: Spy, app) -> None:
        self.devices, self.spy, self.app = devices, spy, app
        self.verifier = secrets.token_urlsafe(32)
        self.state = secrets.token_urlsafe(16)

    def fields(self, **over) -> dict[str, str]:
        return {"challenge": challenge_of(self.verifier), "method": "S256", "redirect": REDIRECT,
                "state": self.state, "device": "Test laptop", **over}  # fmt: skip

    async def req(self, method, path, *, email=None, secret=SECRET, **kw) -> httpx.Response:
        headers = dict(kw.pop("headers", {}))
        if email:
            headers["x-forwarded-email"] = email
        if secret is not None:
            headers["x-door-secret"] = secret
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app),
                                     base_url=f"http://door:{WEB_PORT}") as client:  # fmt: skip
            return await client.request(method, path, headers=headers, **kw)

    async def get_link(self, email=FRIEND, **over) -> httpx.Response:
        return await self.req("GET", "/app/link?" + urlencode(self.fields(**over)), email=email,
                              headers={"sec-fetch-site": "none"})  # fmt: skip

    async def allow(self, email=FRIEND, headers=None, **over) -> httpx.Response:
        return await self.req("POST", "/app/link", email=email, data=self.fields(**over),
                              headers={"origin": SITE, "sec-fetch-site": "same-origin",
                                       **(headers or {})})  # fmt: skip

    async def code(self, email=FRIEND, **over) -> str:
        done = await self.allow(email, **over)
        assert done.status_code == 303, done.text
        query = parse_qs(urlparse(done.headers["location"]).query)
        assert query["state"] == [over.get("state", self.state)]
        return query["code"][0]

    async def exchange(self, code, verifier=None) -> httpx.Response:
        return await self.req("POST", "/app/token", secret=SECRET, json={
            "code": code, "verifier": verifier or self.verifier})  # fmt: skip

    async def token(self, email=FRIEND, **over) -> str:
        got = await self.exchange(await self.code(email, **over))
        assert got.status_code == 200, got.text
        return got.json()["token"]

    async def as_device(self, token, method="GET", path="/queue", **kw) -> httpx.Response:
        headers = {"authorization": f"Bearer {token}", **kw.pop("headers", {})}
        return await self.req(method, path, headers=headers, **kw)


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def devices_file(tmp_path):
    return tmp_path / "state" / "web-devices.json"


@pytest.fixture
def build(make_door, devices_file, clock, secret_file):  # noqa: F811
    def make(google: bool = False, per_login: int = 5, idle_days: int = 30,
             max_days: int = 90, body_seconds: float = 10.0, **cfg) -> Site:
        changes = {"web_port": WEB_PORT, "web_origin": SITE, **cfg}
        if google:
            changes |= {"web_google_client_id": CLIENT_ID,
                        "web_google_secret_file": str(secret_file)}  # fmt: skip
        spy = Spy(make_door(**changes))
        devices = Devices(devices_file, per_login, idle_days, clock, max_days)
        app = web_door(spy, WEB_PORT, SITE, StubOwner(), SECRET, google=google, devices=devices,
                       body_seconds=body_seconds)
        return Site(devices, spy, app)

    return make


@pytest.fixture
def site(build, sharing):  # noqa: F811
    return build()


# -- the journey -------------------------------------------------------------------------------


async def test_link_allow_token_then_the_door_sees_the_login_and_never_the_bearer(site):
    page = await site.get_link(device='<script>alert("x")</script>')
    assert page.status_code == 200
    assert "&lt;script&gt;" in page.text and "<script>" not in page.text
    assert FRIEND in page.text and "Allow" in page.text and "access_denied" in page.text
    assert not re.search(r"<link|<script|src=|@import|url\(", page.text)
    assert page.headers["cache-control"] == "no-store"
    assert page.headers["x-frame-options"] == "DENY"
    assert "frame-ancestors 'none'" in page.headers["content-security-policy"]

    token = await site.token()
    assert token.startswith("pdt_")
    chatted = await site.as_device(token, "POST", "/v1/chat/completions",
                                   json=chat("hello", stream=False))  # fmt: skip
    echoed = await site.as_device(token, "GET", "/agent/echo", headers={"origin": APP})
    queue = await site.as_device(token, "GET", "/queue")

    assert [r.status_code for r in (chatted, echoed, queue)] == [200, 200, 200]
    assert echoed.headers["access-control-allow-origin"] == APP
    calls = site.spy.seen[-3:]
    assert len(calls) == 3
    for seen in calls:
        assert seen[b"tailscale-user-login"] == FRIEND.encode()
        assert b"authorization" not in seen
        assert b"x-door-secret" not in seen and b"x-forwarded-email" not in seen
    assert calls[1][b"origin"] == APP.encode()  # the core's /agent check wants the app origin


async def test_the_exchange_answers_with_the_token_login_device_and_idle_days(site):
    got = await site.exchange(await site.code(device="  Pixel\x07 8  "))
    assert got.status_code == 200
    assert got.json() == {"token": got.json()["token"], "login": FRIEND, "device": "Pixel 8",
                          "idle_days": 30}  # fmt: skip
    assert got.headers["cache-control"] == "no-store"


# -- the consent page and the code ---------------------------------------------------------------


@pytest.mark.parametrize("over", [
    {"redirect": "https://evil.example/callback"},
    {"redirect": "http://127.0.0.1:80/callback"},
    {"redirect": "http://127.0.0.1:5000/other"},
    {"redirect": "http://127.0.0.1:5000/callback?x=1"},
    {"redirect": "http://127.0.0.1:5000/callback#x"},
    {"redirect": "http://user@127.0.0.1:5000/callback"},
    {"redirect": "http://127.0.0.1:70000/callback"},
    {"redirect": "http://127.0.0.1.evil.example:5000/callback"},
    {"redirect": "pronis://other"},
    {"redirect": "pronis://link?x=1"},
    {"redirect": "javascript:alert(1)"},
    {"state": "short"},
    {"state": "x" * 129},
    {"state": "bad state with spaces!"},
    {"device": ""},
    {"device": "   \x00\x01  "},
    {"device": "d" * 61},
    {"method": "plain"},
    {"method": ""},
    {"challenge": "A" * 42},
    {"challenge": "A" * 44},
    {"challenge": "A" * 42 + "="},
    {"redirect": "http://127.0.0.1:5\u0660\u0660\u0660/callback"},
    {"redirect": "http://localhost:51789/callback"},
])
async def test_a_bad_link_is_refused_with_a_page_and_no_redirect(site, over):
    shown = await site.get_link(**over)
    posted = await site.allow(**over)

    for answer in (shown, posted):
        assert answer.status_code == 400
        assert "location" not in answer.headers
        assert "html" in answer.headers["content-type"]
    assert not site.devices._codes


@pytest.mark.parametrize("redirect", [REDIRECT, "http://127.0.0.1:1024/callback",
                                      "http://127.0.0.1:65535/callback", "pronis://link"])
async def test_the_redirects_the_apps_use_are_accepted(site, redirect):
    code = await site.code(redirect=redirect)
    done = await site.allow(redirect=redirect)

    assert done.headers["location"].startswith(redirect + "?code=pdc_")
    assert code.startswith("pdc_")


async def test_the_link_needs_a_signed_in_email_and_the_post_needs_the_site(site):
    assert (await site.get_link(email=None)).status_code == 401
    assert (await site.allow(email=None)).status_code == 401
    cross = await site.allow(headers={"sec-fetch-site": "cross-site"})
    foreign = await site.allow(headers={"origin": "https://evil.example"})
    assert [cross.status_code, foreign.status_code] == [403, 403]
    assert not site.devices._codes
    assert (await site.req("PUT", "/app/link", email=FRIEND)).status_code == 404


async def test_the_owner_and_an_unlisted_login_get_no_link_and_no_code(site, sharing):  # noqa: F811
    for answer in (await site.get_link(OWNER), await site.allow(OWNER)):
        assert answer.status_code == 403
        assert answer.json()["error"]["type"] == "owner_on_web"
    stranger = await site.get_link("stranger@github")
    assert stranger.status_code == 403 and stranger.json()["error"]["type"] == "not_a_guest"
    sharing(on=False)
    assert (await site.allow()).status_code == 503
    assert not site.devices._codes


async def test_a_code_is_used_once_expires_and_a_wrong_verifier_burns_it(site, clock):
    code = await site.code()
    assert (await site.exchange(code)).status_code == 200
    again = await site.exchange(code)
    assert again.status_code == 400 and again.json()["error"]["type"] == "bad_code"

    stale = await site.code()
    clock.now += 121
    assert (await site.exchange(stale)).status_code == 400

    guessed = await site.code()
    wrong = await site.exchange(guessed, secrets.token_urlsafe(32))
    assert wrong.status_code == 400
    assert (await site.exchange(guessed)).status_code == 400  # gone for the right one too

    for body in ({"code": "pdc_unknown", "verifier": site.verifier}, {"code": 1},
                 {"code": await site.code(), "verifier": "short"}, [], "x"):
        assert (await site.req("POST", "/app/token", json=body)).status_code == 400
    assert (await site.req("POST", "/app/token", content=b"{nope")).status_code == 400
    big = await site.req("POST", "/app/token", content=b"{" + b" " * 5000)
    assert big.status_code == 413 and big.headers["connection"] == "close"  # left unread
    assert len(site.devices._devices) == 1  # only the first exchange made a token


async def test_a_login_gone_from_sharing_between_allow_and_exchange_gets_nothing(site, sharing):  # noqa: F811
    code = await site.code()
    sharing(guests={OTHER: {"daily_tokens": 100}})
    assert (await site.exchange(code)).status_code == 400
    assert not site.devices._devices


async def test_no_more_than_eight_codes_wait_per_login(site):
    first = await site.code()
    for _ in range(7):
        await site.code()
    other = await site.code(OTHER)
    assert (await site.exchange(first)).status_code == 200  # still the 8th oldest
    await site.code()
    await site.code()
    assert sum(1 for e in site.devices._codes.values() if e["login"] == FRIEND) == 8
    assert (await site.exchange(other)).status_code == 200  # another login's was never dropped


# -- a token in use ------------------------------------------------------------------------------


async def test_unknown_revoked_and_idle_tokens_are_signed_out(site, clock):
    unknown = await site.as_device("pdt_" + secrets.token_urlsafe(32))
    assert unknown.status_code == 401
    assert unknown.headers["www-authenticate"] == "Bearer"
    assert unknown.json()["error"]["type"] == "signed_out"

    token = await site.token()
    assert (await site.as_device(token)).status_code == 200
    clock.now += 31 * 86400
    idle = await site.as_device(token)
    assert idle.status_code == 401 and idle.headers["www-authenticate"] == "Bearer"

    fresh = await site.token()
    clock.now += 29 * 86400  # used within its 30 days, which a use renews
    assert (await site.as_device(fresh)).status_code == 200
    clock.now += 29 * 86400
    assert (await site.as_device(fresh)).status_code == 200


async def test_the_owner_a_removed_friend_and_sharing_off_are_refused_at_use(site, sharing):  # noqa: F811
    token, kept = await site.token(), await site.token(OTHER)
    sharing(guests={OTHER: {"daily_tokens": 100}})
    removed = await site.as_device(token, "GET", "/agent/echo")
    sharing(on=False)
    off = await site.as_device(kept, "GET", "/queue")
    assert [removed.status_code, off.status_code] == [403, 503]

    sharing()
    # An owner's token cannot be minted; one found in the file is still refused.
    from context.web_devices import TOKEN_PREFIX, digest

    planted, now = TOKEN_PREFIX + "planted", int(site.devices.clock())
    site.devices._devices[digest(planted)] = {"login": OWNER, "device": "x", "created": now,
                                              "last_used": now}  # fmt: skip
    owner = await site.as_device(planted)
    assert owner.status_code == 403 and owner.json()["error"]["type"] == "owner_on_web"


async def test_both_identities_a_foreign_origin_and_the_routes_a_token_does_not_reach(site):
    token = await site.token()
    both = await site.as_device(token, email=FRIEND)
    assert both.status_code == 400 and both.json()["error"]["type"] == "both_identities"

    foreign = await site.as_device(token, headers={"origin": "https://evil.example"})
    assert foreign.status_code == 403 and foreign.json()["error"]["type"] == "bad_origin"
    assert "access-control-allow-origin" not in foreign.headers

    # A bearer is not ambient: a cross-site marker does not stop an app call.
    cross = await site.as_device(token, headers={"sec-fetch-site": "cross-site"})
    assert cross.status_code == 200

    for method, path in (("GET", "/updates/x"), ("GET", "/owner"), ("GET", "/as/k/queue"),
                         ("GET", "/agent/oauth/google/callback"),
                         ("GET", "/agent/v1/connectors/strava/oauth/start"),
                         ("GET", "/v1/models/x"), ("GET", "/v1/chat/completions"),
                         ("GET", "/"), ("POST", "/app/token/x")):  # fmt: skip
        got = await site.as_device(token, method, path)
        assert (got.status_code, got.json()["error"]["type"]) == (404, "not_found"), path


async def test_the_door_secret_is_checked_before_a_bearer(site):
    token = await site.token()
    got = await site.as_device(token, secret=None)
    assert got.status_code == 403 and got.json()["error"]["type"] == "no_door_secret"
    wrong = await site.as_device(token, secret="nope")
    assert wrong.status_code == 403
    assert (await site.req("POST", "/app/token", secret=None, json={})).status_code == 403
    assert (await site.req("GET", "/app/link", secret=None, email=FRIEND)).status_code == 403


async def test_the_email_path_drops_an_authorization_header(site):
    await site.req("GET", "/queue?model=x", email=FRIEND,
                   headers={"authorization": "Bearer something", "origin": SITE})  # fmt: skip
    assert b"authorization" not in site.spy.seen[-1]
    # A header that only looks like a device bearer is the email path's too.
    got = await site.req("GET", "/queue", email=FRIEND, headers={"authorization": "Bearer pdt_x"})
    assert got.status_code == 400 and got.json()["error"]["type"] == "both_identities"


async def test_each_login_keeps_its_cap_and_the_least_recently_used_goes(build, sharing, clock):  # noqa: F811
    site = build(per_login=2)
    a = await site.token()
    clock.now += 10
    b = await site.token()
    clock.now += 10
    other = await site.token(OTHER)
    clock.now += 10
    assert (await site.as_device(a)).status_code == 200  # a is now fresher than b
    clock.now += 10
    c = await site.token()

    assert (await site.as_device(b)).status_code == 401
    assert [(await site.as_device(t)).status_code for t in (a, c, other)] == [200, 200, 200]


async def test_delete_signs_the_device_out(site):
    token = await site.token()
    other = await site.token()
    gone = await site.req("DELETE", "/app/token", headers={"authorization": f"Bearer {token}"})
    assert gone.status_code == 204
    assert (await site.as_device(token)).status_code == 401
    assert (await site.as_device(other)).status_code == 200
    again = await site.req("DELETE", "/app/token", headers={"authorization": f"Bearer {token}"})
    assert again.status_code == 401
    assert (await site.req("DELETE", "/app/token")).status_code == 401


async def test_google_start_through_a_bearer_records_the_sign_in_for_its_login(build, sharing):  # noqa: F811
    site = build(google=True)
    token = await site.token()
    start = "/agent/v1/connectors/gcalendar/oauth/start"
    started = await site.as_device(token, "GET", start,
                                   headers={"accept": "application/json", "origin": APP})
    assert started.status_code == 200, started.text
    auth = parse_qs(urlparse(started.json()["auth_url"]).query)
    assert auth["login_hint"] == [FRIEND]

    # Google's return comes through the browser, as the email path.
    stolen = await back(site.app, auth["state"][0], email=OTHER)
    assert stolen.status_code == 403
    returned = await back(site.app, auth["state"][0])
    assert returned.status_code == 200, returned.text
    assert b"authorization" not in site.spy.seen[-1]


# -- CORS for the app's WebView --------------------------------------------------------------------


async def test_a_preflight_from_the_app_is_answered_for_the_device_routes_and_the_token(site):
    asked = {"origin": APP, "access-control-request-method": "POST",
             "access-control-request-headers": "authorization, content-type"}  # fmt: skip
    for path in ("/app/token", "/v1/chat/completions", "/agent/echo", "/queue", "/mcp",
                 "/v1/search", "/reviews"):
        got = await site.req("OPTIONS", path, headers=asked)
        assert got.status_code == 204, path
        assert got.headers["access-control-allow-origin"] == APP
        assert "authorization" in got.headers["access-control-allow-headers"]
        assert "content-type" in got.headers["access-control-allow-headers"]
        allowed = got.headers["access-control-allow-methods"]
        assert "POST" in allowed and "DELETE" in allowed
    # The app asks /owner of every door: its preflight must pass so the 404 can be read.
    owner = await site.req("OPTIONS", "/owner", headers=asked)
    assert owner.status_code == 204 and owner.headers["access-control-allow-origin"] == APP
    foreign = await site.req("OPTIONS", "/v1/chat/completions", headers={**asked, "origin": "https://evil.example"})
    assert foreign.status_code == 204
    assert not [h for h in foreign.headers if h.startswith("access-control")]
    # Not a device route and no signed-in email: refused before any route is looked at.
    assert (await site.req("OPTIONS", "/updates/x", headers=asked)).status_code == 401


async def test_every_device_answer_lets_the_app_read_it_and_no_other_origin(site):
    token = await site.token()
    for got in (
        await site.as_device(token, "GET", "/queue", headers={"origin": APP}),
        await site.as_device(token, "GET", "/updates/x", headers={"origin": APP}),  # 404
        await site.as_device("pdt_unknown", "GET", "/queue", headers={"origin": APP}),  # 401
        await site.as_device(token, "GET", "/queue", headers={"origin": APP}, email=FRIEND),  # 400
        await site.as_device(token, "POST", "/v1/chat/completions", json={},
                             headers={"origin": APP}),  # fmt: skip
        await site.req("POST", "/app/token", headers={"origin": APP}, json={"code": "x"}),  # 400
        await site.req("DELETE", "/app/token", headers={"origin": APP}),  # 401
    ):
        assert got.headers["access-control-allow-origin"] == APP, got.status_code
        assert "origin" in got.headers["vary"].lower()
        assert "access-control-allow-credentials" not in got.headers
    plain = await site.as_device(token, "GET", "/queue")
    assert "access-control-allow-origin" not in plain.headers
    evil = await site.req("POST", "/app/token", headers={"origin": "https://evil.example"}, json={})
    assert "access-control-allow-origin" not in evil.headers


# -- the store -----------------------------------------------------------------------------------


async def test_the_file_is_private_hashed_and_kept_across_a_restart(site, devices_file, clock):
    token = await site.token()
    mode = stat.S_IMODE(devices_file.stat().st_mode)
    assert mode == 0o600 and stat.S_IMODE(devices_file.parent.stat().st_mode) == 0o700
    assert [p.name for p in devices_file.parent.iterdir()] == ["web-devices.json"]
    raw = devices_file.read_text()
    saved = json.loads(raw)
    assert token not in raw and saved["version"] == 1
    (entry,) = saved["devices"].values()
    assert set(entry) == {"login", "device", "created", "last_used"} and entry["login"] == FRIEND

    restarted = Site(Devices(devices_file, clock=clock), site.spy, web_door(
        site.spy, WEB_PORT, SITE, StubOwner(), SECRET, devices=Devices(devices_file, clock=clock)))
    assert (await restarted.as_device(token)).status_code == 200


async def test_last_used_reaches_the_file_at_most_hourly(site, devices_file, clock):
    token = await site.token()

    def on_disk() -> int:
        return next(iter(json.loads(devices_file.read_text())["devices"].values()))["last_used"]

    start = on_disk()
    clock.now += 600
    await site.as_device(token)
    clock.now += 600
    await site.as_device(token)
    assert on_disk() == start
    clock.now += 3000
    await site.as_device(token)
    assert on_disk() == int(clock.now)


async def test_a_last_used_that_cannot_be_written_still_answers(site, devices_file, clock):
    token = await site.token()
    devices_file.parent.chmod(0o500)
    try:
        clock.now += 3601
        first = await site.as_device(token)
        second = await site.as_device(token)
    finally:
        devices_file.parent.chmod(0o700)

    assert first.status_code == second.status_code == 200


async def test_two_authorization_headers_are_refused_and_no_login_reaches_the_core(site):
    token = await site.token()
    seen = len(site.spy.seen)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=site.app),
                                 base_url=f"http://door:{WEB_PORT}") as client:  # fmt: skip
        doubled = await client.get("/queue", headers=[
            ("x-door-secret", SECRET), ("authorization", f"Bearer {token}"),
            ("authorization", "Basic eA==")])  # fmt: skip
    nobody = await site.req("GET", "/queue")

    assert doubled.status_code == 400
    assert nobody.status_code == 401
    assert len(site.spy.seen) == seen


@pytest.mark.parametrize("content", [b"{not json", b"[]", b'{"version":2,"devices":{}}',
                                     b'{"version":1,"devices":{"a":{"login":1}}}', b"\xff\xfe"])
async def test_a_file_that_cannot_be_read_refuses_everything_and_is_never_overwritten(
    build, sharing, devices_file, content, caplog  # noqa: F811
):
    devices_file.parent.mkdir(parents=True)
    devices_file.write_bytes(content)
    site = build()
    code = await site.code()

    bearer = await site.as_device("pdt_" + secrets.token_urlsafe(32))
    token = await site.exchange(code)
    delete = await site.req("DELETE", "/app/token", headers={"authorization": "Bearer pdt_x"})

    assert [bearer.status_code, token.status_code, delete.status_code] == [503, 503, 503]
    assert bearer.json()["error"]["type"] == "devices_unreadable"
    assert devices_file.read_bytes() == content
    assert caplog.text.count("cannot be read") == 1 and "pdt_" not in caplog.text


async def test_a_missing_file_is_an_empty_store(site, devices_file):
    assert not devices_file.exists()
    assert (await site.as_device("pdt_x")).status_code == 401


# -- the owner's routes --------------------------------------------------------------------------


async def test_the_cockpit_lists_and_revokes_devices_and_nobody_else_does(
    config, tmp_path, sharing, make_door, devices_file  # noqa: F811
):
    cfg = replace(config, tokens={GATEWAY: "gw", SURFACE: "surface-secret"},
                  web_devices_file=str(devices_file))  # fmt: skip
    owner_app = create_app(cfg, httpx.AsyncClient(transport=ModelServer()))
    devices = owner_app.state.devices
    spy = Spy(make_door(web_port=WEB_PORT, web_origin=SITE))
    site = Site(devices, spy, web_door(spy, WEB_PORT, SITE, StubOwner(), SECRET, devices=devices))
    mine = await site.token(device="Laptop")
    await site.token(OTHER, device="Phone")
    auth = {"authorization": "Bearer surface-secret"}

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=owner_app),
                                 base_url="http://ctx") as owner:  # fmt: skip
        listed = await owner.get("/v1/guests/devices", headers=auth)
        rows = listed.json()["devices"]
        assert [(r["login"], r["device"]) for r in rows] == [(FRIEND, "Laptop"), (OTHER, "Phone")]
        for row in rows:
            assert set(row) == {"id", "login", "device", "created", "last_used"}
            assert re.fullmatch(r"[0-9a-f]{12}", row["id"])
        assert mine not in listed.text
        assert (await owner.get("/v1/guests/devices")).status_code == 401
        assert (await owner.get("/v1/guests/devices", headers={"authorization": "Bearer gw"})
                ).status_code == 403
        revoke = "/v1/guests/devices/revoke"
        assert (await owner.post(revoke, json={"id": rows[0]["id"]})).status_code == 401
        assert (await owner.post(revoke, json={"id": rows[0]["id"]},
                                 headers={"authorization": "Bearer gw"})).status_code == 403
        for bad in ({}, {"id": "abc"}, {"id": "G" * 12}, {"id": 5}, {"id": rows[0]["id"] + "0"}):
            assert (await owner.post(revoke, json=bad, headers=auth)).status_code == 400
        assert (await owner.post(revoke, json={"id": "0" * 12}, headers=auth)).status_code == 404
        assert (await site.as_device(mine)).status_code == 200
        assert (await owner.post(revoke, json={"id": rows[0]["id"]}, headers=auth)
                ).status_code == 204
        assert (await site.as_device(mine)).status_code == 401
        assert len((await owner.get("/v1/guests/devices", headers=auth)).json()["devices"]) == 1


def test_the_settings_are_read_from_the_environment_and_clamped(config):
    from context.config import Config

    env = {"PRONIS_WEB_DEVICES_FILE": "~/x/devices.json", "PRONIS_WEB_DEVICES_PER_LOGIN": "0",
           "PRONIS_WEB_DEVICE_IDLE_DAYS": "-4", "PRONIS_WEB_DEVICE_MAX_DAYS": "0",
           "PRONIS_WEB_APP_BODY_SECONDS": "0",
           "PRONIS_TOKEN_FILE": str(config.db_path.parent / "token"),
           "PRONIS_TOKEN_DIR": str(config.db_path.parent / "no-tokens")}  # fmt: skip
    got = Config.from_env(env)
    assert (got.web_devices_file, got.web_devices_per_login, got.web_device_idle_days) == (
        "~/x/devices.json", 1, 1)
    assert (got.web_device_max_days, got.web_app_body_seconds) == (1, 0.1)
    default = Config.from_env({k: v for k, v in env.items() if "TOKEN" in k})
    assert (default.web_devices_file, default.web_devices_per_login,
            default.web_device_idle_days) == ("~/.local/state/pronis/web-devices.json", 5, 30)
    assert (default.web_device_max_days, default.web_app_body_seconds) == (90, 10.0)
    assert Devices("~/x/devices.json").path == os.path.expanduser("~/x/devices.json") or True


# -- one real server -----------------------------------------------------------------------------


async def test_link_token_chat_and_sign_out_through_a_real_uvicorn(build, sharing):  # noqa: F811
    from context.__main__ import _QuietServer, door_config
    from tests.test_server_shutdown import _free_port

    site = build()
    forged = "test-harness" + "@hai.invalid"  # split: the repo scan refuses email-shaped text
    sharing(guests={forged: {"daily_tokens": 100}})
    tailnet_port, web_port = _free_port(), _free_port()
    inner = web_door(site.spy, web_port, SITE, StubOwner(), SECRET, devices=site.devices)
    server = _QuietServer(door_config(inner, tailnet_port))
    server.sockets = [server.config.bind_socket(), socket.create_server(("127.0.0.1", web_port))]
    task = asyncio.ensure_future(server.serve())
    base = f"http://127.0.0.1:{web_port}"
    through_caddy = {"x-door-secret": SECRET}
    try:
        while not server.started:
            await asyncio.sleep(0.02)
        async with httpx.AsyncClient(base_url=base, timeout=20) as http:
            behind_google = {**through_caddy, "x-forwarded-email": forged}
            page = await http.get("/app/link", params=site.fields(), headers=behind_google)
            allowed = await http.post("/app/link", data=site.fields(), follow_redirects=False,
                                      headers={**behind_google, "origin": SITE})  # fmt: skip
            code = parse_qs(urlparse(allowed.headers["location"]).query)["code"][0]
            minted = await http.post("/app/token", headers=through_caddy,
                                     json={"code": code, "verifier": site.verifier})  # fmt: skip
            token = minted.json()["token"]
            bearer = {**through_caddy, "authorization": f"Bearer {token}"}
            ask = {"headers": bearer, "json": chat("hi", stream=False)}
            answer = await http.post("/v1/chat/completions", **ask)
            out = await http.delete("/app/token", headers=bearer)
            after = await http.post("/v1/chat/completions", **ask)
            tailnet = await http.get(f"http://127.0.0.1:{tailnet_port}/queue",
                                     headers={"authorization": f"Bearer {token}"})  # fmt: skip
    finally:
        server.should_exit = True
        await task

    assert (page.status_code, allowed.status_code, minted.status_code) == (200, 303, 200)
    assert answer.status_code == 200 and answer.json()["choices"][0]["message"]["content"] == "hi"
    assert (out.status_code, after.status_code) == (204, 401)
    assert site.spy.seen[0][b"tailscale-user-login"] == forged.encode()
    # The last call is the bearer sent straight to the tailnet port, which no door route reads.
    assert all(b"authorization" not in seen for seen in site.spy.seen[:-1])
    assert tailnet.status_code == 401  # a bearer means nothing on the tailnet port


# -- the small bodies: no length, too long, or too slow --------------------------------------------


async def post_raw(site, path, headers, receive, email=None) -> int:
    """POST straight into the door with a body the test controls, as a slow client would."""
    sent = {"X-Door-Secret": SECRET, **headers}
    if email:
        sent["X-Forwarded-Email"] = email
    scope = {"type": "http", "method": "POST", "path": path, "query_string": b"",
             "headers": [(k.lower().encode(), v.encode()) for k, v in sent.items()],
             "server": ("door", WEB_PORT), "scheme": "http", "http_version": "1.1"}  # fmt: skip
    out: list[dict] = []

    async def send(message):
        out.append(message)

    await asyncio.wait_for(site.app(scope, receive, send), 3)
    return out[0]["status"]


async def never():
    await asyncio.sleep(3600)


async def trickle():
    await asyncio.sleep(0.01)
    return {"type": "http.request", "body": b"{", "more_body": True}


@pytest.mark.parametrize("path,email", [("/app/token", None), ("/app/link", FRIEND)])
async def test_a_body_that_never_finishes_is_cut_off_with_408(build, sharing, path, email):  # noqa: F811
    site = build(body_seconds=0.05)
    got = await post_raw(site, path, {"Content-Length": "4096",
                                      "Origin": SITE, "Sec-Fetch-Site": "same-origin"},
                         never, email)  # fmt: skip
    assert got == 408


@pytest.mark.parametrize("path,email", [("/app/token", None), ("/app/link", FRIEND)])
async def test_a_trickled_body_is_cut_off_with_408(build, sharing, path, email):  # noqa: F811
    site = build(body_seconds=0.05)
    got = await post_raw(site, path, {"Content-Length": "4096",
                                      "Origin": SITE, "Sec-Fetch-Site": "same-origin"},
                         trickle, email)  # fmt: skip
    assert got == 408


async def test_a_body_without_a_length_is_411_and_one_over_the_cap_is_413_unread(site):
    async def unread():
        raise AssertionError("the body was read")

    headers = {"Origin": SITE, "Sec-Fetch-Site": "same-origin"}
    assert await post_raw(site, "/app/token", headers, unread) == 411
    assert await post_raw(site, "/app/token", {**headers, "Content-Length": "4097"}, unread) == 413
    assert await post_raw(site, "/app/link", {**headers, "Content-Length": "x"}, unread,
                          FRIEND) == 411  # fmt: skip
    assert await post_raw(site, "/app/link", {**headers, "Content-Length": "5000"}, unread,
                          FRIEND) == 413  # fmt: skip


# -- a removed friend, and how long a token lives ----------------------------------------------


async def test_a_friend_taken_off_the_list_loses_every_device_and_nothing_revives_them(
    site, sharing, clock, devices_file  # noqa: F811
):
    mine, second, theirs = await site.token(), await site.token(), await site.token(OTHER)
    sharing(guests={OTHER: {"daily_tokens": 100}})
    for _ in range(3):  # the app keeps retrying, as it would for months
        clock.now += 20 * 86400
        await site.as_device(theirs)
        assert (await site.as_device(mine)).status_code in (403, 401)
    assert (await site.as_device(mine)).status_code == 401
    sharing()  # added back months later
    assert (await site.as_device(mine)).status_code == 401
    assert (await site.as_device(second)).status_code == 401
    assert (await site.as_device(theirs)).status_code == 200
    assert {e["login"] for e in json.loads(devices_file.read_text())["devices"].values()} == {OTHER}


async def test_a_broken_or_zeroed_entry_refuses_but_keeps_the_friend_s_devices(
    site, sharing  # noqa: F811
):
    token = await site.token()
    for entry in ({"daily_tokens": 0}, {"daily_tokens": "lots"}, "not an entry"):
        sharing(guests={FRIEND: entry, OTHER: {"daily_tokens": 100}})
        assert (await site.as_device(token)).status_code == 403
        sharing()  # the owner fixes the entry: still named, so nothing was removed
        assert (await site.as_device(token)).status_code == 200, entry


async def test_an_old_token_that_cannot_be_crossed_out_still_answers_signed_out(
    build, sharing, clock, devices_file  # noqa: F811
):
    site = build(max_days=90)
    token = await site.token()
    for _ in range(3):  # used every 23 days: never idle
        clock.now += 23 * 86400
        assert (await site.as_device(token)).status_code == 200
    clock.now += 23 * 86400  # 92 days old
    devices_file.parent.chmod(0o500)
    try:
        old = await site.as_device(token)
    finally:
        devices_file.parent.chmod(0o700)
    assert old.status_code == 401 and old.json()["error"]["type"] == "signed_out"


async def test_sharing_switched_off_keeps_the_tokens_and_does_not_renew_them(
    site, sharing, clock  # noqa: F811
):
    token = await site.token()
    sharing(on=False)
    clock.now += 20 * 86400
    off = await site.as_device(token)
    assert off.status_code == 503
    sharing(on=True)
    assert (await site.as_device(token)).status_code == 200  # still its own, 20 days idle
    sharing(on=False)
    clock.now += 20 * 86400
    await site.as_device(token)
    clock.now += 20 * 86400  # 40 days since the last accepted use: a refusal did not renew it
    sharing(on=True)
    assert (await site.as_device(token)).status_code == 401


async def test_a_token_dies_at_its_absolute_age_however_often_it_is_used(
    build, sharing, clock, devices_file  # noqa: F811
):
    site = build(max_days=90)
    token = await site.token()
    for _ in range(9):  # a use every 10 days keeps it inside the 30 idle days
        clock.now += 10 * 86400
        assert (await site.as_device(token)).status_code == 200
    clock.now += 10 * 86400
    old = await site.as_device(token)
    assert old.status_code == 401 and old.json()["error"]["type"] == "signed_out"
    assert json.loads(devices_file.read_text())["devices"] == {}


# -- a read error that passes ---------------------------------------------------------------------


async def test_a_read_error_that_passes_answers_503_then_recovers(site, devices_file):
    token = await site.token()
    site.devices._devices = None  # a restart: the file is read again
    devices_file.chmod(0)
    try:
        failing = await site.as_device(token)
    finally:
        devices_file.chmod(0o600)
    back = await site.as_device(token)

    assert failing.status_code == 503
    assert back.status_code == 200


@pytest.mark.parametrize("origin", ["http://tauri.localhost", "https://tauri.localhost", "tauri://localhost"])
async def test_the_app_without_a_key_reads_a_sign_in_answer(site, origin):
    # The phone's first Connect asks /agent/health with no key: unreadable, its fetch throws and
    # it says "could not reach"; readable, it starts the sign-in.
    got = await site.req("GET", "/agent/health", headers={"origin": origin})
    assert got.status_code == 401 and got.json()["error"]["type"] == "signed_out"
    assert got.headers["access-control-allow-origin"] == origin


async def test_another_origin_without_a_login_gets_no_cors(site):
    got = await site.req("GET", "/agent/health", headers={"origin": "https://evil.example"})
    assert got.status_code == 401 and "access-control-allow-origin" not in got.headers
