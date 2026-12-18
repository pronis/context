"""The guest door reached from a browser: oauth2-proxy's verified email is the login (D.209)."""

from __future__ import annotations

import httpx
import pytest

from context.guests import web_door
from tests.test_guest_engines import (  # noqa: F401
    FRIEND,
    StubOwner,
    engine_config,
    make_door,
    sharing,
)

WEB_PORT = 18717
SITE = "https://pronis.example"


@pytest.fixture
def web(make_door):  # noqa: F811
    def build():
        return web_door(make_door(), WEB_PORT, SITE, StubOwner())

    return build


async def call(app, path="/agent/echo", *, port=WEB_PORT, email=FRIEND, method="GET", **headers):
    if email:
        headers["x-forwarded-email"] = email
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url=f"http://door:{port}") as client:  # fmt: skip
        return await client.request(method, path, headers=headers)


async def test_the_email_is_the_login_and_the_sharing_list_decides(web, sharing):  # noqa: F811
    app = web()
    friend = await call(app, origin=SITE)
    stranger = await call(app, email="stranger@github")
    anonymous = await call(app, email=None)

    assert friend.status_code == 200, friend.text
    assert [stranger.status_code, anonymous.status_code] == [403, 401]


async def test_a_forged_tailscale_login_is_dropped_on_the_web_port(web, sharing):  # noqa: F811
    app = web()
    forged = await call(app, email=None, **{"tailscale-user-login": FRIEND})
    over_email = await call(app, email="stranger@github", **{"tailscale-user-login": FRIEND})

    assert [forged.status_code, over_email.status_code] == [401, 403]


async def test_another_site_is_refused_and_the_site_itself_is_not(web, sharing):  # noqa: F811
    app = web()
    evil = await call(app, origin="https://evil.example")
    own = await call(app, origin=SITE)

    assert evil.status_code == 403
    assert evil.json()["error"]["type"] == "bad_origin"
    assert own.status_code == 200


async def test_the_owner_is_not_signed_in_from_the_internet(web, sharing):  # noqa: F811
    app = web()
    owner = await call(app, email="BOSS@github")  # the stub owner's login, case aside
    engine_callback = await call(app, path="/as/anykey/v1/models")
    talk = await call(app, path="/talk")

    assert owner.status_code == 403
    assert owner.json()["error"]["type"] == "owner_on_web"
    assert [engine_callback.status_code, talk.status_code] == [404, 404]


async def test_the_tailnet_port_is_untouched(web, sharing):  # noqa: F811
    app = web()
    by_tailscale = await call(app, port=80, email=None, **{"tailscale-user-login": FRIEND})
    email_there = await call(app, port=80, email=FRIEND)  # oauth2-proxy's header means nothing here

    assert [by_tailscale.status_code, email_there.status_code] == [200, 401]


async def test_one_real_server_on_both_ports_tells_them_apart():
    """uvicorn on two sockets: the web port's caller is the email, the tailnet port's is not."""
    import asyncio
    import socket

    from starlette.applications import Starlette
    from starlette.responses import JSONResponse
    from starlette.routing import Route

    from context.__main__ import _QuietServer, door_config
    from tests.test_server_shutdown import _free_port

    async def who(request):
        return JSONResponse({"login": request.headers.get("tailscale-user-login")})

    tailnet_port, web_port = _free_port(), _free_port()
    inner = Starlette(routes=[Route("/who", who)])
    server = _QuietServer(door_config(web_door(inner, web_port, SITE, None), tailnet_port))
    server.sockets = [server.config.bind_socket(), socket.create_server(("127.0.0.1", web_port))]
    task = asyncio.ensure_future(server.serve())
    try:
        while not server.started:
            await asyncio.sleep(0.02)
        async with httpx.AsyncClient() as client:
            web = await client.get(f"http://127.0.0.1:{web_port}/who",
                                   headers={"x-forwarded-email": "A@b.c"})  # fmt: skip
            tailnet = await client.get(f"http://127.0.0.1:{tailnet_port}/who",
                                       headers={"x-forwarded-email": "a@b.c"})  # fmt: skip
    finally:
        server.should_exit = True
        await task
    assert web.json() == {"login": "a@b.c"}
    assert tailnet.json() == {"login": None}


def test_a_web_port_without_an_https_origin_is_a_config_error(tmp_path):
    from context.config import Config, ConfigError

    with pytest.raises(ConfigError, match="PRONIS_WEB_ORIGIN"):
        Config(upstream="http://x", tokens={}, db_path=tmp_path / "db", web_port=WEB_PORT,
               web_origin="http://pronis.example")  # fmt: skip
