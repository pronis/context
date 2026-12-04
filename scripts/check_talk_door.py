"""The door's `/talk` under real uvicorn, against a fake hai-surface: refusals and the kind filter.

Owner is the test harness login only.
Run unsandboxed: .venv/bin/python scripts/check_talk_door.py
"""

import asyncio
import json
import tempfile
from pathlib import Path

import httpx
import uvicorn
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed, InvalidStatus

from pronis_context.__main__ import door_config
from pronis_context.app import create_app
from pronis_context.config import Config
from pronis_context.guests import LOGIN_HEADER, create_guest_app

OWNER = "@".join(("test-harness", "hai.invalid"))


class StubOwner:
    async def is_owner(self, login):
        return login == OWNER

    async def page(self, origin):
        return False


got = []


async def fake_surface(ws):
    async for f in ws:
        got.append(json.loads(f))
        if len(got) == 1:
            await ws.send(json.dumps({"type": "MESSAGES_SNAPSHOT", "messages": []}))


async def main():
    tmp = Path(tempfile.mkdtemp())
    s = await serve(fake_surface, "127.0.0.1", 0)
    sp = s.sockets[0].getsockname()[1]
    cfg = Config(
        upstream="http://upstream.invalid:8080",
        tokens={"gateway": "g", "phone": "p-test"},
        db_path=tmp / "t.sqlite3",
        surface_url=f"ws://127.0.0.1:{sp}/",
    )
    app = create_app(cfg, httpx.AsyncClient())
    door = create_guest_app(cfg, app.state.gate, app.state.client, owner=StubOwner())
    server = uvicorn.Server(door_config(door, 0))
    server.config.log_level = "warning"
    t = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.05)
    port = server.servers[0].sockets[0].getsockname()[1]
    url = f"ws://127.0.0.1:{port}/talk"
    for name, hdr in [
        ("no-login", {"Origin": "http://tauri.localhost"}),
        ("foreign-origin", {"Origin": "https://evil.example", LOGIN_HEADER: OWNER}),
        ("guest", {"Origin": "http://tauri.localhost", LOGIN_HEADER: "friend@github"}),
    ]:
        try:
            async with connect(url, additional_headers=hdr) as ws:
                await ws.recv()
                print(name, "ACCEPTED (bad)")
        except InvalidStatus as e:
            print(name, "refused HTTP", e.response.status_code)
        except ConnectionClosed as e:
            print(name, "closed", e.rcvd and e.rcvd.code)
    async with connect(
        url, additional_headers={"Origin": "http://tauri.localhost", LOGIN_HEADER: OWNER}
    ) as ws:
        print("owner first frame", json.loads(await ws.recv())["type"])
        await ws.send(json.dumps({"type": "terminal.spawn", "key": "x"}))
        await ws.send(json.dumps({"type": "approval", "id": "x", "decision": "deny"}))
        await ws.send(json.dumps({"type": "chat.stop"}))
        await asyncio.sleep(0.5)
    print("surface got kinds", [g.get("type", "token" if "token" in g else "?") for g in got])
    server.should_exit = True
    await t
    s.close()


asyncio.run(main())
