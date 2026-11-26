"""The owner goes first on a box (D.166): a bench's request is background without the header,
and an owner request arriving while a background one runs cuts it with 503 `owner_first`."""

# ruff: noqa: F811 (the fixtures come from test_box_lane and are named in the signatures)
from __future__ import annotations

import asyncio
import json
from dataclasses import replace

import httpx
import pytest

from hai_context.app import create_app
from hai_context.auth import GATEWAY, SURFACE
from tests.conftest import TOKEN
from tests.test_box_lane import (  # noqa: F401
    CHAT,
    LLAMA_KEY,
    OWNER,
    QWEN,
    Net,
    Tiiny,
    box_chat,
    box_on,
    llama,
)
from tests.test_guest_door import talk, within

BACKGROUND = {**OWNER, "x-hai-priority": "background"}
EVALS_TOKEN = "evals-only-secret"
SCHEDULER_TOKEN = "scheduler-only-secret"
SURFACE_TOKEN = "surface-only-secret"


class SlowTiiny(Tiiny):
    """A chat whose last message says `slow` is not answered until `go`, streamed or not."""

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        sent = json.loads(request.content) if request.url.path == CHAT else {}
        if sent and sent.get("messages") and not sent.get("stream") \
                and sent["messages"][-1]["content"] == "slow":
            self.seen.append(request)
            await self.go.wait()
            return httpx.Response(200, json={"choices": [{"message": {"content": "late"}}]})
        if sent and sent.get("messages") \
                and sent["messages"][-1]["content"] == "slowbody":  # JSON headers now, body later
            self.seen.append(request)

            async def body():
                yield b'{"choices": ['
                await self.go.wait()
                yield b'{"message": {"content": "late"}}]}'

            return httpx.Response(200, headers={"content-type": "application/json"},
                                  content=body())
        return await super().handle_async_request(request)

    def chats(self) -> list[str]:
        return [json.loads(r.content)["messages"][-1]["content"] for r in self.seen
                if r.url.path == CHAT]


@pytest.fixture
def tiiny() -> SlowTiiny:
    return SlowTiiny()


@pytest.fixture(autouse=True)
def owner_first_on(sharing_file):
    """The cut is the owner's choice (`sharing.json` `owner_first`, off by default); these
    tests are about what it does once on."""
    sharing_file.write_text(json.dumps({"owner_first": True}))
    return sharing_file


@pytest.fixture
def owner(config, llama, tiiny, backend_key_file):
    backend_key_file.parent.mkdir(parents=True, exist_ok=True)
    backend_key_file.write_text(LLAMA_KEY)
    tokens = {GATEWAY: TOKEN, SURFACE: SURFACE_TOKEN, "evals": EVALS_TOKEN,
              "scheduler": SCHEDULER_TOKEN}  # fmt: skip
    client = httpx.AsyncClient(transport=Net(llama, tiiny))
    return create_app(replace(config, tokens=tokens), client)


def bearer(token: str) -> dict:
    return {"authorization": f"Bearer {token}"}


async def test_an_owner_request_cuts_a_running_background_one_and_is_sent(
    owner, tiiny, box_on
):
    tiiny.run(QWEN)
    gate = owner.state.boxes.gate("tiiny")
    async with talk(owner) as c:
        bg = asyncio.ensure_future(
            c.post(CHAT, json=box_chat("slow", stream=False), headers=BACKGROUND))
        await asyncio.sleep(0.1)
        assert tiiny.chats() == ["slow"] and gate.snapshot()["background"]
        mine = await within(c.post(CHAT, json=box_chat("owner", stream=False), headers=OWNER))
        cut = await within(bg)
    assert cut.status_code == 503
    assert cut.headers["retry-after"] == "60"
    assert cut.json()["error"]["code"] == "owner_first"
    assert mine.status_code == 200 and tiiny.chats() == ["slow", "owner"]
    assert [r["error"] for r in owner.state.store.exchanges() if r["error"]] == ["owner_first"]
    assert gate.snapshot()["owner_requests"] == 0 and not gate.snapshot()["background"]


async def test_a_background_reply_cut_while_its_body_is_read_is_cut_too(owner, tiiny, box_on):
    tiiny.run(QWEN)
    async with talk(owner) as c:
        bg = asyncio.ensure_future(
            c.post(CHAT, json=box_chat("slowbody", stream=False), headers=BACKGROUND))
        await asyncio.sleep(0.1)
        mine = await within(c.post(CHAT, json=box_chat("owner", stream=False), headers=OWNER))
        cut = await within(bg)
    assert mine.status_code == 200
    assert cut.status_code == 503 and cut.json()["error"]["code"] == "owner_first"
    assert owner.state.boxes.gate("tiiny").snapshot()["owner_requests"] == 0


async def test_a_running_background_stream_ends_with_the_owner_first_error(
    owner, tiiny, box_on
):
    tiiny.run(QWEN)
    async with talk(owner) as c:
        bg = asyncio.ensure_future(c.post(CHAT, json=box_chat("slow"), headers=BACKGROUND))
        await asyncio.sleep(0.1)
        mine = await within(c.post(CHAT, json=box_chat("owner", stream=False), headers=OWNER))
        cut = await within(bg)
    assert mine.status_code == 200
    assert cut.status_code == 200 and b'"code": "owner_first"' in cut.content
    assert b'"content":"hi"' in cut.content, "what it said before the cut is kept"
    assert owner.state.boxes.gate("tiiny").snapshot()["owner_requests"] == 0


async def test_a_bench_request_without_the_header_waits_behind_an_owner_one(
    owner, tiiny, box_on
):
    tiiny.run(QWEN)
    async with talk(owner) as c:
        mine = asyncio.ensure_future(
            c.post(CHAT, json=box_chat("slow", stream=False), headers=OWNER))
        await asyncio.sleep(0.1)
        bench = asyncio.ensure_future(
            c.post(CHAT, json=box_chat("bench", stream=False), headers=bearer(EVALS_TOKEN)))
        await asyncio.sleep(0.2)
        assert not bench.done() and tiiny.chats() == ["slow"]
        # Only the owner's request marks the gate (its early mark and the lane's); a bench's
        # own would make it an owner request that waits at the box instead of in the gate.
        assert owner.state.boxes.gate("tiiny").snapshot()["owner_requests"] == 2
        tiiny.go.set()
        assert (await within(mine)).status_code == 200
        assert (await within(bench)).status_code == 200
    assert tiiny.chats() == ["slow", "bench"]


@pytest.mark.parametrize(
    ("token", "background"),
    [(TOKEN, False), (SURFACE_TOKEN, False), (EVALS_TOKEN, True), (SCHEDULER_TOKEN, True)],
)
async def test_only_the_evals_and_scheduler_principals_are_background(
    owner, tiiny, box_on, token, background
):
    tiiny.run(QWEN)
    gate = owner.state.boxes.gate("tiiny")
    async with talk(owner) as c:
        first = asyncio.ensure_future(
            c.post(CHAT, json=box_chat("slow", stream=False), headers=bearer(token)))
        await asyncio.sleep(0.1)
        held = gate.snapshot()
        tiiny.go.set()
        assert (await within(first)).status_code == 200
    assert held["background"] is background
    assert (held["owner_requests"] > 0) is not background


async def test_with_owner_first_off_a_running_background_call_is_not_cut(
    owner, tiiny, box_on, owner_first_on
):
    owner_first_on.write_text(json.dumps({"owner_first": False}))
    tiiny.run(QWEN)
    async with talk(owner) as c:
        bg = asyncio.ensure_future(
            c.post(CHAT, json=box_chat("slow", stream=False), headers=BACKGROUND))
        await asyncio.sleep(0.1)
        mine = asyncio.ensure_future(
            c.post(CHAT, json=box_chat("owner", stream=False), headers=OWNER))
        await asyncio.sleep(0.2)
        assert not bg.done() and not mine.done(), "the owner waits behind the running call"
        tiiny.go.set()
        assert (await within(bg)).status_code == 200
        assert (await within(mine)).status_code == 200
    assert tiiny.chats() == ["slow", "owner"]


async def test_a_background_request_still_waiting_for_the_box_gives_way_without_touching_it(
    owner, tiiny, box_on
):
    """2026-11-26: a bench request held its mark while it waited out the box's rest; the owner
    asked meanwhile, and the bench request reached the box first only to be cut there, and its
    empty turn cost the owner a full pause. It gives way before it is sent, and owes no rest."""
    box_on(pause_s=0.5)
    tiiny.run(QWEN)
    gate = owner.state.boxes.gate("tiiny")
    held = await gate.pace.take()  # the box is busy, or resting, when both arrive
    async with talk(owner) as c:
        bg = asyncio.ensure_future(
            c.post(CHAT, json=box_chat("bench", stream=False), headers=BACKGROUND))
        await asyncio.sleep(0.1)
        mine = asyncio.ensure_future(
            c.post(CHAT, json=box_chat("owner", stream=False), headers=OWNER))
        await asyncio.sleep(0.1)
        held()  # Pace.take's own release: no pause, so only the bench request's could delay
        cut = await within(bg)
        freed = asyncio.get_running_loop().time()
        assert (await within(mine)).status_code == 200
        waited = asyncio.get_running_loop().time() - freed
    assert cut.status_code == 503 and cut.json()["error"]["code"] == "owner_first"
    assert tiiny.chats() == ["owner"], "the bench request never reached the box"
    assert waited < 0.4, f"the owner waited {waited:.2f} s for a rest the box did not need"


async def test_after_a_long_background_call_the_owner_waits_only_his_share_of_the_rest(
    owner, tiiny, box_on
):
    box_on(rest_ratio=1.0, person_rest_ratio=0.1, person_rest_max_s=10)
    tiiny.run(QWEN)
    async with talk(owner) as c:
        bg = asyncio.ensure_future(
            c.post(CHAT, json=box_chat("slow", stream=False), headers=BACKGROUND))
        await asyncio.sleep(0.5)  # the box works 0.5 s, so it owes 0.5 s of rest
        tiiny.go.set()
        assert (await within(bg)).status_code == 200
        began = asyncio.get_running_loop().time()
        assert (await within(c.post(CHAT, json=box_chat("owner", stream=False),
                                    headers=OWNER))).status_code == 200  # fmt: skip
        waited = asyncio.get_running_loop().time() - began
    assert waited < 0.3, f"the owner waited {waited:.2f} s of a 0.5 s rest; his share is 0.05 s"
