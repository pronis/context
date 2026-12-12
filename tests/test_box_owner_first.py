"""The owner goes first on a box (D.166): a bench's request is background without the header,
and an owner request arriving while a background one runs cuts it. A cut call that has sent its
caller nothing is queued behind the owner and sent again once he is done, as often as he comes
back; a stream cut after it began ends with an `owner_first` error the caller can retry."""

# ruff: noqa: F811 (the fixtures come from test_box_lane and are named in the signatures)
from __future__ import annotations

import asyncio
import json
from dataclasses import replace

import httpx
import pytest

from context import boxes
from context.app import create_app
from context.auth import GATEWAY, SURFACE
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

BACKGROUND = {**OWNER, "x-pronis-priority": "background"}
EVALS_TOKEN = "evals-only-secret"
SCHEDULER_TOKEN = "scheduler-only-secret"
SURFACE_TOKEN = "surface-only-secret"
OMP_TOKEN = "omp-only-secret"
RESEARCH_TOKEN = "research-only-secret"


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
        if sent and sent.get("stream") and sent["messages"][-1]["content"] == "slowfirst":
            self.seen.append(request)  # headers now, the first frame only after `go`

            async def frames():
                await self.go.wait()
                yield b'data: {"choices":[{"delta":{"content":"late"}}]}\n\ndata: [DONE]\n\n'

            return httpx.Response(200, headers={"content-type": "text/event-stream"},
                                  content=frames())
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
              "scheduler": SCHEDULER_TOKEN, "omp": OMP_TOKEN,
              "research": RESEARCH_TOKEN}  # fmt: skip
    client = httpx.AsyncClient(transport=Net(llama, tiiny))
    return create_app(replace(config, tokens=tokens), client)


async def until(ready) -> None:
    while not ready():
        await asyncio.sleep(0.01)


def bearer(token: str) -> dict:
    return {"authorization": f"Bearer {token}"}


async def test_a_cut_background_call_waits_behind_each_owner_request_then_is_sent_again(
    owner, tiiny, box_on
):
    """The owner's choice (2026-11-29): a cut lane call queues behind his chat, and another
    chat of his takes priority again. The caller only waits; it never sees the cut."""
    tiiny.run(QWEN)
    gate = owner.state.boxes.gate("tiiny")
    async with talk(owner) as c:
        bg = asyncio.ensure_future(
            c.post(CHAT, json=box_chat("slow", stream=False), headers=BACKGROUND))
        for sent in (1, 2):
            await within(until(lambda n=sent: tiiny.chats().count("slow") == n))
            assert gate.snapshot()["background"]
            mine = await within(c.post(CHAT, json=box_chat("owner", stream=False),
                                       headers=OWNER))  # fmt: skip
            assert mine.status_code == 200 and not bg.done()
        await within(until(lambda: tiiny.chats().count("slow") == 3))
        tiiny.go.set()
        answer = await within(bg)
    assert answer.status_code == 200
    assert tiiny.chats() == ["slow", "owner", "slow", "owner", "slow"]
    assert [r["error"] for r in owner.state.store.exchanges() if r["error"]] == \
        ["owner_first", "owner_first"]  # fmt: skip
    assert gate.snapshot()["owner_requests"] == 0 and not gate.snapshot()["background"]


async def test_a_background_reply_cut_while_its_body_is_read_is_sent_again(owner, tiiny, box_on):
    tiiny.run(QWEN)
    async with talk(owner) as c:
        bg = asyncio.ensure_future(
            c.post(CHAT, json=box_chat("slowbody", stream=False), headers=BACKGROUND))
        await within(until(lambda: tiiny.chats() == ["slowbody"]))
        mine = await within(c.post(CHAT, json=box_chat("owner", stream=False), headers=OWNER))
        await within(until(lambda: tiiny.chats().count("slowbody") == 2))
        tiiny.go.set()
        answer = await within(bg)
    assert mine.status_code == 200
    assert answer.status_code == 200 and answer.json()["choices"][0]["message"]["content"] == "late"
    assert owner.state.boxes.gate("tiiny").snapshot()["owner_requests"] == 0


async def test_a_background_stream_cut_before_its_first_frame_ends_with_nothing_said(
    owner, tiiny, box_on
):
    """omp replays a turn that failed with a retryable error only while nothing of it was
    shown: an empty cut stream is retried (omp 19.1.0, 2026-11-29), and the retry queues."""
    tiiny.run(QWEN)
    async with talk(owner) as c:
        bg = asyncio.ensure_future(c.post(CHAT, json=box_chat("slowfirst"), headers=BACKGROUND))
        await within(until(lambda: tiiny.chats() == ["slowfirst"]))
        mine = await within(c.post(CHAT, json=box_chat("owner", stream=False), headers=OWNER))
        cut = await within(bg)
    assert mine.status_code == 200
    assert cut.status_code == 200 and cut.content == boxes.OWNER_FIRST_FRAME
    error = json.loads(cut.content.split(b"\n")[0].removeprefix(b"data: "))["error"]
    assert error["code"] == "owner_first" and error["type"] == "server_error"
    assert error["message"].startswith("503 service unavailable"), "omp's retryable wording"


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
    assert cut.content.endswith(boxes.OWNER_FIRST_FRAME)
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
    ("token", "marks", "background"),
    [(TOKEN, {}, False), (SURFACE_TOKEN, {}, False), (RESEARCH_TOKEN, {}, False),
     (EVALS_TOKEN, {}, True), (SCHEDULER_TOKEN, {}, True),
     # omp is the coding lane's and the owner's own terminal's: unmarked, it waits.
     (OMP_TOKEN, {}, True), (OMP_TOKEN, {"x-pronis-priority": "owner"}, False),
     (SURFACE_TOKEN, {"x-pronis-priority": "background"}, True)],
)
async def test_only_a_person_principal_or_the_owner_mark_counts_as_the_owner_on_the_box(
    owner, tiiny, box_on, token, marks, background
):
    tiiny.run(QWEN)
    gate = owner.state.boxes.gate("tiiny")
    async with talk(owner) as c:
        first = asyncio.ensure_future(
            c.post(CHAT, json=box_chat("slow", stream=False),
                   headers={**bearer(token), **marks}))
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


async def test_a_background_request_waiting_for_the_box_gives_way_and_is_sent_after(
    owner, tiiny, box_on
):
    """2026-11-26: a bench request held its mark while it waited out the box's rest; the owner
    asked meanwhile, and the bench request reached the box first only to be cut there, and its
    empty turn cost the owner a full pause. It gives way before it is sent, owes no rest, and is
    sent once the owner is answered."""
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
        freed = asyncio.get_running_loop().time()
        assert (await within(mine)).status_code == 200
        waited = asyncio.get_running_loop().time() - freed
        assert tiiny.chats()[0] == "owner", "the bench request did not reach the box first"
        assert (await within(bg)).status_code == 200
    assert tiiny.chats() == ["owner", "bench"]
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
