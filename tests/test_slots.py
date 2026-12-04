"""llama.cpp KV-slot control: save around the proxy's own compaction, restore
on undoing one — a failed slot call never blocks the request it rides on."""

from __future__ import annotations

import json
from dataclasses import replace

import httpx
import pytest

from pronis_context.app import create_app
from pronis_context.slots import SlotClient, slot_filename, slot_id_for
from tests.conftest import TOKEN

CHAT = "/v1/chat/completions"
AUTH = {"x-hai-token": TOKEN, "x-hai-session": "chat-1"}


def payload(content: str) -> dict:
    return {"model": "qwen3", "stream": True, "messages": [{"role": "user", "content": content}]}


def test_slot_id_is_always_zero_at_the_default_single_slot():
    assert slot_id_for("any-session") == 0
    assert slot_id_for("another-session") == 0


def test_slot_id_is_deterministic_and_in_range_for_multiple_slots():
    ids = {slot_id_for(f"session-{i}", n_parallel=4) for i in range(20)}
    assert ids <= {0, 1, 2, 3}
    assert slot_id_for("same-session", n_parallel=4) == slot_id_for("same-session", n_parallel=4)


def test_slot_filename_is_stable_and_distinguishes_compactions():
    a = slot_filename("s1", 1)
    b = slot_filename("s1", 2)
    c = slot_filename("s2", 1)
    assert a == slot_filename("s1", 1)
    assert len({a, b, c}) == 3


async def test_save_and_restore_hit_the_right_slot_and_action():
    seen = []

    async def handler(request: httpx.Request) -> httpx.Response:
        await request.aread()
        seen.append((request.url.path, dict(request.url.params), json.loads(request.content)))
        return httpx.Response(200, json={"id_slot": 0})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    slots = SlotClient(client, "http://upstream.invalid:8080")

    saved = await slots.save("s1", "s1-1.bin")
    restored = await slots.restore("s1", "s1-1.bin")

    assert saved is True
    assert restored is True
    assert seen[0] == ("/slots/0", {"action": "save"}, {"filename": "s1-1.bin"})
    assert seen[1] == ("/slots/0", {"action": "restore"}, {"filename": "s1-1.bin"})
    await client.aclose()


async def test_a_slot_call_failure_is_reported_but_never_raises():
    async def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(500)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    slots = SlotClient(client, "http://upstream.invalid:8080")

    assert await slots.save("s1", "s1-1.bin") is False

    async def broken(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    client2 = httpx.AsyncClient(transport=httpx.MockTransport(broken))
    assert await SlotClient(client2, "http://upstream.invalid:8080").save("s1", "x") is False
    await client.aclose()
    await client2.aclose()


@pytest.fixture
def narrow_app(config, upstream):
    """An 8-token window: a handful of one-word turns crosses 80%, and enough of them
    fold five loose spans into a compaction — the trigger the slot save rides on."""
    return create_app(replace(config, window_tokens=8), httpx.AsyncClient(transport=upstream))


async def test_a_new_compaction_saves_the_slot_it_stands_on(narrow_app, upstream):
    transport = httpx.ASGITransport(app=narrow_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://ctx") as talk:
        for i in range(30):
            await talk.post(CHAT, json=payload(f"turn{i}"), headers=AUTH)

    view = narrow_app.state.scroll.view("chat-1")
    assert any(e["kind"] == "compaction" for e in view)
    saves = [r for r in upstream.slot_requests if r.url.params["action"] == "save"]
    assert saves
    assert saves[0].url.path == "/slots/0"
    filename = json.loads(saves[0].content)["filename"]
    assert filename.endswith(".bin")


async def test_restoring_a_compaction_restores_its_slot(narrow_app, upstream):
    transport = httpx.ASGITransport(app=narrow_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://ctx") as talk:
        for i in range(30):
            await talk.post(CHAT, json=payload(f"turn{i}"), headers=AUTH)
        (marker,) = [e for e in narrow_app.state.scroll.view("chat-1") if e["kind"] == "compaction"]

        await talk.post(
            f"/v1/context/compactions/{marker['compaction']}/restore",
            headers={"x-hai-token": TOKEN},
        )

    restores = [r for r in upstream.slot_requests if r.url.params["action"] == "restore"]
    assert restores
    assert restores[0].url.path == "/slots/0"
