"""The owner's phone engine reaches the main engine's memory; lesson calls run beside a chat."""

from __future__ import annotations

import asyncio
import json
import tomllib
from dataclasses import replace

import httpx
import pytest

from context import guest_engines
from context.app import create_app
from context.guests import LESSON_HEADER, LESSON_MAX_TOKENS, create_guest_app
from tests.test_guest_door import CHAT, LOGIN, ModelServer, talk
from tests.test_guest_engines import FRIEND, StubOwner

PHONE_TOKEN = "phone-secret"


def test_only_the_owners_engine_learns_and_remembers():
    owner = tomllib.loads(guest_engines.toml_config(base="http://d/as/k", api_key="a", owner=True))
    assert owner["memory"] == {"enabled": True, "extract": False, "lessons": True,
                               "backend": "door", "facts_path": "http://d/as/k/v1/memory"}
    assert "remember" in owner["tools"]["enabled"]
    friend = tomllib.loads(guest_engines.toml_config(base="http://d/as/k", api_key="a"))
    assert "memory" not in friend and "remember" not in friend["tools"]["enabled"]


@pytest.fixture
def model() -> ModelServer:
    return ModelServer()


@pytest.fixture
def box(config, model, sharing_file):
    sharing_file.write_text(json.dumps(
        {"on": True, "models": ["model-a"], "guests": {FRIEND: {"daily_tokens": 1000}}}))
    asked: list[httpx.Request] = []

    def engine(request: httpx.Request) -> httpx.Response:
        asked.append(request)
        return httpx.Response(200, json={"added": True})

    config = replace(config, tokens={**config.tokens, "phone": PHONE_TOKEN})
    owner_app = create_app(config, httpx.AsyncClient(transport=model))
    app = create_guest_app(config, owner_app.state.gate, owner_app.state.client,
                           owner=StubOwner(),
                           memory_client=httpx.AsyncClient(transport=httpx.MockTransport(engine)))
    return app, asked


def engine_of(app, login: str, owner: bool) -> str:
    """A running engine's key, as `_start` registers it."""
    engines = app.state.engines
    engine = guest_engines.Engine(login, f"key-{login}", "api", 1, None, owner=owner)
    engines._engines[login], engines._by_key[engine.key] = engine, login
    return engine.key


async def test_the_owners_engine_reaches_the_memory_routes_and_nothing_else(box):
    app, asked = box
    key = engine_of(app, "boss@github", True)
    async with talk(app) as client:
        added = await client.post(f"/as/{key}/v1/memory/facts", json={"text": "t"})
        listed = await client.get(f"/as/{key}/v1/memory/facts")
        other = await client.post(f"/as/{key}/v1/memory/wrap/save", json={})
        huge = await client.post(f"/as/{key}/v1/memory/facts", content=b"x" * 70_000)
    assert (added.status_code, added.json(), listed.status_code) == (200, {"added": True}, 200)
    assert (other.status_code, huge.status_code) == (404, 413)
    assert [(r.method, str(r.url), r.headers["authorization"]) for r in asked] == [
        (method, "http://127.0.0.1:8000/v1/memory/facts", f"Bearer {PHONE_TOKEN}")
        for method in ("POST", "GET")
    ]
    assert json.loads(asked[0].content) == {"text": "t"}


@pytest.mark.parametrize("method, route", [
    ("GET", "facts"), ("POST", "facts"), ("POST", "facts/forget"), ("POST", "facts/clear"),
    ("POST", "lessons/settle"),
])
async def test_a_friend_never_reaches_the_owners_memory(box, method, route):
    app, asked = box
    key = engine_of(app, FRIEND, False)
    async with talk(app) as client:
        by_key = await client.request(method, f"/as/{key}/v1/memory/{route}", json={})
        by_login = await client.request(method, f"/v1/memory/{route}", json={}, headers=LOGIN)
    assert (by_key.status_code, by_login.status_code) == (404, 404)
    assert asked == []


def chat(content: str = "hi", **more) -> dict:
    return {"model": "model-a", "messages": [{"role": "user", "content": content}], **more}


async def test_a_chat_sent_during_a_lesson_call_is_served(box, model):
    app, _ = box
    marked = {**LOGIN, LESSON_HEADER: "1"}
    async with talk(app) as client:
        lesson = asyncio.ensure_future(
            client.post(CHAT, json=chat("slow", max_tokens=5000), headers=marked))
        while not model.chats:
            await asyncio.sleep(0.01)
        second = await client.post(CHAT, json=chat(), headers=marked)
        message = asyncio.ensure_future(client.post(CHAT, json=chat(), headers=LOGIN))
        await asyncio.sleep(0.05)
        model.go.set()
        answers = await asyncio.gather(lesson, message)
    assert (second.status_code, second.json()["error"]["code"]) == (429, "busy")
    assert [a.status_code for a in answers] == [200, 200]
    assert json.loads(model.chats[0].content)["max_tokens"] == LESSON_MAX_TOKENS


async def test_a_lesson_call_beside_a_running_chat_is_served_and_counted(box, model):
    app, _ = box
    async with talk(app) as client:
        message = asyncio.ensure_future(client.post(CHAT, json=chat("slow"), headers=LOGIN))
        while not model.chats:
            await asyncio.sleep(0.01)
        lesson = asyncio.ensure_future(client.post(
            CHAT, json=chat(tools=[{"type": "function", "function": {"name": "f"}}]),
            headers={**LOGIN, LESSON_HEADER: "1"}))
        await asyncio.sleep(0.05)
        model.go.set()
        first = sum((await message).json()["usage"].values())
        both = sum((await lesson).json()["usage"].values()) + first
    assert "tools" not in json.loads(model.chats[1].content)
    assert first > 0 and app.state.usage.spent_today(FRIEND) == both


async def test_a_marked_call_is_short_and_stops_at_the_daily_cap(box):
    app, _ = box
    marked = {**LOGIN, LESSON_HEADER: "1"}
    async with talk(app) as client:
        long = await client.post(CHAT, json=chat("x" * 70_000), headers=marked)
        app.state.usage.add(FRIEND, "model-a", 1000, 0)
        over = await client.post(CHAT, json=chat(), headers=marked)
    assert (long.status_code, over.json()["error"]["code"]) == (413, "daily_cap")


async def test_the_phone_is_told_when_the_main_engine_cannot_answer(config, model):
    async def ask(tokens: dict, answer) -> httpx.Response:
        set_up = replace(config, tokens=tokens)
        owner_app = create_app(set_up, httpx.AsyncClient(transport=model))
        memory = httpx.AsyncClient(transport=httpx.MockTransport(answer))
        app = create_guest_app(set_up, owner_app.state.gate, owner_app.state.client,
                               owner=StubOwner(), memory_client=memory)
        async with talk(app) as client:
            return await client.get(f"/as/{engine_of(app, 'boss@github', True)}/v1/memory/facts")

    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    plain = {k: v for k, v in config.tokens.items() if k != "phone"}
    both = {**plain, "phone": PHONE_TOKEN}
    assert (await ask(plain, down)).status_code == 503
    assert (await ask(both, down)).status_code == 502
    assert (await ask(both, lambda r: httpx.Response(403, json={}))).status_code == 403
