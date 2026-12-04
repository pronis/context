"""The owner's chat is told which model answers it and where (objective 3, 2026-11-12).

Asked "What are you running on?", the assistant said OpenRouter and "not running locally":
the engine's prompt cannot know, since hai-context picks the lane after the engine asks. So
the lane stamps one line at the end of the first system message, on the engine's chat only.
Fake upstream, this process (`conftest.FakeUpstream`): no network, no credential.
"""

from __future__ import annotations

import json

from pronis_context.cloud import PASSTHROUGH_MODELS
from pronis_context.instructions import owner_where_line, stamp_system
from tests.conftest import TOKEN

CHAT = "/v1/chat/completions"
GGUF = "/models/Qwen3.6-35B-A3B-Q8_0.gguf"
SYSTEM = "You are the resident mind of one machine."


def body(model: str = "hai-local") -> dict:
    return {"model": model, "messages": [{"role": "system", "content": SYSTEM},
                                         {"role": "user", "content": "What are you running on?"}]}


async def ask(client, payload: dict, task: str = "", **extra: str) -> None:
    headers = {"authorization": f"Bearer {TOKEN}", "x-hai-session": "talk", **extra}
    if task:
        headers["x-hai-task"] = task
    await client.post(CHAT, json=payload, headers=headers)


async def test_the_chat_on_this_computer_is_told_the_loaded_model(client, upstream):
    upstream.props = {"model_path": GGUF}
    await ask(client, body())
    system = json.loads(upstream.requests[0].content)["messages"][0]["content"]
    assert system == SYSTEM + "\n\n" + owner_where_line(
        "Qwen3.6-35B-A3B-Q8_0", "the owner's own computer, this one")


async def test_a_cloud_model_says_the_conversation_leaves_the_box(client, upstream):
    await ask(client, body(PASSTHROUGH_MODELS[0]))
    (sent,) = upstream.cloud_bodies()
    system = sent["messages"][0]["content"]
    assert f"your model is {PASSTHROUGH_MODELS[0]}, running on a cloud service" in system
    assert "leaves the owner's computers" in system


async def test_the_gateways_other_jobs_are_left_as_they_came(client, upstream):
    upstream.props = {"model_path": GGUF}
    await ask(client, body(), task="coder-judge")
    await ask(client, {**body(), "messages": body()["messages"][1:]})
    await ask(client, body(), **{"x-hai-audience": "nobody"})
    firsts = [json.loads(r.content)["messages"][0]["content"] for r in upstream.requests]
    assert len(firsts) == 3
    assert not any("Where you run" in str(first) for first in firsts)


def test_stamp_system_adds_a_system_message_when_there_is_none_and_never_mutates():
    messages = [{"role": "user", "content": "hi"}]
    assert stamp_system(messages, "L") == [{"role": "system", "content": "L"}, *messages]
    listed = [{"role": "system", "content": [{"type": "text", "text": "S"}]}]
    assert stamp_system(listed, "L")[0]["content"][-1] == {"type": "text", "text": "L"}
    assert listed[0]["content"] == [{"type": "text", "text": "S"}]
    assert stamp_system([], "L") == []
