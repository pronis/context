"""A tool call the local model wrote as text comes back to the caller as a tool call, and
the record keeps what the model actually said."""

from __future__ import annotations

import json

import httpx
import pytest

from pronis_context import toolcalls
from pronis_context.auth import GATEWAY
from pronis_context.config import Config

CHAT = "/v1/chat/completions"
TOKENS = {GATEWAY: "tok-gateway"}
JSON = {"content-type": "application/json"}
TOOLS = [
    {"type": "function", "function": {"name": "system_status", "parameters": {
        "type": "object", "properties": {"part": {"type": "string"}}}}},
    {"type": "function", "function": {"name": "notify", "parameters": {
        "type": "object", "properties": {"text": {"type": "string"},
                                         "urgent": {"type": "boolean"}}}}},
]
# Live, 2026-11-03, hai-context exchange 2483: the owner's "what is the sync situation?"
LEAKED = ("<function=system_status>\n<parameter=part>\nsync\n</parameter>\n</function>\n"
          "</tool_call>\n")


def whole(content: str | None, **message) -> bytes:
    choice = {"index": 0, "message": {"role": "assistant", "content": content, **message},
              "finish_reason": "stop"}
    return json.dumps({"id": "chatcmpl-1", "model": "hai-local", "choices": [choice]}).encode()


def message_of(answer: bytes) -> dict:
    return json.loads(answer)["choices"][0]["message"]


OFFERED = toolcalls.offered({"tools": TOOLS})


def test_offered_reads_names_and_schemas():
    assert set(OFFERED) == {"system_status", "notify"}
    assert OFFERED["system_status"]["properties"]["part"] == {"type": "string"}


def test_the_live_leak_becomes_a_call():
    reply = json.loads(toolcalls.recover(whole(LEAKED), OFFERED))
    choice = reply["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["content"] == ""
    [call] = choice["message"]["tool_calls"]
    assert call["function"]["name"] == "system_status"
    assert json.loads(call["function"]["arguments"]) == {"part": "sync"}
    assert call["id"].startswith("call_")


def test_text_before_the_call_stays_content_and_arguments_follow_their_schema():
    text = ("Let me tell them.\n<tool_call>\n<function=notify>\n<parameter=text>\n42\n"
            "</parameter>\n<parameter=urgent>\ntrue\n</parameter>\n</function>\n</tool_call>")
    message = message_of(toolcalls.recover(whole(text), OFFERED))
    assert message["content"] == "Let me tell them."
    assert json.loads(message["tool_calls"][0]["function"]["arguments"]) == {
        "text": "42", "urgent": True}


def test_two_calls_in_a_row():
    text = LEAKED + ("<tool_call>\n<function=notify>\n<parameter=text>\nhi\n</parameter>\n"
                     "</function>\n</tool_call>")
    calls = message_of(toolcalls.recover(whole(text), OFFERED))["tool_calls"]
    assert [c["function"]["name"] for c in calls] == ["system_status", "notify"]


@pytest.mark.parametrize("answer", [
    whole("The sync is fine."),                                     # plain answer
    whole(LEAKED.replace("system_status", "rm_rf")),                # a tool nobody offered
    whole(LEAKED + "and then some prose"),                          # text after the call
    whole("Write `<function=system_status>` to call it."),          # a mention, no block
    whole(None, tool_calls=[{"id": "t", "type": "function",
                             "function": {"name": "notify", "arguments": "{}"}}]),
    b"not json",
])
def test_nothing_to_recover(answer):
    assert toolcalls.recover(answer, OFFERED) is None


def test_no_tools_offered_recovers_nothing():
    assert toolcalls.recover(whole(LEAKED), {}) is None


# --- through the proxy ------------------------------------------------------------------


@pytest.fixture
def config(tmp_path) -> Config:
    return Config(upstream="http://upstream.invalid:8080", tokens=TOKENS,
                  db_path=tmp_path / "transcripts.sqlite3")


async def ask(client, body: dict) -> httpx.Response:
    return await client.post(CHAT, json=body, headers={
        "Authorization": f"Bearer {TOKENS[GATEWAY]}", "x-hai-session": "s-toolcalls"})


def body(**extra) -> dict:
    return {"model": "hai-local", "stream": False, "tools": TOOLS,
            "messages": [{"role": "user", "content": "what is the sync situation?"}], **extra}


async def test_the_caller_gets_the_call_and_the_record_keeps_the_text(client, upstream, app):
    upstream.chat_queue = [(200, whole(LEAKED), JSON)]
    response = await ask(client, body())
    assert response.status_code == 200
    [call] = response.json()["choices"][0]["message"]["tool_calls"]
    assert call["function"]["name"] == "system_status"
    [row] = app.state.store.exchanges()
    assert message_of(row["response_body"])["content"] == LEAKED
    assert row["error"] == "a tool call written as text, made a call"


async def test_a_reply_without_tools_passes_through_untouched(client, upstream):
    upstream.chat_queue = [(200, whole(LEAKED), JSON)]
    response = await ask(client, {k: v for k, v in body().items() if k != "tools"})
    assert message_of(response.content)["content"] == LEAKED
