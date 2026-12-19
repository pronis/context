"""Thinking per lane (DECISIONS D.22, answered in D.110): the owner's `thinking.json`
turns the local model's thinking on for the chat or research, a caller that names
`enable_thinking` keeps it, and a reply that thinking left empty is asked again once
with thinking off — whole or streamed — against a fake upstream."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from context import thinking
from context.auth import GATEWAY, SURFACE
from context.config import Config
from context.store import TranscriptStore

CHAT = "/v1/chat/completions"
TOKENS = {GATEWAY: "tok-gateway", SURFACE: "tok-surface", "research": "tok-research"}
JSON = {"content-type": "application/json"}
SSE = {"content-type": "text/event-stream"}


def whole(content: str, reasoning: str = "") -> bytes:
    message = {"role": "assistant", "content": content}
    if reasoning:
        message["reasoning_content"] = reasoning
    choice = {"index": 0, "message": message, "finish_reason": "stop"}
    return json.dumps({"id": "chatcmpl-1", "model": "hai-local", "choices": [choice]}).encode()


def sse(*deltas: dict, finish: str = "stop") -> bytes:
    lines = [
        "data: " + json.dumps({"id": "chatcmpl-s", "model": "hai-local",
                               "choices": [{"index": 0, "delta": d, "finish_reason": None}]})
        for d in deltas
    ]
    last = {"index": 0, "delta": {}, "finish_reason": finish}
    lines.append("data: " + json.dumps({"id": "chatcmpl-s", "model": "hai-local",
                                        "choices": [last]}))
    lines.append("data: [DONE]")
    return ("\n\n".join(lines) + "\n\n").encode()


def streamed_text(raw: bytes) -> str:
    out = []
    for line in raw.decode().splitlines():
        data = line.removeprefix("data: ").strip()
        if not line.startswith("data: ") or data == "[DONE]":
            continue
        for choice in json.loads(data)["choices"]:
            out.append(choice["delta"].get("content") or "")
    return "".join(out)


def switch(path, **lanes) -> None:
    path.write_text(json.dumps(lanes))


@pytest.fixture
def config(tmp_path) -> Config:
    return Config(upstream="http://upstream.invalid:8080", tokens=TOKENS,
                  db_path=tmp_path / "transcripts.sqlite3")


async def ask(client, who: str, body: dict, task: str | None = None) -> httpx.Response:
    headers = {"Authorization": f"Bearer {TOKENS[who]}", "x-pronis-session": f"s-{who}-{task}"}
    if task:
        headers["x-pronis-task"] = task
    return await client.post(CHAT, json=body, headers=headers)


def body(stream: bool = False, **extra) -> dict:
    return {"model": "hai-local", "stream": stream,
            "messages": [{"role": "user", "content": "what is 17*23?"}], **extra}


def sent(upstream, index: int = 0) -> dict:
    return json.loads(upstream.requests[index].content)


# --- the settings file and the lanes ---------------------------------------------------


def test_no_settings_file_is_every_lane_off(thinking_file):
    assert not thinking_file.exists()
    assert thinking.switched_on() == frozenset()


def test_a_corrupt_settings_file_is_off_and_logged(thinking_file, caplog):
    thinking_file.write_text("{not json")
    assert thinking.switched_on() == frozenset()
    assert "unreadable" in caplog.text


@pytest.mark.parametrize("raw", ['["chat"]', '{"chat": "true", "research": 1}', '"on"'])
def test_only_a_literal_true_switches_a_lane_on(thinking_file, raw):
    thinking_file.write_text(raw)
    assert thinking.switched_on() == frozenset()


def test_each_lane_switches_on_alone(thinking_file):
    switch(thinking_file, chat=True, research=False, voice=True)
    assert thinking.switched_on() == {"chat"}


@pytest.mark.parametrize(("who", "task", "lane"), [
    (GATEWAY, "", "chat"),                  # the engine: Talk panel and voice
    (SURFACE, "chat", "chat"),              # the compose box's one-completion switch
    ("research", "research", "research"),
    (GATEWAY, "research", "research"),      # the vault's research, on the gateway's token
    (GATEWAY, "coder-judge", None),         # the gateway's other callers name their task
    (SURFACE, "", None),                    # the brief, the inbox, the sources
    (SURFACE, "morning", None),
    ("scheduler", "", None),
    ("evals", "", None),
])
def test_lane_of(who, task, lane):
    assert thinking.lane_of(who, task) == lane


def test_turn_on_keeps_a_callers_own_choice_and_its_other_kwargs(thinking_file):
    switch(thinking_file, chat=True)
    named = {"chat_template_kwargs": {"enable_thinking": False}}
    assert not thinking.turn_on(named, GATEWAY, "")
    assert named == {"chat_template_kwargs": {"enable_thinking": False}}

    other = {"chat_template_kwargs": {"keep": 1}}
    assert thinking.turn_on(other, GATEWAY, "")
    assert other["chat_template_kwargs"] == {"keep": 1, "enable_thinking": True}


@pytest.mark.parametrize(("answer", "empty"), [
    (whole("", "the answer is 391"), True),
    (whole("  \n", "thinking"), True),
    (json.dumps({"choices": []}).encode(), True),
    (whole("391"), False),
    (json.dumps({"choices": [{"message": {"content": "", "tool_calls": [{"id": "t"}]}}]}).encode(),
     False),
    (b'{"error": {"message": "busy"}}', False),
    (b"not json", False),
])
def test_empty_reply(answer, empty):
    assert thinking.empty_reply(answer) is empty


def test_stream_watch_waits_for_content_or_a_tool_call():
    watch = thinking.StreamWatch()
    for line in sse({"reasoning_content": "hmm"}, {"content": " "}).decode().splitlines():
        watch.feed(line)
    assert not watch.said_something
    assert watch.reply_id == "chatcmpl-s"
    watch.feed('data: {"choices":[{"delta":{"tool_calls":[{"index":0}]}}]}')
    assert watch.said_something


def test_as_stream_reads_back_as_the_text():
    raw = thinking.as_stream("391", "id-1", "hai-local")
    assert streamed_text(raw) == "391"
    assert raw.endswith(b"data: [DONE]\n\n")


# --- through the proxy -----------------------------------------------------------------


async def test_switch_off_forwards_the_body_without_the_field(client, upstream):
    upstream.chat_queue = [(200, whole("391"), JSON)]
    response = await ask(client, GATEWAY, body())
    assert response.json()["choices"][0]["message"]["content"] == "391"
    assert "chat_template_kwargs" not in sent(upstream)


async def test_switch_on_turns_thinking_on_for_the_engine_chat(client, upstream, thinking_file):
    switch(thinking_file, chat=True)
    upstream.chat_queue = [(200, whole("391", "17*23"), JSON)]
    response = await ask(client, GATEWAY, body())
    assert response.json()["choices"][0]["message"]["content"] == "391"
    assert sent(upstream)["chat_template_kwargs"] == {"enable_thinking": True}
    assert len(upstream.requests) == 1


async def test_chat_switch_leaves_research_and_the_json_lanes_alone(
        client, upstream, thinking_file):
    switch(thinking_file, chat=True)
    upstream.chat_queue = [(200, whole("{}"), JSON)]
    await ask(client, "research", body(), task="research")
    await ask(client, SURFACE, body(), task="morning")
    await ask(client, GATEWAY, body(), task="coder-judge")
    await ask(client, GATEWAY, body(chat_template_kwargs={"enable_thinking": False}))
    assert [sent(upstream, i).get("chat_template_kwargs") for i in range(4)] == [
        None, None, None, {"enable_thinking": False}]


async def test_research_switch_reaches_research_only(client, upstream, thinking_file):
    switch(thinking_file, research=True)
    upstream.chat_queue = [(200, whole("{}"), JSON)]
    await ask(client, "research", body(), task="research")
    await ask(client, GATEWAY, body())
    assert sent(upstream, 0)["chat_template_kwargs"] == {"enable_thinking": True}
    assert "chat_template_kwargs" not in sent(upstream, 1)


async def test_an_empty_whole_reply_is_asked_again_without_thinking(
        client, upstream, thinking_file, config):
    switch(thinking_file, chat=True)
    upstream.chat_queue = [(200, whole("", "391, unclosed"), JSON), (200, whole("391"), JSON)]

    response = await ask(client, GATEWAY, body())

    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "391"
    assert len(upstream.requests) == 2
    retry = sent(upstream, 1)
    assert retry["chat_template_kwargs"] == {"enable_thinking": False}
    assert retry["stream"] is False
    assert retry["messages"] == sent(upstream, 0)["messages"]
    # Both answers kept as they came, the first one marked as retried.
    rows = TranscriptStore(config.db_path).exchanges()
    bodies = [row["response_body"] for row in rows]
    assert any(b and b"391, unclosed" in b for b in bodies)
    assert any(row["error"] and "asked again" in row["error"] for row in rows)


async def test_a_retry_that_is_empty_too_hands_back_the_first_answer(
        client, upstream, thinking_file):
    switch(thinking_file, chat=True)
    upstream.chat_queue = [(200, whole("", "first"), JSON), (200, whole("", "second"), JSON)]
    response = await ask(client, GATEWAY, body())
    assert response.json()["choices"][0]["message"]["reasoning_content"] == "first"
    assert len(upstream.requests) == 2  # one retry, never more


async def test_no_retry_when_the_caller_turned_thinking_on_itself(client, upstream):
    upstream.chat_queue = [(200, whole("", "mine"), JSON)]
    await ask(client, GATEWAY, body(chat_template_kwargs={"enable_thinking": True}))
    assert len(upstream.requests) == 1


async def test_an_empty_streamed_reply_is_replaced_by_the_retry(client, upstream, thinking_file):
    switch(thinking_file, chat=True)
    upstream.chat_queue = [
        (200, sse({"reasoning_content": "17*23 is"}, {"reasoning_content": " 391"}), SSE),
        (200, whole("391"), JSON),
    ]

    response = await ask(client, GATEWAY, body(stream=True))

    raw = response.content
    assert streamed_text(raw) == "391"
    assert b"reasoning_content" not in raw  # the held-back stream never reached the caller
    assert raw.count(b"data: [DONE]") == 1
    assert len(upstream.requests) == 2
    assert sent(upstream, 1)["stream"] is False


async def test_a_streamed_reply_that_answers_passes_through_whole(
        client, upstream, thinking_file):
    switch(thinking_file, chat=True)
    original = sse({"reasoning_content": "hmm"}, {"content": "39"}, {"content": "1"})
    upstream.chat_queue = [(200, original, SSE)]

    response = await ask(client, GATEWAY, body(stream=True))

    assert response.content == original
    assert len(upstream.requests) == 1


async def test_a_streamed_tool_call_is_an_answer(client, upstream, thinking_file):
    switch(thinking_file, chat=True)
    original = sse({"tool_calls": [{"index": 0, "id": "t", "function": {"name": "x"}}]},
                   finish="tool_calls")
    upstream.chat_queue = [(200, original, SSE)]
    response = await ask(client, GATEWAY, body(stream=True))
    assert response.content == original
    assert len(upstream.requests) == 1


async def test_a_failed_streamed_retry_hands_back_the_original_stream(
        client, upstream, thinking_file):
    switch(thinking_file, chat=True)
    original = sse({"reasoning_content": "unclosed"})
    upstream.chat_queue = [(200, original, SSE), (503, b'{"error":"busy"}', JSON)]
    response = await ask(client, GATEWAY, body(stream=True))
    assert response.content == original
    assert len(upstream.requests) == 2


# --- the chat lane's whole reply, read as a stream ---------------------------------------


async def test_gather_reports_how_far_the_model_has_read_the_prompt():
    # The shape llama-server answered with on the laptop, 2026-11-05.
    frames = [{"prompt_progress": {"total": 12510, "cache": 0, "processed": p, "time_ms": 1}}
              for p in (0, 2054, 12510)]

    async def lines():
        for frame in frames:
            yield "data: " + json.dumps(frame)
        for line in sse({"content": "ok"}).decode().splitlines():
            yield line

    read: list[int] = []
    reply = json.loads(await thinking.gather(lines(), lambda piece: None, read.append))
    assert read == [0, 16, 100]
    assert reply["choices"][0]["message"]["content"] == "ok"


async def test_gather_puts_a_stream_back_as_the_whole_reply():
    pieces: list[str] = []

    async def lines():
        for line in sse({"reasoning_content": "hm"}, {"reasoning_content": "m"},
                        {"content": "39"}, {"content": "1"}).decode().splitlines():
            yield line

    message = json.loads(await thinking.gather(lines(), pieces.append))["choices"][0]
    assert pieces == ["hm", "m"]
    assert message["message"]["content"] == "391"
    assert message["message"]["reasoning_content"] == "hmm"
    assert message["finish_reason"] == "stop"


async def test_gather_joins_a_tool_call_written_in_pieces():
    async def lines():
        for line in sse(
            {"tool_calls": [{"index": 0, "id": "t",
                             "function": {"name": "calc", "arguments": ""}}]},
            {"tool_calls": [{"index": 0, "function": {"arguments": '{"a"'}}]},
            {"tool_calls": [{"index": 0, "function": {"arguments": ": 1}"}}]},
            finish="tool_calls",
        ).decode().splitlines():
            yield line

    choice = json.loads(await thinking.gather(lines(), lambda _: None))["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["tool_calls"] == [{
        "type": "function", "id": "t", "function": {"name": "calc", "arguments": '{"a": 1}'},
    }]


async def test_an_error_in_the_stream_is_a_failure_not_an_empty_reply():
    async def lines():
        yield 'data: {"error": {"code": 500, "message": "device lost"}}'

    with pytest.raises(thinking.StreamFailed, match="device lost"):
        await thinking.gather(lines(), lambda _: None)


async def test_the_engine_chat_is_streamed_upstream_and_handed_back_whole(
        client, upstream, thinking_file):
    switch(thinking_file, chat=True)
    upstream.chat_queue = [
        (200, sse({"reasoning_content": "hmm"}, {"content": "391"}), SSE)]

    response = await ask(client, GATEWAY, body())

    assert sent(upstream)["stream"] is True
    assert response.headers["content-type"].startswith("application/json")
    assert response.json()["choices"][0]["message"]["content"] == "391"


async def test_a_gathered_empty_reply_is_still_asked_again(client, upstream, thinking_file):
    switch(thinking_file, chat=True)
    upstream.chat_queue = [
        (200, sse({"reasoning_content": "unclosed"}), SSE),
        (200, whole("391"), JSON),
    ]
    response = await ask(client, GATEWAY, body())
    assert response.json()["choices"][0]["message"]["content"] == "391"
    assert sent(upstream, 1)["stream"] is False


async def test_the_json_lanes_stay_whole_upstream(client, upstream):
    upstream.chat_queue = [(200, whole("{}"), JSON)]
    await ask(client, GATEWAY, body(), task="dream")
    assert sent(upstream)["stream"] is False


async def test_reasoning_is_published_to_the_cockpits_stream(app, client, upstream):
    upstream.chat_queue = [(200, sse({"reasoning_content": "hmm"}, {"content": "ok"}), SSE)]
    async with app.state.reasoning.subscribe() as queue:
        await ask(client, GATEWAY, body())
        event = queue.get_nowait()
    assert event["event"] == "reasoning"
    assert event["data"]["delta"] == "hmm"


@pytest.mark.parametrize(("token", "status"), [
    (None, 401), ("wrong", 401), (TOKENS[GATEWAY], 403), (TOKENS["research"], 403),
])
async def test_only_the_cockpit_reads_the_reasoning(client, token, status):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    response = await client.get("/v1/chat/reasoning", headers=headers)
    assert response.status_code == status


class HeldReply(httpx.AsyncByteStream):
    """A reply llama-server is still writing: one piece of thinking, then nothing."""

    def __init__(self) -> None:
        self.closed = False
        self.writing = asyncio.Event()

    async def __aiter__(self):
        yield sse({"reasoning_content": "hmm"}).split(b"\n\n")[0] + b"\n\n"
        self.writing.set()
        await asyncio.Event().wait()

    async def aclose(self) -> None:
        self.closed = True


async def stop(client, who: str = SURFACE) -> httpx.Response:
    headers = {"Authorization": f"Bearer {TOKENS[who]}"}
    return await client.post("/v1/chat/stop", headers=headers)


async def stop_once_held(client) -> dict:
    for _ in range(200):
        stopped = (await stop(client)).json()
        if stopped["stopped"]:
            return stopped
        await asyncio.sleep(0.01)
    raise AssertionError("no chat call was ever held")


@pytest.mark.parametrize(("token", "status"), [
    (None, 401), ("wrong", 401), (TOKENS[GATEWAY], 403), (TOKENS["research"], 403),
])
async def test_only_the_cockpit_stops_a_chat(client, token, status):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    assert (await client.post("/v1/chat/stop", headers=headers)).status_code == status


async def test_stop_answers_with_nothing_running(client):
    assert (await stop(client)).json() == {"stopped": 0}


async def test_stop_cuts_a_call_still_waiting_for_its_first_token(client, upstream, config):
    # llama-server sends headers at the first token: 40 to 56 s of prompt processing.
    real = upstream.handle_async_request

    async def waits_forever(request):
        if request.url.path != CHAT:
            return await real(request)
        await asyncio.Event().wait()

    upstream.handle_async_request = waits_forever
    call = asyncio.create_task(ask(client, GATEWAY, body()))
    await stop_once_held(client)
    # Never a 5xx or a dropped connection: the engine's SDK retries those, which would
    # start a new model call after Stop.
    assert (await asyncio.wait_for(call, 2)).status_code == 499
    row = TranscriptStore(config.db_path).exchanges()[-1]
    assert (row["status"], row["error"]) == (499, "stopped")


async def test_stop_cuts_a_call_mid_reply_and_frees_the_model(client, upstream, config):
    held = HeldReply()

    real = upstream.handle_async_request

    async def writes_forever(request):
        if request.url.path != CHAT:
            return await real(request)
        return httpx.Response(200, headers=SSE, stream=held)

    upstream.handle_async_request = writes_forever
    call = asyncio.create_task(ask(client, GATEWAY, body()))
    # Mid-reply means the model has begun writing: a Stop that lands while the send is still
    # queued in its task cuts a call that opened nothing, so there is no upstream to close.
    await asyncio.wait_for(held.writing.wait(), 2)
    await stop_once_held(client)
    assert (await asyncio.wait_for(call, 2)).status_code == 499
    assert held.closed, "the cut never reached llama-server"
    upstream.handle_async_request = real
    upstream.chat_queue = [(200, sse({"content": "391"}), SSE)]
    assert (await asyncio.wait_for(ask(client, GATEWAY, body()), 2)).status_code == 200


async def test_stop_cuts_a_streamed_reply_and_frees_the_model(client, upstream):
    # The engine's agent asks with stream on, which no lane's stream read could be cut in:
    # a Talk turn's call to the other box's Tiiny ran 74 s past Stop (2026-11-18).
    held = HeldReply()
    real = upstream.handle_async_request

    async def writes_forever(request):
        if request.url.path != CHAT:
            return await real(request)
        return httpx.Response(200, headers=SSE, stream=held)

    upstream.handle_async_request = writes_forever
    call = asyncio.create_task(ask(client, GATEWAY, body(stream=True)))
    assert (await stop_once_held(client)) == {"stopped": 1}
    await asyncio.wait_for(call, 2)
    assert held.closed, "the cut never reached the model server"


async def test_stop_leaves_the_other_lanes_running(client, upstream):
    release = asyncio.Event()
    real = upstream.handle_async_request

    async def held(request):
        if request.url.path == CHAT:
            await release.wait()
        return await real(request)

    upstream.handle_async_request = held
    call = asyncio.create_task(ask(client, "research", body(), task="research"))
    await asyncio.sleep(0.05)
    assert (await stop(client)).json() == {"stopped": 0}
    release.set()
    assert (await asyncio.wait_for(call, 2)).status_code == 200


async def test_event_stream_lines_split_only_where_the_wire_format_allows():
    """JSON may hold U+2028 and U+0085 raw; a line break inside a frame cuts a token off."""
    wire = 'data: {"c":"a b\u0085c"}\r\nx\ry\n\nlast'.encode()

    class Body:
        async def aiter_bytes(self):
            for byte in wire:  # one byte at a time: CRLF and UTF-8 split across reads
                yield bytes([byte])

    lines = [line async for line in thinking.sse_lines(Body())]
    assert lines == ['data: {"c":"a b\u0085c"}', "x", "y", "", "last"]


@pytest.mark.parametrize("pieces, expected", [
    ([b"a\r", b"\n", b"\nb"], ["a", "", "b"]),  # CRLF across reads, then an empty line
    ([b"a\r", b"", b"b\r"], ["a", "b"]),  # a lone CR ends a line, also last of all
    ([b"\xc3", b"\xa9\n\xff"], ["é", "�"]),  # split and broken UTF-8
])
async def test_event_stream_lines_across_reads_match_the_wire_format(pieces, expected):
    class Body:
        async def aiter_bytes(self):
            for piece in pieces:
                yield piece

    assert [line async for line in thinking.sse_lines(Body())] == expected


async def test_a_long_line_read_in_small_pieces_costs_linear_time():
    """A whole JSON reply is one line; splitting it again on every read was quadratic."""
    body = b"x" * 1_000_000 + b"\n"

    class Body:
        async def aiter_bytes(self):
            for start in range(0, len(body), 16):
                yield body[start : start + 16]

    began = asyncio.get_running_loop().time()
    assert [len(line) async for line in thinking.sse_lines(Body())] == [1_000_000]
    assert asyncio.get_running_loop().time() - began < 2  # the quadratic split took 209 s
