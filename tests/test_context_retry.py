"""B3: one compacted retry on an upstream context-length error, then a loud failure
with the per-section breakdown instead of the raw upstream text — against a fake
upstream that answers a first call with a context-length rejection and a fake tool
set the retry must actually shrink."""

from __future__ import annotations

import json

import pytest

from context.config import DEFAULT_WINDOW_TOKENS
from context.retry import compact_body, is_context_length_error
from context.tokenjuice import MARKER_RE, JuiceStash
from tests.conftest import TOKEN

CHAT = "/v1/chat/completions"
AUTH = {"x-pronis-token": TOKEN}
CONTEXT_ERROR_BODY = json.dumps(
    {"error": {"message": "the request exceeds the available context size, try increasing it"}}
).encode()
OTHER_ERROR_BODY = json.dumps({"error": {"message": "invalid request: malformed json"}}).encode()
SUCCESS_BODY = json.dumps(
    {"model": "qwen3", "choices": [{"message": {"role": "assistant", "content": "fits now"}}]}
).encode()

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "vault__search",
            "description": "Search the owner's vault for notes.\nMore detail nobody needs.",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
        },
    }
]


def chat_body(tool_output: str) -> dict:
    return {
        "model": "qwen3",
        "stream": False,
        "tools": TOOLS,
        "messages": [
            {"role": "system", "content": "you are an assistant"},
            {"role": "tool", "content": tool_output},
            {"role": "user", "content": "please search the vault for x"},
        ],
    }


# --- pure functions -----------------------------------------------------------------


def test_is_context_length_error_matches_known_wording():
    assert is_context_length_error(400, CONTEXT_ERROR_BODY)
    assert is_context_length_error(413, b'{"message": "maximum context exceeded"}')


def test_is_context_length_error_rejects_other_errors_and_statuses():
    assert not is_context_length_error(400, OTHER_ERROR_BODY)
    assert not is_context_length_error(500, CONTEXT_ERROR_BODY)


def test_compact_body_squeezes_tool_messages_regardless_of_size(tmp_path):
    stash = JuiceStash(tmp_path / "juice.sqlite3")
    # Short of TokenJuice's own floor, but long enough that a squeezed preview is
    # still smaller than the raw text — the case this retry path exists for.
    tool_output = "short tool output, well under any normal floor. " * 15
    body = json.dumps(chat_body(tool_output)).encode()
    out = json.loads(compact_body(body, stash))
    tool_message = next(m for m in out["messages"] if m["role"] == "tool")
    assert MARKER_RE.search(tool_message["content"])
    assert len(tool_message["content"].encode()) < len(tool_output.encode())


def test_compact_body_strips_tool_schemas_to_name_and_line(tmp_path):
    stash = JuiceStash(tmp_path / "juice.sqlite3")
    body = json.dumps(chat_body("x")).encode()
    out = json.loads(compact_body(body, stash))
    tool = next(t for t in out["tools"] if t["function"]["name"] == "vault__search")
    assert "parameters" not in tool["function"]
    assert tool["function"]["description"] == "Search the owner's vault for notes."


def test_compact_body_offers_the_fetch_tool_once_something_was_squeezed(tmp_path):
    stash = JuiceStash(tmp_path / "juice.sqlite3")
    tool_output = "short tool output, well under any normal floor. " * 15
    body = json.dumps(chat_body(tool_output)).encode()
    out = json.loads(compact_body(body, stash))
    names = {t["function"]["name"] for t in out["tools"]}
    assert "fetch_artifact" in names


def test_compact_body_on_non_json_or_no_messages_is_a_no_op():
    assert compact_body(b"not json", None) == b"not json"
    assert json.loads(compact_body(b'{"model": "x"}', None)) == {"model": "x"}


def test_compact_body_never_grows_a_body_of_short_tool_results(tmp_path):
    stash = JuiceStash(tmp_path / "juice.sqlite3")
    messages = [{"role": "tool", "content": f"short result {i}"} for i in range(20)]
    body = json.dumps({"messages": messages}).encode()

    out = compact_body(body, stash)

    assert len(out) <= len(body)


# --- through the real proxy against a fake upstream ---------------------------------


@pytest.fixture
def upstream_with_queue(upstream):
    return upstream


async def test_a_compacted_retry_that_fits_reaches_the_caller(client, upstream_with_queue):
    upstream_with_queue.headers = {"content-type": "application/json"}
    upstream_with_queue.chat_queue = [(400, CONTEXT_ERROR_BODY), (200, SUCCESS_BODY)]
    # Short of TokenJuice's own floor, but long enough that squeezing it still shrinks it.
    tool_output = "short tool output. " * 40

    response = await client.post(
        CHAT, json=chat_body(tool_output), headers={**AUTH, "x-pronis-session": "retry-ok"}
    )

    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "fits now"
    assert len(upstream_with_queue.requests) == 2

    first_sent = json.loads(upstream_with_queue.requests[0].content)
    retry_sent = json.loads(upstream_with_queue.requests[1].content)
    # The first attempt still carries the tool result verbatim; the retry forced it
    # into a stashed artifact even though it is nowhere near TokenJuice's own floor.
    assert first_sent["messages"][1]["content"] == tool_output
    assert MARKER_RE.search(retry_sent["messages"][1]["content"])
    assert "parameters" not in retry_sent["tools"][0]["function"]


async def test_both_attempts_failing_returns_the_breakdown_not_the_upstream_text(
    client, upstream_with_queue
):
    upstream_with_queue.headers = {"content-type": "application/json"}
    upstream_with_queue.chat_queue = [(400, CONTEXT_ERROR_BODY), (400, CONTEXT_ERROR_BODY)]

    response = await client.post(
        CHAT,
        json=chat_body("short tool output"),
        headers={**AUTH, "x-pronis-session": "retry-still-fails"},
    )

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "context_length_exceeded"
    breakdown = error["breakdown"]
    assert breakdown["window_tokens"] == DEFAULT_WINDOW_TOKENS
    assert "sections" in breakdown and "total_tokens" in breakdown
    assert len(upstream_with_queue.requests) == 2  # exactly one retry, never more


async def test_a_non_context_length_400_passes_through_without_retrying(
    client, upstream_with_queue
):
    upstream_with_queue.headers = {"content-type": "application/json"}
    upstream_with_queue.chat_queue = [(400, OTHER_ERROR_BODY)]

    response = await client.post(
        CHAT,
        json=chat_body("short tool output"),
        headers={**AUTH, "x-pronis-session": "not-context"},
    )

    assert response.status_code == 400
    assert response.json()["error"]["message"] == "invalid request: malformed json"
    assert len(upstream_with_queue.requests) == 1  # no retry attempted
