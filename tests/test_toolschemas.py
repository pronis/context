"""B2: progressive tool schema loading — only the matched or already-used skill's
tools cross in full, every other skill's tools keep a name and one line, expanded
from the moment the model actually calls one.

Compaction starts at the second call: a request carrying no tool call of its own has
handed the model no schema yet, so stripping one there buys a blind call rather than a
saving (`A_CALL`, below, is what every compacting case has to carry).
"""

from __future__ import annotations

import json

from context.toolschemas import compact_tools, skill_of
from tests.conftest import TOKEN

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "git__commit",
            "description": "Commit staged changes.\nSecond line of detail nobody needs yet.",
            "parameters": {"type": "object", "properties": {"message": {"type": "string"}}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "git__status",
            "description": "Show working tree status.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "vault__search",
            "description": "Full-text search the owner's vault.",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
        },
    },
]


#: What makes a request eligible for compaction at all: one landed tool call. On a skill
#: outside TOOLS, so a case can carry it without expanding any of the three under test.
A_CALL = [
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"function": {"name": "clock__now", "arguments": "{}"}}],
    },
    {"role": "tool", "name": "clock__now", "content": "17:02"},
]


def test_skill_of_splits_on_the_mcp_style_double_underscore():
    assert skill_of("git__commit") == "git"
    assert skill_of("lonewolf") == "lonewolf"


def test_no_tools_field_is_unaffected():
    assert compact_tools(None, []) is None
    assert compact_tools([], []) == []


def _called(name):
    return [
        {"role": "assistant", "content": None,
         "tool_calls": [{"function": {"name": name, "arguments": "{}"}}]},
        {"role": "tool", "name": name, "content": "done"},
    ]


def _by_name(tools):
    return {t["function"]["name"]: t for t in tools}


def test_a_tool_that_has_been_called_keeps_its_parameters_and_one_line():
    """Without `parameters` the second call came back as `{}`: 2026-12-22, Strix on
    deepseek-v4.1-flash made one real call per tool and then up to 471 empty ones a run."""
    messages = [*_called("git__commit"), {"role": "user", "content": "what time is it"}]
    out = _by_name(compact_tools(TOOLS, messages))
    assert out["git__commit"] == {
        "type": "function",
        "function": {
            "name": "git__commit",
            "description": "Commit staged changes.",
            "parameters": TOOLS[0]["function"]["parameters"],
        },
    }


def test_a_tool_keeps_its_schema_until_it_has_itself_been_called():
    """D.37 amended 2026-10-21: a `read` landing must not strip `edit`, whose first call
    would otherwise be made blind. Even a sibling of the called tool (same skill) is whole."""
    messages = [*_called("git__commit"), {"role": "user", "content": "what time is it"}]
    out = _by_name(compact_tools(TOOLS, messages))
    assert out["git__status"] == TOOLS[1]
    assert out["vault__search"] == TOOLS[2]


def test_a_request_that_has_landed_no_tool_call_crosses_in_full():
    # The defect this guards: a name with no `parameters` is called with `{}`. Measured
    # 2026-09-18 against Nemotron-3-Nano-4B, direct at llama-server against through here.
    for messages in ([], [{"role": "user", "content": "what time is it"}]):
        assert compact_tools(TOOLS, messages) == TOOLS


def test_the_last_resort_compacts_a_request_that_has_called_nothing():
    # retry.py on an upstream context-length rejection: a blind call beats no answer.
    out = compact_tools(TOOLS, [], force=True)
    assert out != TOOLS
    for tool in out:
        assert set(tool["function"]) == {"name", "description"}


def test_a_called_tool_named_in_the_latest_user_turn_stays_in_full():
    tools = [TOOLS[0], {**TOOLS[2], "function": {
        **TOOLS[2]["function"], "description": "Full-text search.\nMore detail."}}]
    messages = [*_called("git__commit"), *_called("vault__search"),
                {"role": "user", "content": "please run git status for me"}]
    out = _by_name(compact_tools(tools, messages))
    assert out["git__commit"] == TOOLS[0]
    assert out["vault__search"] != tools[1]  # called, not mentioned: compacted


def test_only_the_latest_user_turn_is_read_for_a_match():
    messages = [
        {"role": "user", "content": "commit this for me"},
        *_called("git__commit"),
        {"role": "user", "content": "what time is it"},
    ]
    assert _by_name(compact_tools(TOOLS, messages))["git__commit"] != TOOLS[0]


def test_non_function_tools_pass_through_unexamined():
    weird = [{"type": "web_search"}]
    assert compact_tools(weird, A_CALL) == weird


# --- through the proxy ------------------------------------------------------------------
# Live, 2026-11-03: every Talk step on Nemotron-3-Nano re-read its whole 5-7k prompt
# (`cache_n` 0, 70-123 s of prefill each), because compaction changed the tools block
# between steps and a hybrid model can roll back only to a checkpoint at a user message.


def _step(content: str) -> dict:
    return {"model": "hai-local", "stream": False, "tools": TOOLS,
            "messages": [{"role": "user", "content": content},
                         {"role": "assistant", "content": None, "tool_calls": [
                             {"id": "c1", "type": "function",
                              "function": {"name": "git__commit", "arguments": "{}"}}]},
                         {"role": "tool", "tool_call_id": "c1", "name": "git__commit",
                          "content": "done"}]}


async def _forwarded_tools(client, upstream, body: dict) -> list[dict]:
    response = await client.post("/v1/chat/completions", json=body, headers={
        "Authorization": f"Bearer {TOKEN}", "x-pronis-session": "s-toolschemas"})
    assert response.status_code == 200
    return json.loads(upstream.requests[-1].content)["tools"]


async def test_a_small_request_keeps_a_called_tools_schema(client, upstream):
    assert await _forwarded_tools(client, upstream, _step("tidy up")) == TOOLS


async def test_a_request_past_the_share_still_compacts(client, upstream):
    # The fixture's window is the 8192-token default; ~6000 words of turn put it past half.
    tools = await _forwarded_tools(client, upstream, _step("word " * 6000))
    commit = {t["function"]["name"]: t for t in tools}["git__commit"]["function"]
    assert commit["description"] == "Commit staged changes."
    assert commit["parameters"] == TOOLS[0]["function"]["parameters"]
