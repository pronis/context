"""B2: progressive tool schema loading — only the matched or already-used skill's
tools cross in full, every other skill's tools keep a name and one line, expanded
from the moment the model actually calls one.

Compaction starts at the second call: a request carrying no tool call of its own has
handed the model no schema yet, so stripping one there buys a blind call rather than a
saving (`A_CALL`, below, is what every compacting case has to carry).
"""

from __future__ import annotations

from hai_context.toolschemas import compact_tools, skill_of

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


def test_unmatched_and_unused_skills_compact_to_name_and_one_line():
    messages = [*A_CALL, {"role": "user", "content": "what time is it"}]
    out = compact_tools(TOOLS, messages)
    for tool in out:
        assert set(tool["function"]) == {"name", "description"}
        assert "\n" not in tool["function"]["description"]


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


def test_a_skill_named_in_the_latest_user_turn_stays_in_full():
    messages = [*A_CALL, {"role": "user", "content": "please run git status for me"}]
    out = compact_tools(TOOLS, messages)
    by_name = {t["function"]["name"]: t for t in out}
    assert by_name["git__commit"] == TOOLS[0]
    assert by_name["git__status"] == TOOLS[1]
    assert by_name["vault__search"] != TOOLS[2]  # never mentioned, never used: compacted


def test_only_the_latest_user_turn_is_read_for_a_match():
    messages = [
        {"role": "user", "content": "commit this for me"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"function": {"name": "git__commit", "arguments": "{}"}}],
        },
        {"role": "tool", "name": "git__commit", "content": "committed"},
        {"role": "user", "content": "what time is it"},
    ]
    out = compact_tools(TOOLS, messages)
    by_name = {t["function"]["name"]: t for t in out}
    assert by_name["vault__search"] != TOOLS[2]


def test_a_skill_used_earlier_expands_from_then_on_even_off_topic_now():
    messages = [
        {"role": "user", "content": "search my notes"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"function": {"name": "vault__search", "arguments": "{}"}}],
        },
        {"role": "tool", "name": "vault__search", "content": "3 results"},
        {"role": "user", "content": "what time is it"},
    ]
    out = compact_tools(TOOLS, messages)
    by_name = {t["function"]["name"]: t for t in out}
    assert by_name["vault__search"] == TOOLS[2]
    assert by_name["git__commit"] != TOOLS[0]


def test_non_function_tools_pass_through_unexamined():
    weird = [{"type": "web_search"}]
    assert compact_tools(weird, A_CALL) == weird
