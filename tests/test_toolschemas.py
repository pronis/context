"""B2: progressive tool schema loading — only the matched or already-used skill's
tools cross in full, every other skill's tools keep a name and one line, expanded
from the moment the model actually calls one."""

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


def test_skill_of_splits_on_the_mcp_style_double_underscore():
    assert skill_of("git__commit") == "git"
    assert skill_of("lonewolf") == "lonewolf"


def test_no_tools_field_is_unaffected():
    assert compact_tools(None, []) is None
    assert compact_tools([], []) == []


def test_unmatched_and_unused_skills_compact_to_name_and_one_line():
    messages = [{"role": "user", "content": "what time is it"}]
    out = compact_tools(TOOLS, messages)
    for tool in out:
        assert set(tool["function"]) == {"name", "description"}
        assert "\n" not in tool["function"]["description"]


def test_a_skill_named_in_the_latest_user_turn_stays_in_full():
    messages = [{"role": "user", "content": "please run git status for me"}]
    out = compact_tools(TOOLS, messages)
    by_name = {t["function"]["name"]: t for t in out}
    assert by_name["git__commit"] == TOOLS[0]
    assert by_name["git__status"] == TOOLS[1]
    assert by_name["vault__search"] != TOOLS[2]  # never mentioned, never used: compacted


def test_only_the_latest_user_turn_is_read_for_a_match():
    messages = [
        {"role": "user", "content": "search the vault please"},
        {"role": "assistant", "content": "ok"},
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
    assert compact_tools(weird, []) == weird
