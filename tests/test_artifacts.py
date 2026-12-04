"""B1: a tool result over a configurable size lives outside the window as an artifact
with a bounded preview and a ranged-fetch tool — a generalisation of B4's TokenJuice
stash (same content-addressed store) with a floor the caller picks and a tool schema
a model can call instead of a human hitting the HTTP endpoint by hand."""

from __future__ import annotations

from pathlib import Path

from pronis_context.artifacts import FETCH_ARTIFACT_TOOL, squeeze_tool_messages, with_fetch_tool
from pronis_context.tokenjuice import MARKER_RE, JuiceStash


def _stash(tmp_path: Path) -> JuiceStash:
    return JuiceStash(tmp_path / "juice.sqlite3")


def test_content_at_or_under_the_floor_is_untouched(tmp_path):
    js = _stash(tmp_path)
    messages = [{"role": "tool", "content": "small"}]
    out, changed = squeeze_tool_messages(messages, js, floor=2048)
    assert out == messages
    assert changed is False


def test_only_tool_role_messages_are_candidates(tmp_path):
    js = _stash(tmp_path)
    big = "x" * 1000
    messages = [{"role": "user", "content": big}, {"role": "assistant", "content": big}]
    out, changed = squeeze_tool_messages(messages, js, floor=10)
    assert out == messages
    assert changed is False


def test_over_the_floor_is_stashed_and_replaced_with_a_marked_preview(tmp_path):
    js = _stash(tmp_path)
    # Big enough that the marker preview actually beats the raw size, not just the floor.
    big = "line of output\n" * 50
    assert len(big.encode()) > 50
    out, changed = squeeze_tool_messages([{"role": "tool", "content": big}], js, floor=50)
    assert changed is True
    match = MARKER_RE.search(out[0]["content"])
    assert match is not None
    assert len(out[0]["content"].encode()) < len(big.encode())
    assert js.get(match.group(1)) == big.encode()


def test_the_floor_is_configurable_not_fixed(tmp_path):
    js = _stash(tmp_path)
    # Big enough that squeezing it at the lower floor actually shrinks it.
    content = "y" * 800

    kept, changed_kept = squeeze_tool_messages(
        [{"role": "tool", "content": content}], js, floor=2048
    )
    assert changed_kept is False
    assert kept[0]["content"] == content

    squeezed, changed_squeezed = squeeze_tool_messages(
        [{"role": "tool", "content": content}], js, floor=100
    )
    assert changed_squeezed is True
    assert MARKER_RE.search(squeezed[0]["content"])


def test_same_content_stashed_twice_lands_on_the_same_digest(tmp_path):
    js = _stash(tmp_path)
    big = "repeated tool output\n" * 40
    first, _ = squeeze_tool_messages([{"role": "tool", "content": big}], js, floor=10)
    second, _ = squeeze_tool_messages([{"role": "tool", "content": big}], js, floor=10)
    assert MARKER_RE.search(first[0]["content"]).group(1) == MARKER_RE.search(
        second[0]["content"]
    ).group(1)


def test_fetch_tool_names_digest_start_end():
    function = FETCH_ARTIFACT_TOOL["function"]
    assert function["name"] == "fetch_artifact"
    assert set(function["parameters"]["properties"]) == {"digest", "start", "end"}
    assert function["parameters"]["required"] == ["digest"]


def test_with_fetch_tool_is_added_once():
    tools = [{"type": "function", "function": {"name": "search", "description": "x"}}]
    once = with_fetch_tool(tools)
    assert once[-1] == FETCH_ARTIFACT_TOOL
    assert len(once) == 2
    assert with_fetch_tool(once) == once


def test_with_fetch_tool_on_no_tools_starts_a_fresh_list():
    assert with_fetch_tool(None) == [FETCH_ARTIFACT_TOOL]
