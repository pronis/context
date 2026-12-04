"""Instruction-block detail tiering (instructions.py): a caller-marked block (name in
policy.SECTIONS) renders at the tier the serving model resolves to; an unmarked message,
an already one-line block, and an unrecognized model all pass through untouched."""

from __future__ import annotations

from pronis_context.instructions import compact_instructions

FULL_TASK = "Ship the fix.\nCheck the other callers before patching one.\nRun the tests."


def test_no_messages_is_unaffected():
    assert compact_instructions(None, "qwen3-0.6b-instruct") is None
    assert compact_instructions([], "qwen3-0.6b-instruct") == []


def test_full_tier_model_leaves_every_block_unchanged():
    messages = [{"role": "system", "name": "task", "content": FULL_TASK}]
    assert compact_instructions(messages, "qwen3-27b") == messages


def test_unknown_model_leaves_every_block_unchanged():
    messages = [{"role": "system", "name": "task", "content": FULL_TASK}]
    assert compact_instructions(messages, "unregistered-model") == messages


def test_terse_tier_keeps_only_the_first_line_of_a_marked_block():
    messages = [{"role": "system", "name": "task", "content": FULL_TASK}]
    out = compact_instructions(messages, "qwen3-0.6b-instruct")
    assert out[0]["content"] == "Ship the fix."
    assert out is not messages


def test_terse_tier_leaves_an_unmarked_message_untouched():
    messages = [{"role": "user", "content": FULL_TASK}]
    out = compact_instructions(messages, "qwen3-0.6b-instruct")
    assert out == messages


def test_terse_tier_on_an_already_one_line_block_makes_no_copy():
    messages = [{"role": "system", "name": "identity", "content": "Be terse."}]
    out = compact_instructions(messages, "qwen3-0.6b-instruct")
    assert out is messages
