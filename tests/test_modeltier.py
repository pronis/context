"""Arithmetic instruction-detail tier selection (modeltier.py): parameter_count_b and
context_length only, never a model call and never a guess for a model this proxy has
not seen."""

from __future__ import annotations

from pronis_context.modeltier import FULL, TERSE, tier_for


def test_small_known_model_is_terse():
    assert tier_for("qwen3-0.6b-instruct") == TERSE
    assert tier_for("nemotron-3-nano-4b") == TERSE


def test_large_known_model_is_full():
    assert tier_for("qwen3-27b") == FULL


def test_unknown_model_falls_back_to_full_rather_than_guessing_small():
    assert tier_for("some-model-nobody-registered") == FULL


def test_no_model_named_falls_back_to_full():
    assert tier_for(None) == FULL
    assert tier_for("") == FULL


def test_lookup_is_case_and_whitespace_insensitive():
    assert tier_for(" Qwen3-27B ") == FULL
    assert tier_for(" QWEN3-0.6B-INSTRUCT ") == TERSE
