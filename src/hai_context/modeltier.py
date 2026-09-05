"""Which instruction-detail tier a model gets, from arithmetic over its own spec —
never a second model call and never a second tier vocabulary.

EvolveJarvis's `core/types.py` `ModelSpec` already carries `parameter_count_b` and
`context_length`, and `learning/routing/candidates.py` already names the tier
vocabulary (`_SMALL_TIERS`/`_LARGE_TIERS`). This module mirrors both rather than
minting a second meaning of "tier": the shape is copied, not imported, because
sidecars integrate over the wire, not over cross-repo imports (RULES.md).

`verdict.py` (hai-research) is the house precedent for the selector itself: branch
on observables, never spend a model call deciding how to spend a model call.
"""

from __future__ import annotations

from dataclasses import dataclass

TERSE = "terse"
FULL = "full"

# A model below this many billion parameters, or below this context length, gets the
# terse tier — fewer resident concepts, not the same concepts with the words squeezed
# (word-squeezing measured 7-11% with grammar damage; see instructions.py). Neither
# threshold is tuned yet: the run that would tune it is per-phrase behavioural
# measurement against the real fleet, out of scope here (arithmetic v1; a selector
# model is the upgrade path only if measurement shows this under-selects).
SMALL_PARAMS_B = 8.0
SMALL_CONTEXT_TOKENS = 16384


@dataclass(frozen=True)
class ModelSpec:
    parameter_count_b: float
    context_length: int


# The known fleet, keyed by the model id each server reports on its own wire (RULES.md
# "Default local model"). A model not listed here names no size at all, so it never
# guesses small — see tier_for.
_KNOWN_MODELS: dict[str, ModelSpec] = {
    "qwen3-0.6b-instruct": ModelSpec(parameter_count_b=0.6, context_length=32768),
    "nemotron-3-nano-4b": ModelSpec(parameter_count_b=4.0, context_length=131072),
    "nemotron-3-nano-4b-omni": ModelSpec(parameter_count_b=4.0, context_length=131072),
    "qwen3-27b": ModelSpec(parameter_count_b=27.0, context_length=131072),
}


def spec_for(model: str | None) -> ModelSpec | None:
    if not model:
        return None
    return _KNOWN_MODELS.get(model.strip().lower())


def tier_for(model: str | None) -> str:
    """FULL for a model this table has never seen — unknown never guesses small."""
    spec = spec_for(model)
    if spec is None:
        return FULL
    if spec.parameter_count_b < SMALL_PARAMS_B or spec.context_length < SMALL_CONTEXT_TOKENS:
        return TERSE
    return FULL


__all__ = ["FULL", "ModelSpec", "TERSE", "spec_for", "tier_for"]
