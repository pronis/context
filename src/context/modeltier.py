"""Which instruction-detail tier a model gets, from arithmetic over its own spec —
never a second model call and never a second tier vocabulary.

engine's `core/types.py` `ModelSpec` already carries `parameter_count_b` and
`context_length`, and `learning/routing/candidates.py` already names the tier
vocabulary (`_SMALL_TIERS`/`_LARGE_TIERS`). This module mirrors both rather than
minting a second meaning of "tier": the shape is copied, not imported, because
sidecars integrate over the wire, not over cross-repo imports (RULES.md).

`verdict.py` (research) is the house precedent for the selector itself: branch
on observables, never spend a model call deciding how to spend a model call.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

from context import pronis
from context.identity import KINDS

logger = logging.getLogger(__name__)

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
    # The kinds of work (identity.KINDS, D.84) this model is cleared for (D.150); every kind
    # unless the row says less.
    kinds: frozenset[str] = field(default_factory=lambda: frozenset(KINDS))


_SMALL_KINDS = frozenset({"human", "memory"})
CODE = "code"

# The known fleet, keyed by the model id each server reports on its own wire (RULES.md
# "Default local model"). A model not listed here names no size at all, so it never
# guesses small — see tier_for.
_KNOWN_MODELS: dict[str, ModelSpec] = {
    # Menlo's Lucy: a 1.7B agentic web-search model, so research and nothing else.
    "lucy": ModelSpec(parameter_count_b=1.7, context_length=40960,
                      kinds=frozenset({"research"})),
    # An embedding model returns vectors, not answers: no kind of work fits it.
    "embed": ModelSpec(parameter_count_b=0.6, context_length=8192, kinds=frozenset()),
    "qwen3-0.6b-instruct": ModelSpec(parameter_count_b=0.6, context_length=32768,
                                     kinds=frozenset()),
    "nemotron-3-nano-4b": ModelSpec(parameter_count_b=4.0, context_length=131072,
                                       kinds=_SMALL_KINDS),
    "nemotron-3-nano-4b-omni": ModelSpec(parameter_count_b=4.0, context_length=131072,
                                         kinds=_SMALL_KINDS),
    "qwen3-27b": ModelSpec(parameter_count_b=27.0, context_length=131072),
    # The Tiiny reports `Qwen/Qwen3.6-35B-A3B`; the lookup reads the last path part.
    "qwen3.6-35b-a3b": ModelSpec(parameter_count_b=35.0, context_length=131072),
}

# What the card's alias stands for while its server sleeps and names no file (RULES.md
# "Default local model"); only clearance reads it, so instruction tiering is unchanged.
#: `own-local` is the plain name (plan F4b); `hai-local` is the llama unit's alias and what a
#: friend's guest app and omp profile still send, so both stand for the card until R7.
CARD_ALIASES = ("own-local", "hai-local")
_CARD_ALIAS = {name: "nemotron-3-nano-4b" for name in CARD_ALIASES}


def _name(model: str) -> str:
    """The id a server reports, whatever route named it: `box/<box>/<model>`, `shared/...`
    and a vendor prefix (`Qwen/...`) all end in it."""
    return model.strip().lower().rsplit("/", 1)[-1]


def _row(name: str) -> str | None:
    """The table key for a reported id: exact, else the longest key inside it, so a GGUF stem
    (`NVIDIA-Nemotron-3-Nano-4B-UD-Q4_K_XL`) finds its row and `-omni` beats the plain 4B."""
    if name in _KNOWN_MODELS:
        return name
    return max((k for k in _KNOWN_MODELS if k in name), key=len, default=None)


def spec_for(model: str | None) -> ModelSpec | None:
    if not model:
        return None
    row = _row(_name(model))
    return _KNOWN_MODELS[row] if row else None


def tier_for(model: str | None) -> str:
    """FULL for a model this table has never seen — unknown never guesses small."""
    spec = spec_for(model)
    if spec is None:
        return FULL
    if spec.parameter_count_b < SMALL_PARAMS_B or spec.context_length < SMALL_CONTEXT_TOKENS:
        return TERSE
    return FULL


#: The size a model must name before it codes by default (the owner, 2026-11-22: the composition
#: needs about a 27B model to be useful); `PRONIS_CODE_MIN_PARAMS_B` changes it, read per call.
CODE_MIN_PARAMS_B = 24.0
#: The size an unlisted model must name for each other kind (the owner, 2026-11-23: judge a
#: model by what its size can carry; a 1.7B Lucy can search, a 0.6B can do nothing).
KIND_MIN_PARAMS_B = {"reasoning": 14.0, "research": 3.0, "human": 3.0, "memory": 3.0}
_SIZE = re.compile(r"(\d+(?:\.\d+)?)b(?![a-z0-9])")


def _named_size(name: str) -> float | None:
    """The largest `<n>b` in a model id (`qwen3.6-35b-a3b` is 35), or None when it names none."""
    sizes = [float(m) for m in _SIZE.findall(name)]
    return max(sizes) if sizes else None


def _kinds_by_size(size: float) -> frozenset[str]:
    try:
        code_floor = float(pronis.env("PRONIS_CODE_MIN_PARAMS_B") or CODE_MIN_PARAMS_B)
    except ValueError:
        code_floor = CODE_MIN_PARAMS_B
    floors = {**KIND_MIN_PARAMS_B, CODE: code_floor}
    return frozenset(k for k, floor in floors.items() if size >= floor)


def params_b(model: str | None) -> float | None:
    """The size in billions a model is judged by: its table row's, else the one its id names."""
    if not model:
        return None
    spec = spec_for(model)
    return spec.parameter_count_b if spec else _named_size(_name(model))


def capabilities_path() -> Path:
    return Path(pronis.env("PRONIS_CAPABILITIES_FILE")
                or Path.home() / ".config/pronis/capabilities.json")


def _section(name: str) -> dict:
    """One object of the owner's `capabilities.json`, read per request; {} when the file or
    the object is absent (the normal state), or unreadable, which is logged."""
    path = capabilities_path()
    try:
        raw = json.loads(path.read_text())
        section = raw.get(name, {})
        if not isinstance(section, dict):
            raise TypeError(f"{name} is not an object")
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, AttributeError, TypeError) as exc:
        logger.warning("capabilities %s unreadable (%s); the table's defaults stand", path, exc)
        return {}
    return section


def ranking() -> tuple[dict[str, list[str]], str | None]:
    """The owner's "best" settings: `{"prefer": {"<kind>/<weight>": ["<model>", ...]},
    "routing": {"cloud": "never" | "fallback" | "ranked"}}`. A cell whose value is not a list
    of names is dropped and logged; the policy is None when unset (route.py's default)."""
    prefer = {}
    for cell, names in _section("prefer").items():
        if isinstance(names, list) and all(isinstance(n, str) for n in names):
            prefer[cell] = names
        else:
            logger.warning("capabilities %s: prefer %r needs a list of model names",
                           capabilities_path(), cell)
    policy = _section("routing").get("cloud")
    return prefer, policy if isinstance(policy, str) else None


def _overrides() -> dict[str, frozenset[str]]:
    """The owner's `{"models": {"<id>": ["human", ...]}}`, read per request. No file is the
    normal state. A corrupt file, or one entry with a bad value, is logged and ignored, so
    the table's default stands for it and never "cleared for everything"."""
    models = _section("models")
    kept: dict[str, frozenset[str]] = {}
    for model, kinds in models.items():
        if isinstance(kinds, list) and all(k in KINDS for k in kinds):
            kept[_name(model)] = frozenset(kinds)
        else:
            logger.warning("capabilities %s: %r needs a list of %s; its default stands",
                           capabilities_path(), model, ", ".join(KINDS))
    return kept


#: Where a model's kinds came from: the owner's file, the table's row, the size its id names,
#: or none of these.
YOURS, TABLE, SIZE, DEFAULT = "yours", "table", "size", "default"


def clearance(model: str | None) -> tuple[frozenset[str], str]:
    """The kinds `model` may take (D.150) and which rule decided them. A model neither the
    table nor the owner's file lists is cleared, for each kind, when its id names a size of at
    least that kind's floor (`KIND_MIN_PARAMS_B`, `CODE_MIN_PARAMS_B`); an id naming none is
    cleared for every kind but `code`, as `tier_for` never guesses small."""
    but_code = frozenset(KINDS) - {CODE}
    if not model:
        return but_code, DEFAULT
    asked = _name(model)
    name = _CARD_ALIAS.get(asked, asked)
    row = _row(name)
    owner = _overrides()
    for key in (asked, name, row):
        if key in owner:
            return owner[key], YOURS
    # The panel writes the GGUF stem it lists while requests name the card `own-local` or
    # `hai-local`: an entry under any spelling of the same table row is the owner's word for
    # this model too.
    if row:
        for key, kinds in owner.items():
            if _row(_CARD_ALIAS.get(key, key)) == row:
                return kinds, YOURS
    if row:
        return _KNOWN_MODELS[row].kinds, TABLE
    size = _named_size(name)
    if size is None:
        return but_code, DEFAULT
    return _kinds_by_size(size), SIZE


def cleared(model: str | None, kind: str) -> bool:
    """Whether `model` may take `kind` of work; `clearance` says why."""
    return kind in clearance(model)[0]


__all__ = ["CARD_ALIASES", "DEFAULT", "FULL", "ModelSpec", "SIZE", "TABLE", "TERSE", "YOURS",
           "capabilities_path", "KIND_MIN_PARAMS_B", "clearance", "cleared", "params_b", "ranking",
           "spec_for",
           "tier_for"]
