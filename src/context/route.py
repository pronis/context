"""Which model takes a turn when the owner picked "best" (pronis D.200, plan
`docs/plans/2026-12-11-best-model-routing.md` chunk 3).

A sorter names the turn's kind (identity.KINDS) and weight (light or heavy); this module
picks among the models cleared for that kind (D.150) and reachable now. Code decides, never a
model: the owner's ranking for the cell when `capabilities.json` names one, else quality before
speed until a model is too slow to use (owner, 2026-12-12), size standing in for quality: light
takes the largest cleared model already loaded (a load would make it wait) and heavy the largest
cleared one. The cloud is reached only under the owner's policy and never while the turn must stay
local (privacy mode, a talk that read his notes, a secret talk).
"""

from __future__ import annotations

from dataclasses import dataclass

from context.identity import KINDS
from context.modeltier import cleared, params_b

WEIGHTS = ("light", "heavy")
#: What an unreadable sort falls back to: the bigger model is the safe side.
FALLBACK = ("human", "heavy")
CLOUD_PREFIX = "cloud/"
#: `never`: local only. `fallback` (the default): the cloud only when no reachable local model is
#: cleared for the kind. `ranked`: a `cloud/<slug>` in the owner's ranking is taken in its turn.
POLICIES = ("never", "fallback", "ranked")
DEFAULT_POLICY = "fallback"


@dataclass(frozen=True)
class Candidate:
    model: str  # the name a chat request sends: `box/<box>/<id>`, `shared/<node>/...`, `own-local`
    loaded: bool  # running now; a box that is not would load it first
    where: str  # a few words for the reason line: "tiiny", "this computer"
    size: float | None = None  # billions, when the name alone does not say (the card's alias)
    stem: str | None = None  # the GGUF the card has loaded, which a battery's `gguf/<stem>` names


@dataclass(frozen=True)
class Choice:
    model: str | None  # None: nothing may take the turn
    kind: str
    weight: str
    reason: str
    cloud: bool = False


def sorted_as(kind: object, weight: object) -> tuple[str, str]:
    """The sort as code accepts it: one of the fixed kinds and weights, else FALLBACK whole."""
    if kind in KINDS and weight in WEIGHTS:
        return str(kind), str(weight)
    return FALLBACK


def _same(model: str, wanted: str) -> bool:
    """A ranking entry names a model by its full route or by the id alone (`Qwen3.6-35B-A3B`)."""
    model, wanted = model.lower(), wanted.strip().lower()
    return model == wanted or model.rsplit("/", 1)[-1] == wanted.rsplit("/", 1)[-1]


def _size(c: Candidate) -> float:
    return c.size or params_b(c.model) or 0.0


def choose(kind: object, weight: object, candidates: list[Candidate], *,
           prefer: list[str] | None = None, policy: str = DEFAULT_POLICY,
           local_only: str | None = None, cloud_model: str | None = None,
           cloud_slugs: tuple[str, ...] = (), last: object = None) -> Choice:  # fmt: skip
    """The model for one turn. `local_only` names why the cloud is out (privacy mode, notes
    read); `cloud_model` is the pass-through slug the fallback would use, None when the box
    has no cloud lane. `cloud_slugs` are the models the pass-through lane serves now, empty when
    the cloud is not configured: a ranked `cloud/<slug>` outside them is skipped. `last` is the
    talk's previous answer, `(model, kind, weight)`: a talk stays on that model while the kind
    holds and the weight does not rise and the model is still reachable and cleared, so it does
    not hop between models turn by turn."""
    kind, weight = sorted_as(kind, weight)
    # Unset is the default; a value no policy names is the safest one, never a way to the cloud.
    policy = policy or DEFAULT_POLICY
    policy = policy if policy in POLICIES else "never"
    cloud_ok = policy != "never" and local_only is None
    # The card is judged as the file it runs, as its size is, never as its `own-local` alias.
    fits = [c for c in candidates if cleared(c.stem or c.model, kind)]
    cell = f"{kind} · {weight}"

    if isinstance(last, (tuple, list)) and len(last) == 3 and last[1] == kind \
            and WEIGHTS.index(weight) <= (WEIGHTS.index(last[2]) if last[2] in WEIGHTS else -1):
        if kept := next((c for c in fits if c.model == last[0]), None):
            return Choice(kept.model, kind, weight, f"{cell}: {kept.model.rsplit('/', 1)[-1]}"
                          f" on {kept.where}, kept from the last turn")

    for wanted in prefer or []:
        if wanted.startswith(CLOUD_PREFIX):
            slug = wanted[len(CLOUD_PREFIX):]
            if cloud_ok and policy == "ranked" and slug in cloud_slugs:
                return Choice(slug, kind, weight, f"{cell}: {slug} in the cloud, your ranking",
                              cloud=True)
            continue
        if found := next((c for c in fits
                          if _same(c.model, wanted) or (c.stem and _same(c.stem, wanted))), None):
            name = found.model.rsplit("/", 1)[-1]
            return Choice(found.model, kind, weight,
                          f"{cell}: {name} on {found.where}, your ranking")

    if fits:
        if weight == "light":
            # Quality before speed (owner, 2026-12-12), size standing in for quality; a load is the
            # wait that makes a light turn too slow, so a loaded model comes first.
            pick = max(fits, key=lambda c: (c.loaded, _size(c)))
            why = "largest cleared, loaded" if pick.loaded else "largest cleared, loads first"
        else:
            pick = max(fits, key=lambda c: (_size(c), c.loaded))
            why = "largest cleared" + ("" if pick.loaded else ", loads first")
        return Choice(pick.model, kind, weight,
                      f"{cell}: {pick.model.rsplit('/', 1)[-1]} on {pick.where}, {why}")

    if cloud_ok and cloud_model:
        return Choice(cloud_model, kind, weight,
                      f"{cell}: no local model is cleared for {kind},"
                      f" so {cloud_model} in the cloud",
                      cloud=True)  # fmt: skip
    why = (f"kept local ({local_only})" if local_only
           else "the cloud is off in your setting" if policy == "never"
           else "no cloud lane on this box")
    return Choice(None, kind, weight, f"{cell}: no local model is cleared for {kind}; {why}")


__all__ = ["Candidate", "Choice", "DEFAULT_POLICY", "FALLBACK", "POLICIES", "WEIGHTS", "choose",
           "sorted_as"]
