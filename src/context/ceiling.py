"""Which models the owner's Talk may reach, as he set it in the cockpit's model picker.

One value in `talk-ceiling.json`, which surface writes and this module reads on every request,
never at import and never through `Config`, so a change applies to the next call with no restart:

    none          no limit (also what a missing file means, so the update changes nothing)
    local         the owner's own computers only
    cloud         those, and OpenRouter models paid per token
    subscription  those, and the owner's flat-rate plan; never a model paid per token

A friend's model leaves the owner's computers but costs nothing, so only `local` blocks it. The
subscription is not reached through this proxy (surface sends it straight to the provider and
holds its own half of the limit), so here `subscription` and `local` differ only in the friend.

The limit only refuses or skips: it never adds an `x-pronis-escalate` header, so a request that
sent none still reaches no cloud model at any value. Only the owner's chat lane is limited
(`app.py` asks `thinking.lane_of`); scout, dream, estimate, research and the coder's judge are
other work and must keep escalating.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from context import pronis

logger = logging.getLogger(__name__)

NONE, LOCAL, CLOUD, SUBSCRIPTION = "none", "local", "cloud", "subscription"
VALUES = (NONE, LOCAL, CLOUD, SUBSCRIPTION)

#: Where a request would go. `METERED` is a cloud model paid per token (the escalation lane,
#: the pass-through lane, the double shot); `FRIEND` is a model another person lends.
METERED, FRIEND = "metered", "friend"
_FORBIDDEN = {
    NONE: frozenset(),
    LOCAL: frozenset({METERED, FRIEND}),
    CLOUD: frozenset(),
    SUBSCRIPTION: frozenset({METERED}),
}


def settings_file() -> Path:
    return Path(
        pronis.env("PRONIS_TALK_CEILING_FILE") or Path.home() / ".config/pronis/talk-ceiling.json"
    )


def current(path: Path | None = None) -> str:
    """The limit now. A missing file is no limit; one that cannot be read, or that names a
    value this build does not know, is `local` and logged: a limit the owner set must never
    fall open because its file was cut off or written by a newer surface."""
    path = path or settings_file()
    try:
        raw = json.loads(path.read_text())
    except FileNotFoundError:
        return NONE
    except (OSError, ValueError) as exc:
        logger.warning("talk limit %s unreadable (%s); reading it as %s", path, exc, LOCAL)
        return LOCAL
    value = raw.get("ceiling") if isinstance(raw, dict) else None
    if value not in VALUES:
        logger.warning("talk limit %s holds %r, not one of %s; reading it as %s",
                       path, value, ", ".join(VALUES), LOCAL)  # fmt: skip
        return LOCAL
    return value


def forbids(value: str, destination: str) -> bool:
    return destination in _FORBIDDEN[value]
