"""`PRONIS_X` read from the environment, and which of the box's addons are switched off or on.

This package cannot import openjarvis, so `env` mirrors `env` in the engine's
`openjarvis/core/pronis.py`. `env_in` is the same lookup over a given mapping, for the
`from_env(env)` constructors that take one.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path


def env(name: str, default: str | None = None) -> str | None:
    """`name` from the environment, else `default`; a variable set to "" counts as set."""
    return os.environ.get(name, default)


def env_in(mapping: Mapping[str, str], name: str, default: str | None = None) -> str | None:
    """`env` over `mapping` instead of `os.environ`."""
    return mapping.get(name, default)


def addon_off(addon: str) -> bool:
    """Whether the owner switched `addon` off on this box, read from the two files
    `machine/addons/addons.py` writes (its `switched_off` is the same rule).

    Only a known choice counts: with no stored set the catalogue's defaults hold, and an
    addon missing from `addons-seen` has not been offered here yet (a box that pulled this
    package before the catalogue row), so its feature stays as it was. A sandboxed tab sees
    neither file, so its launcher names what is off in `PRONIS_ADDONS_OFF`.
    """
    if addon in (env("PRONIS_ADDONS_OFF") or "").split():
        return True
    try:
        on = (Path.home() / ".config/pronis/addons").read_text(encoding="utf-8").split()
        seen = (Path.home() / ".local/state/pronis/addons-seen").read_text(encoding="utf-8").split()
    except FileNotFoundError:
        return False
    return addon in seen and addon not in on


def addon_on(addon: str) -> bool:
    """Whether an addon that is off by default is on here: only a stored choice counts
    (`switched_on` in `machine/addons/addons.py` is the same rule)."""
    try:
        text = (Path.home() / ".config/pronis/addons").read_text(encoding="utf-8")
    except FileNotFoundError:
        return False
    return addon in text.split()
