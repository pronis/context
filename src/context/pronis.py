"""`PRONIS_X` read beside `HAI_X`, the new name first (rename plan F2, readers step).

This package cannot import openjarvis, so `env` is a verbatim copy of `env` in the engine's
`openjarvis/core/pronis.py`. `env_in` is the same lookup over a given mapping, for the
`from_env(env)` constructors that take one.
"""

from __future__ import annotations

import os
from collections.abc import Mapping


def env(name: str, default: str | None = None) -> str | None:
    """`PRONIS_X` if set, else `HAI_X`, else `default`.

    `name` is the old `HAI_X`; `PRONIS_X` is also accepted. A variable set to ""
    counts as set, as with `os.environ.get`.
    """
    prefix = "PRONIS_" if name.startswith("PRONIS_") else "HAI_"
    suffix = name.removeprefix(prefix)
    for key in (f"PRONIS_{suffix}", f"HAI_{suffix}"):
        if key in os.environ:
            return os.environ[key]
    return default


def env_in(mapping: Mapping[str, str], name: str, default: str | None = None) -> str | None:
    """`env` over `mapping` instead of `os.environ`."""
    prefix = "PRONIS_" if name.startswith("PRONIS_") else "HAI_"
    suffix = name.removeprefix(prefix)
    for key in (f"PRONIS_{suffix}", f"HAI_{suffix}"):
        if key in mapping:
            return mapping[key]
    return default
