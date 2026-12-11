"""`PRONIS_X` read from the environment.

This package cannot import openjarvis, so `env` mirrors `env` in the engine's
`openjarvis/core/pronis.py`. `env_in` is the same lookup over a given mapping, for the
`from_env(env)` constructors that take one.
"""

from __future__ import annotations

import os
from collections.abc import Mapping


def env(name: str, default: str | None = None) -> str | None:
    """`name` from the environment, else `default`; a variable set to "" counts as set."""
    return os.environ.get(name, default)


def env_in(mapping: Mapping[str, str], name: str, default: str | None = None) -> str | None:
    """`env` over `mapping` instead of `os.environ`."""
    return mapping.get(name, default)
