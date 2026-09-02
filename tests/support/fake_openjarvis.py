"""Installs a minimal fake `openjarvis` package tree into `sys.modules`.

`anneal_backend.py` imports `openjarvis.tools.storage._stubs.MemoryBackend` /
`RetrievalResult` and `openjarvis.core.registry.MemoryRegistry` lazily, inside
function bodies, precisely so it can be tested without the real (dependency-
heavy) OpenJarvis package installed. This mirrors those two modules' real
shapes closely enough for the lazy imports to resolve — read from
`src/openjarvis/tools/storage/_stubs.py` and `src/openjarvis/core/registry.py`
in the EvolveJarvis worktree — without pulling in the real package or any of
its dependencies.
"""

from __future__ import annotations

import sys
import types
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


def install(monkeypatch: Any) -> type:
    """Install the fake tree; return the fake `MemoryRegistry` class."""

    @dataclass(slots=True)
    class RetrievalResult:
        content: str
        score: float = 0.0
        source: str = ""
        metadata: dict[str, Any] = field(default_factory=dict)

    class MemoryBackend(ABC):
        backend_id: str

        @abstractmethod
        def store(
            self, content: str, *, source: str = "", metadata: dict[str, Any] | None = None
        ) -> str: ...

        @abstractmethod
        def retrieve(self, query: str, *, top_k: int = 5, **kwargs: Any) -> list: ...

        @abstractmethod
        def delete(self, doc_id: str) -> bool: ...

        @abstractmethod
        def clear(self) -> None: ...

    class MemoryRegistry:
        _entries: dict[str, Any] = {}

        @classmethod
        def contains(cls, key: str) -> bool:
            return key in cls._entries

        @classmethod
        def register_value(cls, key: str, value: Any) -> Any:
            if key in cls._entries:
                raise ValueError(f"MemoryRegistry already has an entry for {key!r}")
            cls._entries[key] = value
            return value

        @classmethod
        def create(cls, key: str, *args: Any, **kwargs: Any) -> Any:
            return cls._entries[key](*args, **kwargs)

        @classmethod
        def keys(cls) -> tuple:
            return tuple(cls._entries)

    stubs_mod = types.ModuleType("openjarvis.tools.storage._stubs")
    stubs_mod.MemoryBackend = MemoryBackend  # type: ignore[attr-defined]
    stubs_mod.RetrievalResult = RetrievalResult  # type: ignore[attr-defined]

    registry_mod = types.ModuleType("openjarvis.core.registry")
    registry_mod.MemoryRegistry = MemoryRegistry  # type: ignore[attr-defined]

    for name in ("openjarvis", "openjarvis.core", "openjarvis.tools", "openjarvis.tools.storage"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "openjarvis.core.registry", registry_mod)
    monkeypatch.setitem(sys.modules, "openjarvis.tools.storage._stubs", stubs_mod)

    return MemoryRegistry
