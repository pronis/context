"""Anneal-memory as an OpenJarvis `MemoryRegistry` backend (Blueprint slot 4).

Anneal owns durable memory — episodes, wrap, continuity — reached here over
MCP and registered under its own key, `"anneal"`, **never** as
`tools.storage.default_backend`. The `MemoryBackend` ABC is a document-chunk
store/retrieve; anneal is not a chunk store, so making it the default would
push `jarvis memory index` output into episodes and every wrap would compress
vault text into identity. `register()` below only ever touches the `"anneal"`
key for exactly that reason.

Every episode this backend writes is tagged with the source convention
`openjarvis:<operator>` (see `tag_source`), so anneal's own wrap does not
mistake machine-originated noise for something a human said or decided.

Importing this module does nothing to OpenJarvis or to anneal — the
`openjarvis` imports below are deferred into function bodies so the module
loads fine without OpenJarvis installed. Only `build_backend_class()` and
`register()` need it importable, which is always true when OpenJarvis's own
plugin loader (`openjarvis.system.plugins.load_plugins`) is the one importing
a module that calls them — see `plugin.py`.
"""

from __future__ import annotations

import json
from typing import Any

SOURCE_PREFIX = "openjarvis"


def tag_source(source: str, *, operator: str) -> str:
    """Apply the `openjarvis:<operator>` convention to a machine-written source.

    A caller that already passed a namespaced source (anything with a colon)
    is left alone — this only fills in the convention when it is missing, it
    never overrides one a caller chose deliberately.
    """
    if source and ":" in source:
        return source
    return f"{SOURCE_PREFIX}:{source or operator}"


def _text(result: dict[str, Any]) -> str:
    """First text content block of an MCP tool result, per the MCP content-block shape."""
    for item in result.get("content", []) or []:
        if item.get("type") == "text":
            return item.get("text", "")
    return ""


def build_backend_class() -> type:
    """Build `AnnealMemoryBackend`, importing OpenJarvis's ABC lazily."""
    from openjarvis.tools.storage._stubs import MemoryBackend, RetrievalResult

    class AnnealMemoryBackend(MemoryBackend):
        """Routes the `MemoryBackend` ABC to anneal-memory over MCP.

        `delete`/`clear` are deliberately unsupported: anneal episodes are
        append-only, and a backend registered here must never be able to wipe
        a store built for continuity just because something called the
        generic document-chunk contract.
        """

        backend_id = "anneal"

        def __init__(
            self,
            client: Any,
            *,
            operator: str = "sdk",
            record_tool: str = "record",
            retrieve_tool: str = "retrieve_relevant",
        ) -> None:
            self._client = client
            self._operator = operator
            self._record_tool = record_tool
            self._retrieve_tool = retrieve_tool

        def _call(self, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
            result = self._client.call_tool(tool, arguments)
            if result.get("isError"):
                raise RuntimeError(f"anneal MCP tool {tool!r} failed: {_text(result)}")
            return result

        def store(
            self,
            content: str,
            *,
            source: str = "",
            metadata: dict[str, Any] | None = None,
        ) -> str:
            result = self._call(
                self._record_tool,
                {
                    "content": content,
                    "source": tag_source(source, operator=self._operator),
                    "metadata": metadata or {},
                },
            )
            return _text(result)

        def retrieve(
            self,
            query: str,
            *,
            top_k: int = 5,
            **kwargs: Any,
        ) -> list[RetrievalResult]:
            result = self._call(
                self._retrieve_tool,
                {"query": query, "top_k": top_k, **kwargs},
            )
            raw = _text(result)
            episodes = json.loads(raw) if raw else []
            return [
                RetrievalResult(
                    content=episode.get("content", ""),
                    score=episode.get("score", 0.0),
                    source=episode.get("source", ""),
                    metadata=episode.get("metadata", {}),
                )
                for episode in episodes
            ]

        def delete(self, doc_id: str) -> bool:
            raise NotImplementedError(
                "anneal episodes are append-only; MemoryRegistry cannot delete one"
            )

        def clear(self) -> None:
            raise NotImplementedError(
                "anneal is never wiped through the document-chunk MemoryBackend contract"
            )

    return AnnealMemoryBackend


def register(client: Any, *, operator: str = "sdk") -> None:
    """Register anneal in `MemoryRegistry` under the fixed key `"anneal"`.

    The key is not a parameter — it never collides with, or replaces,
    `tools.storage.default_backend` (which stays `"sqlite"`). Idempotent: a
    plugin module may be imported more than once in a process.
    """
    from openjarvis.core.registry import MemoryRegistry

    if MemoryRegistry.contains("anneal"):
        return
    backend_cls = build_backend_class()

    def factory(**kwargs: Any) -> Any:
        return backend_cls(client, operator=kwargs.pop("operator", operator), **kwargs)

    MemoryRegistry.register_value("anneal", factory)  # type: ignore[arg-type]


__all__: list[str] = ["SOURCE_PREFIX", "tag_source", "build_backend_class", "register"]
