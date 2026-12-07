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

import re
from typing import Any

SOURCE_PREFIX = "openjarvis"

#: anneal's `record` tool takes a typed episode and refuses an untyped one.
#: The `MemoryBackend` contract has no such notion, so a write that arrives
#: through it is an observation — the type anneal documents as
#: "pattern/insight", which is what a machine-written memory is. A caller with
#: a better answer passes `metadata["episode_type"]`.
EPISODE_TYPES = ("observation", "decision", "tension", "question", "outcome", "context")
DEFAULT_EPISODE_TYPE = "observation"

#: anneal answers in prose, not JSON: `record` says "Recorded observation
#: (8cd6c6a9) at <iso>", and `recall` lists "- (id) [type] <iso> [source]:
#: content", with a "(keyword 1x, ...)" note after the source from 4.x on. Both
#: are parsed here rather than asked for in another format — the MCP server has
#: no JSON mode for them (0.9.9 and 4.0.5, verified on this box).
RECORDED = re.compile(r"\(([0-9a-f]+)\)")
EPISODE_LINE = re.compile(
    r"^- \((?P<id>[0-9a-f]+)\) \[(?P<type>[a-z]+)\] (?P<at>\S+) "
    r"\[(?P<source>[^\]]*)\](?: \([^)]*\))?: (?P<content>.*)$"
)
#: `prepare_wrap` ends its compression package with this line, and answers
#: "No episodes since last wrap. Nothing to compress." with no token at all
#: when there is nothing to wrap (anneal 0.9.9 and 4.0.5, verified on a scratch
#: store). From 4.x the package opens with a header; the prompt to run in a
#: fresh context starts at the SYSTEM banner, and the header says how many wrap
#: steps follow this one.
WRAP_TOKEN = re.compile(r"Wrap token: ([0-9a-f]{32})")
WRAP_PROMPT = re.compile(r"^=== SYSTEM ===$.*", re.MULTILINE | re.DOTALL)
WRAP_STEPS_AFTER = re.compile(r"(\d+) more step\(s\) after this one")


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
            retrieve_tool: str = "recall",
            episode_type: str = DEFAULT_EPISODE_TYPE,
        ) -> None:
            self._client = client
            self._operator = operator
            self._episode_type = episode_type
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
            metadata = dict(metadata or {})
            episode_type = metadata.pop("episode_type", self._episode_type)
            if episode_type not in EPISODE_TYPES:
                raise ValueError(f"episode_type {episode_type!r} is not one of {EPISODE_TYPES}")
            result = self._call(
                self._record_tool,
                {
                    "content": content,
                    "episode_type": episode_type,
                    "source": tag_source(source, operator=self._operator),
                    "metadata": metadata,
                },
            )
            text = _text(result)
            found = RECORDED.search(text)
            # The sentence is anneal's, the id is the document id this contract
            # promised its caller — returning the sentence gives a caller a
            # string it cannot look anything up with.
            return found.group(1) if found else text

        def retrieve(
            self,
            query: str,
            *,
            top_k: int = 5,
            **kwargs: Any,
        ) -> list[RetrievalResult]:
            result = self._call(
                self._retrieve_tool,
                {"keyword": query, "limit": top_k, **kwargs},
            )
            out = []
            for rank, line in enumerate(_text(result).splitlines()):
                match = EPISODE_LINE.match(line.strip())
                if not match:
                    continue
                out.append(
                    RetrievalResult(
                        content=match["content"],
                        # anneal 4.x ranks recall by relevance but quotes no
                        # score (1.x filtered, newest first). The score is the
                        # rank order and nothing more, rather than inventing a
                        # similarity the server never computed.
                        score=1.0 / (rank + 1),
                        source=match["source"],
                        metadata={"episode_id": match["id"], "episode_type": match["type"],
                                  "at": match["at"]},
                    )
                )
            return out

        # The wrap is not part of the MemoryBackend contract: it is anneal's own
        # three-step close of a session, exposed so one process — the one
        # already holding this store's server — can land it for a caller that
        # must never open the store itself.

        def prepare_wrap(self) -> dict[str, Any]:
            """Open a wrap. `ready` is False, with no token, when nothing is there to wrap.

            `prompt` is what to run in a fresh context (the whole package before
            4.x, which has no banner); `steps_after` counts the wraps still to
            do once this one is saved.
            """
            package = _text(self._call("prepare_wrap", {}))
            found = WRAP_TOKEN.search(package)
            prompt = WRAP_PROMPT.search(package)
            steps = WRAP_STEPS_AFTER.search(package)
            return {
                "ready": found is not None,
                "package": package,
                "wrap_token": found.group(1) if found else None,
                "prompt": prompt.group(0) if prompt else package,
                "steps_after": int(steps.group(1)) if steps else 0,
            }

        def save_continuity(self, text: str, wrap_token: str) -> str:
            """Close the wrap with a compressed continuity file.

            Before 4.0 anneal refused a file lacking its four sections; since, it
            checks only that the text is non-empty, under the step's character cap,
            and answers the open step's token.
            """
            return _text(self._call("save_continuity", {"text": text, "wrap_token": wrap_token}))

        def wrap_cancel(self, wrap_token: str) -> str:
            """Close the wrap without saving: its episodes go back to wait for the next one."""
            return _text(self._call("wrap_cancel", {"wrap_token": wrap_token}))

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
