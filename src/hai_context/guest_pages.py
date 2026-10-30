"""The owner's pages, lent read-only through the guest door at `POST /mcp`.

A guest's app gets two tools, `pages_search` and `pages_read`, over the categories the owner
lists in `sharing.json` `pages` (by default his writing, thinking and research skills). There
is no write tool and no way to name a page outside those categories: a page outside them is
"no page", as if it did not exist. A skill page answers with the skill's whole `SKILL.md` from
the plugin package it was seeded from, since the page itself holds only its summary; any other
page answers with its title and body, never its frontmatter (the host, the author, a path).

The protocol is MCP's Streamable HTTP with plain JSON answers: one JSON-RPC message per POST,
no session, no event stream. The JSON-RPC methods are the stdio server's (`memory/mcp_server`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from hai_context.memory.mcp_server import MAX_TOP_K, PAGE_ID, PREVIEW_CHARS, PROTOCOL_VERSIONS
from hai_context.memory.memoryfield import MemoryField, Page, _category

#: What a guest's app reads when the owner's `sharing.json` names no `pages`.
DEFAULT_PAGES = ("skills/hai-write", "skills/hai-think", "skills/hai-research")

TOOLS = [
    {
        "name": "pages_search",
        "description": (
            "Search the methods the owner of this model shares with you: how he writes, "
            "thinks, researches and takes meeting minutes. Use it before a writing, research "
            "or meeting-notes task, then read the page that fits. Returns short previews."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What you need, in plain words."},
                "top_k": {"type": "integer", "minimum": 1, "maximum": MAX_TOP_K, "default": 5},
            },
            "required": ["query"],
        },
    },
    {
        "name": "pages_read",
        "description": "Read one shared page in full, by the page_id a search returned.",
        "inputSchema": {
            "type": "object",
            "properties": {"page_id": {"type": "string"}},
            "required": ["page_id"],
        },
    },
]


def lent(page: Page, categories: tuple[str, ...]) -> bool:
    filed = str(page.frontmatter.get("category", ""))
    return any(filed == c or filed.startswith(f"{c}/") for c in categories)


def _skill_file(page: Page, plugins: Path | None) -> Path | None:
    """The `SKILL.md` a seeded skill page summarises: `skills/<package>` + `skill_name`."""
    package = str(page.frontmatter.get("category", "")).removeprefix("skills/")
    name = str(page.frontmatter.get("skill_name", ""))
    if plugins is None or not PAGE_ID.fullmatch(package) or not PAGE_ID.fullmatch(name):
        return None
    path = plugins / package / "skills" / name / "SKILL.md"
    return path if path.is_file() else None


def search(field: MemoryField, categories: tuple[str, ...], args: dict[str, Any]) -> str:
    query = str(args.get("query", "")).strip()
    if not query:
        raise ValueError("query is empty")
    top_k = max(1, min(int(args.get("top_k", 5)), MAX_TOP_K))
    hits = [hit for c in categories for hit in field.search(query, top_k, c)]
    hits.sort(key=lambda hit: hit[1], reverse=True)
    blocks = [
        f"{page.page_id}  {page.frontmatter.get('title', '')}\n"
        + " ".join(page.body.split())[:PREVIEW_CHARS]
        for page, _ in hits[:top_k]
    ]
    return "\n\n".join(blocks) or "No shared pages match."


def read(
    field: MemoryField, categories: tuple[str, ...], plugins: Path | None, args: dict[str, Any]
) -> str:
    page_id = str(args.get("page_id", ""))
    page = field.read(page_id) if PAGE_ID.fullmatch(page_id) else None
    if page is None or not lent(page, categories):
        raise ValueError(f"no page {page_id!r}")
    skill = _skill_file(page, plugins)
    if skill is not None:
        return skill.read_text()
    return f"# {page.frontmatter.get('title', page_id)}\n\n{page.body}"


def handle(
    field: MemoryField | None,
    categories: tuple[str, ...],
    plugins: Path | None,
    message: Any,
) -> dict[str, Any] | None:
    """The reply to one JSON-RPC message; None for a notification."""
    if not isinstance(message, dict) or "id" not in message:
        return None
    raw_params = message.get("params")
    params: dict[str, Any] = raw_params if isinstance(raw_params, dict) else {}
    method = message.get("method")
    if method == "initialize":
        asked = params.get("protocolVersion")
        result: dict[str, Any] = {
            "protocolVersion": asked if asked in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0],
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "owner-pages", "version": "0.1.0"},
        }
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": TOOLS}
    elif method == "tools/call":
        name, args = params.get("name"), params.get("arguments") or {}
        try:
            if field is None:
                raise ValueError("the owner shares no pages right now")
            if not isinstance(args, dict):
                raise ValueError("arguments must be an object")
            if name == "pages_search":
                text = search(field, categories, args)
            elif name == "pages_read":
                text = read(field, categories, plugins, args)
            else:
                raise ValueError(f"unknown tool {name!r}")
            is_error = False
        # The embedder down, a bad argument, a page that moved: a result the model reads, never
        # a dead tool. The message never carries a path: only ValueError text is shown.
        except ValueError as failure:
            text, is_error = str(failure), True
        except Exception as failure:  # noqa: BLE001
            text, is_error = f"the owner's pages are unavailable ({type(failure).__name__})", True
        result = {"content": [{"type": "text", "text": text}], "isError": is_error}
    else:
        return {
            "jsonrpc": "2.0",
            "id": message["id"],
            "error": {"code": -32601, "message": f"method not found: {method}"},
        }
    return {"jsonrpc": "2.0", "id": message["id"], "result": result}


def categories_of(raw: object) -> tuple[str, ...]:
    """`sharing.json` `pages`: absent is the default list, anything malformed lends nothing."""
    if raw is None:
        return DEFAULT_PAGES
    if not isinstance(raw, list):
        return ()
    return tuple(c for c in (_category(v) for v in raw if isinstance(v, str)) if c)
