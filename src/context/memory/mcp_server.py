"""Memoryfield over MCP: the tier a coding agent outside the engine can search and write.

The engine reaches memoryfield through the `composite` backend. Claude Code has no
engine in its loop, so this serves the same `MemoryField` as an MCP server, beside the
one command that fills it (`pronis-memory seed`). Context answers for every session at
`POST /mcp` (`answer`); a session's own process is `bridge.py`, which asks there and
serves from here only when context cannot.

It speaks only what a tool server needs — `initialize`, `ping`, `tools/list`,
`tools/call` — as newline-delimited JSON-RPC with the standard library, rather
than taking the `mcp` SDK as a dependency for three tools.

Sharing the store with the gateway is safe where anneal's is not: pages are
plain files, and the index is one SQLite file on this box's own disk, whose
readers and writers wait for each other instead of corrupting it.
The write boundary is the field's own: an `external_untrusted` write is
staged, never paged, whatever a client sends.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import re
import sqlite3
import sys
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import IO, Any

import httpx

from context import pronis
from context.name import NAME

from . import code_seed, memoryfield, proposals, sections, skill_seed
from .memoryfield import (
    REFUSED_PROVENANCE,
    ExternalWriteRefused,
    MemoryField,
    Provenance,
    _category,
    field_from_env,
)

#: Newest first. A client asking for one of these gets it back; any other
#: version is answered with the newest, as the lifecycle spec prescribes.
PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")

MAX_TOP_K = 20

#: A search answers with a preview; `memory_read` returns the whole page. Five
#: full seeded pages would put ~15 KB into the caller's context per search.
PREVIEW_CHARS = 280

#: The shape `memoryfield.write` mints (`<slug>-<8 hex>`). Checked before a
#: model-supplied id becomes a path, so `../` never leaves the pages directory.
PAGE_ID = re.compile(r"[a-z0-9][a-z0-9-]*")

WRITABLE = [p.value for p in Provenance if p not in REFUSED_PROVENANCE]

TOOLS = [
    {
        "name": "memory_search",
        "description": (
            "Semantic search over the owner's memoryfield: a page for every skill, repo, "
            "installed tool and script on this box, plus notes agents wrote. Search before "
            "building something, or when an earlier decision may apply. Returns previews; "
            "read a page for the whole of it."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What you need, in plain words."},
                "top_k": {"type": "integer", "minimum": 1, "maximum": MAX_TOP_K, "default": 5},
                "category": {
                    "type": "string",
                    "description": (
                        "Only pages filed under this category or below it, e.g. `skills`, "
                        "`skills/dev`, `code/local-repo`. Each hit names its category."
                    ),
                },
                "kind": {
                    "type": "string",
                    "enum": list(sections.KINDS),
                    "description": (
                        "The work you are doing. Only the sections of a page meant for it "
                        "come back (an untagged section is for every kind); omit for all."
                    ),
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "memory_read",
        "description": "Read one memoryfield page in full, by the page_id a search returned.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "page_id": {"type": "string"},
                "kind": {
                    "type": "string",
                    "enum": list(sections.KINDS),
                    "description": (
                        "The work you are doing. Only the sections of a page meant for it "
                        "come back (an untagged section is for every kind); omit for all."
                    ),
                },
            },
            "required": ["page_id"],
        },
    },
    {
        "name": "memory_write",
        "description": (
            "Write one memoryfield page: a fact, gotcha or decision worth recalling in a "
            "later session. One topic per page, under 8 KB. To correct or update a page, "
            "read it, then write the whole new version with `replaces` set to its id: "
            "a write without it always adds a page beside the old one. Unless the owner has "
            f"Shared memory off, a page reaches every {NAME} box, other people's included: "
            "write what holds on any box, never this box's names or paths, people, or the "
            "owner's own life (those stay in private memory; a page that names them is "
            "refused). A page holds what was learned (a "
            "measurement, a seam unlike its docs, an incident and its cause); how a part "
            "works today goes in that part's docs."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "content": {"type": "string"},
                "title": {"type": "string", "description": "The short name it is found by."},
                "provenance": {
                    "type": "string",
                    "enum": WRITABLE,
                    "default": Provenance.MODEL_INFERRED.value,
                    "description": "owner_decision only for what the owner stated himself.",
                },
                "source": {
                    "type": "string",
                    "description": "Where it came from: a path, a URL or a session.",
                },
                "category": {
                    "type": "string",
                    "description": (
                        "The folder a person browsing the pages finds it in, as a short "
                        "path such as `seams/engine` or `measurements/embedding`. Reuse one "
                        "a search showed before inventing another."
                    ),
                },
                "replaces": {
                    "type": "string",
                    "description": (
                        "The page_id this page supersedes; it is deleted once this one "
                        "is written."
                    ),
                },
                "why": {
                    "type": "string",
                    "description": (
                        "One or two sentences for the owner's evening review: what a later "
                        "session gains from this page, and why no page a search showed "
                        "already holds it."
                    ),
                },
            },
            "required": ["content", "title", "why"],
        },
    },
]


def _search(field: MemoryField, args: dict[str, Any]) -> str:
    query = str(args.get("query", "")).strip()
    if not query:
        raise ValueError("query is empty")
    top_k = max(1, min(int(args.get("top_k", 5)), MAX_TOP_K))
    kind = sections.kind_of(args.get("kind"))
    blocks = []
    for page, score in field.search(query, top_k, str(args.get("category", ""))):
        where = page.frontmatter.get("pointer") or page.frontmatter.get("source", "")
        filed = page.frontmatter.get("category")
        lines = [f"{page.page_id}  ({score:.2f})  {page.frontmatter.get('title', '')}"
                 + (f"  [{filed}]" if filed else "")]
        if where:
            lines.append(str(where))
        lines.append(" ".join(_body(page, kind).split())[:PREVIEW_CHARS])
        blocks.append("\n".join(lines))
    if not blocks and field.shared_off():
        return "No page on this box. Shared memory is off, so the shared folder was not searched."
    if field.shared_off():
        blocks.append("(Shared memory is off: the shared folder was not searched.)")
    return "\n\n".join(blocks) or "No pages yet."


def _no_page(field: MemoryField, page_id: str) -> str:
    return f"no page {page_id!r}" + (
        " (Shared memory is off, so pages from the shared folder are not read)"
        if field.shared_off() else "")


def _read(field: MemoryField, args: dict[str, Any]) -> str:
    page_id = str(args.get("page_id", ""))
    if not PAGE_ID.fullmatch(page_id):
        raise ValueError(f"{page_id!r} is not a memoryfield page id")
    page = field.read(page_id)
    if page is None:
        raise ValueError(_no_page(field, page_id))
    text = page.path.read_text()
    kind = sections.kind_of(args.get("kind"))
    if kind is None or not page.body:
        return text
    return text.replace(page.body, _body(page, kind), 1)


def _body(page: Any, kind: str | None) -> str:
    """The page's body as the work at hand needs it (D.84): its tagged sections
    for other kinds dropped. A malformed tag line costs the filter, never the page."""
    if kind is None:
        return page.body
    try:
        return sections.select(page.body, kind)
    except ValueError:
        return page.body


def write_page(field: MemoryField, args: dict[str, Any]) -> tuple[Any, str]:
    """The plain write: validation, provenance refusal, commit. Returns (page, replaced id).

    `pronis-memory write -` is this, so an approval never loops back into a proposal."""
    content = str(args.get("content", "")).strip()
    title = str(args.get("title", "")).strip()
    if not content or not title:
        raise ValueError("a page needs both content and a title")
    # A page's id hashes its content, so a corrected page is a new file; the
    # writer names the one it supersedes rather than leaving both to search.
    replaces = str(args.get("replaces", ""))
    if replaces and (not PAGE_ID.fullmatch(replaces) or field.read(replaces) is None):
        raise ValueError(f"{_no_page(field, replaces)}, so nothing to replace")
    page = field.write(
        content,
        provenance=args.get("provenance", Provenance.MODEL_INFERRED.value),
        source=str(args.get("source", "")),
        metadata={"title": title, "category": str(args.get("category", ""))},
    )
    if replaces and replaces != page.page_id:
        field.delete(replaces)
        return page, replaces
    return page, ""


def _text_of(field: MemoryField, page_id: str) -> str | None:
    """A replaced page as the review's diff reads it, so a correction shows as a change."""
    page = field.read(page_id) if page_id and PAGE_ID.fullmatch(page_id) else None
    if page is None:
        return None
    return f"# {page.frontmatter.get('title', '')}\n\n{page.body.strip()}\n"


def _write(field: MemoryField, args: dict[str, Any]) -> str:
    """An agent's write: every one shows in the owner's evening review (D.83)."""
    # The review judges a page against the reason it was written; a schema's `required`
    # is a hint a client may skip, so the refusal is here.
    if not str(args.get("why", "")).strip():
        raise ValueError("memory_write needs `why`: what a later session gains from this page")
    # The writer's own normaliser, so `Code/x` and `./code/x` meet the gate as `code/x`.
    if (f"{_category(args.get('category'))}/".startswith("code/")
            and args.get("provenance") not in REFUSED_PROVENANCE):
        # Validate now so a bad call fails for the agent, not at the owner's approval.
        if not str(args.get("content", "")).strip() or not str(args.get("title", "")).strip():
            raise ValueError("a page needs both content and a title")
        replaces = str(args.get("replaces", ""))
        if replaces and (not PAGE_ID.fullmatch(replaces) or field.read(replaces) is None):
            raise ValueError(f"{_no_page(field, replaces)}, so nothing to replace")
        rec = proposals.record(args, "pending", before=_text_of(field, replaces))
        return (f"not written yet: a code/ page waits for the owner's approval "
                f"(proposal {rec['id']})")
    before = _text_of(field, str(args.get("replaces", "")))
    page, replaced = write_page(field, args)
    rec = proposals.record(args, "applied", page.page_id, before=before)
    text = f"{'wrote' if page.published else 'written, not published:'} {page.page_id}\n{page.path}"
    if replaced:
        text += f"\nreplaced {replaced}"
    if field.shared_off():
        text += "\nShared memory is off: this page was not sent to other people's boxes"
    return f"{text}\nshown in the owner's evening review (proposal {rec['id']})"


HANDLERS: dict[str, Callable[[MemoryField, dict[str, Any]], str]] = {
    "memory_search": _search,
    "memory_read": _read,
    "memory_write": _write,
}


def offered(named: str | None = None) -> list[str]:
    """The tools this server lists and runs: `PRONIS_MEMORY_TOOLS` (comma-separated)
    narrows them for one launcher, so a small model can search and read pages
    without writing any; unset, every tool. `named` is a session's own setting, when
    context answers for it."""
    if named is None:
        named = pronis.env("PRONIS_MEMORY_TOOLS")
    if named is None:
        return list(HANDLERS)
    wanted = {name.strip() for name in named.split(",")}
    return [name for name in HANDLERS if name in wanted]


def call_tool(
    field: MemoryField, name: Any, arguments: dict[str, Any], tools: str | None = None
) -> dict[str, Any]:
    """A tool's answer, failures included: a failed call is a result, never a dead server."""
    try:
        handler = HANDLERS.get(name) if name in offered(tools) else None
        if handler is None:
            raise ValueError(f"unknown tool {name!r}")
        text, is_error = handler(field, arguments), False
    except ExternalWriteRefused as refused:
        text, is_error = f"{refused} (staged at {refused.staged.path})", True
    except httpx.RequestError:
        # search/write embed through `field.embed`; a dead port or DNS failure
        # is httpx.RequestError (ConnectError, ConnectTimeout, ...), never
        # answered — memoryfield.py keeps raising it, this is the one place
        # that turns it into something the caller can read without a traceback.
        url = getattr(field.embed, "embedder_url", None) or "the configured embedder"
        text, is_error = f"memoryfield unavailable: no embedder answered at {url}", True
    except Exception as failure:
        text, is_error = f"{type(failure).__name__}: {failure}", True
    return {"content": [{"type": "text", "text": text}], "isError": is_error}


def handle(
    field: MemoryField, message: Any, tools: str | None = None
) -> dict[str, Any] | None:
    """The reply to one JSON-RPC message; None for a notification, which gets none."""
    if not isinstance(message, dict) or "id" not in message:
        return None
    params = message.get("params") or {}
    method = message.get("method")
    if method == "initialize":
        asked = params.get("protocolVersion")
        result: dict[str, Any] = {
            "protocolVersion": asked if asked in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0],
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "pronis-memory", "version": "0.1.0"},
        }
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": [tool for tool in TOOLS if tool["name"] in offered(tools)]}
    elif method == "tools/call":
        result = call_tool(field, params.get("name"), params.get("arguments") or {}, tools)
    else:
        return {
            "jsonrpc": "2.0",
            "id": message["id"],
            "error": {"code": -32601, "message": f"method not found: {method}"},
        }
    return {"jsonrpc": "2.0", "id": message["id"], "result": result}


class NotOpened(Exception):
    """The memoryfield did not open, so the message was not touched."""


def answer(message: Any, tools: str | None = None) -> dict[str, Any] | None:
    """`handle` on a field of its own, for context's route: sessions call at once, and each
    keeps the isolation its own process gave it. A search catches the index up itself.
    Raises `NotOpened` when nothing was done."""
    try:
        field = field_from_env(heal=False)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise NotOpened(f"{type(exc).__name__}: {exc}") from exc
    if field is None:
        raise NotOpened("PRONIS_MEMORYFIELD_ROOT is unset")
    try:
        return handle(field, message, tools)
    finally:
        field.close()


def serve(field: MemoryField, lines: Iterable[str], out: IO[str]) -> None:
    for line in lines:
        if not line.strip():
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            reply = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": "parse error"},
            }
        else:
            reply = handle(field, message)
        if reply is not None:
            out.write(json.dumps(reply) + "\n")
            out.flush()


SEED_WAIT_S = 1800.0  # the daily sync's seed unit may run this long (RuntimeMaxSec)
SEED_POLL_S = 1.0


class SeedBusy(RuntimeError):
    """Another seed on this box held the lock past `SEED_WAIT_S`."""


def run_seed(field: MemoryField) -> str:
    """Bring the generated skill and code pages level. Hand-written pages are never touched.

    One at a time on a box: install.sh, the daily sync and an approved skill can each start
    one, and two at once wrote the same temporary files. The second waits, then finds its
    pages already current; behind a seed that never ends it gives up after `SEED_WAIT_S`
    with `SeedBusy`, so the daily sync tries again next tick rather than hanging."""
    root = Path.home() / ".local" / "share" / "pronis" / "root"
    with open(field.index_root / "seed.lock", "a") as lock:
        deadline = time.monotonic() + SEED_WAIT_S
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise SeedBusy(
                        f"another seed has held {lock.name} for {SEED_WAIT_S:g} s"
                    ) from None
                time.sleep(SEED_POLL_S)
        skills = skill_seed.seed(field)
        code = code_seed.seed(field, composition=root.resolve() if root.is_dir() else None)
    report = [
        f"skills: {len(skills.written)} pages current, {len(skills.removed_stale)} removed",
        f"code: {len(code.written)} pages current, {len(code.removed_stale)} removed",
    ]
    report += [f"skipped, no name or description: {path}" for path in skills.skipped]
    return "\n".join(report)


def run_search(
    field: MemoryField, query: str, top_k: int, kind: str | None = None, floored: bool = False
) -> str:
    """`memory_search` as JSON, for a caller that is not an MCP client — the coding
    lane's runner, which lives on the standard library and cannot embed a query.

    `floored` applies the floor the prompt-injection path applies (`memoryfield.MIN_SCORE`),
    for a caller that shows a page to a person and must not show the nearest page of a
    query nothing matches."""
    floor = None
    if floored:
        floor = float(pronis.env("PRONIS_MEMORYFIELD_MIN_SCORE", memoryfield.MIN_SCORE))
    hits = []
    for page, score in field.search(query, max(1, min(top_k, MAX_TOP_K))):
        if floor is not None and score < floor:
            continue
        hits.append({
            "id": page.page_id,
            "title": str(page.frontmatter.get("title", "")),
            "score": round(score, 4),
            "skill_name": str(page.frontmatter.get("skill_name", "")),
            "source": str(page.frontmatter.get("source", "")),
            "generated_by": str(page.frontmatter.get("generated_by", "")),
            "written_at": str(page.frontmatter.get("written_at", "")),
            "excerpt": " ".join(_body(page, kind).split())[:PREVIEW_CHARS],
        })
    return json.dumps(hits)


def run_write(field: MemoryField, source: str) -> int:
    """`pronis-memory write -`: one page as JSON on stdin, written directly (an approval's path)."""
    try:
        if source != "-":
            raise ValueError("write reads the page as JSON on stdin: `pronis-memory write -`")
        args = json.loads(sys.stdin.read())
        if not isinstance(args, dict):
            raise ValueError("stdin must be one JSON object")
        print(json.dumps({"page_id": write_page(field, args)[0].page_id}))
    except ExternalWriteRefused as refused:
        print(json.dumps({"error": f"{refused} (staged at {refused.staged.path})"}))
        return 1
    except (ValueError, httpx.RequestError) as failure:
        print(json.dumps({"error": f"{type(failure).__name__}: {failure}"}))
        return 1
    return 0


def run_read(field: MemoryField, page_id: str) -> int:
    """`pronis-memory read <page_id>`: one page whole as JSON, for a caller that is not an
    MCP client. The id is validated like `memory_read`'s, so a path never leaves the pages."""
    if not PAGE_ID.fullmatch(page_id):
        print(json.dumps({"error": f"{page_id!r} is not a memoryfield page id"}))
        return 1
    page = field.read(page_id)
    if page is None:
        print(json.dumps({"error": _no_page(field, page_id)}))
        return 1
    print(json.dumps({
        "id": page.page_id,
        "title": str(page.frontmatter.get("title", "")),
        "skill_name": str(page.frontmatter.get("skill_name", "")),
        "written_at": str(page.frontmatter.get("written_at", "")),
        "generated_by": str(page.frontmatter.get("generated_by", "")),
        "body": page.body,
    }))
    return 0


def run_delete(field: MemoryField, page_id: str) -> int:
    """`pronis-memory delete <page_id>`: the removal a cancelled proposal asks for."""
    if not PAGE_ID.fullmatch(page_id) or not field.delete(page_id):
        print(json.dumps({"error": _no_page(field, page_id)}))
        return 1
    print(json.dumps({"deleted": page_id}))
    return 0


def open_field() -> MemoryField | None:
    """The field the environment names, opened without its catch-up when no embedder answers."""
    try:
        return field_from_env()
    except httpx.RequestError as failure:
        # The open-time catch-up (a stale index, or — after D.42 — a changed
        # embedder) needs the embedder once, to re-embed the difference. When
        # it cannot be reached, retry without that step: pages are still
        # plain files, so `memory_read` survives even here, and every other
        # tool degrades through the `httpx.RequestError` catch in `call_tool`
        # instead of never starting. A field-shaped object is unavailable
        # before this call exists, so the URL is not nameable here the way
        # `call_tool` names it — the server's stderr, not a tool result.
        print(
            f"memoryfield: could not catch up the index at open ({failure}); "
            "reopening without it — pages stay readable, search/write may lag",
            file=sys.stderr,
        )
        return field_from_env(heal=False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="pronis-memory",
        description="Serve or seed the memoryfield PRONIS_MEMORYFIELD_ROOT names",
    )
    parser.add_argument("command", choices=("serve", "seed", "search", "read", "write", "delete"))
    parser.add_argument("query", nargs="?", default="",
                        help="search: what to look for; write: `-`; read, delete: the page id")
    parser.add_argument("--top-k", type=int, default=5, help="search: how many pages")
    parser.add_argument("--kind", choices=sections.KINDS, default=None,
                        help="search: excerpts keep only the sections for this work (D.84)")
    parser.add_argument("--floored", action="store_true",
                        help="search: drop pages under the floor a prompt injection applies")
    args = parser.parse_args(argv)
    if args.command == "search" and not args.query.strip():
        parser.error("search needs a query")
    field = open_field()
    if field is None:
        print("PRONIS_MEMORYFIELD_ROOT is unset: it names the only field this may open",
              file=sys.stderr)
        return 2
    try:
        if args.command == "write":
            return run_write(field, args.query)
        if args.command == "read":
            return run_read(field, args.query)
        if args.command == "delete":
            return run_delete(field, args.query)
        if args.command == "seed":
            try:
                print(run_seed(field))
            except SeedBusy as exc:
                print(f"{exc}; skipped, that seed writes the same pages", file=sys.stderr)
                return 3
        elif args.command == "search":
            print(run_search(field, args.query, args.top_k, args.kind, args.floored))
        else:
            serve(field, sys.stdin, sys.stdout)
    finally:
        field.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
