"""`pronis-memory`: a coding session's memory server, kept small by asking the one in context.

Every Claude Code or omp session starts its own `pronis-memory serve`. Opening the field in
each held about 23 MB a session. This hands each message to `POST /mcp` on context (:18701),
which opens the field there, and imports only what that takes.

It serves the message itself, as every session did before, and then keeps the field open until
the session ends, when context cannot: it is down, runs a release without the route, refuses
the token (a sandboxed tab has none), or answers for another field than this process's settings
name (a test, a worktree). A message that was sent and lost is asked again here unless it
writes a page: a second write could land twice.

Every other command (`seed`, `search`, ...) is `mcp_server`'s, in this process.
"""

from __future__ import annotations

import http.client
import json
import os
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import IO, Any
from urllib.parse import urlsplit

from context import pronis

PATH = "/mcp"
#: This process's memory settings and the tools it may offer, as JSON.
SETTINGS_HEADER = "x-pronis-memory"
#: A write commits, pulls and pushes, each step up to 30 s, behind any other write.
TIMEOUT_S = 300.0

_SETTINGS = {"PRONIS_LLAMACPP_EMBED_URL", "PRONIS_OLLAMA_URL", "PRONIS_PRIVATE_WORDS",
             "PRONIS_PROPOSALS_DIR", "PRONIS_ADDONS_OFF"}


def settings() -> dict[str, str]:
    """What decides, in this process, which pages a call reads and where a write goes."""
    return {name: value for name, value in os.environ.items()
            if name.startswith("PRONIS_MEMORYFIELD_") or name in _SETTINGS}


class Lost(Exception):
    """The message reached context, which did not answer it."""


def ask(line: str) -> tuple[bool, str]:
    """Context's answer to one message ("" for a notification), or (False, "") when it did
    nothing with it. Raises `Lost` when it may have."""
    token_file = Path.home() / ".config" / "pronis" / "tokens" / "claude-code"
    try:
        token = token_file.read_text(encoding="utf-8").strip()
    except OSError:
        return False, ""
    url = urlsplit(pronis.env("PRONIS_CONTEXT_URL") or "http://127.0.0.1:18701")
    # The token and the pages stay on this box, whatever PRONIS_CONTEXT_URL says.
    if url.hostname not in ("127.0.0.1", "::1", "localhost"):
        return False, ""
    link = http.client.HTTPConnection(url.hostname, url.port or 80, timeout=TIMEOUT_S)
    try:
        try:
            link.connect()
        except OSError:
            return False, ""
        try:
            link.request("POST", PATH, line.encode(), {
                "authorization": f"Bearer {token}", "content-type": "application/json",
                SETTINGS_HEADER: json.dumps(
                    {"settings": settings(), "tools": pronis.env("PRONIS_MEMORY_TOOLS")}),
            })
            answer = link.getresponse()
            body = answer.read().decode()
        except (OSError, http.client.HTTPException) as exc:
            raise Lost(f"{type(exc).__name__}: {exc}") from exc
    finally:
        link.close()
    if answer.status in (200, 202):
        return True, body
    if answer.status >= 500:
        raise Lost(f"HTTP {answer.status}")
    # Claude Code keeps this in the server's log: the only sign that a session saves nothing.
    print(f"memory: context refused ({answer.status}: {body[:300]}); served here", file=sys.stderr)
    return False, ""


def _write_unknown(line: str, lost: Lost) -> str:
    """The reply to a page write that was lost, or "" for a message that is safe to repeat."""
    try:
        message: Any = json.loads(line)
        if message["params"]["name"] != "memory_write":
            return ""
    except (ValueError, KeyError, TypeError):
        return ""
    text = (f"no answer from the memory server ({lost}): the page may or may not be written. "
            "Search for it before writing it again.")
    return json.dumps({"jsonrpc": "2.0", "id": message.get("id"), "result": {
        "content": [{"type": "text", "text": text}], "isError": True}})


def serve(lines: Iterable[str], out: IO[str]) -> None:
    field = None
    try:
        for line in lines:
            if not line.strip():
                continue
            try:
                done, reply = ask(line)
            except Lost as lost:
                reply = _write_unknown(line, lost)
                done = bool(reply)
            if done:
                if reply:
                    out.write(reply + "\n")
                    out.flush()
                continue
            from . import mcp_server

            if field is None:
                try:
                    field = mcp_server.open_field()
                except (OSError, ValueError, mcp_server.sqlite3.Error) as exc:
                    # Tried again at the next message; the session keeps its server meanwhile.
                    try:
                        message = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(message, dict) and "id" in message:
                        out.write(json.dumps({"jsonrpc": "2.0", "id": message["id"], "error": {
                            "code": -32603, "message": f"the memoryfield did not open: {exc}"}})
                            + "\n")
                        out.flush()
                    continue
            mcp_server.serve(field, [line], out)
    finally:
        if field is not None:
            field.close()


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args == ["serve"] and pronis.env("PRONIS_MEMORYFIELD_ROOT"):
        serve(sys.stdin, sys.stdout)
        return 0
    from . import mcp_server

    return mcp_server.main(args)


if __name__ == "__main__":
    raise SystemExit(main())
