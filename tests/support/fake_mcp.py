"""A fake anneal MCP server, plus a minimal MCP stdio client to drive it.

HARD RULE for the memory/ test suite: **the owner's anneal store is never
touched, started, or read.** Every test in test_memory_anneal_backend.py talks
to the subprocess launched here — a from-scratch stand-in that speaks the same
JSON-RPC-over-stdio shape OpenJarvis's own MCP transport uses (newline-
delimited JSON, an `initialize` handshake, `tools/call` returning a
`{"content": [...], "isError": bool}` envelope) — or, in the one contract test,
to the real `anneal-memory` binary against a store in `tmp_path`.

The tool shapes below are anneal 4.0.5's own: a `record` that refuses an
untyped episode, a `recall` whose lines carry a note after the source, a
`prepare_wrap` with a header before the prompt, a `save_continuity` that refuses
only empty text, and prose answers rather than JSON. This file said `retrieve_relevant`
with a `query` and a JSON reply for a while — a tool that does not exist —
and every test passed against the fiction while the backend could not write a
single episode. Change a shape here only to match what the binary answers.
"""

from __future__ import annotations

import itertools
import json
import subprocess
import sys
from typing import Any

# Runs as its own subprocess. Keeps one in-memory episode list for the life of
# that process, so a test can store() then retrieve() within one fake server.
SERVER_SCRIPT = r"""
import json
import sys

episodes = []
next_id = 1
wrap_token = None

def respond(id_, result):
    if id_ is None:
        return
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": id_, "result": result}) + "\n")
    sys.stdout.flush()

def tool_result(text, is_error=False):
    return {"content": [{"type": "text", "text": text}], "isError": is_error}

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    request = json.loads(line)
    method = request.get("method")
    params = request.get("params") or {}
    id_ = request.get("id")

    if method == "initialize":
        respond(id_, {"capabilities": {}})
    elif method == "notifications/initialized":
        pass
    elif method == "tools/call":
        name = params.get("name")
        arguments = params.get("arguments") or {}
        if name == "record":
            if not arguments.get("episode_type"):
                respond(id_, tool_result("Error: episode_type is required", is_error=True))
                continue
            episode = {
                "id": "%08x" % next_id,
                "type": arguments["episode_type"],
                "content": arguments.get("content", ""),
                "source": arguments.get("source", ""),
                "metadata": arguments.get("metadata", {}),
            }
            episodes.append(episode)
            respond(id_, tool_result(
                "Recorded %s (%s) at 2026-01-01T00:00:00Z" % (episode["type"], episode["id"])))
            next_id += 1
        elif name == "recall":
            keyword = arguments.get("keyword", "")
            limit = arguments.get("limit", 100)
            matches = [e for e in reversed(episodes) if keyword in e["content"]][:limit]
            lines = ["Found %d episodes (showing %d):" % (len(matches), len(matches))]
            line = ("- (%(id)s) [%(type)s] 2026-01-01T00:00:00Z [%(source)s]"
                    " (keyword 1x, in its opening): %(content)s")
            lines += [line % e for e in matches]
            respond(id_, tool_result("\n".join(lines)))
        elif name == "prepare_wrap":
            if not episodes:
                respond(id_, tool_result("No episodes since last wrap. Nothing to compress."))
                continue
            wrap_token = "%032x" % next_id
            respond(id_, tool_result(
                "Ready: %d episode(s) of 2026-01-01.\nWrap token: %s\n"
                "Step: 2026-01-01 (%d episode(s)); 0 more step(s) after this one.\n"
                "Memory limit: 26,000 characters.\n\n"
                "The prompt is everything from the SYSTEM banner below to the end.\n\n"
                "=== SYSTEM ===\nCompress these episodes.\n=== USER ===\n%s"
                % (len(episodes), wrap_token, len(episodes),
                   "\n".join(e["content"] for e in episodes))))
        elif name == "save_continuity":
            if arguments.get("wrap_token") != wrap_token:
                respond(id_, tool_result("Error: wrap token mismatch", is_error=True))
                continue
            if not arguments.get("text", "").strip():
                respond(id_, tool_result("Error: text is empty", is_error=True))
                continue
            episodes.clear()
            wrap_token = None
            respond(id_, tool_result("Continuity saved."))
        elif name == "wrap_cancel":
            wrap_token = None
            respond(id_, tool_result("Wrap cancelled (token: %s)." % arguments.get("wrap_token")))
        elif name == "boom":
            respond(id_, tool_result("simulated tool failure", is_error=True))
        else:
            respond(id_, {"error": {"code": -32601, "message": f"unknown tool {name!r}"}})
    else:
        respond(id_, {"error": {"code": -32601, "message": f"unknown method {method!r}"}})
"""


class FakeAnnealClient:
    """Minimal MCP client: a JSON-RPC id counter and stdin/stdout framing.

    Only implements what `AnnealMemoryBackend` and these tests need
    (`call_tool`), plus `initialize`/`close` for a realistic handshake and
    teardown.
    """

    def __init__(self, argv: list[str] | None = None) -> None:
        # `argv` is how the one contract test points this client at the real
        # `anneal-memory` binary — same framing, a different server.
        self._process = subprocess.Popen(
            argv or [sys.executable, "-c", SERVER_SCRIPT],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        self._ids = itertools.count(1)

    def _send(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        assert self._process.stdin is not None and self._process.stdout is not None
        request = {
            "jsonrpc": "2.0",
            "id": next(self._ids),
            "method": method,
            "params": params or {},
        }
        self._process.stdin.write(json.dumps(request) + "\n")
        self._process.stdin.flush()
        line = self._process.stdout.readline()
        if not line:
            stderr = self._process.stderr.read() if self._process.stderr else ""
            raise RuntimeError(f"fake anneal server exited without a response: {stderr}")
        response = json.loads(line)
        if "error" in response:
            raise RuntimeError(f"fake anneal server error: {response['error']}")
        return response["result"]

    def initialize(self) -> dict[str, Any]:
        return self._send("initialize", {"protocolVersion": "2025-03-26"})

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        return self._send("tools/call", {"name": name, "arguments": arguments or {}})

    def close(self) -> None:
        if self._process.stdin:
            self._process.stdin.close()
        self._process.wait(timeout=5)


def episodes_seen_by(client: FakeAnnealClient, keyword: str) -> list[str]:
    """Convenience for tests: the recall lines matching a keyword, ids stripped."""
    result = client.call_tool("recall", {"keyword": keyword, "limit": 10})
    return [line for line in result["content"][0]["text"].splitlines() if line.startswith("- ")]
