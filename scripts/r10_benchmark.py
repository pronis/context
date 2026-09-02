#!/usr/bin/env python3
"""PRD R10 — the benchmark that fails when the context layer does not fit an
8k local model (Blueprint slot 12; "SystemPromptBuilder caps in tokens plus
llama.cpp /tokenize"). A scripted session — identity, pinned task, retrieved
tool schemas, a growing working set — runs through the real proxy against a
real llama-server, tokenised by its own `/tokenize` (never the chars/4
estimate), and the assembled context is asserted to fit the window. A second,
deliberately oversized session proves the assertion is not dead code: it must
fail, loudly, with the same per-section breakdown.

Needs a real llama-server: this is not a pytest test (a sandboxed test's own
network namespace cannot reach a server started outside its call) — it is a
standalone script that starts the server itself and drives it in the same
process, so both live in one Bash call.

    python3 scripts/r10_benchmark.py

Env overrides: LLAMA_SERVER_BIN, HAI_R10_MODEL, HAI_R10_LLAMA_PORT.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from hai_context.app import create_app  # noqa: E402
from hai_context.config import Config  # noqa: E402

WINDOW = 8192
LLAMA_SERVER = Path(
    os.environ.get(
        "LLAMA_SERVER_BIN", str(Path.home() / "Documents/GitHub/llama.cpp/build/bin/llama-server")
    )
)
MODEL = Path(
    os.environ.get("HAI_R10_MODEL", str(Path.home() / "Documents/models/Qwen3-0.6B-Q8_0.gguf"))
)
PORT = int(os.environ.get("HAI_R10_LLAMA_PORT", "18801"))
UPSTREAM = f"http://127.0.0.1:{PORT}"
# The server's own context: real headroom for the raw prompt this script sends, which
# is larger than WINDOW on purpose. The proxy does not yet trim what crosses to the
# upstream on eviction — this benchmark checks R10's actual claim, the *assembled and
# tracked* context (scroll.section_tokens after policy eviction) against WINDOW, using
# the real tokenizer; trimming what physically reaches the model is a separate step.
LLAMA_CTX_SIZE = int(os.environ.get("LLAMA_CTX_SIZE", "16384"))


def identity_text() -> str:
    return (
        "You are HAI, a local cognitive OS running entirely on the owner's own machine. "
        "You hold conversation state, tool access and memory locally; nothing you read "
        "leaves this box unless the owner's own egress fence explicitly allows it. You are "
        "careful, direct, and you say when you are uncertain rather than guessing. You favour "
        "the smallest correct change over a larger one, and you never invent a tool result. "
        "When a request is ambiguous you ask one clarifying question instead of assuming. "
        "You keep your own working context small on purpose: a small local model reasons "
        "well only when what it is given to read is itself well curated."
    )


def task_text() -> str:
    return (
        "Current task: triage the owner's inbox of open questions from the last day, group "
        "them by project, and propose one next action per group. Use only the tool results "
        "already retrieved this session; do not call a tool that is not in the schema list "
        "below. Keep the proposal to one sentence per group."
    )


def tool_schemas() -> str:
    tools = [
        {
            "name": "search_vault",
            "description": "Full-text search over the owner's personal knowledge vault.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer", "default": 10},
                },
                "required": ["query"],
            },
        },
        {
            "name": "read_note",
            "description": "Read one vault note verbatim by its slug.",
            "parameters": {
                "type": "object",
                "properties": {"slug": {"type": "string"}},
                "required": ["slug"],
            },
        },
        {
            "name": "list_open_tasks",
            "description": "List open items from the personal todo file, optionally filtered.",
            "parameters": {
                "type": "object",
                "properties": {
                    "project": {"type": "string"},
                    "include_backlog": {"type": "boolean", "default": False},
                },
            },
        },
        {
            "name": "activitywatch_window",
            "description": "Query ActivityWatch for window-focus events in an ISO time range.",
            "parameters": {
                "type": "object",
                "properties": {
                    "start": {"type": "string", "format": "date-time"},
                    "end": {"type": "string", "format": "date-time"},
                },
                "required": ["start", "end"],
            },
        },
        {
            "name": "send_notification",
            "description": "Send a mail notification to the owner when something needs a call "
            "only he can make.",
            "parameters": {
                "type": "object",
                "properties": {
                    "subject": {"type": "string"},
                    "body": {"type": "string"},
                },
                "required": ["subject", "body"],
            },
        },
    ]
    return json.dumps({"tools": tools}, indent=2)


def history_messages(pairs: int, padding_words: int) -> list[dict]:
    """A working set long enough, on its own, to cross the eviction line — proving the
    policy actually drains it rather than the scenario simply staying under budget."""
    padding = " ".join(f"detail{i}" for i in range(padding_words))
    messages = []
    for i in range(pairs):
        messages.append(
            {"role": "user", "content": f"Turn {i}: what is the status of project {i}? {padding}"}
        )
        messages.append(
            {
                "role": "assistant",
                "content": f"Turn {i} answer: project {i} is on track. {padding}",
            }
        )
    return messages


def build_request(*, oversized: bool) -> dict:
    messages = [{"role": "system", "content": identity_text()}]
    if oversized:
        # A pinned block that alone blows the window — the failure R10 exists to catch.
        # Kept small on the *history* side so the raw prompt still fits the server's
        # actual context (LLAMA_CTX_SIZE) — it is the pinned task that must not fit.
        messages.append(
            {"role": "system", "name": "task", "content": task_text() + (" filler" * 6000)}
        )
        messages.append({"role": "tool", "name": "retrieved", "content": tool_schemas()})
        messages += history_messages(pairs=4, padding_words=20)
    else:
        # Sized so the working set alone crosses the 80% eviction line — this proves
        # the policy actually drains history rather than the scenario just staying
        # under budget by construction.
        messages.append({"role": "system", "name": "task", "content": task_text()})
        messages.append({"role": "tool", "name": "retrieved", "content": tool_schemas()})
        messages += history_messages(pairs=50, padding_words=30)
    messages.append({"role": "user", "content": "Give me the triage summary now."})
    return {
        "model": "qwen3",
        "session": "r10-oversized" if oversized else "r10-golden",
        "max_tokens": 24,
        "stream": False,
        "messages": messages,
    }


def start_llama_server() -> subprocess.Popen:
    if not LLAMA_SERVER.exists():
        sys.exit(f"FAIL: llama-server binary not found at {LLAMA_SERVER}")
    if not MODEL.exists():
        sys.exit(f"FAIL: model GGUF not found at {MODEL}")
    slot_dir = tempfile.mkdtemp(prefix="hai-r10-slots-")
    proc = subprocess.Popen(
        [
            str(LLAMA_SERVER),
            "-m",
            str(MODEL),
            "--host",
            "127.0.0.1",
            "--port",
            str(PORT),
            "-c",
            str(LLAMA_CTX_SIZE),
            "-np",
            "1",
            "--slots",
            "--slot-save-path",
            slot_dir,
            "-t",
            str(min(8, os.cpu_count() or 4)),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            sys.exit("FAIL: llama-server exited before it became healthy")
        try:
            if httpx.get(f"{UPSTREAM}/health", timeout=1.0).status_code == 200:
                return proc
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    proc.kill()
    sys.exit("FAIL: llama-server never became healthy within 120s")


def breakdown_table(sections: dict[str, int], budgets: dict[str, int], window: int) -> str:
    lines = [f"{'section':<10} {'tokens':>8} {'budget':>8}"]
    for name in sorted(set(sections) | set(budgets)):
        lines.append(f"{name:<10} {sections.get(name, 0):>8} {budgets.get(name, 0):>8}")
    lines.append(f"{'TOTAL':<10} {sum(sections.values()):>8} {window:>8}  (window)")
    return "\n".join(lines)


async def run_scenario(*, oversized: bool) -> tuple[bool, str]:
    config = Config(
        upstream=UPSTREAM,
        token="r10-bench-token",
        db_path=Path(tempfile.mkdtemp(prefix="hai-r10-db-")) / "transcripts.sqlite3",
        window_tokens=WINDOW,
    )
    upstream_client = httpx.AsyncClient(timeout=httpx.Timeout(None, connect=10.0))
    app = create_app(config, upstream_client)
    transport = httpx.ASGITransport(app=app)
    request = build_request(oversized=oversized)
    key = request.pop("session")
    async with httpx.AsyncClient(transport=transport, base_url="http://ctx") as talk:
        response = await talk.post(
            "/v1/chat/completions",
            json=request,
            headers={"x-hai-token": config.token, "x-hai-session": key},
            timeout=180.0,
        )
        response.raise_for_status()

    sections = app.state.scroll.section_tokens(key)
    budgets = app.state.scroll.budgets
    policy = app.state.scroll.policy
    over = policy.over_budget(sections, WINDOW)
    total = sum(sections.values())
    fits = total <= WINDOW and not over
    table = breakdown_table(sections, budgets, WINDOW)
    if over:
        table += f"\nover budget: {over}"
    return fits, table


async def main() -> int:
    server = start_llama_server()
    try:
        golden_fits, golden_table = await run_scenario(oversized=False)
        print("== golden session ==")
        print(golden_table)
        print("PASS: fits the window" if golden_fits else "FAIL: does not fit the window")

        over_fits, over_table = await run_scenario(oversized=True)
        print("\n== oversized session (must be rejected) ==")
        print(over_table)
        print(
            "PASS: correctly flagged over budget"
            if not over_fits
            else "FAIL: oversized session was NOT flagged — the check is dead code"
        )

        if not golden_fits:
            print("\nR10 BENCHMARK FAILED: the assembled context does not fit an 8k window.")
            return 1
        if over_fits:
            print("\nR10 BENCHMARK FAILED: the loud-failure path never fires.")
            return 1
        print("\nR10 BENCHMARK PASSED.")
        return 0
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()


if __name__ == "__main__":
    import asyncio

    raise SystemExit(asyncio.run(main()))
