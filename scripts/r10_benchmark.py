#!/usr/bin/env python3
"""PRD R10 — proves the context layer's token accounting is honest: the body actually
forwarded to the upstream (`store.begin(body=body)` at app.py:824 records the exact same
bytes object app.py:834 sends as `content=` — what the transcript store holds for an
exchange is exactly what crossed the wire), counted by the upstream's own `POST
/tokenize` (never the chars/4 estimate), against the real context window the upstream
reports on `GET /props` (window.py's `WindowProbe` — `measured` when the upstream can
answer that, `configured` when it can't). A scripted session — identity, pinned task,
retrieved tool schemas, a growing working set — runs through the real proxy against a
real llama-server. A second, deliberately oversized session pins a task block that alone
blows its 10%-of-window policy budget; the existing per-section breakdown (this port's
own tracked accounting, policy.py, kept as a second, separately-labelled check) proves
that loud-failure path is still live. The forwarded-body check alone cannot prove that on
its own: a real model's context is often large enough to swallow the raw bytes even while
a policy budget inside those bytes is blown, so both checks run and are reported
separately.

A third, small-window session (its own llama-server, started with a small
LLAMA_CTX_SIZE) makes the forwarded-body check itself falsifiable: against a small real
window an ordinary body genuinely overflows on the first attempt, so the bytes
`store.begin` recorded (app.py:824, before B3 ever runs) are honestly too big — see
`build_small_window_request`'s docstring for why this, and not the B3 compacted-retry
body, is what the check has to catch.

What this benchmark is and is not: `Qwen3-0.6B-Q8_0.gguf` is a CI fixture, picked because
it runs cheaply in a script — it is NOT the deployment target. The target is Qwen3.8 27B
on the Tiiny AI Pocket Lab (arrived August 2026; the product requirements document, line 206,
cross-references
Perplexity's Portable Computer running the same 27B on a 128 GB box). Tiiny hardware: 80
GB LPDDR5X unified memory, partitioned 48 GB to the NPU and 32 GB CPU DRAM, so the
model's usable budget is the 48 GB NPU share, not the headline 80; 12-core ARMv9.2, ~190
TOPS NPU, 30 W TDP / 65 W system. A 0.6B and a 27B differ on every axis that matters for
whether a rendering makes sense to the model, and neither of them is short of context —
this script has nothing to say about that. It proves TOKEN ACCOUNTING IS HONEST, not that
a model behaves correctly given a rendering: that is a behavioural question token counts
cannot answer. A green run here is never evidence that "the tiering works".

Needs a real llama-server: this is not a pytest test (a sandboxed test's own
network namespace cannot reach a server started outside its call) — it is a
standalone script that starts the server itself and drives it in the same
process, so both live in one Bash call.

    python3 scripts/r10_benchmark.py

Env overrides: LLAMA_SERVER_BIN, PRONIS_R10_MODEL, PRONIS_R10_LLAMA_PORT.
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

from context import pronis  # noqa: E402
from context.app import create_app  # noqa: E402
from context.config import Config  # noqa: E402
from context.tokens import TokenCounter  # noqa: E402
from context.window import WindowProbe  # noqa: E402

LLAMA_SERVER = Path(
    os.environ.get(
        "LLAMA_SERVER_BIN", str(Path.home() / "Documents/GitHub/llama.cpp/build/bin/llama-server")
    )
)
MODEL = Path(
    pronis.env("PRONIS_R10_MODEL", str(Path.home() / "Documents/models/Qwen3-0.6B-Q8_0.gguf"))
)
PORT = int(pronis.env("PRONIS_R10_LLAMA_PORT", "18801"))
UPSTREAM = f"http://127.0.0.1:{PORT}"
# The server's own context, and the ceiling WindowProbe measures via /props: real headroom
# for the raw prompt this script sends, sized so the "oversized" scenario below still
# reaches the model as a successful call (its point is the tracked-accounting check
# failing loudly, not an upstream context-length error).
LLAMA_CTX_SIZE = int(os.environ.get("LLAMA_CTX_SIZE", "16384"))
# The small-window scenario's own server: small enough that an ordinary (not
# purpose-oversized) body genuinely overflows it. See build_small_window_request.
SMALL_CTX_SIZE = int(os.environ.get("LLAMA_R10_SMALL_CTX", "1024"))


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
        # A pinned block that alone blows its policy budget — the failure R10 exists to
        # catch. Kept small on the *history* side so the raw prompt still fits the
        # server's actual context (LLAMA_CTX_SIZE) — it is the pinned task that must not.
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


def build_small_window_request() -> dict:
    """Third scenario: makes the *forwarded-body* check itself fail, honestly — run
    against a llama-server started with SMALL_CTX_SIZE, not LLAMA_CTX_SIZE.

    T1 measured that no scenario built for the real 16384-token window can ever blow
    that check: the oversized scenario's raw body (7405 tokens) is *smaller* than
    golden's (10959) by construction, and both fit. Two ways to make it falsifiable:

      1. Assert on the B3 compacted-retry body instead of the original.
      2. Run an ordinary (not purpose-oversized) body against a small real window, so
         it overflows on the first attempt.

    (1) doesn't work: `store.begin(body=body)` (app.py:824) runs before B3's retry
    logic ever touches the request, so `store.exchanges()[-1]["request_body"]` always
    holds the *first* attempt's bytes — there is no stored record of what the
    compacted retry actually sent to assert against.

    That is exactly what (2) needs, not a problem to route around: this scenario's
    point is that the *first* forwarded body was genuinely too big for the real window
    — that is *why* B3 fires — so the recorded bytes are honestly the ones to check.
    The proxy's own answer to the caller still comes back 200 (B3's compacted retry
    gets this request's squeezed-to-almost-nothing tool message under the small
    window), proving the check can flag a first attempt that overflowed even when the
    session it belongs to ultimately succeeds.
    """
    messages = [
        {"role": "system", "content": identity_text()},
        {"role": "system", "name": "task", "content": task_text()},
        # All the bulk lives in one tool-role message on purpose: B3's compact_body
        # squeezes only role=="tool" content (artifacts.py squeeze_tool_messages,
        # floor=0) to a small stash marker — history messages are untouched by B3, so
        # keeping them out of this request is what makes the compacted retry small.
        {"role": "tool", "name": "retrieved", "content": tool_schemas() + (" filler" * 6000)},
        {"role": "user", "content": "Give me the triage summary now."},
    ]
    return {
        "model": "qwen3",
        "session": "r10-small-window",
        "max_tokens": 24,
        "stream": False,
        "messages": messages,
    }


def start_llama_server(ctx_size: int = LLAMA_CTX_SIZE) -> subprocess.Popen:
    if not LLAMA_SERVER.exists():
        sys.exit(f"FAIL: llama-server binary not found at {LLAMA_SERVER}")
    if not MODEL.exists():
        sys.exit(f"FAIL: model GGUF not found at {MODEL}")
    slot_dir = tempfile.mkdtemp(prefix="pronis-r10-slots-")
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
            str(ctx_size),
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


def stop_llama_server(proc: subprocess.Popen) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()


def breakdown_table(sections: dict[str, int], budgets: dict[str, int], window: int) -> str:
    lines = [f"{'section':<10} {'tokens':>8} {'budget':>8}"]
    for name in sorted(set(sections) | set(budgets)):
        lines.append(f"{name:<10} {sections.get(name, 0):>8} {budgets.get(name, 0):>8}")
    lines.append(f"{'TOTAL':<10} {sum(sections.values()):>8} {window:>8}  (window)")
    return "\n".join(lines)


async def run_scenario(
    *, oversized: bool = False, request: dict | None = None
) -> tuple[bool, bool, str]:
    config = Config(
        upstream=UPSTREAM,
        token="r10-bench-token",
        db_path=Path(tempfile.mkdtemp(prefix="pronis-r10-db-")) / "transcripts.sqlite3",
    )
    upstream_client = httpx.AsyncClient(timeout=httpx.Timeout(None, connect=10.0))
    app = create_app(config, upstream_client)
    transport = httpx.ASGITransport(app=app)
    request = request or build_request(oversized=oversized)
    key = request.pop("session")
    async with httpx.AsyncClient(transport=transport, base_url="http://ctx") as talk:
        response = await talk.post(
            "/v1/chat/completions",
            json=request,
            headers={"x-pronis-token": config.token, "x-pronis-session": key},
            timeout=180.0,
        )
        response.raise_for_status()

    # R10's actual claim: what crossed the wire fits the upstream's real window.
    # store.begin(body=body) recorded the exact bytes app.py forwarded — read it back
    # and count it with the upstream's own tokenizer, not this port's estimate.
    forwarded_body = bytes(app.state.store.exchanges()[-1]["request_body"])
    body_counter = TokenCounter(upstream_client, UPSTREAM)
    body_tokens, body_token_source = await body_counter.count(forwarded_body.decode("utf-8"))
    window_probe = WindowProbe(upstream_client, UPSTREAM, config.window_tokens)
    window, window_source = await window_probe.window()
    body_fits = body_tokens <= window

    # Second, separately-labelled check: this port's own tracked accounting after
    # policy eviction (policy.py) — kept because the forwarded-body check above cannot
    # prove the loud-failure path is live: a real model's window is often large enough
    # to swallow the raw bytes even while a policy budget inside them is blown.
    sections = app.state.scroll.section_tokens(key)
    budgets = app.state.scroll.budgets
    policy = app.state.scroll.policy
    over = policy.over_budget(sections, window)
    tracked_total = sum(sections.values())
    tracked_fits = tracked_total <= window and not over

    lines = [
        f"forwarded body: {body_tokens} tokens ({body_token_source}) "
        f"vs window {window} ({window_source})",
        "PASS: forwarded body fits the window"
        if body_fits
        else "FAIL: forwarded body does not fit the window",
        "",
        "-- tracked accounting (this port's own bookkeeping, not the wire) --",
        breakdown_table(sections, budgets, window),
    ]
    if over:
        lines.append(f"over budget: {over}")
    lines.append(
        "PASS: tracked accounting fits the window"
        if tracked_fits
        else "FAIL: tracked accounting does not fit the window"
    )
    return body_fits, tracked_fits, "\n".join(lines)


async def main() -> int:
    failed = False

    server = start_llama_server()
    try:
        golden_body_fits, golden_tracked_fits, golden_table = await run_scenario(oversized=False)
        print("== golden session ==")
        print(golden_table)

        over_body_fits, over_tracked_fits, over_table = await run_scenario(oversized=True)
        print("\n== oversized session (tracked accounting must be rejected) ==")
        print(over_table)
    finally:
        stop_llama_server(server)

    if not golden_body_fits or not golden_tracked_fits:
        print("\nR10 BENCHMARK FAILED: the golden session does not fit the window.")
        failed = True
    if over_tracked_fits:
        print(
            "\nR10 BENCHMARK FAILED: the loud-failure path never fires — the oversized "
            "pinned block was not flagged by the tracked accounting."
        )
        failed = True
    if over_body_fits:
        # Not a failure: the pinned block was sized to blow its policy budget, not
        # necessarily the model's whole (often much larger) real window. Reported so
        # a reader does not mistake this for the loud-failure check above.
        print(
            "\nNote: the oversized request's forwarded body still fit the upstream's "
            "real window — expected when the window is honestly measured and large; "
            "the tracked-accounting check above is what proves the loud failure fires."
        )

    # Third scenario, its own small-context server — see build_small_window_request's
    # docstring for why a small real window, not the B3 retry body, is what falsifies
    # the forwarded-body check.
    small_server = start_llama_server(ctx_size=SMALL_CTX_SIZE)
    try:
        small_body_fits, _small_tracked_fits, small_table = await run_scenario(
            request=build_small_window_request()
        )
        print("\n== small-window session (forwarded-body check must be rejected) ==")
        print(small_table)
    finally:
        stop_llama_server(small_server)

    if small_body_fits:
        print(
            "\nR10 BENCHMARK FAILED: the forwarded-body check never fires — a first "
            "attempt that genuinely overflowed the real window was not flagged."
        )
        failed = True

    if failed:
        return 1
    print("\nR10 BENCHMARK PASSED.")
    return 0


if __name__ == "__main__":
    import asyncio

    raise SystemExit(asyncio.run(main()))
