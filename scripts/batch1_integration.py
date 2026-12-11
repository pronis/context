"""Batch 1 integration: everything the batch built, engaged once, in one session.

The proxy chain (B1 token gate → B2 scroll → B3 policy → B4 TokenJuice), W1's
anneal registration and the pinned continuity block it yields, and one
cloud-bound request through B7's fence and B8's descriptor. Companion to
`r10_benchmark.py`, which covers the same window claim against a real
llama-server; this one runs entirely in-process against the test suite's own
fake upstream, so it needs no server and no credential.

    python3 scripts/batch1_integration.py

Findings land in BATCH.md; the last two checks are the ones that establish
what an over-window assembly actually does on the chat path.
"""

from __future__ import annotations

import asyncio
import json
import sys
from dataclasses import replace
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

import httpx  # noqa: E402
import pytest  # noqa: E402

from context.app import create_app  # noqa: E402
from context.auth import GATEWAY  # noqa: E402
from context.cloud import CloudConfig  # noqa: E402
from context.config import Config  # noqa: E402
from context.policy import HISTORY, IDENTITY, RETRIEVED, TASK  # noqa: E402
from context.tokenjuice import FLOOR_BYTES, MARKER_RE  # noqa: E402
from tests.conftest import CLOUD_KEY, TOKEN, FakeUpstream  # noqa: E402
from tests.support import fake_mcp, fake_openjarvis  # noqa: E402

# The route table's pick, not a copy: a re-pin must not turn this check red.
PINNED_REASON = CloudConfig(api_key=CLOUD_KEY).route_for("reason").model

CHAT = "/v1/chat/completions"
SESSION = "batch-integration"
CONTINUITY = (
    "CONTINUITY (anneal): the owner is mid-way through the context sidecar; "
    "identity is pinned, nothing here is ever evicted. " * 3
)
BIG_TOOL = "tool output line that is long enough to matter\n" * 120
# Assembled, never written out: a committed file carrying this shape is what
# tests/test_cloud.py::test_no_committed_file_carries_an_api_key exists to refuse.
PLANTED_KEY = "sk-or-" + "v1-" + "abcdef0123456789" * 2
FAILS = []


def check(label: str, ok: bool, detail: str = "") -> None:
    print(f"{'PASS' if ok else 'FAIL'}  {label}" + (f" — {detail}" if detail else ""))
    if not ok:
        FAILS.append(label)


def anneal_continuity() -> tuple[str, tuple, str]:
    """W1: the fake anneal MCP server registers in a fake MemoryRegistry, and the
    continuity text comes back through the registered backend, not out of a literal."""
    monkeypatch = pytest.MonkeyPatch()
    registry = fake_openjarvis.install(monkeypatch)
    registry._entries = {}
    client = fake_mcp.FakeAnnealClient()
    client.initialize()
    from context.memory.anneal_backend import register

    register(client, operator="integration")
    keys = registry.keys()
    backend = registry.create("anneal")
    backend.store(CONTINUITY, source="continuity")
    hits = backend.retrieve("CONTINUITY", top_k=1)
    text = hits[0].content
    source = hits[0].source
    client.close()
    monkeypatch.undo()
    return text, keys, source


async def long_session(app, upstream: FakeUpstream) -> dict:
    transport = httpx.ASGITransport(app=app)
    auth = {"x-pronis-token": TOKEN, "x-pronis-session": SESSION}
    async with httpx.AsyncClient(transport=transport, base_url="http://ctx") as talk:
        # B1: the token is required on the port.
        no_token = await talk.post(CHAT, json={"model": "q", "messages": []})
        bad_token = await talk.post(
            CHAT, json={"model": "q", "messages": []}, headers={"x-pronis-token": "wrong"}
        )
        check(
            "B1 token required on the port",
            no_token.status_code == 401,
            f"no header → {no_token.status_code}",
        )
        check(
            "B1 wrong token refused",
            bad_token.status_code == 401,
            f"wrong header → {bad_token.status_code}",
        )

        continuity, keys, source = anneal_continuity()
        check(
            "W1 registered under its own key only",
            keys == ("anneal",),
            f"MemoryRegistry.keys() == {keys}",
        )
        check(
            "W1 write tagged openjarvis:<operator>",
            source == "openjarvis:continuity",
            f"source == {source!r}",
        )
        check("W1 continuity text came back through the backend", CONTINUITY[:40] in continuity)

        messages = [
            {"role": "system", "name": IDENTITY, "content": continuity},
            {"role": "system", "name": TASK, "content": "task: drive the whole chain once"},
        ]
        statuses = set()
        for i in range(1, 31):
            messages.append({"role": "user", "content": f"turn {i}: question about the chain"})
            if i % 3 == 0:
                messages.append({"role": "tool", "content": f"{i}\n{BIG_TOOL}"})
            if i == 5:
                messages.append(
                    {
                        "role": "user",
                        "provenance": "texting:whatsapp",
                        "content": "imported chat line that must never leave the box",
                    }
                )
            if i == 7:
                messages.append(
                    {
                        "role": "user",
                        "provenance": "vault:private",
                        "content": "private vault note that must never leave the box",
                    }
                )
            if i == 9:
                messages.append(
                    {
                        "role": "user",
                        "content": f"my key is {PLANTED_KEY}",
                    }
                )
            r = await talk.post(
                CHAT, json={"model": "qwen3", "stream": True, "messages": messages}, headers=auth
            )
            statuses.add(r.status_code)
            messages.append({"role": "assistant", "content": "hi"})
        check("B1 30 proxied turns all 200", statuses == {200}, f"statuses {sorted(statuses)}")

        view = (await talk.get(f"/v1/context/sessions/{SESSION}", headers=auth)).json()
        exchanges = app.state.store.exchanges()
        check(
            "B1 every exchange recorded verbatim",
            len(exchanges) == 32,
            f"{len(exchanges)} rows (2 unauthorised + 30)",
        )

        scroll = app.state.scroll
        spans = scroll.spans(SESSION)
        compaction = scroll.active_compaction(SESSION)
        check("B2 scroll evicted by span", len(spans) > 0, f"{len(spans)} spans")
        check(
            "B3 compaction marker folded the headlines",
            compaction is not None,
            f"compaction id {compaction['id'] if compaction else None}",
        )

        live = {row["section"] for row in scroll.live_turns(SESSION)}
        check(
            "B3 pinned sections never evicted",
            {IDENTITY, TASK} <= live,
            f"live sections {sorted(live)}",
        )
        pinned_text = [r["content"] for r in scroll.live_turns(SESSION) if r["section"] == IDENTITY]
        check(
            "W1 pinned continuity block live in one proxied request",
            any(CONTINUITY[:40] in t for t in pinned_text),
            f"{len(pinned_text)} identity turn(s)",
        )

        # B4: the tool output was stashed, and the scroll carries the marker, not the bytes.
        retrieved = [r for r in scroll.turns(SESSION) if r["section"] == RETRIEVED]
        markers = [m.group(0) for r in retrieved for m in [MARKER_RE.search(r["content"])] if m]
        check(
            "B4 tool output pre-pruned to a ⟦tj:…⟧ marker",
            len(markers) >= 8,
            f"{len(markers)}/{len(retrieved)} retrieved turns carry a marker",
        )
        digest = markers[0].split(":")[1].rstrip("⟧")
        whole = await talk.get(f"/v1/context/juice/{digest}", headers=auth)
        ranged = await talk.get(
            f"/v1/context/juice/{digest}", headers={**auth, "range": "bytes=0-19"}
        )
        check(
            "B4 stash retrievable whole",
            whole.status_code == 200 and len(whole.content) > FLOOR_BYTES,
            f"{whole.status_code}, {len(whole.content)} bytes",
        )
        check(
            "B4 stash retrievable by byte range",
            ranged.status_code == 206 and len(ranged.content) == 20,
            f"{ranged.status_code}, {len(ranged.content)} bytes",
        )

        # B7/B8: one cloud-bound request. The SSE endpoint is driven as ASGI directly —
        # httpx's ASGI transport buffers a response that never ends.
        sent_frames: asyncio.Queue = asyncio.Queue()

        async def receive() -> dict:
            await asyncio.sleep(30)
            return {"type": "http.disconnect"}

        async def send(message: dict) -> None:
            await sent_frames.put(message)

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": "/v1/cloud/egress",
            "raw_path": b"/v1/cloud/egress",
            "query_string": b"",
            "root_path": "",
            "headers": [(b"x-pronis-token", TOKEN.encode())],
            "client": ("127.0.0.1", 33333),
            "server": ("127.0.0.1", 18701),
        }
        served = asyncio.create_task(app(scope, receive, send))
        start = await asyncio.wait_for(sent_frames.get(), 5)
        while not app.state.events.subscribers:
            await asyncio.sleep(0)

        cloud = await talk.post(
            CHAT,
            json={"model": "qwen3", "stream": False, "messages": messages},
            headers={
                **auth,
                "x-pronis-escalate": "reason",
                "x-pronis-escalate-reason": "local model stalled",
                "x-pronis-task": "batch-integration-task",
            },
        )
        check("B7 cloud call answered", cloud.status_code == 200, f"{cloud.status_code}")
        sent = json.loads(upstream.cloud_requests[-1].content)
        body = json.dumps(sent)
        check(
            "B7 our pinned model, never the caller's",
            sent["model"] == PINNED_REASON,
            f"model {sent['model']!r} (caller asked for 'qwen3')",
        )
        check("B7 fence: texting provenance never left", "imported chat line" not in body)
        check("B7 fence: vault:private never left", "private vault note" not in body)
        check(
            "B7 fence: secret redacted at the exit",
            PLANTED_KEY not in body and "[redacted:" in body,
        )

        ledger = (await talk.get("/v1/cloud/ledger", headers=auth)).json()
        egress = ledger["egress"][0]
        call = ledger["calls"][0]
        check(
            "B8 descriptor emitted before the send",
            egress["service"] == "openrouter.ai" and egress["model_selection"] == "pinned",
            json.dumps(
                {
                    k: egress[k]
                    for k in (
                        "service",
                        "model_requested",
                        "model_selection",
                        "data_kinds",
                        "reason",
                        "risk",
                    )
                }
            ),
        )
        check(
            "B8 answering model written back to the same row",
            egress["model_answered"] == PINNED_REASON
            and egress["model_match"] == "match",
            f"model_answered={egress['model_answered']!r} match={egress['model_match']!r}",
        )
        check(
            "B7 ledger row per attempt",
            call["status"] == "sent" and call["redactions"] >= 1,
            f"status={call['status']} model={call['model']}"
            f" tokens={call['prompt_tokens']}/{call['completion_tokens']}"
            f" cost={call['cost_usd']} redactions={call['redactions']}",
        )
        frame = await asyncio.wait_for(sent_frames.get(), 5)
        served.cancel()
        text = frame["body"].decode()
        event = json.loads(text.split("data: ", 1)[1].split("\n\n")[0])
        check(
            "B8 descriptor live on GET /v1/cloud/egress",
            start["status"] == 200
            and text.startswith("event: egress")
            and event["risk"] == egress["risk"],
            f"{text.strip()[:160]}…",
        )
        # 4b: what an over-window assembly actually does on the chat path.
        check(
            "B5/B3 over-budget assembly is REPORTED, not refused",
            view["over_budget"] and 200 in statuses,
            f"over_budget {view['over_budget']} and every request still 200",
        )
        upstream.chat_queue = [
            (400, b'{"error":{"message":"the request exceeds the available context size"}}'),
            (400, b'{"error":{"message":"the request exceeds the available context size"}}'),
        ]
        refused = await talk.post(
            CHAT, json={"model": "qwen3", "stream": False, "messages": messages}, headers=auth
        )
        payload = refused.json()["error"]
        check(
            "B9 the only refusal on the chat path is upstream-driven"
            " (422 after one compacted retry)",
            refused.status_code == 422
            and payload["code"] == "context_length_exceeded"
            and "breakdown" in payload,
            f"{refused.status_code} {payload['code']}, breakdown over_budget="
            f"{payload['breakdown']['over_budget']}",
        )
        return view


async def main() -> int:
    import tempfile

    upstream = FakeUpstream()
    upstream.tokenizer = True  # llama-server's own /tokenize, as the real chain has
    tmp = Path(tempfile.mkdtemp(prefix="pronis-integration-"))
    config = Config(
        upstream="http://127.0.0.1:8080",
        tokens={GATEWAY: TOKEN},
        db_path=tmp / "transcripts.sqlite3",
        window_tokens=400,
    )
    config = replace(config, cloud=CloudConfig(api_key=CLOUD_KEY))
    app = create_app(config, httpx.AsyncClient(transport=upstream))
    async with app.router.lifespan_context(app):
        view = await long_session(app, upstream)
    print(
        f"\n== session view, per section"
        f" (window {view['window_tokens']}, evict above {view['evict_above']}) =="
    )
    for name in (IDENTITY, TASK, RETRIEVED, HISTORY):
        print(
            f"{name:<10} {view['sections'].get(name, 0):>6} tokens"
            f"   budget {view['budgets'].get(name, 0):>6}"
        )
    print(f"{'live':<10} {view['live_tokens']:>6} tokens   over_budget {view['over_budget']}")
    print("\n" + ("INTEGRATION PASSED" if not FAILS else f"INTEGRATION FAILED: {FAILS}"))
    return 1 if FAILS else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
