"""The proxy itself: authenticate, forward to the upstream, stream through, record verbatim."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sqlite3
import time
from collections.abc import AsyncIterator, Awaitable
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import anyio
import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse
from starlette.routing import Route

from context import ceiling, guest_confine, pronis, thinking, toolcalls
from context.auth import (
    CLAUDE_CODE,
    GATEWAY,
    MASKED_HEADERS,
    SCHEDULER,
    SURFACE,
    principal,
    redact,
)
from context.boxes import ANY_LOCAL, BoxLane, box_target, not_loaded, read_boxes, read_last
from context.cloud import (
    PASSTHROUGH_ONLY,
    PASSTHROUGH_PURPOSE,
    PASSTHROUGH_RESERVE_USD,
    PRINCIPAL_PURPOSES,
    RESERVED_COMPLETION_TOKENS,
    CloudConfig,
    CloudUpstream,
    published_caps,
    usage_of,
    usage_of_answer,
)
from context.concepts import SOURCES as CONCEPT_SOURCES
from context.concepts import compose_concepts
from context.concepts import summarize as summarize_concepts
from context.config import (
    DOUBLESHOT_EVERY_TURN,
    DOUBLESHOT_FIRST_TURN,
    DOUBLESHOT_OFF,
    INSTRUCTION_TIER_OFF,
    Config,
    backend_key,
    reviews_path,
)
from context.egress import (
    AUTO,
    CLOUD_EXCLUDED_PROVENANCE,
    LOCAL,
    PRIVATE_REFUSAL,
    announce_egress,
    describe,
    excluded,
    is_local,
    private_unapproved,
    provenance_of,
    redact_messages,
    redact_secrets,
    service_of,
    settle_egress,
)
from context.events import EventHub
from context.gate import is_background
from context.gpu_speech import GpuSpeech
from context.guests import (
    USAGE_ZERO,
    Gate,
    GuestUsage,
    ReleasingStream,
    read_body,
    read_sharing,
)
from context.identity import (
    AUDIENCE_HEADER,
    KIND_HEADER,
    KINDS,
    inject_identity,
    resolve_audience,
)
from context.instructions import compact_instructions, owner_where_line, stamp_system
from context.ledger import (
    BLOCKED,
    ESTIMATE,
    FAILED,
    SENT,
    UPSTREAM,
    Caps,
    CloudCall,
    Ledger,
    local_today,
    total,
)
from context.memory import bridge, mcp_server
from context.modeltier import CARD_ALIASES, cleared, params_b, ranking
from context.own import FALL_THROUGH, OwnLane, Tailnet, any_local, card_name
from context.policy import HISTORY, RETRIEVED
from context.refine import CloudRefiner, Refiner
from context.remotes import (
    ANY_LENT,
    ANY_SHARED,
    RemoteLane,
    lent_first,
    read_remotes,
    shared_target,
)
from context.remotes import (
    PREFIX as SHARED,
)
from context.retry import CONTEXT_LENGTH_STATUSES, compact_body, is_context_length_error
from context.reviews import Reviews
from context.route import Candidate, choose, sorted_as
from context.scroll import ScrollStore, Turn, message_text, session_key
from context.slots import SlotClient, slot_filename
from context.sorter import sort
from context.store import TranscriptStore
from context.tokenjuice import JuiceStash, parse_range, squeeze
from context.tokens import TokenCounter, estimate
from context.toolschemas import compact_tools
from context.web_devices import HEX12, Devices, Unreadable
from context.window import WindowProbe

logger = logging.getLogger(__name__)

#: How long one `/v1/context/drop-text` call empties rows before it answers `more`.
DROP_TEXT_S = 50.0

#: One message to the memory server; a page is under 8 KB.
MAX_MEMORY_BYTES = 1024 * 1024
#: Memory calls run at once, on threads of their own: writes queue behind one git checkout for
#: up to minutes, and the shared pool they would fill also looks up the model servers' names.
MEMORY_CALLS = 8
#: The furthest a declared busy-until may lie ahead (`/v1/guests/busy`).
BUSY_MAX_S = 48 * 3600
#: The most model ids one busy declaration may name.
BUSY_MAX_MODELS = 50
#: Where the declared ends are kept, so a restart of this service (a sync, the cockpit's restart
#: button) does not forget a long job that is still running.
DEFAULT_BUSY_FILE = "~/.local/state/pronis/busy.json"


def busy_path() -> Path:
    return Path(pronis.env("PRONIS_BUSY_FILE", DEFAULT_BUSY_FILE)).expanduser()


def _until_or_refusal(raw: object) -> float | None | Response:
    """A declared end as epoch seconds (None clears it), or the 400 that refuses it: epoch
    seconds or an ISO-8601 time with its zone, within the next 48 hours."""
    if raw is None:
        return None
    try:
        if isinstance(raw, bool):
            raise ValueError
        if isinstance(raw, int | float):
            until = float(raw)
        elif isinstance(raw, str):
            stamp = datetime.fromisoformat(raw)
            if stamp.tzinfo is None:  # a local time is a guess at the zone
                raise ValueError
            until = stamp.timestamp()
        else:
            raise TypeError
    except (ValueError, TypeError, OverflowError, OSError):
        return _error(400, "until must be epoch seconds, an ISO-8601 time or null",
                      "invalid_request")  # fmt: skip
    if not time.time() < until <= time.time() + BUSY_MAX_S:
        return _error(400, "until must be within the next 48 hours", "invalid_request")
    return until


def read_busy() -> dict[str, dict]:
    """`{lane: {"until": epoch, "label": str, "models"?: [str]}}`, absent when none. An unreadable
    file is logged and read as none: a display flag never stops the proxy from booting."""
    try:
        raw = json.loads(busy_path().read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        logger.warning("could not read %s", busy_path(), exc_info=True)
        return {}
    if not isinstance(raw, dict):
        return {}
    return {name: entry for name, entry in raw.items()
            if isinstance(entry, dict) and isinstance(entry.get("until"), int | float)
            and not isinstance(entry.get("until"), bool)}  # fmt: skip


def write_busy(name: str, until: float | None, label: str,
               models: list[str] | None = None) -> None:
    kept = {n: e for n, e in read_busy().items() if n != name and e["until"] > time.time()}
    if until is not None:
        kept[name] = {"until": until, "label": label,
                      **({"models": models} if models is not None else {})}
    path = busy_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(kept), encoding="utf-8")
    os.replace(tmp, path)

# R4 decides to escalate and says so on these headers; this port only carries the verdict
# (RULES, "one escalation contract"). No header, no cloud call — ever.
ESCALATE_HEADER = "x-pronis-escalate"
REASON_HEADER = "x-pronis-escalate-reason"
TASK_HEADER = "x-pronis-task"
# How the refusal names each value, in the cockpit's own words.
LIMIT_WORDS = {
    ceiling.LOCAL: "his own and his friends' computers",
    ceiling.SUBSCRIPTION: "his own and his friends' computers and his subscription",
}
#: On every completion this proxy serves: the upstream model id that answered (D.150).
ANSWERED_BY_HEADER = "x-pronis-answered-by"

# Headers that describe this hop only; the ones below are re-derived by the next hop.
HOP_BY_HOP = {
    "connection",
    "content-encoding",
    "content-length",
    "host",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}


def chat_messages(request: Request, body: bytes) -> list[dict] | None:
    """The `messages` of a chat request; None for anything else crossing the port."""
    if request.method != "POST" or not request.url.path.endswith("/chat/completions"):
        return None
    try:
        payload = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        return None
    messages = payload.get("messages") if isinstance(payload, dict) else None
    if not isinstance(messages, list):
        return None
    return [m for m in messages if isinstance(m, dict)]


def request_model(body: bytes) -> str | None:
    """The `model` field of an OpenAI-compatible chat-completions body — already on the
    wire, so this is a second read of it, never a second upstream call."""
    try:
        payload = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        return None
    model = payload.get("model") if isinstance(payload, dict) else None
    return model if isinstance(model, str) else None


def doubleshot_fires(when: str, prior_turns: int) -> bool:
    """WHEN the double shot runs, for a request that is turn number `prior_turns + 1`
    of its session. `prior_turns` is the scroll's live turn count before this request's
    own messages are recorded — 0 means this is the session's first turn."""
    if when == DOUBLESHOT_EVERY_TURN:
        return True
    if when == DOUBLESHOT_FIRST_TURN:
        return prior_turns == 0
    return False


# The double shot has no purpose header of its own (it is not an escalation the caller
# asked for by name); it always spends against the same pinned "cheap" route CloudRefiner
# defaults to, so the cap check below prices it the way it will actually be billed.
DOUBLESHOT_PURPOSE = "cheap"
DOUBLESHOT_REASON = "doubleshot"


async def refine_outgoing_prompt(
    payload: dict,
    refiner: Refiner,
    cloud_config: CloudConfig,
    ledger: Ledger,
    events: EventHub,
    caps: Caps,
    key: str,
    task: str,
) -> bool:
    """Replaces the latest user message of an outgoing request with the refiner's
    condensation of it — a "double shot" on what the model is about to read, distinct
    from refine.py's eviction-headline seam. This is a cloud call like any escalation, so
    it goes through the same egress fence: the provenance filter, secret redaction, the
    spend cap, the announced-before-it-leaves descriptor, and one ledger row per attempt
    (RULES, "one escalation contract" — no lane invents its own accounting). Returns
    whether it changed anything."""
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return False
    message = next(
        (m for m in reversed(messages) if isinstance(m, dict) and m.get("role") == "user"), None
    )
    if message is None:
        return False
    content = message_text(message)
    if not content:
        return False
    if excluded(provenance_of(message), CLOUD_EXCLUDED_PROVENANCE):
        return False
    content, redactions = redact_secrets(content)
    route = cloud_config.route_for(getattr(refiner, "purpose", DOUBLESHOT_PURPOSE))
    if route is None:
        return False
    prompt_tokens = estimate(content)

    def entry(status: str, **fields) -> CloudCall:
        return CloudCall(
            session_key=key,
            task=task,
            purpose=route.purpose,
            model=route.model,
            reason=DOUBLESHOT_REASON,
            status=status,
            redactions=redactions,
            **fields,
        )

    reserved = route.cost(prompt_tokens, RESERVED_COMPLETION_TOKENS)
    stop = ledger.over_cap(caps, task, reserved, hold=True)
    if stop is not None:
        ledger.record(entry(BLOCKED, prompt_tokens=prompt_tokens, detail=stop))
        return False

    # Announced before it leaves, same as escalate() (egress.py) — the double shot is a
    # cloud-bound prompt like any other, not a lane exempt from being shown on the wire.
    # The one live turn being sent is the owner's own words (excluded provenance already
    # returned above), so it carries HISTORY's section, not a retrieved or pinned one.
    descriptor = describe(
        service=cloud_config.service,
        model_requested=route.model,
        auto=route.purpose == AUTO,
        turns=[{"section": HISTORY, "provenance": provenance_of(message)}],
        reason=DOUBLESHOT_REASON,
    )
    event_id = ledger.record_egress(
        session_key=key, task=task, purpose=route.purpose, descriptor=descriptor
    )
    events.publish(
        "egress",
        {
            "id": event_id,
            "session": key,
            "task": task,
            "purpose": route.purpose,
            **descriptor.asdict(),
        },
    )

    def resolve(model_answered: str | None) -> None:
        # CloudRefiner.refine returns only the condensed text, not the response envelope,
        # so the model that actually answered is never known here — resolved UNREPORTED,
        # same as an escalation whose payload names no model.
        verdict = ledger.resolve_egress(event_id, model_answered)
        events.publish(
            "egress_result",
            {
                "id": event_id,
                "model_requested": descriptor.model_requested,
                "model_answered": model_answered,
                "model_match": verdict,
                "status": None,
            },
        )

    row = {"role": "user", "content": content, "tokens": prompt_tokens}
    try:
        # refiner.refine (CloudRefiner) is a synchronous httpx.Client call; run it off
        # the event loop so one double shot cannot stall every concurrent stream on the
        # port for the length of the round trip.
        refined = await asyncio.to_thread(refiner.refine, [row])
    except Exception as exc:
        ledger.record(
            entry(FAILED, prompt_tokens=prompt_tokens, detail=f"{type(exc).__name__}: {exc}")
        )
        ledger.release(task, reserved)
        resolve(None)
        return False
    ledger.record(
        entry(
            SENT,
            prompt_tokens=prompt_tokens,
            cost_usd=route.cost(prompt_tokens, RESERVED_COMPLETION_TOKENS),
            cost_source=ESTIMATE,
        )
    )
    ledger.release(task, reserved)
    resolve(None)
    message["content"] = refined
    return True


def assistant_reply(body: bytes, content_type: str) -> str:
    """The answer as the caller received it — streamed deltas rejoined, or the whole message."""
    text = body.decode("utf-8", "replace")
    if "text/event-stream" in content_type:
        parts = []
        for line in thinking.LINE_BREAK.split(text):  # not splitlines: JSON may hold U+2028
            if not line.startswith("data:"):
                continue
            data = line[len("data:") :].strip()
            if not data or data == "[DONE]":
                continue
            try:
                choices = json.loads(data).get("choices") or []
            except ValueError:
                continue
            for choice in choices:
                parts.append((choice.get("delta") or {}).get("content") or "")
        return "".join(parts)
    try:
        choices = json.loads(text).get("choices") or []
    except (ValueError, AttributeError):
        return ""
    if not choices:
        return ""
    return (choices[0].get("message") or {}).get("content") or ""


def local_day_bounds() -> tuple[str, str]:
    """Today, in the machine's own local timezone, as the UTC ISO strings
    `TranscriptStore.tokens_spent` compares `started_at` against. A daily token budget
    (the composition R9) means the owner's day, not UTC's, so the boundary is drawn here rather
    than left implicit in whatever timezone the caller happens to be in. Always "now",
    never an arbitrary named day: a fixed offset taken from the current moment is only
    correct for today — a day picked across a DST change would need the offset that
    applied on that day, not this one."""
    start_local = datetime.now().astimezone().replace(hour=0, minute=0, second=0, microsecond=0)
    end_local = start_local + timedelta(days=1)
    return start_local.astimezone(UTC).isoformat(), end_local.astimezone(UTC).isoformat()


class ChatStopped(Exception):
    """The owner pressed Stop on the call being awaited."""


async def _with_any_local(answer: StreamingResponse) -> Response:
    """llama-server's model list with `any-local` added: this proxy serves that name, so
    unlisted, the engine swapped its configured `any-local` for `hai-local` at startup and
    every chat skipped the owner's box (2026-11-14). Draining the stream runs its release."""
    raw = b"".join([chunk async for chunk in answer.body_iterator])  # type: ignore[misc]
    try:
        listed = json.loads(raw)
    except ValueError:
        return Response(raw, status_code=200, media_type=answer.media_type)
    rows = listed.get("data") if isinstance(listed, dict) else None
    if not isinstance(rows, list):
        return Response(raw, status_code=200, media_type=answer.media_type)
    if ANY_LOCAL not in [r.get("id") for r in rows if isinstance(r, dict)]:
        rows.append({"id": ANY_LOCAL, "object": "model", "owned_by": "pronis-context"})
    return JSONResponse(listed)


def served_as(model: str) -> str:
    """The id the box reports for a model another route named (`box/<box>/<model>`)."""
    return (box_target(model) or ("", model))[1]


def _error(status: int, message: str, code: str) -> JSONResponse:
    return JSONResponse(
        {"error": {"message": message, "type": "invalid_request_error", "code": code}},
        status_code=status,
    )


def _error_code(answer: Response) -> str | None:
    """The `error.code` of a non-2xx JSON answer, else None: a 2xx body (an MP4) is never read."""
    if answer.status_code < 400:
        return None
    try:
        code = json.loads(answer.body)["error"]["code"]
    except (ValueError, KeyError, TypeError):
        return None
    return code if isinstance(code, str) else None


class BackendKey(httpx.Auth):
    """Presents the local backend's key on every request to `upstream`, and on nothing else.

    On the client rather than at each call site: the forward, /tokenize, /props and /slots
    all go through it, and the cloud requests sharing the client never see the key.
    """

    def __init__(self, upstream: str) -> None:
        self.upstream = upstream

    def auth_flow(self, request: httpx.Request):
        url = str(request.url)
        if (url == self.upstream or url.startswith(self.upstream + "/")) and (key := backend_key()):
            request.headers["Authorization"] = f"Bearer {key}"
        yield request


def _forwarded_request_headers(request: Request) -> list[tuple[str, str]]:
    # The local token authenticates the client to us and stops here; the upstream key
    # (this port fronts it) is the upstream's own business, never the caller's.
    return [
        (k, v)
        for k, v in request.headers.items()
        if k.lower() not in HOP_BY_HOP and k.lower() not in MASKED_HEADERS
    ]


def _returned_response_headers(response: httpx.Response) -> dict[str, str]:
    return {k: v for k, v in response.headers.items() if k.lower() not in HOP_BY_HOP}


# REPORTED-ONLY (2026-09-05 decision): a live session once measured 8192 configured against
# a 16384 real server, all 200 the whole way, because the tracked window was never checked
# against the upstream (window.py now does, where /props exists) — so this never refuses or
# edits the forwarded body over budget. It only tells whoever reads response headers that the
# local tracking already disagreed with what shipped.
BUDGET_HEADER = "x-pronis-context-over-budget"


def _with_budget_header(
    headers: dict[str, str], tracked: int | None, configured: int
) -> dict[str, str]:
    if tracked is None or tracked <= configured:
        return headers
    return {**headers, BUDGET_HEADER: f"tracked={tracked} configured={configured}"}


def create_app(
    config: Config,
    upstream_client: httpx.AsyncClient | None = None,
    doubleshot_refiner: Refiner | None = None,
    concept_catalog: dict[str, str] | None = None,
    gate: Gate | None = None,
) -> Starlette:
    # Privacy mode refuses to construct, never merely to call: both upstreams are checked
    # here, at boot, and the error names the service and the config line that enables it.
    # Cloud only fences the cloud: a model box on the LAN or tailnet is the owner's own.
    if config.privacy.strict and not is_local(config.upstream):
        config.privacy.refuse(
            service_of(config.upstream), f"PRONIS_CONTEXT_UPSTREAM={config.upstream}"
        )
    store = TranscriptStore(config.db_path)
    scroll = ScrollStore(config.db_path, window_tokens=config.window_tokens)
    juice = JuiceStash(config.db_path)
    ledger = Ledger(config.db_path, config.spend_dir)
    guest_usage = GuestUsage(config.db_path)
    client = upstream_client or httpx.AsyncClient(timeout=httpx.Timeout(None, connect=10.0))
    # Shared with the guest door (guests.py): it is how the door sees the owner's requests.
    gate = gate or Gate()
    client.auth = BackendKey(config.upstream)
    counter = TokenCounter(client, config.upstream, config.llama_backend)
    window_probe = WindowProbe(
        client, config.upstream, config.window_tokens, config.llama_backend
    )
    slots = SlotClient(client, config.upstream, n_parallel=config.slot_parallel)
    # The proxy-wide privacy mode governs. A key under privacy mode leaves the cloud off and
    # the box answering locally (privacy mode ships on, and a key may be added later, pronis
    # D.199); both cloud lanes then answer 503 `privacy_mode` with `cloud_held`.
    # `CloudUpstream.__init__` still refuses, should anything else try to build one.
    cloud_config = replace(config.cloud, privacy=config.privacy)
    cloud_held = cloud_config.configured and config.privacy.held(
        cloud_config.service,
        "the cloud key in CREDENTIALS_DIRECTORY/openrouter or OPENROUTER_API_KEY")
    if cloud_held:
        logger.warning("the cloud is off: %s", cloud_held)
    cloud = CloudUpstream(client, cloud_config) if cloud_config.configured and not cloud_held \
        else None
    def caps_now() -> Caps:
        """The caps in force for this call: the owner's published numbers over
        the configured ones, field by field.

        Resolved per call, not at startup. The dial is where he sets them
        (`background/trust.py` presets a set per level and the cockpit edits
        any of the three), `surface` writes `cloud.CAPS_FILE`, and this
        reads it — so moving the dial moves the cap without a restart, which
        it could not do until 2026-09-17.
        """
        published = published_caps()
        return Caps(
            per_day_usd=published.get("per_day_usd", config.cloud.per_day_usd),
            per_task_usd=published.get("per_task_usd", config.cloud.per_task_usd),
            per_month_usd=published.get("per_month_usd", config.cloud.per_month_usd),
        )
    events = EventHub()
    reasoning = EventHub()
    remote_lane = RemoteLane(client, ledger, events, store, config.privacy)
    tailnet = Tailnet()
    box_lane = BoxLane(client, store, GpuSpeech(config, gate, client), tailnet)
    own_lane = OwnLane(client, store, tailnet, config.guest_port,
                       load_s=config.own_load_s)
    boxes_now = read_boxes()
    for name, entry in read_busy().items():  # a declaration made before this restart
        lane = gate if name == "card" else box_lane.gate(name) if name in boxes_now else None
        if lane is not None:
            models = entry.get("models")
            lane.declare_busy(float(entry["until"]), str(entry.get("label") or ""),
                              models if isinstance(models, list)
                              and all(isinstance(m, str) for m in models) else None)
    # Same Refiner seam as the scroll's eviction headlines (refine.py) — no second model
    # seam, just a second call site. Off unless the caller passed one in (tests: StubRefiner)
    # or the policy is on and cloud is configured; either way it only ever runs when
    # `config.doubleshot_when` says to fire for this turn.
    doubleshot = doubleshot_refiner
    if doubleshot is None and config.doubleshot_when != DOUBLESHOT_OFF and cloud is not None:
        doubleshot = CloudRefiner(cloud_config)
    # concepts.py's composition seam: which sources are enabled is config, the concepts
    # themselves are data a caller supplies (no corpus reader lives in this sidecar).
    # Empty either way reproduces today's behaviour byte for byte.
    catalog = concept_catalog or {}
    concept_sources = {
        name: source for name, source in CONCEPT_SOURCES.items() if name in config.concept_sources
    }

    async def health(_: Request) -> PlainTextResponse:
        return PlainTextResponse("ok")

    async def record(
        key: str,
        role: str,
        content: str,
        section: str = HISTORY,
        provenance: str = LOCAL,
        model: str | None = None,
    ) -> None:
        # Pre-prune: a retrieved (tool-output) turn is squeezed before it is counted or
        # stored, so the token budget it lands in is the preview's, not the raw output's.
        # `unrecorded` below still dedups on what the client actually sent, so resending
        # the same tool output across turns (every OpenAI-style client does) is not
        # mistaken for a new one just because its stored form shrank.
        dedup_content = None
        if section == RETRIEVED:
            dedup_content = content
            content = squeeze(content, juice, floor=config.artifact_floor_bytes)
        tokens, source = await counter.count(content)
        # Cached after the first call (or the first success, if the upstream was down);
        # this is what makes every budget in policy.py a share of the real window.
        window_tokens, window_source = await window_probe.window()
        scroll.window_tokens = window_tokens
        scroll.append(
            key,
            Turn(
                role, content, tokens, source, section, provenance, dedup_content,
                model, window_source,
            ),
        )

    def turn_json(row) -> dict:
        return {
            "seq": row["seq"],
            "role": row["role"],
            "section": row["section"],
            "content": row["content"],
            "tokens": row["tokens"],
            "token_source": row["token_source"],
            "model": row["model"],
            "window_source": row["window_source"],
        }

    def compaction_json(row) -> dict:
        """The marker and everything it stands for, verbatim."""
        return {
            "compaction": dict(row),
            "spans": [dict(span) for span in scroll.compaction_spans(row["id"])],
            "turns": [turn_json(turn) for turn in scroll.compaction_turns(row["id"])],
        }

    async def compaction(request: Request) -> JSONResponse:
        if principal(request.headers, config.tokens) is None:
            return _error(401, "local token missing or wrong", "invalid_api_key")
        row = scroll.compaction(int(request.path_params["compaction_id"]))
        if row is None:
            return _error(404, "no such compaction", "not_found")
        return JSONResponse(compaction_json(row))

    async def restore(request: Request) -> JSONResponse:
        """Undo a compaction: its headlines return to the view, its marker stays on record."""
        if principal(request.headers, config.tokens) is None:
            return _error(401, "local token missing or wrong", "invalid_api_key")
        row = scroll.restore_compaction(int(request.path_params["compaction_id"]))
        if row is None:
            return _error(404, "no such compaction", "not_found")
        await slots.restore(row["session_key"], slot_filename(row["session_key"], row["id"]))
        return JSONResponse(compaction_json(row))

    async def recall(request: Request) -> JSONResponse:
        """Expand an evicted span back: the turns it holds, verbatim, in sequence order."""
        if principal(request.headers, config.tokens) is None:
            return _error(401, "local token missing or wrong", "invalid_api_key")
        span = scroll.span(int(request.path_params["span_id"]))
        if span is None:
            return _error(404, "no such span", "not_found")
        return JSONResponse(
            {"span": dict(span), "turns": [turn_json(row) for row in scroll.span_turns(span["id"])]}
        )

    async def session_view(request: Request) -> JSONResponse:
        """The scroll as the window sees it: live turns, and one headline per evicted span."""
        if principal(request.headers, config.tokens) is None:
            return _error(401, "local token missing or wrong", "invalid_api_key")
        key = request.path_params["session"]
        sections = scroll.section_tokens(key)
        policy = scroll.policy
        return JSONResponse(
            {
                "session": key,
                "window_tokens": scroll.window_tokens,
                "evict_above": scroll.evict_above,
                "live_tokens": scroll.live_tokens(key),
                "sections": sections,
                "budgets": scroll.budgets,
                "over_budget": policy.over_budget(sections, scroll.window_tokens),
                "policy": {
                    "pinned": sorted(policy.pinned),
                    "evict_order": list(policy.evict_order),
                    "evict_at": policy.evict_at,
                    "compact_after": policy.compact_after,
                },
                "entries": scroll.view(key),
            }
        )

    async def search(request: Request) -> JSONResponse:
        if principal(request.headers, config.tokens) is None:
            return _error(401, "local token missing or wrong", "invalid_api_key")
        query = request.query_params.get("q", "").strip()
        if not query:
            return _error(400, "search needs a ?q= query", "missing_query")
        hits = scroll.search(query, session_key=request.query_params.get("session"))
        return JSONResponse({"query": query, "hits": hits})

    async def juice_retrieve(request: Request) -> Response:
        """The verbatim original a ⟦tj:<hash>⟧ marker points at — whole, or a byte range."""
        if principal(request.headers, config.tokens) is None:
            return _error(401, "local token missing or wrong", "invalid_api_key")
        digest = request.path_params["digest"]
        length = juice.length(digest)
        if length is None:
            return _error(404, "no such stash", "not_found")
        range_header = request.headers.get("range")
        start, end, status = 0, length, 200
        if range_header:
            parsed = parse_range(range_header, length)
            if parsed is None:
                return PlainTextResponse(
                    "range not satisfiable",
                    status_code=416,
                    headers={"Content-Range": f"bytes */{length}"},
                )
            start, end = parsed
            status = 206
        content = juice.get(digest, start, end)
        headers = {"Accept-Ranges": "bytes"}
        if status == 206:
            headers["Content-Range"] = f"bytes {start}-{end - 1}/{length}"
        return Response(
            content, status_code=status, media_type="application/octet-stream", headers=headers
        )

    async def cloud_ledger(request: Request) -> JSONResponse:
        """R8's cockpit row: what left the box, what it cost, what is left to spend today.

        Walks the whole hash chain (`Ledger.verify`, O(rows)) on every call to this route —
        deliberately not on `escalate`'s hot path, since that would make every cloud call as
        slow as the ledger is long. Report only: a tampered chain still appears here, it
        never blocks a call (RULES, "one escalation contract" — this route is not R4's
        verdict, and a false positive here must not be able to jam escalation shut)."""
        if principal(request.headers, config.tokens) is None:
            return _error(401, "local token missing or wrong", "invalid_api_key")
        chain = ledger.verify()
        if chain.tampered_id is not None:
            logger.warning("cloud_calls ledger chain broken at row id=%s", chain.tampered_id)
        elif chain.truncated:
            logger.warning("cloud_calls ledger chain truncated: newest rows are missing")
        caps = caps_now()
        others = ledger.other_boxes()
        return JSONResponse(
            {
                "caps": {
                    "per_day_usd": caps.per_day_usd,
                    "per_task_usd": caps.per_task_usd,
                    "per_month_usd": caps.per_month_usd,
                },
                # What the caps are judged on: this box plus the owner's others, listed below.
                "spent_today_usd": ledger.spent_today() + total(others, "spent_today_usd"),
                "spent_this_month_usd": ledger.spent_this_month()
                + total(others, "spent_this_month_usd"),
                "other_boxes": others,
                "configured": config.cloud.configured,
                "allow_auto": config.cloud.allow_auto,
                "routes": [
                    {"purpose": r.purpose, "model": r.model} for r in config.cloud.routes
                ],
                "local_only": config.privacy.local_only,
                # Strict privacy refuses friends' boxes too; `cloud` mode lets them through.
                "strict": config.privacy.local_only and config.privacy.strict,
                # The Talk limit as this build reads it: its presence tells surface this context
                # enforces it, so the picker offers the limit only once both halves are here.
                "talk_limit": ceiling.current(),
                "calls": ledger.entries(),
                "egress": ledger.egress_entries(),
                "chain": {
                    "tampered_id": chain.tampered_id,
                    "unchained": chain.unchained,
                    "truncated": chain.truncated,
                },
            }
        )

    async def tokens_spent(request: Request) -> JSONResponse:
        """R9's meter: today's `usage.total_tokens` summed out of recorded exchanges —
        read off disk, never estimated."""
        if principal(request.headers, config.tokens) is None:
            return _error(401, "local token missing or wrong", "invalid_api_key")
        start, end = local_day_bounds()
        return JSONResponse(
            {
                "day": local_today().isoformat(),
                "since": start,
                "until": end,
                "tokens_spent": store.tokens_spent(start=start, end=end),
            }
        )

    async def guests_queue(request: Request) -> JSONResponse:
        """Who holds each model and which guests wait for it, by login and in order: what
        the Sharing panel shows. Never what anyone asked; the cockpit's backend only."""
        who = principal(request.headers, config.tokens)
        if who is None:
            return _error(401, "local token missing or wrong", "invalid_api_key")
        if who == SCHEDULER:
            # The job runner's model-box check: one flag per model, never a login.
            return JSONResponse({"card": {"owner_holds": gate.owner_holds()},
                                 "boxes": {name: {"owner_holds": box_lane.gate(name).owner_holds()}
                                           for name in read_boxes()}})  # fmt: skip
        if who != SURFACE:
            return _error(
                403, f"principal {who!r} may not read the guest queue: that is the {SURFACE}'s",
                "principal_forbidden",
            )
        # `pace`: the box's rest left and the requests waiting it out, for the model menu
        boxes = {name: {**(g := box_lane.gate(name)).snapshot(), "pace": g.pace.snapshot()}
                 for name in read_boxes()}
        # cloud passthrough skips every gate, so only the ledger's held reservations show it.
        # `guest_sandbox_problem`: why every friend is refused now, or None (the panel's line).
        return JSONResponse(
            {"card": gate.snapshot(), "boxes": boxes, "cloud_in_flight": ledger.in_flight(),
             "guest_sandbox_problem": await asyncio.to_thread(guest_confine.friend_problem)}
        )

    def surface_only(request: Request) -> JSONResponse | None:
        who = principal(request.headers, config.tokens)
        if who is None:
            return _error(401, "local token missing or wrong", "invalid_api_key")
        if who != SURFACE:
            return _error(403, f"principal {who!r} may not manage the app's devices: that is "
                          f"the {SURFACE}'s", "principal_forbidden")  # fmt: skip
        return None

    async def guests_devices(request: Request) -> Response:
        """The devices friends linked through the site, for the Sharing panel: an id (the
        first 12 characters of the token's hash), the login, the device's name and unix times.
        Never a token."""
        if (refusal := surface_only(request)) is not None:
            return refusal
        try:
            return JSONResponse({"devices": devices.listing()})
        except Unreadable:
            return _error(503, "the device tokens file cannot be read", "devices_unreadable")

    async def guests_devices_revoke(request: Request) -> Response:
        """`{"id": "<12 hex>"}` takes that device's token away: 204, 404 when none matches."""
        if (refusal := surface_only(request)) is not None:
            return refusal
        try:
            short = (await request.json()).get("id")
        except (ValueError, AttributeError):
            short = None
        if not isinstance(short, str) or not HEX12.fullmatch(short):
            return _error(400, "expected {\"id\": <12 hex characters>}", "invalid_request")
        try:
            gone = devices.revoke_prefix(short)
        except Unreadable:
            return _error(503, "the device tokens file cannot be read", "devices_unreadable")
        return Response(status_code=204) if gone else _error(404, "no such device", "not_found")

    async def guests_busy(request: Request) -> JSONResponse:
        """A long job declares when it expects to free a lane: `{"box": "<name>"|"card",
        "until": <epoch seconds or ISO-8601>|null, "label": "<short>", "models": ["<id>"]}`;
        null clears it. `models`, optional, are the ones the job runs on that lane: any other
        may be removed meanwhile (`BoxLane.remove`). The door then tells friends `busy_until`,
        never the label. Only the cockpit's backend."""
        who = principal(request.headers, config.tokens)
        if who is None:
            return _error(401, "local token missing or wrong", "invalid_api_key")
        if who != SURFACE:
            return _error(
                403, f"principal {who!r} may not declare a lane busy: that is the {SURFACE}'s",
                "principal_forbidden",
            )
        try:
            body = await request.json()
            name, raw, label = body["box"], body["until"], body.get("label", "")
        except (ValueError, KeyError, TypeError):
            return _error(400, "expected a JSON body with box and until", "invalid_request")
        lanes = {"card": gate, **{n: box_lane.gate(n) for n in read_boxes()}}
        if not isinstance(name, str) or name not in lanes:
            return _error(400, "box must be \"card\" or a box in boxes.json", "invalid_request")
        if not isinstance(label, str) or len(label) > 40:
            return _error(400, "label must be a string of at most 40 characters",
                          "invalid_request")  # fmt: skip
        models = body.get("models")
        if models is not None and not (
                isinstance(models, list) and len(models) <= BUSY_MAX_MODELS
                and all(isinstance(m, str) and 0 < len(m) <= 200 for m in models)):
            return _error(400, f"models must be a list of at most {BUSY_MAX_MODELS} model ids",
                          "invalid_request")  # fmt: skip
        until = _until_or_refusal(raw)
        if isinstance(until, Response):
            return until
        lanes[name].declare_busy(until, label, models)
        try:
            write_busy(name, until, label, models)
        except OSError:
            logger.warning("could not keep the busy-until of %s past a restart", name,
                           exc_info=True)
        return JSONResponse({"box": name, "busy_until": until})

    async def guests_hold(request: Request) -> JSONResponse:
        """A bench holds a box for one cell: `{"box": "<name>", "until": <epoch seconds or
        ISO-8601>|null}`, null at the cell's end. A friend who picks another model waits for
        the gap between cells, and a new hold returns only once the friend has had the answer
        and the box runs what it ran before. Only the cockpit's backend, which benches use."""
        who = principal(request.headers, config.tokens)
        if who is None:
            return _error(401, "local token missing or wrong", "invalid_api_key")
        if who != SURFACE:
            return _error(403, f"principal {who!r} may not hold a box: that is the {SURFACE}'s",
                          "principal_forbidden")  # fmt: skip
        try:
            body = await request.json()
            name, raw = body["box"], body["until"]
        except (ValueError, KeyError, TypeError):
            return _error(400, "expected a JSON body with box and until", "invalid_request")
        box = read_boxes().get(name) if isinstance(name, str) else None
        if box is None:
            return _error(400, "box must be a box in boxes.json", "invalid_request")
        until = _until_or_refusal(raw)
        if isinstance(until, Response):
            return until
        await box_lane.gate(name).hold(until)
        if until is not None:
            await box_lane.restore_guest_swap(box)  # before the cell's first call, not in it
        return JSONResponse({"box": name, "held_until": until})

    async def guests_usage(request: Request) -> JSONResponse:
        """What the owner's guests used, from the door's token counts: per login today and over
        the last 30 days, beside each login's daily cap. Counts only, and only the cockpit's
        backend reads them: another principal's token is a leaked one, not a reader."""
        who = principal(request.headers, config.tokens)
        if who is None:
            return _error(401, "local token missing or wrong", "invalid_api_key")
        if who != SURFACE:
            return _error(
                403, f"principal {who!r} may not read guest usage: that is the {SURFACE}'s",
                "principal_forbidden",
            )
        sharing = read_sharing()
        counted = guest_usage.report()
        zero = dict(USAGE_ZERO)
        # A login removed from sharing.json keeps its history; a listed one with none shows zeros.
        guests = {
            login: {
                "daily_tokens": sharing.guests.get(login),
                "today": counted.get(login, {}).get("today", zero),
                "last_30_days": counted.get(login, {}).get("window", zero),
            }
            for login in sorted(set(sharing.guests) | set(counted))
        }
        return JSONResponse({
            "day": datetime.now(UTC).date().isoformat(),
            "daily_searches": sharing.daily_searches,
            "guests": guests,
        })  # fmt: skip

    async def guests_reviews(request: Request) -> JSONResponse:
        """The guests' shared questions and answers, pooled and anonymous (reviews.py): the
        cockpit's backend reads them for the owner, no other principal."""
        who = principal(request.headers, config.tokens)
        if who is None:
            return _error(401, "local token missing or wrong", "invalid_api_key")
        if who != SURFACE:
            return _error(
                403, f"principal {who!r} may not read guest reviews: that is the {SURFACE}'s",
                "principal_forbidden",
            )
        return JSONResponse({"reviews": Reviews(reviews_path(config)).read()})

    def sse_of(hub: EventHub) -> StreamingResponse:
        async def body() -> AsyncIterator[bytes]:
            async with hub.subscribe() as queue:
                while True:
                    event = await queue.get()
                    payload = json.dumps(event["data"])
                    yield f"event: {event['event']}\ndata: {payload}\n\n".encode()

        return StreamingResponse(
            body(), media_type="text/event-stream", headers={"cache-control": "no-store"}
        )

    async def egress_stream(request: Request) -> Response:
        """The descriptors as they happen, SSE on this box's own port: the cockpit sees what
        is leaving while it leaves. History is the ledger's `egress` rows, not this stream."""
        if principal(request.headers, config.tokens) is None:
            return _error(401, "local token missing or wrong", "invalid_api_key")
        return sse_of(events)

    # The chat lane's calls in flight, each its own task so one can be cut without touching
    # the request's: a cancelled request task would have to be told apart from a shutdown.
    # A streamed answer's is held by its scope (`cut_off`), a step's by its task.
    chat_calls: set[asyncio.Task | anyio.CancelScope] = set()

    async def cuttable(call: Awaitable[Any]) -> Any:
        """Await a step of a chat call so `/v1/chat/stop` can cut it."""
        step = asyncio.ensure_future(call)
        chat_calls.add(step)
        try:
            return await step
        except asyncio.CancelledError:
            if step.cancelled() and not asyncio.current_task().cancelling():
                raise ChatStopped from None
            raise
        finally:
            chat_calls.discard(step)

    async def cut_off(items: AsyncIterator[Any]) -> AsyncIterator[Any]:
        """A chat answer's stream, read in a task of its own so `/v1/chat/stop` can cut it: a
        read cannot be cancelled from the task serving the response. A cut ends the stream;
        the lane's own `finally` closes its upstream, and that is what frees the model."""
        queue: asyncio.Queue = asyncio.Queue()
        done = object()

        # Cut through an anyio scope, never `Task.cancel()`: httpcore shields the close that hands
        # a connection back to the pool from anyio cancellation only, and a plain task cancel
        # landing mid-read left it checked out for good; 100 of them filled the client's pool and
        # every model call waited forever (2026-11-19).
        scope = anyio.CancelScope()

        async def pump() -> None:
            try:
                with scope:
                    async for item in items:
                        queue.put_nowait(item)
            except Exception as exc:  # noqa: BLE001 - raised again in the reader below
                queue.put_nowait(exc)
            finally:
                queue.put_nowait(done)

        step = asyncio.ensure_future(pump())
        chat_calls.add(scope)
        try:
            while (item := await queue.get()) is not done:
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            chat_calls.discard(scope)
            scope.cancel()
            # Shielded: a reader that left cancels this wait, and a cancelled `gather` would
            # pass a plain task cancel on to the pump.
            with anyio.CancelScope(shield=True):
                await asyncio.gather(step, return_exceptions=True)

    async def chat_stop(request: Request) -> Response:
        """Cut every chat call in flight, for the Stop button. The cockpit's backend alone."""
        who = principal(request.headers, config.tokens)
        if who is None:
            return _error(401, "local token missing or wrong", "invalid_api_key")
        if who != SURFACE:
            return _error(
                403, f"principal {who!r} may not stop the chat: that is the {SURFACE}'s",
                "principal_forbidden",
            )
        running = list(chat_calls)
        for step in running:
            step.cancel()
        return JSONResponse({"stopped": len(running)})

    async def reasoning_stream(request: Request) -> Response:
        """The chat lane's reasoning as it is written, for the Talk panel. The owner's
        thoughts in the model's words: the cockpit's backend alone reads them."""
        who = principal(request.headers, config.tokens)
        if who is None:
            return _error(401, "local token missing or wrong", "invalid_api_key")
        if who != SURFACE:
            return _error(
                403, f"principal {who!r} may not read the chat's reasoning: that is the "
                f"{SURFACE}'s", "principal_forbidden",
            )
        return sse_of(reasoning)

    async def escalate(request: Request, key: str, purpose: str, who: str) -> JSONResponse:
        """The cloud lane. Our model from the pinned table, our budget, our fence — and one
        ledger row whether the call left or was refused.

        The gateway drives it for any purpose; another principal only for the purposes
        `PRINCIPAL_PURPOSES` names (the scheduler compresses an anneal wrap). Every
        principal may use the proxy, but a leaked token cannot buy cloud tokens for
        anything wider than its own job. The refusal is here, at the one door into the
        lane, rather than at the call sites that reach it."""
        if who != GATEWAY and (who in PASSTHROUGH_ONLY
                               or purpose not in PRINCIPAL_PURPOSES.get(who, ())):
            return _error(
                403,
                f"principal {who!r} may not escalate to the cloud for {purpose!r}: that lane"
                f" is the {GATEWAY}'s, and cloud.PRINCIPAL_PURPOSES names what else may use it",
                "principal_forbidden",
            )
        reason = request.headers.get(REASON_HEADER, "").strip() or "unstated"
        task = request.headers.get(TASK_HEADER, "").strip() or key
        if cloud_held:
            return _error(503, cloud_held, "privacy_mode")
        if cloud is None:
            return _error(
                503,
                "no cloud upstream configured: the key is read at start from systemd-creds"
                " or OPENROUTER_API_KEY, never from a file in a repo",
                "cloud_unconfigured",
            )
        route = config.cloud.route_for(purpose)
        if route is None:
            known = ", ".join(r.purpose for r in config.cloud.routes)
            return _error(
                400,
                f"no pinned model for purpose {purpose!r} (known: {known};"
                " 'auto' needs PRONIS_CLOUD_ALLOW_AUTO=1) — a call whose model we cannot name"
                " in advance does not leave",
                "unknown_purpose",
            )

        # Egress fence, first half (Spec 4 rule 2): the cloud-bound prompt is assembled from
        # the one provenance-filtered retrieval, which is the last point that still knows
        # where each turn came from. Second half: secrets/PII regex at the exit.
        turns = scroll.retrieve(key, exclude_provenance=CLOUD_EXCLUDED_PROVENANCE)
        messages, redactions = [], 0
        for turn in turns:
            content, removed = redact_secrets(turn["content"])
            messages.append({"role": turn["role"], "content": content})
            redactions += removed
        counted = sum(turn["tokens"] for turn in turns)
        prompt_tokens = counted or estimate("".join(m["content"] for m in messages))

        def entry(status: str, **fields) -> CloudCall:
            return CloudCall(
                session_key=key,
                task=task,
                purpose=purpose,
                model=route.model,
                reason=reason,
                status=status,
                redactions=redactions,
                **fields,
            )

        reserve = route.cost(prompt_tokens, route.max_tokens)
        stop = ledger.over_cap(caps_now(), task, reserve, hold=True)
        if stop is not None:
            ledger.record(entry(BLOCKED, prompt_tokens=prompt_tokens, detail=stop))
            return _error(402, stop, "budget_exhausted")

        try:
            # Announced before it leaves, never after: the descriptor names the destination
            # (pinned in the table, so it is knowable in advance), what kinds of data are in the
            # assembled body, why R4 sent it, and how bad it would be. The model that actually
            # answers is compared with this promise below.
            descriptor = describe(
                service=config.cloud.service,
                model_requested=route.model,
                auto=route.purpose == AUTO,
                turns=turns,
                reason=reason,
            )
            event_id = ledger.record_egress(
                session_key=key, task=task, purpose=purpose, descriptor=descriptor
            )
            events.publish(
                "egress",
                {
                    "id": event_id,
                    "session": key,
                    "task": task,
                    "purpose": purpose,
                    **descriptor.asdict(),
                },
            )

            def resolve(model_answered: str | None, status: int | None) -> None:
                verdict = ledger.resolve_egress(event_id, model_answered)
                events.publish(
                    "egress_result",
                    {
                        "id": event_id,
                        "model_requested": descriptor.model_requested,
                        "model_answered": model_answered,
                        "model_match": verdict,
                        "status": status,
                    },
                )

            # The transcript row for this hop is what actually crossed the boundary — the
            # assembled, redacted body, not the caller's own (that is verbatim on the scroll).
            sent = json.dumps({"model": route.model, "messages": messages}).encode()
            exchange_id = store.begin(
                method="POST",
                path=request.url.path,
                upstream=f"{config.cloud.base_url}/chat/completions#{route.model}",
                headers=redact(cloud.headers()),
                body=sent,
                principal=who,
            )
            try:
                response = await cloud.complete(route, messages)
            except httpx.HTTPError as exc:
                detail = f"{type(exc).__name__}: {exc}"
                store.finish(exchange_id, status=None, error=detail)
                ledger.record(entry(FAILED, prompt_tokens=prompt_tokens, detail=detail))
                resolve(None, None)
                return _error(502, f"cloud upstream unreachable: {exc}", "upstream_error")

            request.state.answered_by = route.model
            store.finish(
                exchange_id,
                status=response.status_code,
                headers=dict(response.headers),
                body=response.content,
            )
            try:
                payload = response.json()
            except ValueError:
                payload = {"error": {"message": "cloud upstream returned no JSON"}}
            # What answered, against what we announced: `auto` is exactly the case where these
            # can differ, which is why the descriptor said so before sending.
            answered = payload.get("model") if isinstance(payload, dict) else None
            resolve(answered if isinstance(answered, str) else None, response.status_code)
            used_in, used_out, reported = usage_of(payload)
            ledger.record(
                entry(
                    SENT if response.status_code == 200 else FAILED,
                    prompt_tokens=used_in or prompt_tokens,
                    completion_tokens=used_out,
                    cost_usd=(
                        reported
                        if reported is not None
                        else route.cost(used_in or prompt_tokens, used_out)
                    ),
                    cost_source=UPSTREAM if reported is not None else ESTIMATE,
                    detail=None if response.status_code == 200 else response.text[:500],
                )
            )
            if response.status_code == 200:
                reply = assistant_reply(response.content, response.headers.get("content-type", ""))
                if reply:
                    await record(key, "assistant", reply, model=route.model)
            return JSONResponse(payload, status_code=response.status_code)
        finally:
            ledger.release(task, reserve)

    async def cloud_passthrough(
        request: Request, payload: dict, key: str, who: str
    ) -> StreamingResponse | JSONResponse:
        """An agent's own request on the cloud lane: its messages, its tools and its stream,
        forwarded whole, under the same meter, fence and ledger as an escalation.

        `escalate()` cannot carry this. It assembles the body itself from a
        provenance-filtered retrieval, which is what lets it promise where every chunk came
        from — and an agent's body is its own, tools and tool output included, so there is
        nothing to assemble. What survives the difference is everything after assembly: the
        model is one of a named few, the secrets pass runs over what actually goes on the
        wire, the descriptor is written before the send and resolved against the model that
        answered, the caps refuse the call rather than notice it afterwards, and the ledger
        gets a row whether it left or not (the composition D.43).

        What does not survive is provenance: these messages never went through
        `scroll.retrieve`, so nothing here can say a tool result did not read the private
        vault. The tool that runs the agent is what keeps it out of such a file — on this
        box, `background/coder.py`'s sandbox — and this lane records rather than promises.
        """
        if who != GATEWAY and PASSTHROUGH_PURPOSE not in PRINCIPAL_PURPOSES.get(who, ()):
            return _error(
                403,
                f"principal {who!r} may not drive a cloud model: that lane is the"
                f" {GATEWAY}'s, and cloud.PRINCIPAL_PURPOSES names what else may use it",
                "principal_forbidden",
            )
        if cloud_held:
            return _error(503, cloud_held, "privacy_mode")
        if cloud is None:
            return _error(
                503,
                "no cloud upstream configured: the key is read at start from systemd-creds"
                " or OPENROUTER_API_KEY, never from a file in a repo",
                "cloud_unconfigured",
            )
        model = str(payload.get("model") or "")
        task = request.headers.get(TASK_HEADER, "").strip() or key
        reason = request.headers.get(REASON_HEADER, "").strip() or "an agent's own request"

        # The exit half of the fence, over the body that actually goes on the wire.
        redactions, prompt_tokens = redact_messages(payload)

        def entry(status: str, **fields) -> CloudCall:
            return CloudCall(
                session_key=key,
                task=task,
                purpose=PASSTHROUGH_PURPOSE,
                model=model,
                reason=reason,
                status=status,
                redactions=redactions,
                **fields,
            )

        stop = ledger.over_cap(caps_now(), task, PASSTHROUGH_RESERVE_USD, hold=True)
        if stop is not None:
            ledger.record(entry(BLOCKED, prompt_tokens=prompt_tokens, detail=stop))
            return _error(402, stop, "budget_exhausted")

        try:
            event_id = announce_egress(
                ledger,
                events,
                key=key,
                task=task,
                purpose=PASSTHROUGH_PURPOSE,
                service=cloud_config.service,
                model=model,
                reason=reason,
            )

            upstream_request = cloud.passthrough_request(payload)
            exchange_id = store.begin(
                method="POST",
                path=request.url.path,
                upstream=f"{cloud_config.base_url}/chat/completions#{model}",
                headers=redact(cloud.headers()),
                body=upstream_request.content,
                principal=who,
            )
            try:
                response = await client.send(upstream_request, stream=True)
            except httpx.HTTPError as exc:
                detail = f"{type(exc).__name__}: {exc}"
                store.finish(exchange_id, status=None, error=detail)
                ledger.record(entry(FAILED, prompt_tokens=prompt_tokens, detail=detail))
                ledger.release(task, PASSTHROUGH_RESERVE_USD)
                ledger.resolve_egress(event_id, None)
                return _error(502, f"cloud upstream unreachable: {exc}", "upstream_error")

            response_headers = _returned_response_headers(response)

            async def stream() -> AsyncIterator[bytes]:
                chunks: list[bytes] = []
                error: str | None = None
                try:
                    async for chunk in response.aiter_bytes():
                        # Decoded: `content-encoding` is hop-by-hop here, so gzip bytes would
                        # reach the agent and the usage parse with nothing saying what they are.
                        chunks.append(chunk)
                        yield chunk
                except httpx.HTTPError as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    raise
                finally:
                    await response.aclose()
                    # No await from here to the row below, so no other call sees the gap.
                    ledger.release(task, PASSTHROUGH_RESERVE_USD)
                    answer = b"".join(chunks)
                    store.finish(
                        exchange_id,
                        status=response.status_code,
                        headers=response_headers,
                        body=answer,
                        error=error,
                    )
                    # The row and the descriptor's verdict are written from the finished
                    # answer, so a stream the caller abandoned still ends in a measurement.
                    seen = usage_of_answer(answer, response_headers.get("content-type", ""))
                    used_in, used_out, reported = usage_of(seen)
                    cost = reported if reported is not None else 0.0
                    if reported is None and response.status_code == 200:
                        # Cut before the usage chunk, but the provider ran it: record what
                        # it would charge at the table's price for the tokens seen, never
                        # less than the reservation, so the caps still see the money.
                        used_out = used_out or estimate(
                            assistant_reply(answer, response_headers.get("content-type", ""))
                        )
                        priced = cloud_config.route_for(PASSTHROUGH_PURPOSE)
                        cost = max(
                            PASSTHROUGH_RESERVE_USD,
                            priced.cost(used_in or prompt_tokens, used_out) if priced else 0.0,
                        )
                    ledger.record(
                        entry(
                            SENT if response.status_code == 200 and not error else FAILED,
                            prompt_tokens=used_in or prompt_tokens,
                            completion_tokens=used_out,
                            cost_usd=cost,
                            cost_source=UPSTREAM if reported is not None else ESTIMATE,
                            detail=error
                            or (
                                None
                                if response.status_code == 200
                                else answer.decode("utf-8", "replace")[:500]
                            ),
                        )
                    )
                    answered = seen.get("model")
                    settle_egress(
                        ledger,
                        events,
                        event_id,
                        requested=model,
                        answered=answered if isinstance(answered, str) else None,
                        status=response.status_code,
                    )

            return StreamingResponse(
                stream(),
                status_code=response.status_code,
                headers=response_headers,
                media_type=response.headers.get("content-type"),
            )
        except BaseException:
            ledger.release(task, PASSTHROUGH_RESERVE_USD)
            raise

    async def proxy(request: Request) -> StreamingResponse | JSONResponse:
        """`forward`, holding guests off a box from the moment an owner's request names its
        model: the work before the box lane (recording, rewrites) took over a second live, and
        a guest asking meanwhile went first. The box lane holds its own mark to the stream's end.
        A chat for this card is held the same way: its token count waits for the model to wake,
        and a background request sent meanwhile went first (2026-11-11)."""
        release = None
        # A background request waits its own turn in the lane; a mark here would hold it.
        who = principal(request.headers, config.tokens)
        if who is not None and not is_background(request.headers, who):
            model = request_model(await request.body())
            if (target := box_target(model)) is not None:
                release = box_lane.gate(target[0]).owner_start(counted=False)
            elif (
                request.method == "POST"
                and request.url.path.endswith("/chat/completions")
                and ESCALATE_HEADER not in request.headers
                and model != ANY_LOCAL  # resolved later, to a box or to this card
                and model != ANY_SHARED  # resolved later, to a friend's door
                and shared_target(model) is None
                and not cloud_config.passes_through(model)
            ):
                release = gate.owner_start(counted=False)
        try:
            answer = await forward(request)
        finally:
            if release is not None:
                release()
        # Every lane's stream (this card, a box, another own box, a friend's door) hands its
        # answer back here: the one place the chat's can be made cuttable whichever lane ran it.
        # Each lane names the model it hands the request to on `request.state`; the stream
        # or the whole answer carries it from here, whichever lane ran.
        if served := getattr(request.state, "answered_by", None):
            answer.headers[ANSWERED_BY_HEADER] = served
        if isinstance(answer, StreamingResponse) and thinking.lane_of(
            principal(request.headers, config.tokens) or "",
            request.headers.get(TASK_HEADER, "").strip(),
        ) == thinking.CHAT:
            answer.body_iterator = cut_off(answer.body_iterator)
        return answer

    def box_window(model: str | None) -> int | None:
        """The window of the box model this chat goes to, as the box last listed it; None for
        this card. `any-local` counts the largest box plugged in here: it goes to a box first,
        and a card that is smaller answers a too-long prompt with the retry's compaction."""
        if (target := box_target(model)) is not None:
            return box_lane.window(*target)
        if model != ANY_LOCAL or not (plugged := read_boxes()):
            return None
        try:
            last = read_last()
        except ValueError:
            return None
        known = [e.get("window") for name, e in last.items() if name in plugged]
        return max((w for w in known if isinstance(w, int) and w > 0), default=None)

    async def forward(request: Request) -> StreamingResponse | JSONResponse:
        body = await request.body()
        path = request.url.path
        recorded_headers = redact(request.headers)

        who = principal(request.headers, config.tokens)
        if who is None:
            exchange_id = store.begin(
                method=request.method,
                path=path,
                upstream=config.upstream,
                headers=recorded_headers,
                body=body,
            )
            store.finish(exchange_id, status=401, error="unauthenticated")
            return _error(401, "local token missing or wrong", "invalid_api_key")

        messages = chat_messages(request, body)
        background = is_background(request.headers, who)
        key = None
        tracked_tokens = None
        model = None
        concept_summary = None
        thinking_on = False
        gathering = False
        tools_offered: dict[str, dict] = {}
        if messages is not None:
            key = session_key(request.headers, messages)
            model = request_model(body)
            # Before this request's own turns are recorded, so "0" means this request is
            # the session's first turn (doubleshot_fires' first-turn policy).
            prior_turns = len(scroll.live_turns(key)) if doubleshot is not None else 0
            for turn in scroll.unrecorded(key, messages):
                await record(key, turn.role, turn.content, turn.section, turn.provenance, model)
            # What we are about to forward, by our own count — the header below compares
            # this against the configured window, never against what the upstream actually has.
            tracked_tokens = scroll.live_tokens(key)
            purpose = request.headers.get(ESCALATE_HEADER, "").strip()
            # The owner's Talk limit, asked where each choice is resolved and on every use
            # (ceiling.py): a limited chat is refused before any cloud lane.
            # Read once per request: a second read could find the limit lifted between the
            # filter it decided and the refusal it returns.
            task = request.headers.get(TASK_HEADER, "").strip()
            talk = thinking.lane_of(who, task) == thinking.CHAT
            limit = ceiling.current() if talk else ceiling.NONE

            def over_limit(destination: str, where_to: str) -> JSONResponse | None:
                if not ceiling.forbids(value := limit, destination):
                    return None
                return _error(403, f"the owner's Talk is limited to {LIMIT_WORDS[value]}, so it"
                                   f" may not use {where_to}", "talk_ceiling")

            if purpose:
                if refused := over_limit(ceiling.METERED, "a cloud model paid per token"):
                    return refused
                return await escalate(request, key, purpose, who)
            # Four additive rewrites of the same parsed payload, none touching the scroll
            # above (which already recorded the verbatim original): concept composition
            # (opt-in, config.concept_sources) adds a concept block an enabled evidence
            # source says this request needs; instruction tiering (opt-in,
            # config.instruction_tier) renders every caller-marked block at the tier this
            # request's model resolves to; progressive tool schemas (B2) send only matched
            # or not-yet-used tools in full, the rest with a one-line description; the double shot
            # (opt-in, config.doubleshot_when) rewrites the outgoing user prompt — through
            # the same egress fence as an escalation, since it is one. Only what is
            # forwarded from here changes.
            try:
                payload = json.loads(body)
            except ValueError:
                payload = None
            payload_changed = False
            if (
                concept_sources
                and isinstance(payload, dict)
                and isinstance(payload.get("messages"), list)
            ):
                added, decisions = compose_concepts(payload["messages"], catalog, concept_sources)
                concept_summary = summarize_concepts(decisions)
                if added:
                    payload["messages"] = payload["messages"] + added
                    payload_changed = True
            # Identity first, so the block it adds is itself tiered by the step
            # below rather than escaping it. Opt-in by header: the engine's agent
            # loop already carries its persona from the builder, and a caller
            # that names no audience keeps exactly today's behaviour.
            if isinstance(payload, dict) and isinstance(payload.get("messages"), list):
                audience = resolve_audience(request.headers.get(AUDIENCE_HEADER, ""), who)
                kind = (request.headers.get(KIND_HEADER, "") or "").strip().lower() or None
                identified = inject_identity(payload["messages"], audience, kind=kind)
                if identified is not payload["messages"]:
                    payload["messages"] = identified
                    payload_changed = True
            if (
                config.instruction_tier != INSTRUCTION_TIER_OFF
                and isinstance(payload, dict)
                and isinstance(payload.get("messages"), list)
            ):
                compacted = compact_instructions(payload["messages"], model)
                if compacted is not payload["messages"]:
                    payload["messages"] = compacted
                    payload_changed = True
            if isinstance(payload, dict) and payload.get("tools"):
                # Read before compaction, which can cut a schema down to a name and one line.
                tools_offered = toolcalls.offered(payload)
                # A tools block that changes between steps moves the prefix before the first
                # checkpoint a hybrid model keeps, so llama-server re-reads the whole prompt:
                # compaction waits until the window needs it (D.112).
                size = tracked_tokens + len(json.dumps(payload["tools"])) // 4
                window = box_window(model) or scroll.window_tokens
                # A pass-through cloud model has its own window, far past this card's.
                if (
                    size > window * config.tool_compact_share
                    and not cloud_config.passes_through(model)
                ):
                    payload["tools"] = compact_tools(payload["tools"], messages)
                    payload_changed = True
            if (
                doubleshot is not None
                and isinstance(payload, dict)
                and over_limit(ceiling.METERED, "") is None
                and doubleshot_fires(config.doubleshot_when, prior_turns)
                and await refine_outgoing_prompt(
                    payload,
                    doubleshot,
                    cloud_config,
                    ledger,
                    events,
                    caps_now(),
                    key,
                    request.headers.get(TASK_HEADER, "").strip() or key,
                )
            ):
                payload_changed = True
            # The owner's chat is told which model answers and where (objective 3, 2026-11-12):
            # the engine cannot know, since the lane is picked here, after it asked.
            # A caller naming an audience is composed a persona here, so it is not the engine.
            chat_lane = thinking.lane_of(who, request.headers.get(TASK_HEADER, "").strip()) \
                == thinking.CHAT and not request.headers.get(AUDIENCE_HEADER, "")

            def where(answering: str, place: str) -> Any:
                # The engine's chat always opens on its system prompt; a bare body is a script's.
                said = payload.get("messages") if isinstance(payload, dict) else None
                if not chat_lane or not said or not isinstance(said, list) \
                        or not isinstance(said[0], dict) or said[0].get("role") != "system":
                    return payload
                line = owner_where_line(answering, place)
                return {**payload, "messages": stamp_system(payload.get("messages"), line)}

            # A request that names its kind of work is served only by a model cleared for it
            # (D.150); a header outside `KINDS` is no kind, so it is not checked.
            need = (request.headers.get(KIND_HEADER, "") or "").strip().lower()
            need = need if need in KINDS else None

            def not_cleared(name: str | None, named: bool = False) -> JSONResponse | None:
                if need is None or cleared(name, need):
                    return None
                then = ("name a model that is, or send it to a cloud tier or a bigger box" if named
                        else "no local model here is cleared for it: a cloud tier or a bigger box"
                             " can take it")
                return _error(422, f"{name or 'the local model'} is not cleared for {need} work;"
                                   f" {then}", "model_not_cleared")

            # The table governs local models; a pass-through cloud model is the ladder's way up.
            if model not in (ANY_LOCAL, ANY_SHARED, ANY_LENT) \
                    and not cloud_config.passes_through(model) \
                    and (refused := not_cleared(model, True)):
                return refused

            # A conversation holding the owner's notes, messages or mail leaves the owner's
            # computers only with a yes, which the engine asks for on this refusal. "friends
            # too" in the Sharing panel is that yes given once for friends' models.
            private = private_unapproved(request.headers)
            friend_private = "" if private and read_sharing().private_to_friends else private

            def kept_home(where_to: str) -> JSONResponse:
                return _error(403, f"this conversation holds the owner's private material"
                                   f" ({private}); sending it to {where_to} needs"
                                   " the owner's approval",
                              PRIVATE_REFUSAL)  # fmt: skip

            # The metered cloud lane for an agent: a body naming one of the few
            # pass-through models leaves the box from here instead of going to the local
            # upstream, with the caps, the fence, the descriptor and the ledger on it.
            if cloud_config.passes_through(model) and isinstance(payload, dict):
                if refused := over_limit(ceiling.METERED, "a cloud model paid per token"):
                    return refused
                if private:
                    return kept_home("a cloud model")
                place = (f"a cloud service ({cloud_config.service}): this conversation leaves the"
                         " owner's computers, and it is paid for")
                request.state.answered_by = model
                return await cloud_passthrough(request, where(model, place), key, who)
            # `any-shared` is whichever model a remote lends right now, so a tier can carry it
            # without a friend's name (a bench-only tier, D.141).
            if model == ANY_SHARED and isinstance(payload, dict):
                if friend_private:
                    return kept_home("a friend's model")
                if (lent := await remote_lane.first()) is None:
                    return _error(503, "no remote lends a model right now", "model_not_found")
                model = lent
                if refused := not_cleared(model, True):
                    return refused
            # The menu's "any shared": one of the owner's boxes or a friend's, free first.
            if model == ANY_LENT and isinstance(payload, dict):
                listing = await lent_listing()
                if friend_private:
                    # Only the owner's own boxes: a friend's is never picked for it unasked.
                    listing = [e for e in listing
                               if isinstance(e.get("pronis_shared"), dict)
                               and e.get("pronis_shared").get("own")]
                    if lent_first(listing) is None:
                        return kept_home("a friend's model (none of the owner's own boxes is free)")
                if (found := lent_first(listing)) is None:
                    return _error(503, "no shared model is free right now: none of your boxes"
                                       " and none of your friends lends one", "model_not_found")
                model = found["id"]
                if refused := not_cleared(model, True):
                    return refused
            # A model a friend lends: `shared/<name>/<model>` goes to that remote's guest door
            # (remotes.py), under the same fence and ledger but no money cap.
            if (target := shared_target(model)) is not None and isinstance(payload, dict):
                # One of the owner's own boxes (own.py): local, so no fence and no ledger row.
                request.state.answered_by = served_as(target[1])
                if target[0] in await own_lane.nodes():
                    return await own_lane.chat(
                        name=target[0], model=target[1], path=path, who=who,
                        payload=where(target[1], f"{target[0]}, another of the owner's computers"),
                        background=background,
                    )
                if friend_private:
                    return kept_home(f"{target[0]}, a computer a friend lends the owner")
                return await remote_lane.chat(
                    name=target[0],
                    model=target[1],
                    payload=where(target[1], f"{target[0]}, a computer a friend lends the owner"),
                    path=path,
                    key=key,
                    task=task or key,
                    interactive=talk and not background,
                    receive=request.receive,
                    reason=request.headers.get(REASON_HEADER, "").strip()
                    or "an agent's own request on a shared model",
                    who=who,
                )
            # A model on the owner's own box (boxes.py): local, so no fence and no ledger row.
            # "Whichever local model is loaded": the box's when one runs there, since it is the
            # larger model; else on to this box's llama-server, which answers any name.
            target = box_target(model)
            if target is not None:
                request.state.answered_by = target[1]
            # "Whichever local model": a box's, running or else started, here or on another of
            # the owner's boxes (`own.any_local`), before this box's card. Gone, unreachable or
            # busy on another box: this card answers.
            if model == ANY_LOCAL and isinstance(payload, dict) and (
                found := await any_local(box_lane, own_lane, kind=need)
            ):
                request.state.answered_by = served_as(found[2])
                if found[0] == "own":
                    answer = await own_lane.chat(
                        name=found[1], model=found[2], path=path, who=who,
                        payload=where(found[2], f"{found[1]}, another of the owner's computers"),
                        background=background,
                    )
                    if answer.status_code not in FALL_THROUGH:
                        return answer
                else:
                    target = found[1], found[2]
            while target is not None and isinstance(payload, dict):
                answer = await box_lane.chat(
                    name=target[0], model=target[1], path=path, who=who,
                    payload=where(target[1], f"{target[0]}, an AI box on the owner's network"),
                    background=background, left=request.is_disconnected,
                )
                if model != ANY_LOCAL or not not_loaded(answer):
                    return answer
                # The box was given another model while this waited its turn (a swap put back,
                # week-review 2027-01-02): any of them will do, so it goes to the one there now.
                found = await any_local(box_lane, own_lane, kind=need)
                if found is None or found[0] != "box" or found[1:] == target:
                    return answer
                target = found[1], found[2]
                request.state.answered_by = served_as(found[2])
            # Only here, on the way to this box's own llama-server: the switch is for its
            # model, and the lanes above never reach it.
            on_card = model
            if (need is not None and model in (ANY_LOCAL, *CARD_ALIASES, "local")) \
                    or where("", "") is not payload:
                # Asleep, the card is not woken to say its name (its alias stands in for the
                # clearance); llama-server answers any alias, so a request naming another
                # model was judged by that name above and costs no `/props`.
                on_card = await card_name(client, config)
                if refused := not_cleared(on_card or CARD_ALIASES[0]):
                    return refused
            request.state.answered_by = on_card or model
            if where("", "") is not payload:  # this request is one the line goes on
                card = on_card or "the local model the owner loaded"
                payload = where(card, "the owner's own computer, this one")
                payload_changed = True
            if isinstance(payload, dict) and thinking.turn_on(
                payload, who, request.headers.get(TASK_HEADER, "").strip()
            ):
                thinking_on = payload_changed = True
            # The engine's chat asks for a whole reply. Read as a stream it is the same
            # reply, and the reasoning can be shown while it is written.
            if (messages is not None and isinstance(payload, dict) and not payload.get("stream")
                    and thinking.lane_of(who, request.headers.get(TASK_HEADER, "").strip())
                    == thinking.CHAT):
                payload["stream"] = True
                payload["stream_options"] = {"include_usage": True}
                payload["return_progress"] = True
                gathering = payload_changed = True
            if payload_changed:
                body = json.dumps(payload).encode()

        query = request.url.query
        url = httpx.URL(config.upstream + path + (f"?{query}" if query else ""))
        exchange_id = store.begin(
            method=request.method,
            path=path,
            upstream=str(url),
            headers=recorded_headers,
            body=body,
            concept_sources=concept_summary,
            principal=who,
        )

        async def answer_without_thinking() -> tuple[httpx.Response | None, bytes]:
            """Ask once more with thinking off, kept as an exchange of its own. None unless
            the retry itself answered something."""
            retried = thinking.without_thinking(body)
            retry_id = store.begin(
                method=request.method,
                path=path,
                upstream=str(url),
                headers=recorded_headers,
                body=retried,
                principal=who,
            )
            try:
                retry = await cuttable(client.send(
                    client.build_request(
                        request.method, url, content=retried,
                        headers=_forwarded_request_headers(request),
                    ),
                    stream=True,
                ))
                answer = await retry.aread()
                await retry.aclose()
            except httpx.HTTPError as exc:
                store.finish(retry_id, status=None, error=f"{type(exc).__name__}: {exc}")
                return None, b""
            except ChatStopped:
                store.finish(retry_id, status=499, error="stopped")
                raise
            store.finish(
                retry_id, status=retry.status_code,
                headers=_returned_response_headers(retry), body=answer,
            )
            if retry.status_code != 200 or thinking.empty_reply(answer):
                return None, b""
            return retry, answer

        async def settle(answer: bytes, content_type: str) -> None:
            """Record the reply in the scroll and keep the scroll within its budget."""
            if key is None:
                return
            reply = assistant_reply(answer, content_type)
            if reply:
                await record(key, "assistant", reply, model=model)
            before = scroll.active_compaction(key)
            scroll.evict_to_budget(key)
            after = scroll.active_compaction(key)
            if after is not None and (before is None or after["id"] != before["id"]):
                await slots.save(key, slot_filename(key, after["id"]))

        # Held from the send to the end of the stream, so a guest never reaches the model
        # while the owner is using it. Every exit but the stream hands the mark back here.
        if request.method == "GET":
            # A listing or /props runs no model: queued, the engine's 2 s probe timed out
            # behind the owner's hold; counted, every cockpit poll restarted that hold.
            def release_owner() -> None:
                return None
        elif background:
            release_owner, _ = await gate.background_start()
        else:
            await gate.clear()  # a transcription holds the card
            release_owner = gate.owner_start()
        handed_off = False
        try:
            if await request.is_disconnected():
                # Left while queued (a caller's timeout): a generation now would run for nobody.
                store.finish(exchange_id, status=499, error="caller left while queued")
                return Response(status_code=499)
            upstream_request = client.build_request(
                request.method, url, content=body, headers=_forwarded_request_headers(request)
            )
            try:
                sending = client.send(upstream_request, stream=True)
                response = await (cuttable(sending) if gathering else sending)
            except httpx.HTTPError as exc:
                store.finish(exchange_id, status=None, error=f"{type(exc).__name__}: {exc}")
                if model == ANY_LOCAL:
                    # Only here once every box was passed over: say that, not the card's port.
                    return _error(502, (
                        "no local model answers: no AI box is reachable (unplugged, locked or "
                        "running nothing) and this computer's own model is not running "
                        f"({config.upstream}: {exc})"), "upstream_error")
                return _error(
                    502, f"upstream {config.upstream} unreachable: {exc}", "upstream_error"
                )

            if messages is not None and response.status_code in CONTEXT_LENGTH_STATUSES:
                first_body = await response.aread()
                await response.aclose()
                if not is_context_length_error(response.status_code, first_body):
                    # A 400/413 for some other reason: pass it through unchanged, just
                    # already read rather than streamed (there is nothing left to stream).
                    headers = _returned_response_headers(response)
                    store.finish(
                        exchange_id, status=response.status_code, headers=headers, body=first_body
                    )
                    return Response(
                        first_body,
                        status_code=response.status_code,
                        headers=_with_budget_header(headers, tracked_tokens, scroll.window_tokens),
                        media_type=response.headers.get("content-type"),
                    )

                # B3: one compacted retry — every tool result forced into an artifact
                # preview and every tool schema down to a name and one line — before the
                # loud failure. Not a policy decision, a last resort.
                retried_body = compact_body(body, juice)
                if gathering:
                    retried_body = thinking.not_streamed(retried_body)
                retry_request = client.build_request(
                    request.method,
                    url,
                    content=retried_body,
                    headers=_forwarded_request_headers(request),
                )
                try:
                    retry_response = await client.send(retry_request, stream=True)
                    retry_answer = await retry_response.aread()
                    await retry_response.aclose()
                except httpx.HTTPError as exc:
                    retry_response, retry_answer = None, f"{type(exc).__name__}: {exc}".encode()

                still_failing = retry_response is None or is_context_length_error(
                    retry_response.status_code, retry_answer
                )
                if not still_failing:
                    headers = _returned_response_headers(retry_response)
                    store.finish(
                        exchange_id,
                        status=retry_response.status_code,
                        headers=headers,
                        body=retry_answer,
                    )
                    if retry_response.status_code == 200:
                        await settle(retry_answer, headers.get("content-type", ""))
                    return Response(
                        retry_answer,
                        status_code=retry_response.status_code,
                        headers=_with_budget_header(headers, tracked_tokens, scroll.window_tokens),
                        media_type=retry_response.headers.get("content-type"),
                    )

                detail = retry_answer.decode("utf-8", "replace")[:500]
                store.finish(
                    exchange_id,
                    status=response.status_code,
                    headers=_returned_response_headers(response),
                    body=first_body,
                    error="context_length_exceeded: compacted retry did not fit either",
                )
                sections = scroll.section_tokens(key)
                return JSONResponse(
                    {
                        "error": {
                            "message": (
                                "context window exceeded, even after squeezing every tool"
                                " result into an artifact and every tool schema to a name"
                                " and one line"
                            ),
                            "type": "context_length_exceeded",
                            "code": "context_length_exceeded",
                            "upstream_detail": detail,
                            "breakdown": scroll.policy.breakdown(sections, scroll.window_tokens),
                        }
                    },
                    status_code=422,
                )

            response_headers = _returned_response_headers(response)
            streamed = "text/event-stream" in response.headers.get("content-type", "")
            retried_note = "thinking left no answer; asked again without thinking"

            gathered = gathering and streamed and response.status_code == 200
            if gathered or (
                (thinking_on or tools_offered) and response.status_code == 200 and not streamed
            ):
                if gathered:
                    try:
                        answer = await cuttable(thinking.gather(
                            thinking.sse_lines(response),
                            lambda delta: reasoning.publish(
                                "reasoning", {"exchange": exchange_id, "delta": delta}
                            ),
                            lambda percent: reasoning.publish(
                                "reasoning", {"exchange": exchange_id, "reading": percent}
                            ),
                        ))
                    except thinking.StreamFailed as exc:
                        store.finish(exchange_id, status=500, body=exc.body, error=str(exc))
                        return Response(exc.body, 500, media_type="application/json")
                    except httpx.HTTPError as exc:
                        store.finish(exchange_id, status=None, error=f"{type(exc).__name__}: {exc}")
                        return _error(
                            502, f"upstream {config.upstream} failed mid-reply: {exc}",
                            "upstream_error",
                        )
                    finally:
                        await response.aclose()
                    response_headers = {**response_headers, "content-type": "application/json"}
                else:
                    answer = await response.aread()
                    await response.aclose()
                original, note = answer, None
                first_headers = response_headers
                if thinking_on and thinking.empty_reply(answer):
                    retry, retry_answer = await answer_without_thinking()
                    if retry is not None:
                        note = retried_note
                        response_headers = _returned_response_headers(retry)
                        answer = retry_answer
                if recovered := toolcalls.recover(answer, tools_offered):
                    answer = recovered
                    made = "a tool call written as text, made a call"
                    note = "; ".join(filter(None, [note, made]))
                store.finish(
                    exchange_id, status=200, headers=first_headers, body=original, error=note,
                )
                await settle(answer, response_headers.get("content-type", ""))
                return Response(
                    answer,
                    status_code=200,
                    headers=_with_budget_header(
                        response_headers, tracked_tokens, scroll.window_tokens
                    ),
                    media_type=response_headers.get("content-type"),
                )

            async def stream() -> AsyncIterator[bytes]:
                # What was sent on, and what the upstream said: the same bytes unless a
                # thinking retry replaced an empty reply, when the store keeps the original.
                chunks: list[bytes] = []
                original: list[bytes] = []
                error: str | None = None
                try:
                    if not (thinking_on and streamed):
                        async for chunk in response.aiter_raw():
                            chunks.append(chunk)
                            original.append(chunk)
                            yield chunk
                    else:
                        watch = thinking.StreamWatch()
                        held: list[bytes] = []
                        async for line in thinking.sse_lines(response):
                            piece = (line + "\n").encode()
                            original.append(piece)
                            watch.feed(line)
                            held.append(piece)
                            if watch.said_something:
                                out, held = b"".join(held), []
                                chunks.append(out)
                                yield out
                        if held and response.status_code == 200:
                            retry, retry_answer = await answer_without_thinking()
                            if retry is not None:
                                error = retried_note
                                held = [thinking.as_stream(
                                    thinking.reply_content(retry_answer), watch.reply_id,
                                    watch.model,
                                )]
                        if held:
                            out = b"".join(held)
                            chunks.append(out)
                            yield out
                except httpx.HTTPError as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    raise
                finally:
                    release_owner()
                    await response.aclose()
                    store.finish(
                        exchange_id,
                        status=response.status_code,
                        headers=response_headers,
                        body=b"".join(original),
                        error=error,
                    )
                    if response.status_code == 200:
                        await settle(b"".join(chunks), response_headers.get("content-type", ""))

            handed_off = True
            return ReleasingStream(
                stream(),
                release=release_owner,
                status_code=response.status_code,
                headers=_with_budget_header(response_headers, tracked_tokens, scroll.window_tokens),
                media_type=response.headers.get("content-type"),
            )
        except ChatStopped:
            store.finish(exchange_id, status=499, error="stopped")
            return _error(499, "stopped by the owner", "stopped")
        finally:
            if not handed_off:
                release_owner()

    async def window_route(request: Request) -> Response:
        """`?model=` -> the tokens the model that name reaches holds, for a caller that sizes
        its own prompt (the coding lane's ctx runner). A box's model as the box last listed it;
        otherwise this card's window as far as known, never asking llama-server, which would
        load its model."""
        if principal(request.headers, config.tokens) is None:
            return _error(401, "local token missing or wrong", "invalid_api_key")
        model = request.query_params.get("model", "")
        if model == ANY_LOCAL:
            # Where a chat would go now, read without starting or restoring anything.
            found = await any_local(box_lane, own_lane, restore=False)
            size = None if found is None else (
                box_lane.window(found[1], found[2]) if found[0] == "box"
                else own_lane.window(found[1], found[2]))  # fmt: skip
            if size is not None:
                return JSONResponse({"model": model, "window": size, "source": found[0]})
            if found is None:
                size, source = window_probe.known()
                return JSONResponse({"model": model, "window": size, "source": source})
        if (size := box_window(model)) is not None:
            return JSONResponse({"model": model, "window": size, "source": "box"})
        lent = await remote_lane.first() if model == ANY_SHARED else model
        if model == ANY_LENT:
            lent = (found := lent_first(await lent_listing())) and found["id"]
        if (target := shared_target(lent)) is not None:
            if remote_lane.window(*target) is None:
                await remote_lane.models()  # nothing listed yet: ask the friend's door once
            if (size := remote_lane.window(*target) or own_lane.window(*target)) is not None:
                return JSONResponse({"model": model, "window": size, "source": "shared"})
        size, source = window_probe.known()
        return JSONResponse({"model": model, "window": size, "source": source})

    async def lent_listing() -> list[dict]:
        """What the owner's own boxes and the friends' lend now, one entry per model."""
        listed = await own_lane.models()
        # An own box shadows a remotes.json entry of the same name: its chats go the own way.
        mine = {m["owned_by"] for m in listed}
        listed += [m for m in (await remote_lane.models() if read_remotes() else [])
                   if m["owned_by"] not in mine]  # fmt: skip
        return listed

    async def models_route(request: Request) -> Response:
        """`?shared=only` is what each configured remote lends, never asking llama-server,
        which on a box that loads its model when needed would load it: the cockpit's menu
        asks this. The plain list is the local server's own answer and never waits on a
        friend: the engine's health probe gives it 2 seconds, and a remote that is offline
        takes `LIST_SECONDS` to give up on, so mixing them kept the engine from starting.
        `?shared=boxes` is the boxes plugged in here alone, which the cockpit polls for its GPU
        dot: a friend's box or another own box is asked only when a menu opens. `?shared=installed`
        is the same boxes with every installed model, speech and image ones too, for the model
        panel that removes them."""
        shared = request.query_params.get("shared")
        if shared not in ("only", "boxes", "installed"):
            answer = await proxy(request)
            # This box's llama-server off (a box that loads no model of its own) with a box
            # plugged in, or another box lending one: `any-local` or a `shared/` model still
            # answers, so the engine's probe must not fail and hold every message as offline.
            if (answer.status_code >= 500 and principal(request.headers, config.tokens) is not None
                    and (read_boxes() or read_remotes() or await own_lane.nodes())):
                return JSONResponse({"object": "list", "data": [
                    {"id": ANY_LOCAL, "object": "model", "owned_by": "pronis-context"}]})
            if answer.status_code == 200 and isinstance(answer, StreamingResponse) \
                    and principal(request.headers, config.tokens) is not None:  # fmt: skip
                return await _with_any_local(answer)
            return answer
        if principal(request.headers, config.tokens) is None:
            return _error(401, "local token missing or wrong", "invalid_api_key")
        if shared in ("boxes", "installed"):
            boxed = await box_lane.models(every=shared == "installed") if read_boxes() else []
            return JSONResponse({"object": "list", "data": boxed})
        listed = await lent_listing()
        if (found := lent_first(listed)) is not None:
            shown = found.get("pronis_shared").get("label") or shared_target(found["id"])[1]
            listed.append({"id": ANY_LENT, "object": "model", "owned_by": found["owned_by"],
                           "pronis_shared": {"remote": found["owned_by"], "available": True,
                                          "any": True, "label": shown}})  # fmt: skip
        listed += await box_lane.models() if read_boxes() else []
        plugged = read_boxes()
        # `listed` already says what the other nodes lend: no call of its own for this.
        elsewhere = any(
            (m.get("pronis_shared") or {}).get("available")
            and m["id"].startswith(f"{SHARED}{m['owned_by']}/box/{config.video_box}/")
            for m in listed if isinstance(m.get("id"), str))  # fmt: skip
        media = await box_lane.media(
            (config.image_box, config.image_model, config.image_box in plugged),
            (config.video_box, config.video_model, config.video_box in plugged or elsewhere),
            video_elsewhere=elsewhere, cache_s=config.video_media_cache_s,
            edit_model=config.image_edit_model,
            music_model=config.video_music_model)  # fmt: skip
        # Another of his nodes draws from pictures when this one's own box does not.
        if own_lane.references(listed) and not media["image"].get("references"):
            media = {**media, "image": {**media["image"], "references": True}}
        return JSONResponse({"object": "list", "data": listed, "media": media})

    async def box_load(request: Request) -> Response:
        """Make one installed model the chat model running on a box. Only the cockpit's
        backend picks what the owner's hardware runs."""
        who = principal(request.headers, config.tokens)
        if who is None:
            return _error(401, "local token missing or wrong", "invalid_api_key")
        if who != SURFACE:
            return _error(
                403, f"principal {who!r} may not load a model on a box: that is the {SURFACE}'s",
                "principal_forbidden",
            )
        try:
            model = (await request.json()).get("model")
        except (ValueError, AttributeError):
            model = None
        if not isinstance(model, str) or not model or len(model) > 200:
            return _error(400, "expected a JSON body naming the model to load", "invalid_request")
        return await box_lane.load(request.path_params["name"], model)

    async def box_model_remove(request: Request) -> Response:
        """Remove an installed model from a box's storage. Only the cockpit's backend, on the
        owner's second press, decides what leaves the owner's hardware."""
        who = principal(request.headers, config.tokens)
        if who is None:
            return _error(401, "local token missing or wrong", "invalid_api_key")
        if who != SURFACE:
            return _error(
                403, f"principal {who!r} may not remove a model from a box: that is the "
                f"{SURFACE}'s", "principal_forbidden",
            )
        model = request.path_params["model_id"]
        if not model or len(model) > 200:
            return _error(400, "expected a model id of at most 200 characters", "invalid_request")
        return await box_lane.remove(request.path_params["name"], model)

    async def speech(request: Request) -> Response:
        """The owner's box speaks or transcribes for a local service (`speech_box`)."""
        who = principal(request.headers, config.tokens)
        if who is None:
            return _error(401, "local token missing or wrong", "invalid_api_key")
        person = not is_background(request.headers, who)
        if request.url.path.endswith("/speech"):
            return await box_lane.speak(request, name=config.speech_box, model=config.speech_model,
                                        voice=config.speech_voice, person=person)  # fmt: skip
        return await box_lane.transcribe(request, name=config.speech_box,
                                         model=config.transcribe_model, person=person,
                                         gpu=config.transcribe_box == "gpu")  # fmt: skip

    async def image(request: Request) -> Response:
        """A picture for a local service (the owner's engine): the box plugged in here
        (`image_box`), else one another of his nodes holds, as `any-local` finds a chat model."""
        who = principal(request.headers, config.tokens)
        if who is None:
            return _error(401, "local token missing or wrong", "invalid_api_key")
        if config.image_box in read_boxes():
            person = not is_background(request.headers, who)
            answer = await box_lane.image(
                request, name=config.image_box, model=config.image_model,
                edit_model=config.image_edit_model, person=person,
                image_max_bytes=config.video_image_max_bytes,
                image_max_side=config.video_image_max_side,
            )  # fmt: skip
            if answer.status_code not in FALL_THROUGH:
                return answer
            elsewhere = await own_lane.image(request, config.image_box,
                                             config.video_image_max_bytes)
            # No other node holds it either: a box that answered here said why it drew nothing.
            if _error_code(elsewhere) == "no_image_box" \
                    and _error_code(answer) not in ("box_unknown", "box_unreachable"):  # fmt: skip
                return answer
            return elsewhere
        return await own_lane.image(request, config.image_box, config.video_image_max_bytes)

    async def video(request: Request) -> Response:
        """A video for a local service (the owner's engine): the box plugged in here
        (`video_box`), else one another of his nodes holds, as `image` finds a picture's."""
        who = principal(request.headers, config.tokens)
        if who is None:
            return _error(401, "local token missing or wrong", "invalid_api_key")
        video_wait_s = config.video_timeout_s + config.video_music_timeout_s
        if config.video_box in read_boxes():
            person = not is_background(request.headers, who)
            answer = await box_lane.video(
                request, name=config.video_box, model=config.video_model,
                timeout_s=config.video_timeout_s, poll_s=config.video_poll_s, person=person,
                poll_tries=config.video_poll_tries,
                image_model=config.image_model,
                edit_model=config.image_edit_model,
                music_model=config.video_music_model,
                music_timeout_s=config.video_music_timeout_s,
                image_max_bytes=config.video_image_max_bytes,
                image_max_side=config.video_image_max_side,
            )  # fmt: skip
            # Only a box that is not here (gone from boxes.json, or out of reach: it may hang
            # off another of his nodes) is passed on; any other error (a failed job, a locked
            # box, no model) is the box's answer, not a reason to make the clip again elsewhere.
            # `box_unreachable` means the box was not reached before the job was submitted; a job
            # lost after it is `video_lost` and is not made again.
            if _error_code(answer) not in ("box_unknown", "box_unreachable"):
                return answer
            elsewhere = await own_lane.video(request, config.video_box, video_wait_s,
                                             config.video_image_max_bytes)
            # No other node holds it either: the box here said why, and that is the answer.
            return answer if _error_code(elsewhere) == "no_video_box" else elsewhere
        return await own_lane.video(request, config.video_box, video_wait_s,
                                    config.video_image_max_bytes)

    async def remote_load(request: Request) -> Response:
        """Make a model on one of the owner's other boxes the one running there. The cockpit's
        backend alone, as for a box plugged in here."""
        who = principal(request.headers, config.tokens)
        if who is None:
            return _error(401, "local token missing or wrong", "invalid_api_key")
        if who != SURFACE:
            return _error(
                403, f"principal {who!r} may not load a model on a box: that is the {SURFACE}'s",
                "principal_forbidden",
            )
        try:
            model = (await request.json()).get("model")
        except (ValueError, AttributeError):
            model = None
        if not isinstance(model, str) or not model or len(model) > 200:
            return _error(400, "expected a JSON body naming the model to load", "invalid_request")
        return await own_lane.load(request.path_params["name"], model)

    async def route(request: Request) -> Response:
        """`{"kind", "weight", "local_only"?, "last"?}` -> the model "best" sends this turn to,
        with the reason line (pronis D.200). With no kind, `{"text", "image"?}` is sorted by the
        rules (`sorter.sort`). `last` is the talk's previous answer (`model`, `kind`, `weight`),
        which the turn keeps when it can (route.choose). Read only: nothing is loaded, restored
        or woken."""
        if principal(request.headers, config.tokens) is None:
            return _error(401, "local token missing or wrong", "invalid_api_key")
        try:
            asked = await request.json()
        except ValueError:
            asked = None
        if not isinstance(asked, dict):
            return _error(400, "expected a JSON object with kind and weight", "invalid_request")
        local_only = asked.get("local_only")
        if config.privacy.local_only:
            local_only = "privacy mode"
        elif not (isinstance(local_only, str) and local_only.strip()):
            local_only = None
        candidates = []
        for row in await box_lane.models():
            info = row.get("pronis_box") or {}
            if info.get("available") and info.get("chat", True):
                candidates.append(Candidate(row["id"], bool(info.get("loaded")), info["box"]))
        for row in await own_lane.models():
            info = row.get("pronis_shared") or {}
            # A box another of the owner's computers holds; its card names no model to judge.
            if info.get("available") and "/box/" in row["id"]:
                candidates.append(Candidate(row["id"], bool(info.get("loaded")), info["remote"]))
        stem = await card_name(client, config)
        candidates.append(Candidate(CARD_ALIASES[0], bool(stem), "this computer",
                                    size=params_b(stem or "nemotron-3-nano-4b"), stem=stem or None))
        prefer, policy = ranking()
        sorted_by = "caller"
        if asked.get("kind") is None and isinstance(asked.get("text"), str):
            found = sort(asked["text"], image=asked.get("image") is True)
            asked = {**asked, "kind": found[0], "weight": found[1]}
            sorted_by = "rules"
        kind, weight = sorted_as(asked.get("kind"), asked.get("weight"))
        cell = f"{kind}/{weight}"
        last = asked.get("last")
        last = (last.get("model"), last.get("kind"), last.get("weight")) \
            if isinstance(last, dict) else None
        lane = cloud_config.passthrough if cloud is not None else ()
        picked = choose(kind, weight, candidates, prefer=prefer.get(cell),
                        policy=policy, local_only=local_only, last=last,
                        cloud_model=lane[0] if lane else None, cloud_slugs=lane)
        return JSONResponse({"model": picked.model, "kind": picked.kind, "weight": picked.weight,
                             "reason": picked.reason, "cloud": picked.cloud,
                             "sorted_by": sorted_by})

    memory_slots = anyio.CapacityLimiter(MEMORY_CALLS)

    async def memory(request: Request) -> Response:
        """The memory server of every coding session on this box (`memory/bridge.py`). A refusal
        under 500 means nothing was done: the session then serves the message itself."""
        who = principal(request.headers, config.tokens)
        if who is None:
            return _error(401, "local token missing or wrong", "invalid_api_key")
        if who != CLAUDE_CODE:
            return _error(403, f"principal {who!r} may not use the memory server: that is the "
                          "coding sessions'", "principal_forbidden")
        try:
            theirs = json.loads(request.headers.get(bridge.SETTINGS_HEADER, ""))
            settings, tools = theirs["settings"], theirs["tools"]
        except (ValueError, KeyError, TypeError):
            return _error(400, f"expected the session's settings in {bridge.SETTINGS_HEADER}",
                          "invalid_request")
        if settings != bridge.settings():
            return _error(409, "this session's memory settings are not this server's",
                          "other_memoryfield")
        raw = await read_body(request, MAX_MEMORY_BYTES)
        if isinstance(raw, Response):
            return raw
        try:
            message = json.loads(raw)
        except ValueError:
            return JSONResponse({"jsonrpc": "2.0", "id": None,
                                 "error": {"code": -32700, "message": "parse error"}})
        try:
            reply = await anyio.to_thread.run_sync(
                mcp_server.answer, message, tools, limiter=memory_slots)
        except mcp_server.NotOpened as exc:
            return _error(424, f"the memoryfield did not open: {exc}", "memory_unavailable")
        if reply is None:
            return Response(status_code=202)
        # ASCII, as the session's own server writes it: its stdout may not be UTF-8.
        return Response(json.dumps(reply), media_type="application/json")

    async def drop_text(request: Request) -> Response:
        """Empty the log's text past `days`, for the Background panel's trim-model-log job: one row
        at a time, as the write runs on the loop every request streams through (a thread would share
        its connection's transactions), for at most `DROP_TEXT_S`; `more` says rows are left."""
        who = principal(request.headers, config.tokens)
        if who is None:
            return _error(401, "local token missing or wrong", "invalid_api_key")
        if who != SCHEDULER:
            return _error(403, f"principal {who!r} may not empty the chat log: that is the "
                          f"{SCHEDULER}'s", "principal_forbidden")
        try:
            days = (await request.json())["days"]
        except (ValueError, KeyError, TypeError):
            days = None
        if isinstance(days, bool) or not isinstance(days, int | float) or not 1 <= days <= 36500:
            return _error(400, "expected {\"days\": a number from 1 to 36500}", "invalid_request")
        before = (datetime.now(UTC) - timedelta(days=days)).isoformat()
        emptied, deadline = 0, time.monotonic() + DROP_TEXT_S
        while time.monotonic() < deadline:
            try:
                dropped = store.drop_text(before=before, limit=1)
            except sqlite3.Error as exc:  # another process holds the file, say
                return _error(503, f"chat log not emptied: {exc}", "store_busy")
            if not dropped:
                # Emptied text leaves free pages inside the file; give them back to the disk.
                try:
                    left = store.reclaim()
                    while left and time.monotonic() < deadline:
                        await asyncio.sleep(0.02)
                        left = store.reclaim()
                except sqlite3.Error as exc:
                    return _error(503, f"chat log emptied but not shrunk: {exc}", "store_busy")
                return JSONResponse({"emptied": emptied, "more": bool(left)})
            emptied += dropped
            await asyncio.sleep(0.02)
        return JSONResponse({"emptied": emptied, "more": True})

    @asynccontextmanager
    async def lifespan(_: Starlette) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await box_lane.close()
            await client.aclose()
            store.close()
            scroll.close()
            juice.close()
            ledger.close()
            guest_usage.close()

    devices = Devices(config.web_devices_file, config.web_devices_per_login,
                      config.web_device_idle_days, max_days=config.web_device_max_days)  # fmt: skip
    app = Starlette(
        routes=[
            Route("/healthz", health),
            Route(bridge.PATH, memory, methods=["POST"]),
            Route("/v1/context/spans/{span_id:int}", recall),
            Route("/v1/context/compactions/{compaction_id:int}", compaction),
            Route("/v1/context/compactions/{compaction_id:int}/restore", restore, methods=["POST"]),
            Route("/v1/context/search", search),
            Route("/v1/context/drop-text", drop_text, methods=["POST"]),
            Route("/v1/context/sessions/{session}", session_view),
            Route("/v1/context/juice/{digest}", juice_retrieve),
            Route("/v1/cloud/ledger", cloud_ledger),
            Route("/v1/route", route, methods=["POST"]),
            Route("/v1/cloud/egress", egress_stream),
            Route("/v1/chat/reasoning", reasoning_stream),
            Route("/v1/chat/stop", chat_stop, methods=["POST"]),
            Route("/v1/tokens/spent", tokens_spent),
            Route("/v1/guests/usage", guests_usage),
            Route("/v1/guests/busy", guests_busy, methods=["POST"]),
            Route("/v1/guests/hold", guests_hold, methods=["POST"]),
            Route("/v1/guests/queue", guests_queue),
            Route("/v1/guests/devices", guests_devices, methods=["GET"]),
            Route("/v1/guests/devices/revoke", guests_devices_revoke, methods=["POST"]),
            Route("/v1/guests/reviews", guests_reviews),
            Route("/v1/models", models_route, methods=["GET"]),
            Route("/v1/window", window_route, methods=["GET"]),
            Route("/v1/boxes/{name}/load", box_load, methods=["POST"]),
            Route("/v1/boxes/{name}/models/{model_id:path}", box_model_remove,
                  methods=["DELETE"]),
            Route("/v1/audio/speech", speech, methods=["POST"]),
            Route("/v1/audio/transcriptions", speech, methods=["POST"]),
            Route("/v1/images/generations", image, methods=["POST"]),
            Route("/v1/videos/generations", video, methods=["POST"]),
            Route("/v1/remotes/{name}/load", remote_load, methods=["POST"]),
            Route("/v1/{rest:path}", proxy, methods=["GET", "POST", "DELETE"]),
        ],
        lifespan=lifespan,
    )
    app.state.config = config
    app.state.devices = devices
    app.state.store = store
    app.state.scroll = scroll
    app.state.juice = juice
    app.state.slots = slots
    app.state.ledger = ledger
    app.state.guest_usage = guest_usage
    app.state.events = events
    app.state.reasoning = reasoning
    app.state.gate = gate
    app.state.memory_slots = memory_slots
    app.state.client = client
    app.state.boxes = box_lane
    app.state.tailnet = tailnet
    app.state.own = own_lane
    return app


def app_from_env() -> Starlette:
    return create_app(Config.from_env())


__all__ = ["create_app", "app_from_env"]
