"""The cloud escalation lane: OpenRouter as one more configured upstream of this proxy.

Transport only (Spec 5 Stage 4, "one escalation contract"): R4 decides `escalate`, this
port carries it. The model is *not* chosen by the router on the other side — it comes from
the small pinned table below, so the destination is known before anything leaves the box and
B8's egress descriptor can name it. `openrouter/auto` exists as one row and is refused unless
explicitly opted in (decision 2026-09-01). LiteLLM Router is deliberately not here: it earns
its place only when multi-provider cooldown is a real problem, and one provider is not that.

The API key is read at proxy start from systemd-creds or the environment and lives only in
this process's memory — never a flag, never a file in any repo, never forwarded to a caller.

Privacy mode (`PRONIS_CONTEXT_LOCAL_ONLY=1`) is enforced in `CloudUpstream.__init__`: with it on
and this service unexempted, the object cannot be built, so a private box fails at boot with
the upstream and the config line named, rather than at the first escalation.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, replace
from pathlib import Path

import httpx

from context import pronis
from context.egress import Privacy, service_of
from context.name import NAME

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
AUTO_MODEL = "openrouter/auto"
# systemd `LoadCredential=openrouter:…` lands the key here, mode 0400, outside every repo.
DEFAULT_CREDENTIAL = "openrouter"
# Preflight budget arithmetic needs an answer length before there is one.
RESERVED_COMPLETION_TOKENS = 1024
DEFAULT_PER_DAY_USD = 5.0
DEFAULT_PER_TASK_USD = 1.0
# The real ceiling for now; day/task are throttles under it.
DEFAULT_PER_MONTH_USD = 50.0
#: Seconds a cloud read may sit silent before the call fails (a stream's gap between chunks,
#: not its whole length); `PRONIS_CLOUD_TIMEOUT_S` overrides. The shared client has none.
DEFAULT_TIMEOUT_S = 120.0
#: Where the owner's own caps are published, as `{"per_task_usd": …,
#: "per_day_usd": …, "per_month_usd": …}`. He sets them on the trust dial (one
#: preset per level, each number editable), surface writes this file, and
#: this proxy reads it per escalation — the env values above are what a box
#: runs on until something writes it. Read per call rather than at startup:
#: caps that need a service restart to take effect are caps nobody can move
#: while the box is running, which is the state this file was added to end
#: (2026-09-17).
CAPS_FILE = Path(
    pronis.env("PRONIS_CLOUD_CAPS_FILE") or Path.home() / ".config/pronis/cloud-caps.json"
)
CAP_FIELDS = ("per_task_usd", "per_day_usd", "per_month_usd")


@dataclass(frozen=True)
class CloudRoute:
    """One purpose, one pinned model. Prices are USD per million tokens, used only to
    estimate a call before it happens; the ledger prefers the cost the upstream reports."""

    purpose: str
    model: str
    usd_per_mtok_in: float
    usd_per_mtok_out: float
    #: The answer's cap, reserved against the caps before the call: a purpose whose
    #: answer is a whole document (meeting notes) needs more than a wrap does.
    max_tokens: int = RESERVED_COMPLETION_TOKENS
    #: OpenRouter's `reasoning.effort` for a thinking model; None leaves the model's default.
    reasoning_effort: str | None = None

    def cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (
            prompt_tokens * self.usd_per_mtok_in + completion_tokens * self.usd_per_mtok_out
        ) / 1_000_000


# The table. Fed by the Router's skill→model binding where one exists; until then these are
# the pinned defaults, each overridable by `PRONIS_CLOUD_MODEL_<PURPOSE>` (dashes as underscores).
# Interim picks favoring cost over the prior top-tier pins (the owner 2026-09-05): these
# OpenRouter slugs and prices are unverified against the live API (no network reaches
# OpenRouter from this sandboxed process) and are corrected at the first real call — via the
# env override above — which is the owner's to make.
DEFAULT_ROUTES = (
    # A reasoning model for the steps that judge (the research critic, a hard question).
    # The 0813 snapshot is DeepSeek's GA release of V4 Pro (OpenRouter, 2026-11-23). Priced at
    # its dearest ZDR endpoint that day (Parasail in, Wafer out), so a reservation never
    # undercounts; the ledger records what the provider charged. Its thinking counts
    # against max_tokens: at 1024 the critic spent 1095 reasoning and answered null, and at
    # its default high effort the model estimate's verdict spent all 8000 (2026-11-23).
    CloudRoute("reason", "deepseek/deepseek-v4-pro-0813", 1.98, 14.0, max_tokens=8000,
               reasoning_effort="low"),
    CloudRoute("code", "qwen/qwen3-coder", 0.22, 1.80),
    # A 1M-token window for less than glm-4.6 charged for 205k (D.83).
    CloudRoute("long-context", "z-ai/glm-5.3-flash", 0.22, 0.75),
    # V4.1 Flash, the model the coding tiers already drive, so the header can pick it too.
    # Priced at its dearest ZDR endpoint on 2026-11-23 (Venice); most charge a tenth of that.
    # It thinks at high effort by default, which 1024 tokens cannot hold; the model estimate
    # judges with it (2026-11-23), so it gets the reason route's room and effort.
    CloudRoute("cheap", "deepseek/deepseek-v4.1-flash", 1.5, 6.0, max_tokens=8000,
               reasoning_effort="low"),
    # The largest model one machine can serve itself, so the header can pick it too.
    CloudRoute("selfhost", "qwen/qwen3.8-27b", 0.99, 4.70),
    # Compressing an anneal wrap (the root's `background/dream_wrap.py`). The owner's OpenRouter
    # account requires zero data retention, which no provider offers for the free variant
    # (refused 2026-09-15). Priced at its dearest ZDR endpoint that day so a reservation
    # never undercounts; the ledger records what the provider actually charged.
    CloudRoute("wrap", "google/gemma-4-31b-it", 0.75, 1.15),
    # Drafting meeting notes from a transcript (whisperX `scripts/meeting_inbox.py`):
    # the local 4B model paired real quotes with invented claims (2026-10-22). Same ZDR
    # pin and price as `wrap`; 6000 tokens because a merge writes the whole note.
    CloudRoute("meeting", "google/gemma-4-31b-it", 0.75, 1.15, max_tokens=6000),
    # `auto` picks its model after the request has left, so nothing here can name the
    # destination in advance: it is priced at the table's ceiling and the upstream's own
    # reported cost overrides that in the ledger.
    CloudRoute("auto", AUTO_MODEL, 15.0, 75.0),
)


#: The models an agent may drive through the pass-through lane: its own body, with its
#: tools and its stream, forwarded to one of these and to nothing else. Measured on
#: `machine/evals/orchestra.py`'s ledger fixture (the composition D.39), and overridable with
#: `PRONIS_CLOUD_PASSTHROUGH=slug,slug`. An empty list closes the lane.
PASSTHROUGH_MODELS = (
    "deepseek/deepseek-v4.1-flash",
    "qwen/qwen3.8-27b",
    "z-ai/glm-5.3-flash",
    "deepseek/deepseek-v4-pro-0813",
)
PASSTHROUGH_ENV = "PRONIS_CLOUD_PASSTHROUGH"
PASSTHROUGH_PURPOSE = "code"
#: What one pass-through call reserves against the caps before it leaves. These slugs'
#: per-token prices are unverified here and an agent's answer length is unknown in
#: advance, so the preflight reserves a flat sum and the ledger records the cost the
#: provider reports. D.39's whole ten-model sweep cost $1.37 and its dearest single run
#: $0.47 across some forty calls, so this is roughly three times a dear call.
PASSTHROUGH_RESERVE_USD = 0.05


#: The purposes a principal other than the gateway may escalate for. The gateway may use
#: every purpose; anyone else only those named here, under the same caps, so a leaked
#: token can spend on nothing wider than its own job (the composition DECISIONS D.13).
#: `research` judges sources and drafts skills with the reasoning model (D.83).
PRINCIPAL_PURPOSES: dict[str, tuple[str, ...]] = {
    "scheduler": ("wrap", "meeting"),
    "research": ("reason", "cheap"),
    # The omp agents' own token: the pass-through their cloud tiers call through.
    "omp": (PASSTHROUGH_PURPOSE,),
    # The benches' token: the routing battery measures cloud models as arms (pronis D.200).
    "evals": (PASSTHROUGH_PURPOSE,),
    # A red-team scan's own token: it drives a cloud model as its arm, metered, at the
    # owner-priority gate.py already grants `redteam`, so a scan need not borrow `evals`.
    "redteam": (PASSTHROUGH_PURPOSE,),
}
#: Principals that reach the pass-through lane only: `escalate` refuses them for any purpose,
#: `code` included, which that lane's own purpose would otherwise let through.
PASSTHROUGH_ONLY = frozenset({"evals", "redteam"})


def read_api_key(env: dict[str, str] | None = None) -> str:
    """systemd-creds first, then the environment. Absent is not an error here — the lane is
    simply unconfigured, and an escalation then fails loudly at request time."""
    env = os.environ if env is None else env
    directory = env.get("CREDENTIALS_DIRECTORY")
    if directory:
        path = Path(directory) / pronis.env_in(env, "PRONIS_CLOUD_CREDENTIAL", DEFAULT_CREDENTIAL)
        try:
            return path.read_text(encoding="utf-8").strip()
        except OSError:
            pass
    return (env.get("OPENROUTER_API_KEY") or "").strip()


@dataclass(frozen=True)
class CloudConfig:
    # `repr=False` keeps the key out of every dataclass repr — logs, tracebacks, `print(config)`.
    api_key: str = field(repr=False, default="")
    base_url: str = DEFAULT_BASE_URL
    routes: tuple[CloudRoute, ...] = DEFAULT_ROUTES
    allow_auto: bool = False
    passthrough: tuple[str, ...] = PASSTHROUGH_MODELS
    per_day_usd: float = DEFAULT_PER_DAY_USD
    per_task_usd: float = DEFAULT_PER_TASK_USD
    per_month_usd: float = DEFAULT_PER_MONTH_USD
    timeout_s: float = DEFAULT_TIMEOUT_S
    privacy: Privacy = Privacy()

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    @property
    def service(self) -> str:
        """The host escalations leave to — what the descriptor names and privacy mode
        refuses or exempts."""
        return service_of(self.base_url)

    def passes_through(self, model: str | None) -> bool:
        """Whether this model goes out on the metered pass-through lane. Named in full, so
        a body naming anything else is forwarded to the local upstream as always and never
        silently to the cloud."""
        return bool(model) and model in self.passthrough

    def route_for(self, purpose: str) -> CloudRoute | None:
        """The pinned model for a purpose, or None — an unknown purpose never falls back to
        a default model, because a call whose destination we cannot name must not leave."""
        if purpose == "auto" and not self.allow_auto:
            return None
        for route in self.routes:
            if route.purpose == purpose:
                return route
        return None

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> CloudConfig:
        env = os.environ if env is None else env
        routes = tuple(
            replace(route, model=model)
            if (model := pronis.env_in(
                env, f"PRONIS_CLOUD_MODEL_{route.purpose.upper().replace('-', '_')}"
            )) is not None
            else route
            for route in DEFAULT_ROUTES
        )
        return cls(
            api_key=read_api_key(env),
            base_url=pronis.env_in(env, "PRONIS_CLOUD_BASE_URL", DEFAULT_BASE_URL).rstrip("/"),
            routes=routes,
            allow_auto=pronis.env_in(env, "PRONIS_CLOUD_ALLOW_AUTO", "") == "1",
            passthrough=(
                tuple(m.strip() for m in passthrough.split(",") if m.strip())
                if (passthrough := pronis.env_in(env, PASSTHROUGH_ENV)) is not None
                else PASSTHROUGH_MODELS
            ),
            per_day_usd=float(pronis.env_in(env, "PRONIS_CLOUD_DAY_USD", DEFAULT_PER_DAY_USD)),
            per_task_usd=float(pronis.env_in(env, "PRONIS_CLOUD_TASK_USD", DEFAULT_PER_TASK_USD)),
            per_month_usd=float(
                pronis.env_in(env, "PRONIS_CLOUD_MONTH_USD", DEFAULT_PER_MONTH_USD)
            ),
            timeout_s=float(pronis.env_in(env, "PRONIS_CLOUD_TIMEOUT_S", DEFAULT_TIMEOUT_S)),
            privacy=Privacy.from_env(env),
        )


def published_caps(path: Path | None = None) -> dict[str, float]:
    """The owner's caps from `CAPS_FILE`, as far as they are usable.

    Everything that can go wrong — no file, unreadable, not JSON, an unknown
    field, a value that is not a positive number — leaves that field out, and
    the caller keeps its configured value for it. A cap file must never be
    able to *raise* a cap by being malformed, and must never take the proxy
    down: a missing one is the normal state of a box nobody has tuned.
    """
    try:
        raw = json.loads((path or CAPS_FILE).read_text())
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    caps: dict[str, float] = {}
    for name in CAP_FIELDS:
        value = raw.get(name)
        if isinstance(value, bool) or not isinstance(value, int | float):
            continue
        value = float(value)
        if value > 0 and value != float("inf"):
            caps[name] = value
    return caps


class CloudUpstream:
    """One POST to the cloud, non-streaming on purpose: the ledger entry is part of the
    contract and `usage` only arrives with the completed answer."""

    def __init__(self, client: httpx.AsyncClient, config: CloudConfig) -> None:
        config.privacy.refuse(
            config.service,
            "the cloud key in CREDENTIALS_DIRECTORY/openrouter or OPENROUTER_API_KEY",
        )
        self._client = client
        self._config = config

    def _timeout(self) -> httpx.Timeout:
        return httpx.Timeout(self._config.timeout_s, connect=10.0)

    def headers(self) -> dict[str, str]:
        return {
            "authorization": f"Bearer {self._config.api_key}",
            "content-type": "application/json",
            # OpenRouter attributes calls to the app that made them; ours is local-only.
            "x-title": NAME,
        }

    async def complete(self, route: CloudRoute, messages: list[dict]) -> httpx.Response:
        return await self._client.post(
            f"{self._config.base_url}/chat/completions",
            headers=self.headers(),
            timeout=self._timeout(),
            json={
                "model": route.model,
                "messages": messages,
                "stream": False,
                # What the preflight reserved against the caps, and no more.
                "max_tokens": route.max_tokens,
                # Ask for the price the provider actually charged, so the ledger records a
                # measurement rather than our own arithmetic.
                "usage": {"include": True},
            }
            | ({"reasoning": {"effort": route.reasoning_effort}} if route.reasoning_effort else {}),
        )


    def passthrough_request(self, payload: dict) -> httpx.Request:
        """The caller's own body on its way out: same messages, same tools, same stream
        flag. Only the usage fields are added, so the ledger records what the provider
        charged rather than this table's arithmetic."""
        body = dict(payload)
        body["usage"] = {"include": True}
        if body.get("stream"):
            options = dict(body.get("stream_options") or {})
            options["include_usage"] = True
            body["stream_options"] = options
        return self._client.build_request(
            "POST",
            f"{self._config.base_url}/chat/completions",
            headers=self.headers(),
            timeout=self._timeout(),
            json=body,
        )


def usage_of_answer(raw: bytes, content_type: str) -> dict:
    """The usage and the answering model, out of a whole answer that may be either JSON or
    a finished SSE stream.

    A streamed answer carries its usage on a late chunk and its model on most of them, so
    the last of each wins; a chunk that is not JSON (`[DONE]`, a keep-alive) is skipped
    rather than failing the read, because this runs after the answer has already been
    delivered to the caller and must never be what breaks it."""
    payloads: list[dict] = []
    if "text/event-stream" in content_type:
        for line in raw.splitlines():
            if not line.startswith(b"data:"):
                continue
            chunk = line[len(b"data:") :].strip()
            if chunk in (b"", b"[DONE]"):
                continue
            try:
                parsed = json.loads(chunk)
            except ValueError:
                continue
            if isinstance(parsed, dict):
                payloads.append(parsed)
    else:
        try:
            parsed = json.loads(raw)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            payloads.append(parsed)
    merged: dict = {}
    for parsed in payloads:
        if isinstance(parsed.get("usage"), dict):
            merged["usage"] = parsed["usage"]
        if isinstance(parsed.get("model"), str):
            merged["model"] = parsed["model"]
    return merged


def usage_of(payload: dict) -> tuple[int, int, float | None]:
    """Prompt tokens, completion tokens, and the cost the upstream reported (None if it
    reported none)."""
    usage = payload.get("usage") if isinstance(payload, dict) else None
    if not isinstance(usage, dict):
        return 0, 0, None
    cost = usage.get("cost")
    return (
        int(usage.get("prompt_tokens") or 0),
        int(usage.get("completion_tokens") or 0),
        float(cost) if isinstance(cost, int | float) else None,
    )


__all__ = [
    "AUTO_MODEL",
    "RESERVED_COMPLETION_TOKENS",
    "CloudConfig",
    "CloudRoute",
    "CloudUpstream",
    "read_api_key",
    "usage_of",
]
