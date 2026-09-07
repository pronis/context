"""The egress fence, in the two halves Spec 4 rule 2 puts it in.

**Provenance is enforced at retrieval.** A cloud-bound prompt is assembled from a scroll
query that excludes `texting:*` and private-vault provenance, because retrieval is the last
place that still knows where a chunk came from: by exit time it is a substring of a prompt
and nothing can tell it from the owner's own words. `ScrollStore.retrieve` therefore has no
default for `exclude_provenance` — an unfiltered cloud-bound retrieval is a TypeError, not a
review finding.

**Secrets and PII are caught at the exit.** The regex pass below is the backstop, the job a
string-and-destination check can actually do. It is not the provenance rule and cannot stand
in for it: a private message with no key in it matches nothing here.

**Nothing leaves unannounced.** Every request bound for a non-local upstream is described
before it is sent — `EgressDescriptor`, ledgered and published on this box's own event
stream — so the cockpit can show what is leaving while it is still leaving, not afterwards.

**Privacy mode refuses to construct.** `Privacy.local_only` is not a check at call time: it
raises in the constructor of any non-local upstream, so a box in privacy mode fails at boot
rather than reaching a first request it would have to refuse.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from urllib.parse import urlsplit

from hai_context.policy import IDENTITY, RETRIEVED, TASK

LOCAL = "local"
# Prefixes, matched against a turn's provenance tag. `texting:whatsapp`, `texting:discord`,
# … are all one rule. `vault:` excludes the whole vault, not just `vault:private`: retrieval
# is the last place that still knows which folder a chunk came from, a missed folder sends
# the owner's own notes to a cloud provider, and the only cost of excluding one that turns
# out to be shareable is that the cloud sees less context — an asymmetric bet that always
# favors the wider prefix. `hai_texting.cloud_fence` made the same call for its own tags.
CLOUD_EXCLUDED_PROVENANCE = ("texting:", "vault:")

# Ordered: the longest, most specific shapes first, so a key is redacted as a key rather
# than half-eaten by a looser pattern.
PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "private-key",
        re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S),
    ),
    ("openrouter-key", re.compile(r"\bsk-or-v1-[A-Za-z0-9_-]{16,}")),
    ("anthropic-key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{16,}")),
    ("openai-key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}")),
    ("github-token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{16,}|github_pat_[A-Za-z0-9_]{20,})")),
    ("aws-key-id", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("slack-token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}")),
    ("bearer-token", re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/-]{20,}=*")),
    ("card-number", re.compile(r"\b\d(?:[ -]?\d){12,18}\b")),
    ("iban", re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){2,7}\b")),
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("phone", re.compile(r"(?<![\w.])\+\d[\d ().-]{7,17}\d(?![\w.])")),
)


# The upstreams that never leave the box. A LAN address is somebody else's machine and
# counts as egress here, same as the public internet.
LOCAL_HOSTS = frozenset({"127.0.0.1", "::1", "localhost", "0.0.0.0"})

LOCAL_ONLY_ENV = "HAI_CONTEXT_LOCAL_ONLY"
EXEMPT_ENV = "HAI_CONTEXT_LOCAL_ONLY_EXEMPT"

# Ordered, low to high; `raised` never runs off the end.
RISK_LEVELS = ("low", "medium", "high", "critical")
PINNED = "pinned"
AUTO = "auto"


def service_of(url: str) -> str:
    """The host a URL sends to — the name the descriptor and the refusal both use."""
    return urlsplit(url).hostname or url


def is_local(url: str) -> bool:
    return service_of(url) in LOCAL_HOSTS


def raised(risk: str, steps: int = 1) -> str:
    return RISK_LEVELS[min(RISK_LEVELS.index(risk) + steps, len(RISK_LEVELS) - 1)]


class LocalOnlyError(RuntimeError):
    """Privacy mode refused to construct a non-local upstream."""


@dataclass(frozen=True)
class Privacy:
    """Privacy mode. The exemption list is explicit and empty by default: a service leaves
    the box only because it was named, never because a check was forgotten."""

    local_only: bool = False
    exempt: tuple[str, ...] = ()

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> Privacy:
        env = os.environ if env is None else env
        names = env.get(EXEMPT_ENV, "")
        return cls(
            local_only=env.get(LOCAL_ONLY_ENV, "") == "1",
            exempt=tuple(name.strip() for name in names.split(",") if name.strip()),
        )

    def refuse(self, service: str, enabled_by: str) -> None:
        """Raise unless this service may be constructed. Called from the constructor of the
        upstream itself, so the refusal happens at boot and names what to change."""
        if not self.local_only or service in self.exempt:
            return
        raise LocalOnlyError(
            f"privacy mode ({LOCAL_ONLY_ENV}=1) refuses to construct the non-local upstream"
            f" {service!r}, enabled by {enabled_by}. Remove that line, unset {LOCAL_ONLY_ENV},"
            f" or name the service in {EXEMPT_ENV} (exemptions now:"
            f" {', '.join(self.exempt) or 'none'})."
        )


@dataclass(frozen=True)
class EgressDescriptor:
    """What is about to leave, in the five fields the cockpit shows: which service, which
    model we asked for, what kinds of data are in the body, why, and how bad it would be."""

    service: str
    model_requested: str
    # `pinned` — the model is known before sending. `auto` — the upstream picks after.
    model_selection: str
    data_kinds: tuple[str, ...]
    reason: str
    risk: str

    def asdict(self) -> dict:
        return {
            "service": self.service,
            "model_requested": self.model_requested,
            "model_selection": self.model_selection,
            "data_kinds": list(self.data_kinds),
            "reason": self.reason,
            "risk": self.risk,
        }


def describe(
    *, service: str, model_requested: str, auto: bool, turns: list[dict], reason: str
) -> EgressDescriptor:
    """Describe an assembled cloud-bound prompt. Called after the provenance filter and the
    redaction pass — the body it describes is the body that goes on the wire — and before
    the request is built, because a descriptor that arrives after the send describes nothing.

    Risk reads the body: system scaffolding alone is `low`, the owner's conversation is
    `medium`, tool output or anything carrying a foreign provenance tag is `high`. An `auto`
    route is one level worse than whatever it carries, because its destination is a model
    nobody named in advance (decision 2026-09-01).
    """
    sections = {turn["section"] for turn in turns}
    foreign = {provenance_of(turn) for turn in turns} - {LOCAL}
    risk = "low"
    if sections - {IDENTITY, TASK}:
        risk = "medium"
    if RETRIEVED in sections or foreign:
        risk = "high"
    if auto:
        risk = raised(risk)
    kinds = sorted(sections) + sorted(f"provenance:{tag}" for tag in foreign)
    return EgressDescriptor(
        service=service,
        model_requested=model_requested,
        model_selection=AUTO if auto else PINNED,
        data_kinds=tuple(kinds),
        reason=reason,
        risk=risk,
    )


def redact_secrets(text: str) -> tuple[str, int]:
    """The text as it may leave the box, and how many things were taken out of it."""
    removed = 0
    for kind, pattern in PATTERNS:
        text, count = pattern.subn(f"[redacted:{kind}]", text)
        removed += count
    return text, removed


def provenance_of(message: dict) -> str:
    """A message says where it came from with `provenance`; anything silent is the owner's
    own words, which is the only tag that may be assumed."""
    value = message.get("provenance")
    return value if isinstance(value, str) and value else LOCAL


def excluded(provenance: str, prefixes: tuple[str, ...] = CLOUD_EXCLUDED_PROVENANCE) -> bool:
    return any(provenance.startswith(prefix) for prefix in prefixes)


__all__ = [
    "AUTO",
    "CLOUD_EXCLUDED_PROVENANCE",
    "EXEMPT_ENV",
    "LOCAL",
    "LOCAL_ONLY_ENV",
    "PATTERNS",
    "PINNED",
    "RISK_LEVELS",
    "EgressDescriptor",
    "LocalOnlyError",
    "Privacy",
    "describe",
    "excluded",
    "is_local",
    "provenance_of",
    "raised",
    "redact_secrets",
    "service_of",
]
