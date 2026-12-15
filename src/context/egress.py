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
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

from context import pronis
from context.policy import IDENTITY, RETRIEVED, TASK
from context.tokens import estimate

LOCAL = "local"
# Prefixes, matched against a turn's provenance tag. `texting:whatsapp`, `texting:discord`,
# … are all one rule. `vault:` excludes the whole vault, not just `vault:private`: retrieval
# is the last place that still knows which folder a chunk came from, a missed folder sends
# the owner's own notes to a cloud provider, and the only cost of excluding one that turns
# out to be shareable is that the cloud sees less context — an asymmetric bet that always
# favors the wider prefix. `texting`'s cloud fence made the same call for its own tags.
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

LOCAL_ONLY_ENV = "PRONIS_CONTEXT_LOCAL_ONLY"
CLOUD_ONLY = "cloud"
EXEMPT_ENV = "PRONIS_CONTEXT_LOCAL_ONLY_EXEMPT"
#: Privacy mode only refuses, so a box that still sets it under the old name keeps it (F7b rule a).
OLD_LOCAL_ONLY_ENV = "HAI_CONTEXT_LOCAL_ONLY"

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
    #: Whether friends' boxes (`remotes.json`) are refused too. `PRONIS_CONTEXT_LOCAL_ONLY=cloud`
    #: refuses the cloud only, what a new box ships with (pronis D.199); `1`, the meaning it
    #: always had, and any other word refuse both.
    strict: bool = True

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> Privacy:
        env = os.environ if env is None else env
        names = pronis.env_in(env, EXEMPT_ENV, "")
        value = pronis.env_in(env, LOCAL_ONLY_ENV)
        value = (env.get(OLD_LOCAL_ONLY_ENV, "") if value is None else value).strip().lower()
        return cls(
            local_only=value not in ("", "0"),
            exempt=tuple(name.strip() for name in names.split(",") if name.strip()),
            strict=value != CLOUD_ONLY,
        )

    def held(self, service: str, enabled_by: str) -> str | None:
        """Why this service may not be constructed, naming what to change; None if it may."""
        if not self.local_only or service in self.exempt:
            return None
        mode = "1" if self.strict else CLOUD_ONLY
        return (
            f"privacy mode ({LOCAL_ONLY_ENV}={mode}) refuses to construct the non-local upstream"
            f" {service!r}, enabled by {enabled_by}. Remove that line, unset {LOCAL_ONLY_ENV},"
            f" or name the service in {EXEMPT_ENV} (exemptions now:"
            f" {', '.join(self.exempt) or 'none'})."
        )

    def refuse(self, service: str, enabled_by: str) -> None:
        """Raise unless this service may be constructed. Called from the constructor of the
        upstream itself, so the refusal happens at boot and names what to change."""
        if (why := self.held(service, enabled_by)) is not None:
            raise LocalOnlyError(why)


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


def redact_messages(payload: dict) -> tuple[int, int]:
    """Take the secrets out of an agent's own body in place, over the text that goes on the
    wire. Returns what was removed and the prompt's estimated tokens. One copy for every lane
    that forwards a body this proxy did not assemble (the cloud pass-through, a shared model)."""
    removed = 0
    messages = payload.get("messages")
    texts: list[str] = []
    for message in messages if isinstance(messages, list) else []:
        if isinstance(message, dict) and isinstance(message.get("content"), str):
            message["content"], count = redact_secrets(message["content"])
            removed += count
            texts.append(message["content"])
    return removed, estimate("".join(texts))


def announce_egress(
    ledger,
    events,
    *,
    key: str,
    task: str,
    purpose: str,
    service: str,
    model: str,
    reason: str,
) -> int:
    """Describe a body that is about to leave, ledger it and publish it, before the send.

    An agent's body is its own conversation plus whatever its tools read, which `describe`
    calls retrieved: `high`. Returns the egress row to hand to `settle_egress`."""
    descriptor = describe(
        service=service,
        model_requested=model,
        auto=False,
        turns=[{"section": RETRIEVED, "content": "", "provenance": LOCAL}],
        reason=reason,
    )
    event_id = ledger.record_egress(
        session_key=key, task=task, purpose=purpose, descriptor=descriptor
    )
    events.publish(
        "egress",
        {"id": event_id, "session": key, "task": task, "purpose": purpose, **descriptor.asdict()},
    )
    return event_id


def settle_egress(
    ledger, events, event_id: int, *, requested: str, answered: str | None, status: int
) -> None:
    """Close the descriptor with the model that answered and publish the verdict."""
    verdict = ledger.resolve_egress(event_id, answered)
    events.publish(
        "egress_result",
        {
            "id": event_id,
            "model_requested": requested,
            "model_answered": answered,
            "model_match": verdict,
            "status": status,
        },
    )


def provenance_of(message: dict) -> str:
    """A message says where it came from with `provenance`; anything silent is the owner's
    own words, which is the only tag that may be assumed."""
    value = message.get("provenance")
    return value if isinstance(value, str) and value else LOCAL


# The engine names what a conversation holds of the owner's: notes, messages, mail, or what
# looks like PII or a secret. Such a conversation never leaves the owner's own computers, to a
# friend's box or a cloud model, unless the engine asked and the owner said yes.
# The label is read in its old spelling too: an engine process still on the code from before the
# rename sends only that one, and missing it would let private text out. The owner's yes is not.
TAINT_HEADER = "x-pronis-taint"
OLD_TAINT_HEADER = "x-hai-taint"
PRIVATE_OK_HEADER = "x-pronis-private-ok"
PRIVATE_LABELS = frozenset({"user_private", "pii", "secret"})
PRIVATE_REFUSAL = "private_context"


def private_unapproved(headers: Mapping[str, str]) -> str:
    """The private labels a request carries without the owner's yes, joined; "" when none."""
    sent = f"{headers.get(TAINT_HEADER, '')},{headers.get(OLD_TAINT_HEADER, '')}"
    said = {label.strip().lower() for label in sent.split(",")}
    labels = said & PRIVATE_LABELS
    if not labels or headers.get(PRIVATE_OK_HEADER, "").strip() == "1":
        return ""
    return ", ".join(sorted(labels))


def excluded(provenance: str, prefixes: tuple[str, ...] = CLOUD_EXCLUDED_PROVENANCE) -> bool:
    return any(provenance.startswith(prefix) for prefix in prefixes)


__all__ = [
    "PRIVATE_OK_HEADER",
    "PRIVATE_REFUSAL",
    "TAINT_HEADER",
    "private_unapproved",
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
    "announce_egress",
    "raised",
    "redact_messages",
    "redact_secrets",
    "settle_egress",
    "service_of",
]
