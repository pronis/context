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
"""

from __future__ import annotations

import re

LOCAL = "local"
# Prefixes, matched against a turn's provenance tag. `texting:whatsapp`, `texting:discord`,
# … are all one rule; `vault:private` is the owner's own vault.
CLOUD_EXCLUDED_PROVENANCE = ("texting:", "vault:private")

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
    "CLOUD_EXCLUDED_PROVENANCE",
    "LOCAL",
    "PATTERNS",
    "excluded",
    "provenance_of",
    "redact_secrets",
]
