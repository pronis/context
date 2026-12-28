"""Who is calling (Spec 2 rule 5): every sidecar port authenticates, by principal.

One token per caller, not one for all: `auth` answers *which* caller, so a rule can
depend on it (only `gateway` may drive the cloud escalation lane, app.escalate).
"""

from __future__ import annotations

import hmac
from collections.abc import Mapping

# The engine (`jarvis serve`), the one principal allowed to escalate to the cloud.
GATEWAY = "gateway"
# The cockpit's backend: the one principal that may read what guests used (app.guests_usage).
SURFACE = "surface"
# The job runner (`background/runner.py`): reads whether the owner holds each model before a job.
SCHEDULER = "scheduler"
# The coding sessions on this box: the one principal the memory server answers (app.memory).
CLAUDE_CODE = "claude-code"

# An OpenAI client sends the key as a bearer; the sense adapters send a plain header.
CREDENTIAL_HEADERS = ("authorization", "x-api-key", "api-key", "x-pronis-token")
# What never reaches a transcript or an upstream: a list that only protects keeps the old spelling.
MASKED_HEADERS = (*CREDENTIAL_HEADERS, "x-hai-token")


def presented_token(headers) -> str | None:
    for name in CREDENTIAL_HEADERS:
        value = headers.get(name)
        if not value:
            continue
        if name == "authorization":
            scheme, _, rest = value.partition(" ")
            if scheme.lower() != "bearer":
                continue
            value = rest
        value = value.strip()
        if value:
            return value
    return None


def principal(headers, tokens: Mapping[str, str]) -> str | None:
    """The name of the caller whose token was presented, or None for no/unknown token."""
    presented = presented_token(headers)
    if presented is None:
        return None
    for name, secret in tokens.items():
        if hmac.compare_digest(presented, secret):
            return name
    return None


def redact(headers) -> dict[str, str]:
    """Headers as recorded: the transcript is verbatim, the credential never is."""
    return {
        k: ("<redacted>" if k.lower() in MASKED_HEADERS else v) for k, v in headers.items()
    }
