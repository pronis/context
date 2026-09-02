"""Shared-local-token check (Spec 2 rule 5): every sidecar port authenticates."""

from __future__ import annotations

import hmac

# An OpenAI client sends the key as a bearer; the sense adapters send a plain header.
CREDENTIAL_HEADERS = ("authorization", "x-api-key", "api-key", "x-hai-token")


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


def is_authorized(headers, token: str) -> bool:
    presented = presented_token(headers)
    if presented is None:
        return False
    return hmac.compare_digest(presented, token)


def redact(headers) -> dict[str, str]:
    """Headers as recorded: the transcript is verbatim, the credential never is."""
    return {
        k: ("<redacted>" if k.lower() in CREDENTIAL_HEADERS else v) for k, v in headers.items()
    }
