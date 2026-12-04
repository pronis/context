#!/usr/bin/env python3
"""The cloud lane's first live run: a real OpenRouter call, ledgered and verified.

Everything in `cloud.py` and `ledger.py` had only ever been exercised against fakes.
This script is the standalone counterpart to `r10_benchmark.py`: it is not pytest,
because it needs a real credential and real network, and neither belongs in a suite
that runs unattended in a sandbox.

It proves five things in one pass, in the order they would fail:

1. the credential is found where `read_api_key` looks for it (systemd-creds layout);
2. a route resolves for a purpose, and the cheapest one is what this script uses;
3. a real completion comes back, with usage the upstream itself reported;
4. that call lands in the ledger as one row, priced from the upstream's number
   rather than from local arithmetic when the upstream provides one;
5. the ledger's hash chain verifies clean afterwards, and detects a row deleted
   underneath it.

Cost: one exchange of a few dozen tokens on the cheapest route in the table,
which is fractions of a cent. It prints the cost it actually incurred.

Usage:
    CREDENTIALS_DIRECTORY=~/.config/hai/credentials python3 scripts/cloud_live_check.py
"""

from __future__ import annotations

import asyncio
import sqlite3
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import httpx  # noqa: E402

from pronis_context.cloud import CloudConfig, CloudUpstream, usage_of  # noqa: E402
from pronis_context.ledger import ESTIMATE, SENT, UPSTREAM, CloudCall, Ledger  # noqa: E402

PURPOSE = "cheap"
# Short enough that the answer cannot run away with the budget, and specific enough
# that a wrong answer is visible rather than plausible.
MESSAGES = [{"role": "user", "content": "Reply with exactly one word: ok"}]


def fail(step: str, detail: str) -> None:
    print(f"FAIL  {step}: {detail}")
    raise SystemExit(1)


async def main() -> None:
    print("== 1. credential ==")
    config = CloudConfig.from_env()
    if not config.configured:
        fail(
            "credential",
            "no key found. Put it in $CREDENTIALS_DIRECTORY/openrouter or set "
            "OPENROUTER_API_KEY. This script never prints the key itself.",
        )
    # Length only — the value must never reach a log or a terminal.
    print(f"ok    key found, {len(config.api_key)} chars, service={config.service}")

    print("== 2. route ==")
    route = config.route_for(PURPOSE)
    if route is None:
        fail("route", f"no route for purpose {PURPOSE!r}")
    print(
        f"ok    {PURPOSE} -> {route.model}"
        f" (${route.usd_per_mtok_in}/M in, ${route.usd_per_mtok_out}/M out)"
    )

    print("== 3. live completion ==")
    async with httpx.AsyncClient(timeout=60.0) as client:
        response = await CloudUpstream(client, config).complete(route, MESSAGES)
    if response.status_code != 200:
        fail("completion", f"HTTP {response.status_code}: {response.text[:300]}")
    payload = response.json()
    answer = payload["choices"][0]["message"]["content"].strip()
    prompt_tokens, completion_tokens, upstream_cost = usage_of(payload)
    print(f"ok    answered {answer!r}")
    print(f"      tokens: {prompt_tokens} prompt, {completion_tokens} completion")
    print(f"      upstream-reported cost: {upstream_cost}")

    print("== 4. ledger row ==")
    # A throwaway ledger: this check must never write into a real one.
    db = Path(tempfile.mkdtemp()) / "cloud-live-check.db"
    ledger = Ledger(db)
    measured = upstream_cost is not None
    cost = upstream_cost if measured else route.cost(prompt_tokens, completion_tokens)
    row_id = ledger.record(
        CloudCall(
            session_key="cloud-live-check",
            task="cloud-live-check",
            purpose=PURPOSE,
            model=route.model,
            reason="first live run of the cloud lane",
            status=SENT,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=cost,
            cost_source=UPSTREAM if measured else ESTIMATE,
            redactions=0,
            detail=None,
        )
    )
    spent = ledger.spent_today()
    print(f"ok    row {row_id} recorded, cost_source={'upstream' if measured else 'estimate'}")
    print(f"      spent today in this throwaway ledger: ${spent:.8f}")
    if abs(spent - cost) > 1e-12:
        fail("ledger", f"spent_today {spent} does not match the one recorded call {cost}")

    print("== 5. chain ==")
    clean = ledger.verify()
    if clean.tampered_id is not None:
        fail("chain", f"a freshly written chain reports tampering at row {clean.tampered_id}")
    print(f"ok    clean chain: {clean}")

    # Two more rows, then delete the middle one behind the ledger's back. A verifier
    # that cannot fail here is not a verifier.
    for n in (2, 3):
        ledger.record(
            CloudCall(
                session_key="cloud-live-check",
                task=f"filler-{n}",
                purpose=PURPOSE,
                model=route.model,
                reason="chain filler",
                status=SENT,
                prompt_tokens=1,
                completion_tokens=1,
                cost_usd=0.0,
                cost_source=ESTIMATE,
                redactions=0,
                detail=None,
            )
        )
    ledger.close()
    raw = sqlite3.connect(db)
    raw.execute("DELETE FROM cloud_calls WHERE id = 2")
    raw.commit()
    raw.close()
    broken = Ledger(db).verify()
    if broken.tampered_id is None:
        fail("chain", "deleting a row went undetected — the chain is decorative")
    print(f"ok    deletion detected: {broken}")

    print()
    print(f"PASS  the cloud lane works end to end. This run cost ${cost:.8f}.")


if __name__ == "__main__":
    asyncio.run(main())
