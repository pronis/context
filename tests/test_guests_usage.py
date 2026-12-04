"""What the cockpit reads about guests: token counts per login, for the `surface` principal only."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from pronis_context.app import create_app
from pronis_context.auth import GATEWAY, SURFACE
from pronis_context.guests import GuestUsage
from tests.conftest import TOKEN

SURFACE_TOKEN = "surface-only-secret"
USAGE = "/v1/guests/usage"
ZERO = {"prompt_tokens": 0, "completion_tokens": 0, "requests": 0, "searches": 0}


def used(prompt: int, completion: int, requests: int, searches: int = 0) -> dict[str, int]:
    return {"prompt_tokens": prompt, "completion_tokens": completion, "requests": requests,
            "searches": searches}  # fmt: skip


@pytest.fixture
def app(config, upstream):
    both = replace(config, tokens={GATEWAY: TOKEN, SURFACE: SURFACE_TOKEN})
    return create_app(both, httpx.AsyncClient(transport=upstream))


@pytest.fixture
async def ctx(app):
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://ctx") as c:
        yield c


def as_surface() -> dict:
    return {"authorization": f"Bearer {SURFACE_TOKEN}"}


def test_report_sums_per_login_for_today_and_the_window_and_drops_older_days(tmp_path):
    usage = GuestUsage(tmp_path / "u.sqlite3")
    now = datetime(2026, 10, 30, 12, 0, tzinfo=UTC)
    usage.add("a@x", "m", 10, 5, now=now)
    usage.add("a@x", "m", 1, 1, now=now)
    usage.add("a@x", "m", 100, 50, now=now - timedelta(days=29))  # the window's first day
    usage.add("a@x", "m", 999, 999, now=now - timedelta(days=30))  # one day too old
    usage.add("b@x", "m", 7, 3, now=now - timedelta(days=2))

    report = usage.report(now=now)

    assert report["a@x"]["today"] == used(11, 6, 2)
    assert report["a@x"]["window"] == {
        "prompt_tokens": 111, "completion_tokens": 56, "requests": 3, "searches": 0}  # fmt: skip
    assert report["b@x"]["today"] == ZERO
    assert report["b@x"]["window"] == used(7, 3, 1)


async def test_surface_reads_counts_beside_the_caps_and_nothing_else(app, ctx, sharing_file):
    sharing_file.write_text(json.dumps({
        "on": True,
        "guests": {"Friend@Github": {"daily_tokens": 500}, "quiet@github": {"daily_tokens": 9}},
    }))  # fmt: skip
    now = datetime.now(UTC)
    app.state.guest_usage.add("friend@github", "m", 7, 3, now=now)
    app.state.guest_usage.add("friend@github", "m", 20, 10, now=now - timedelta(days=3))
    app.state.guest_usage.add("gone@github", "m", 4, 4, now=now - timedelta(days=1))

    response = await ctx.get(USAGE, headers=as_surface())

    assert response.status_code == 200
    body = response.json()
    assert body["day"] == now.date().isoformat()
    assert body["guests"] == {
        "friend@github": {
            "daily_tokens": 500,
            "today": used(7, 3, 1),
            "last_30_days": used(27, 13, 2),
        },
        # Listed, never used: zeros, so the panel shows a row for every person named.
        "quiet@github": {"daily_tokens": 9, "today": ZERO, "last_30_days": ZERO},
        # Removed from the file: the history stays, the cap is gone.
        "gone@github": {
            "daily_tokens": None,
            "today": ZERO,
            "last_30_days": used(4, 4, 1),
        },
    }


async def test_only_the_surface_principal_may_read_it(ctx, sharing_file):
    sharing_file.write_text(json.dumps({"on": True}))

    nobody = await ctx.get(USAGE)
    wrong = await ctx.get(USAGE, headers={"authorization": "Bearer nope"})
    gateway = await ctx.get(USAGE, headers={"authorization": f"Bearer {TOKEN}"})

    assert (nobody.status_code, wrong.status_code) == (401, 401)
    assert gateway.status_code == 403
    assert gateway.json()["error"]["code"] == "principal_forbidden"
    assert "friend" not in gateway.text
