"""The guest door's model list says how loaded each model's lane is, and the owner-only route
a long job declares its end through (`/v1/guests/busy`).

Counts and one declared end only: the guest login the tests use must never appear in a body.
"""

# ruff: noqa: F811  (the imported fixtures are used by name)
from __future__ import annotations

import json
import time
from datetime import UTC, datetime

import pytest

from tests.test_box_lane import (  # noqa: F401  (fixtures)
    COCKPIT,
    OWNER,
    box_on,
    door,
    llama,
    owner,
    tiiny,
)
from tests.test_guest_door import LOGIN, SHARING, talk, within

BOXES = {**SHARING, "boxes": ["tiiny"]}


async def rows(door) -> dict[str, dict]:
    async with talk(door) as guest:
        answer = await within(guest.get("/v1/models", headers=LOGIN))
    assert answer.status_code == 200
    assert LOGIN["tailscale-user-login"] not in answer.text  # a count never names who
    data = answer.json()["data"]
    assert data  # a check over an empty list passes whatever it says
    return {m["id"]: m for m in data}


def iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


async def test_the_card_row_is_loaded_and_counts_who_is_ahead(owner, door, sharing_file):
    sharing_file.write_text(json.dumps(SHARING))
    assert (await rows(door))["model-a"]["pronis_load"] == {"loaded": True, "waiting": 0}

    release = owner.state.gate.owner_start()
    try:
        assert (await rows(door))["model-a"]["pronis_load"] == {"loaded": True, "waiting": 1}
    finally:
        release()


async def test_a_lent_box_row_says_which_model_runs_and_its_own_queue(
    owner, door, tiiny, box_on, sharing_file
):
    sharing_file.write_text(json.dumps(BOXES))
    seen = await rows(door)
    assert seen["Ornith-1.0-35B"]["pronis_load"] == {"loaded": True, "waiting": 0}
    assert seen["model-a"]["pronis_load"]["waiting"] == 0

    release = owner.state.boxes.gate("tiiny").owner_start()
    try:
        seen = await rows(door)
        assert seen["Ornith-1.0-35B"]["pronis_load"]["waiting"] == 1  # the box's gate
        assert seen["model-a"]["pronis_load"]["waiting"] == 0  # not the card's
    finally:
        release()


async def test_a_box_model_that_is_only_installed_is_not_loaded(
    owner, door, tiiny, box_on, sharing_file
):
    # A guest allowed to pick is offered every installed chat model, running or not.
    picker = {"friend@github": {"daily_tokens": 100, "pick_models": True}}
    sharing_file.write_text(json.dumps({**BOXES, "guests": picker}))
    seen = await rows(door)
    assert seen["Ornith-1.0-35B"]["pronis_load"]["loaded"] is True
    assert seen["Qwen3-8B"]["pronis_load"]["loaded"] is False


async def test_busy_until_shows_only_while_a_declared_end_is_ahead(
    owner, door, sharing_file, monkeypatch
):
    sharing_file.write_text(json.dumps(SHARING))
    gate, end = owner.state.gate, time.time() + 3600
    assert "busy_until" not in (await rows(door))["model-a"]["pronis_load"]  # never guessed

    gate.declare_busy(end, "bench")
    load = (await rows(door))["model-a"]["pronis_load"]
    assert load["busy_until"] == iso(end)
    assert "bench" not in json.dumps(load)  # the label stays with the owner

    with monkeypatch.context() as later:
        later.setattr(time, "time", lambda: end + 1)  # it expires by itself
        assert "busy_until" not in (await rows(door))["model-a"]["pronis_load"]

    gate.declare_busy(None)
    assert "busy_until" not in (await rows(door))["model-a"]["pronis_load"]


# -- the declaring route -----------------------------------------------------


async def declare(owner, body, headers=COCKPIT):
    async with talk(owner) as client:
        return await within(client.post("/v1/guests/busy", json=body, headers=headers))


async def test_only_the_cockpit_may_declare(owner):
    ok = {"box": "card", "until": time.time() + 600, "label": "bench"}
    assert (await declare(owner, ok, headers={})).status_code == 401
    assert (await declare(owner, ok, headers={"authorization": "Bearer nope"})).status_code == 401
    assert (await declare(owner, ok, headers=OWNER)).status_code == 403  # another principal
    assert owner.state.gate.busy_until() is None
    assert (await declare(owner, ok)).status_code == 200
    assert owner.state.gate.busy_until() == pytest.approx(ok["until"])


async def test_a_declaration_reaches_the_lane_it_names_and_the_door(
    owner, door, tiiny, box_on, sharing_file
):
    sharing_file.write_text(json.dumps(BOXES))
    stamp = iso(time.time() + 7200)
    answer = await declare(owner, {"box": "tiiny", "until": stamp, "label": "money rerun"})
    assert answer.status_code == 200
    assert owner.state.gate.busy_until() is None  # the card is not the box
    seen = await rows(door)
    assert seen["Ornith-1.0-35B"]["pronis_load"]["busy_until"] == stamp
    assert "busy_until" not in seen["model-a"]["pronis_load"]

    assert (await declare(owner, {"box": "tiiny", "until": None})).status_code == 200
    assert "busy_until" not in (await rows(door))["Ornith-1.0-35B"]["pronis_load"]


async def test_a_declaration_outlives_a_restart_and_a_clear_is_kept_too(
    owner, config, tiiny, box_on, sharing_file
):
    # A sync or the cockpit's restart button restarts this service mid-bench (2026-11-23).
    from context.app import create_app

    sharing_file.write_text(json.dumps(BOXES))
    end = time.time() + 7200
    bench = {"box": "tiiny", "until": end, "label": "bench"}
    assert (await declare(owner, bench)).status_code == 200
    assert (await declare(owner, {"box": "card", "until": end - 60})).status_code == 200
    again = create_app(config)
    assert again.state.boxes.gate("tiiny").busy_until() == pytest.approx(end)
    assert again.state.gate.busy_until() == pytest.approx(end - 60)

    assert (await declare(owner, {"box": "tiiny", "until": None})).status_code == 200
    third = create_app(config)
    assert third.state.boxes.gate("tiiny").busy_until() is None
    assert third.state.gate.busy_until() == pytest.approx(end - 60)


async def test_the_models_a_job_declares_outlive_a_restart(
    owner, config, tiiny, box_on, sharing_file
):
    from context.app import create_app

    sharing_file.write_text(json.dumps(BOXES))
    bench = {"box": "tiiny", "until": time.time() + 7200, "label": "bench", "models": ["Qwen/A"]}
    assert (await declare(owner, bench)).status_code == 200
    for app in (owner, create_app(config)):
        gate = app.state.boxes.gate("tiiny")
        assert gate.busy_needs("Qwen/A") and not gate.busy_needs("Qwen/B")


@pytest.mark.parametrize("body", [
    {"until": 1},
    {"box": "card"},
    {"box": "nowhere", "until": "2999-01-01T00:00:00Z"},
    {"box": "card", "until": "soon"},
    {"box": "card", "until": True},
    {"box": "card", "until": "2999-01-01T00:00:00Z"},  # past the 48 hour limit
    {"box": "card", "until": time.time() + 49 * 3600},  # just past the limit
    {"box": "card", "until": 1},  # in the past
    {"box": "card", "until": "2999-01-01T00:00:00"},  # no zone
    {"box": "card", "until": None, "label": "x" * 41},
    {"box": "card", "until": None, "label": 7},
    {"box": "card", "until": None, "models": "Qwen/Qwen3-8B"},
    {"box": "card", "until": None, "models": [7]},
    {"box": "card", "until": None, "models": [""]},
    {"box": "card", "until": None, "models": ["m"] * 51},
    ["card"],
])
async def test_bad_input_is_refused_and_declares_nothing(owner, body):
    answer = await declare(owner, body)
    assert answer.status_code == 400, answer.text
    assert owner.state.gate.busy_until() is None


async def test_the_owner_only_snapshot_carries_the_label_and_the_door_never_does(owner):
    await declare(owner, {"box": "card", "until": time.time() + 600, "label": "bench"})
    snap = owner.state.gate.snapshot()
    assert snap["busy_label"] == "bench" and "busy_until" in snap
    assert "busy_label" not in owner.state.gate.counts()
