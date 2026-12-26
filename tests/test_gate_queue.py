"""The queue at a model's gate: guests take turns, the owner's priority rule, a wait limit,
and a streaming guest told its place while it waits."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace

import httpx
import pytest

from context.app import create_app
from context.auth import GATEWAY, SURFACE
from context.gate import Gate
from context.guests import create_guest_app
from context.ledger import Caps
from tests.conftest import TOKEN
from tests.test_guest_door import CHAT, SHARING, ModelServer, chat, owner_chat, settle, within

ANA = {"tailscale-user-login": "ana@example"}
GUESTS = {"ana@example": {"daily_tokens": 10_000}, "ben@example": {"daily_tokens": 10_000}}


@pytest.fixture
def sharing(sharing_file):
    def write(**changes) -> None:
        sharing_file.write_text(json.dumps({**SHARING, "guests": GUESTS, **changes}))

    write()
    return write


async def admitted_in_order(gate: Gate, tickets: list) -> list[str]:
    """Release each holder as soon as it is let in; the logins in the order they went."""
    went: list[str] = []
    for _ in tickets:
        await settle()
        running = gate._running
        assert running is not None
        went.append(running.login)
        gate.release_guest(running.cancel)
    return went


async def test_logins_take_turns_instead_of_racing(sharing):
    gate = Gate(poll_s=60)
    release = gate.owner_start()
    tickets = [gate.enqueue_guest(login) for login in ("ana", "ana", "ana", "ben")]
    assert gate.snapshot()["waiting"] == ["ana", "ben", "ana", "ana"]
    release()
    assert await admitted_in_order(gate, tickets) == ["ana", "ben", "ana", "ana"]


async def test_the_login_that_ran_last_goes_after_the_others(sharing):
    gate = Gate(poll_s=60)
    held = await gate.admit_guest("ana")
    later = [gate.enqueue_guest("ana"), gate.enqueue_guest("ben")]
    gate.release_guest(held)
    assert await admitted_in_order(gate, later) == ["ben", "ana"]


async def test_strict_holds_a_guest_until_no_owner_request_is_in_flight(sharing):
    gate = Gate(poll_s=60)
    releases = [gate.owner_start() for _ in range(5)]
    ticket = gate.enqueue_guest("ana")
    for _ in range(5):
        gate.owner_start()  # never released: the owner keeps working
    await settle()
    assert not ticket.ready.done()
    assert gate.ahead(ticket) == 10
    for release in releases:
        release()
    assert not ticket.ready.done()


async def test_turns_lets_a_guest_in_after_n_owner_requests(sharing):
    sharing(priority="turns", guest_turn_after=2, policy="stop")
    gate = Gate(poll_s=60)
    gate.owner_start()
    ticket = gate.enqueue_guest("ana")
    gate.owner_start()
    await settle()
    assert not ticket.ready.done()
    gate.owner_start()
    await within(ticket.ready)
    assert ticket.turn
    # Sent on its turn, it is not cut by the next owner request even under `stop`.
    gate.owner_start()
    assert not ticket.cancel.is_set()


async def test_a_mark_taken_early_is_not_counted_as_a_call(sharing):
    sharing(priority="turns", guest_turn_after=1)
    gate = Gate(poll_s=60)
    gate.owner_start()
    ticket = gate.enqueue_guest("ana")
    gate.owner_start(counted=False)
    await settle()
    assert not ticket.ready.done()


async def test_a_guest_queued_past_the_limit_leaves_the_queue(sharing):
    gate = Gate(poll_s=60)
    gate.owner_start()
    with pytest.raises(TimeoutError):
        await gate.admit_guest("ana", timeout=0.05)
    assert gate.snapshot()["waiting"] == []


@pytest.fixture
def model() -> ModelServer:
    return ModelServer()


@pytest.fixture
def owner_app(config, model):
    return create_app(config, httpx.AsyncClient(transport=model))


@pytest.fixture
def door(config, owner_app):
    return create_guest_app(config, owner_app.state.gate, owner_app.state.client)


def talk(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://ctx")


async def test_a_waiting_streaming_guest_hears_its_place_then_gets_the_answer(
    door, owner_app, sharing, model, monkeypatch
):
    monkeypatch.setattr("context.guests.QUEUED_EVERY_S", 0.02)
    async with talk(owner_app) as owner, talk(door) as guest:
        owner_call = owner_chat(owner, "slow")
        await settle()
        guest_call = asyncio.ensure_future(guest.post(CHAT, headers=ANA, json=chat()))
        await settle()
        assert len(model.chats) == 1 and not guest_call.done()
        model.go.set()
        await within(owner_call)
        answer = await within(guest_call)

    assert answer.status_code == 200
    detail = b': queue-detail {"owner_requests": 1, "friend_answered": false, "friends_ahead": 0}'
    assert answer.content.startswith(detail + b"\n\n: queued 1\n\n")  # detail comes first
    assert b'"content":"hi"' in answer.content and answer.content.endswith(b"data: [DONE]\n\n")
    assert len(model.chats) == 2
    assert owner_app.state.gate.snapshot() == {"owner_requests": 0, "background": False,
                                               "running": None, "waiting": []}  # fmt: skip


async def test_a_streaming_guest_past_the_limit_gets_an_error_frame(
    door, owner_app, sharing, model, monkeypatch
):
    sharing(queue_wait_s=1)
    monkeypatch.setattr("context.guests.QUEUED_EVERY_S", 0.2)
    async with talk(owner_app) as owner, talk(door) as guest:
        owner_call = owner_chat(owner, "slow")
        await settle()
        answer = await within(guest.post(CHAT, headers=ANA, json=chat()))
        model.go.set()
        await within(owner_call)

    assert answer.status_code == 200
    assert b'"type": "queue_timeout"' in answer.content
    assert len(model.chats) == 1  # the guest's question never reached the model
    assert owner_app.state.gate.snapshot()["waiting"] == []


async def test_the_cockpit_reads_the_queue_and_nobody_else_does(config, model, sharing):
    tokens = {GATEWAY: TOKEN, SURFACE: "surface-only-secret"}
    app = create_app(replace(config, tokens=tokens), httpx.AsyncClient(transport=model))
    gate = app.state.gate
    gate.owner_start()
    gate.enqueue_guest("ana@example")
    async with talk(app) as owner:
        seen = await owner.get("/v1/guests/queue",
                               headers={"authorization": "Bearer surface-only-secret"})  # fmt: skip
        gateway = await owner.get("/v1/guests/queue", headers={"authorization": f"Bearer {TOKEN}"})
        stranger = await owner.get("/v1/guests/queue")
    assert seen.status_code == 200
    assert seen.json() == {"card": {"owner_requests": 1, "background": False, "running": None,
                                    "waiting": ["ana@example"]}, "boxes": {},
                           "cloud_in_flight": 0, "guest_sandbox_problem": None}  # fmt: skip
    assert (gateway.status_code, stranger.status_code) == (403, 401)


async def test_the_queue_says_why_every_friend_is_refused(config, model, monkeypatch):
    # Without a sandbox the door refuses every friend; only the owner's Sharing panel can say so.
    monkeypatch.setattr("context.guest_confine.problem", lambda: "pasta is missing")
    tokens = {GATEWAY: TOKEN, SURFACE: "surface-only-secret"}
    app = create_app(replace(config, tokens=tokens), httpx.AsyncClient(transport=model))
    async with talk(app) as owner:
        seen = await owner.get(
            "/v1/guests/queue", headers={"authorization": "Bearer surface-only-secret"}
        )
    assert seen.json()["guest_sandbox_problem"] == "pasta is missing"


async def test_a_background_request_waits_for_the_owner_on_this_card(owner_app, sharing):
    held = owner_app.state.gate.owner_start()
    background = {"authorization": f"Bearer {TOKEN}", "x-pronis-priority": "background"}
    async with talk(owner_app) as c:
        later = asyncio.ensure_future(c.post(CHAT, json=chat(stream=False), headers=background))
        await asyncio.sleep(0.2)
        assert not later.done()
        held()
        assert (await within(later)).status_code == 200
    assert owner_app.state.gate._owners == 0 and not owner_app.state.gate._background


async def test_an_owner_request_holds_this_card_before_its_own_work_ends(owner_app, model, sharing):
    """Its token count waits for the model to wake, seconds live: a background request sent
    meanwhile went first (2026-11-11). The same early hold a box gets (`proxy`)."""
    gate = owner_app.state.gate
    working = asyncio.Event()
    clear = gate.clear

    async def slow_work() -> None:
        await working.wait()  # the owner's request, still before its own mark
        await clear()

    gate.clear = slow_work
    owner = {"authorization": f"Bearer {TOKEN}"}
    background = {**owner, "x-pronis-priority": "background"}
    async with talk(owner_app) as c:
        first = asyncio.ensure_future(
            c.post(CHAT, json=chat("owner", stream=False), headers=owner))  # fmt: skip
        await asyncio.sleep(0.05)
        later = asyncio.ensure_future(
            c.post(CHAT, json=chat("job", stream=False), headers=background))  # fmt: skip
        await asyncio.sleep(0.1)
        assert model.chats == [], "the background request went before the owner's"
        working.set()
        assert (await within(first)).status_code == 200
        assert (await within(later)).status_code == 200
    sent = [json.loads(r.content)["messages"][-1]["content"] for r in model.chats]
    assert sent == ["owner", "job"]
    assert gate._owners == 0


APP = {"origin": "https://tauri.localhost"}


async def test_the_queue_route_counts_the_lane_and_never_names_a_login(
    door, owner_app, sharing, model
):
    async with talk(owner_app) as owner, talk(door) as guest:
        idle = await guest.get("/queue?model=model-a", headers=ANA | APP)
        owner_call = owner_chat(owner, "slow")
        await settle()
        waiting = asyncio.ensure_future(guest.post(CHAT, headers=ANA, json=chat()))
        await settle()
        ben = {"tailscale-user-login": "ben@example"}
        seen = await guest.get("/queue?model=model-a", headers=ben | APP)
        model.go.set()
        await within(owner_call)
        await within(waiting)

    assert idle.status_code == 200
    assert idle.json() == {"busy": False, "owner_requests": 0, "friend_answered": False,
                           "friends_waiting": 0}  # fmt: skip
    assert seen.json() == {"busy": True, "owner_requests": 1, "friend_answered": False,
                           "friends_waiting": 1}  # fmt: skip
    assert idle.headers["access-control-allow-origin"] == APP["origin"]
    assert "ana" not in seen.text


async def test_the_queue_route_refuses_without_a_guest_identity(door, sharing):
    async with talk(door) as guest:
        none = await guest.get("/queue?model=model-a", headers=APP)
        stranger = await guest.get("/queue?model=model-a",
                                   headers={"tailscale-user-login": "eve@example"} | APP)
        foreign = await guest.get("/queue?model=model-a",
                                  headers=ANA | {"origin": "https://evil.example"})
    assert (none.status_code, stranger.status_code, foreign.status_code) == (401, 403, 403)
    assert none.json()["error"]["code"] == "unauthenticated"


async def test_the_queue_shows_a_background_request_and_a_held_cloud_call(config, model):
    tokens = {GATEWAY: TOKEN, SURFACE: "surface-only-secret"}
    app = create_app(replace(config, tokens=tokens), httpx.AsyncClient(transport=model))
    auth = {"authorization": "Bearer surface-only-secret"}
    release, _ = await app.state.gate.background_start()
    app.state.ledger.over_cap(Caps(10, 10, 10), "t", 0.01, hold=True)
    async with talk(app) as c:
        busy = (await c.get("/v1/guests/queue", headers=auth)).json()
        release()
        app.state.ledger.release("t", 0.01)
        idle = (await c.get("/v1/guests/queue", headers=auth)).json()
    assert (busy["card"]["background"], busy["cloud_in_flight"]) == (True, 1)
    assert (idle["card"]["background"], idle["cloud_in_flight"]) == (False, 0)


async def test_the_scheduler_reads_only_whether_the_owner_holds_each_model(config, model, sharing):
    """The job runner starts no model job behind the owner (2026-12-14: a two-hour Red Team
    scan held the Tiiny and two jobs waited to their kill): it reads one flag per model, never
    a login."""
    sharing(background_wait="absolute")
    tokens = {GATEWAY: TOKEN, SURFACE: "surface-only-secret", "scheduler": "scheduler-secret"}
    app = create_app(replace(config, tokens=tokens), httpx.AsyncClient(transport=model))
    gate = app.state.gate
    auth = {"authorization": "Bearer scheduler-secret"}
    gate.enqueue_guest("ana@example")
    async with talk(app) as c:
        idle = await c.get("/v1/guests/queue", headers=auth)
        release = gate.owner_start()
        busy = (await c.get("/v1/guests/queue", headers=auth)).json()
        release()
        resting = (await c.get("/v1/guests/queue", headers=auth)).json()
        sharing(background_wait="turns")
        turns = (await c.get("/v1/guests/queue", headers=auth)).json()
    assert idle.json() == {"card": {"owner_holds": False}, "boxes": {}}
    assert "ana" not in idle.text
    assert busy["card"]["owner_holds"] is True
    assert resting["card"]["owner_holds"] is True  # within OWNER_HOLD_S of his last request
    assert turns["card"]["owner_holds"] is False  # under `turns` a job gets in between


async def test_a_model_listing_never_waits_at_the_gate_nor_counts_as_the_owner(
        config, model, sharing):
    """A GET runs no model. Queued as background work, the engine doctor's 2-second probe
    waited out the owner's hold and read the engine as unreachable (2026-12-26); counted as the
    owner's, every cockpit listing restarted that hold and cut the running background job."""
    sharing(background_wait="absolute")
    tokens = {GATEWAY: TOKEN, SURFACE: "surface-only-secret", "doctor": "doctor-secret"}
    app = create_app(replace(config, tokens=tokens), httpx.AsyncClient(transport=model))
    gate = app.state.gate
    gate.owner_start()()  # the owner's last call just ended: background work holds back now
    seen = gate._owner_seen
    async with talk(app) as c:
        listed = await asyncio.wait_for(
            c.get("/v1/models", headers={"authorization": "Bearer doctor-secret"}), 1)
        await c.get("/v1/models", headers={"authorization": "Bearer surface-only-secret"})
    assert listed.status_code == 200
    assert model.listed == 2
    assert gate._owner_seen == seen, "a listing is not the owner using the model"
    assert gate._owners == 0 and not gate._background


async def test_the_queue_says_when_the_cgroup_limits_cannot_be_set(config, model, monkeypatch):
    monkeypatch.setattr("context.guest_confine.limits_problem",
                        lambda: "the user manager does not delegate pids")
    tokens = {GATEWAY: TOKEN, SURFACE: "surface-only-secret"}
    app = create_app(replace(config, tokens=tokens), httpx.AsyncClient(transport=model))
    async with talk(app) as owner:
        seen = await owner.get(
            "/v1/guests/queue", headers={"authorization": "Bearer surface-only-secret"}
        )
    assert seen.json()["guest_sandbox_problem"] == "the user manager does not delegate pids"
