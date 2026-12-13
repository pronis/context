"""Background requests at a model's gate: held behind the owner's own requests and, as
`sharing.json` `background_yield` says, guests'; one at a time."""

from __future__ import annotations

import asyncio
import json

import pytest

from context.gate import Gate
from tests.test_guest_door import SHARING, settle

GUESTS = {"ana@example": {"daily_tokens": 10_000}}


@pytest.fixture
def sharing(sharing_file):
    def write(**changes) -> None:
        sharing_file.write_text(json.dumps({**SHARING, "guests": GUESTS, **changes}))

    write()
    return write


def start(gate: Gate) -> asyncio.Task:
    return asyncio.get_running_loop().create_task(gate.background_start())


async def test_background_waits_for_the_owner_then_goes(sharing):
    gate = Gate(poll_s=60)
    release_owner = gate.owner_start()
    waiting = start(gate)
    await settle()
    assert not waiting.done()
    release_owner()
    await settle()
    assert waiting.done()


async def test_by_default_background_waits_for_a_running_and_a_queued_guest(sharing):
    gate = Gate(poll_s=60)
    release_owner = gate.owner_start()
    ticket = gate.enqueue_guest("ana")
    waiting = start(gate)
    release_owner()
    await settle()
    assert ticket.ready.done(), "the guest goes before the background request"
    assert not waiting.done()
    gate.release_guest(ticket.cancel)
    await settle()
    assert waiting.done()


async def test_background_in_flight_holds_no_guest_by_default(sharing):
    gate = Gate(poll_s=60)
    release, _ = await gate.background_start()
    held = await asyncio.wait_for(gate.admit_guest("ana"), 1)
    gate.release_guest(held)
    release()


async def test_yielding_to_the_owner_only_goes_past_guests_and_holds_them(sharing):
    sharing(background_yield="owner")
    gate = Gate(poll_s=60)
    held = await gate.admit_guest("ana")
    release, _ = await asyncio.wait_for(gate.background_start(), 1)
    gate.release_guest(held)
    ticket = gate.enqueue_guest("ana")
    await settle()
    assert not ticket.ready.done(), "a guest waits behind it as behind an owner request"
    release()
    await settle()
    assert ticket.ready.done()


async def test_yielding_to_nobody_is_an_owner_request(sharing):
    sharing(background_yield="nobody")
    gate = Gate(poll_s=60)
    gate.owner_start()
    ticket = gate.enqueue_guest("ana")
    await asyncio.wait_for(gate.background_start(), 1)
    await asyncio.wait_for(gate.background_start(), 1)
    assert not ticket.ready.done()


@pytest.mark.parametrize("level", ["everyone", "owner"])
async def test_one_background_request_at_a_time(sharing, level):
    sharing(background_yield=level)
    gate = Gate(poll_s=60)
    release, _ = await gate.background_start()
    second = start(gate)
    await settle()
    assert not second.done()
    release()
    await settle()
    assert second.done()
    second.result()[0]()


async def test_a_lease_waits_for_a_background_request_in_flight(sharing):
    gate = Gate(poll_s=60)
    release, _ = await gate.background_start()
    leased = asyncio.Event()

    async def lease() -> None:
        async with gate.lease():
            leased.set()

    task = asyncio.get_running_loop().create_task(lease())
    await settle()
    assert not leased.is_set()
    release()
    await asyncio.wait_for(task, 1)


async def test_a_background_request_waits_while_a_lease_holds_the_card(sharing):
    gate = Gate(poll_s=60)
    async with gate.lease():
        waiting = start(gate)
        await settle()
        assert not waiting.done()
    await settle()
    assert waiting.done()


async def test_a_background_request_that_leaves_while_waiting_holds_nothing(sharing):
    gate = Gate(poll_s=60)
    release_owner = gate.owner_start()
    waiting = start(gate)
    await settle()
    waiting.cancel()
    await settle()
    release_owner()
    release, _ = await asyncio.wait_for(gate.background_start(), 1)
    release()


async def test_by_default_an_owner_request_cuts_nothing(sharing):
    gate = Gate(poll_s=60)
    release, cut = await gate.background_start()
    release_owner = gate.owner_start()
    assert not cut.is_set(), "owner_first is off unless sharing.json turns it on"
    release_owner()
    release()


async def test_an_owner_request_cuts_the_background_request_in_flight(sharing):
    sharing(owner_first=True)
    gate = Gate(poll_s=60)
    release, cut = await gate.background_start()
    assert not cut.is_set()
    release_owner = gate.owner_start()
    assert cut.is_set()
    release_owner()
    release()


async def test_the_background_mark_itself_does_not_cut_under_owner_yield(sharing):
    sharing(background_yield="owner", owner_first=True)
    gate = Gate(poll_s=60)
    release, cut = await gate.background_start()
    assert not cut.is_set(), "its own uncounted owner mark is not an owner request"
    gate.owner_start(counted=False)
    assert not cut.is_set(), "a mark taken early is not a call either"
    gate.owner_start()
    assert cut.is_set()
    release()


async def test_under_nobody_a_background_request_is_never_cut(sharing):
    sharing(background_yield="nobody", owner_first=True)
    gate = Gate(poll_s=60)
    release, cut = await gate.background_start()
    gate.owner_start()
    assert not cut.is_set()
    release()


async def test_an_owner_request_after_the_release_cuts_nothing(sharing):
    sharing(owner_first=True)
    gate = Gate(poll_s=60)
    release, cut = await gate.background_start()
    release()
    release()  # idempotent
    gate.owner_start()
    assert not cut.is_set()


@pytest.fixture
def hold(monkeypatch):
    monkeypatch.setattr("context.gate.OWNER_HOLD_S", 0.3)


async def test_under_turns_background_goes_right_after_an_owner_request(sharing, hold):
    sharing(background_wait="turns")
    gate = Gate(poll_s=60)
    release_owner = gate.owner_start()
    waiting = start(gate)
    release_owner()
    await settle()
    assert waiting.done(), "turns: it slips into the gap between an owner job's requests"


async def test_an_unknown_background_wait_reads_as_turns(sharing, hold):
    sharing(background_wait="whenever")
    gate = Gate(poll_s=60)
    gate.owner_start()()
    release, _ = await asyncio.wait_for(gate.background_start(), 0.2)
    release()


async def test_under_absolute_background_waits_out_the_hold_on_its_own(sharing, hold):
    sharing(background_wait="absolute")
    gate = Gate(poll_s=60)
    release_owner = gate.owner_start()
    waiting = start(gate)
    await settle()
    assert not waiting.done(), "an owner request is in flight"
    release_owner()
    await settle()
    assert not waiting.done(), "the owner's job may send its next request any moment"
    release, _ = await asyncio.wait_for(waiting, 2)  # woken by the hold's own timer
    release()


async def test_absolute_without_any_owner_request_waits_for_nothing(sharing, hold):
    sharing(background_wait="absolute")
    gate = Gate(poll_s=60)
    release, _ = await asyncio.wait_for(gate.background_start(), 0.2)
    release()


async def test_an_owner_request_during_the_hold_restarts_it(sharing, hold):
    sharing(background_wait="absolute")
    gate = Gate(poll_s=60)
    gate.owner_start()()
    waiting = start(gate)
    await asyncio.sleep(0.2)
    release_owner = gate.owner_start()  # the job's next piece, inside the hold
    await asyncio.sleep(0.15)
    release_owner()
    await asyncio.sleep(0.2)
    assert not waiting.done(), "0.35 s after the first end, but only 0.2 s after the last"
    release, _ = await asyncio.wait_for(waiting, 2)
    release()


async def test_absolute_does_not_hold_back_under_nobody(sharing, hold):
    sharing(background_wait="absolute", background_yield="nobody")
    gate = Gate(poll_s=60)
    gate.owner_start()()
    await asyncio.wait_for(gate.background_start(), 0.2)


async def test_an_owner_request_behind_a_lease_still_holds_background_back(sharing, hold):
    sharing(background_wait="absolute")
    gate = Gate(poll_s=60)
    leased, done = asyncio.Event(), asyncio.Event()

    async def holder():
        async with gate.lease():
            leased.set()
            await done.wait()

    task = asyncio.create_task(holder())
    await leased.wait()
    waiting = start(gate)  # no owner request yet: past the hold, waiting on the lease
    await settle()
    gate.owner_start()()  # the owner's job sends a piece while the lease holds the card
    done.set()
    await task
    await settle()
    assert not waiting.done(), "the lease ended right after an owner request: the hold starts again"
    release, _ = await asyncio.wait_for(waiting, 2)
    release()


def test_a_coding_request_is_background_even_unmarked():
    """A coding-lane run on code older than its priority mark still says `x-pronis-kind: code`,
    which only the lane and scheduled jobs send: it waits behind the owner all the same."""
    from context.gate import is_background

    assert is_background({"x-pronis-kind": "code"}, "surface")
    assert is_background({"x-pronis-kind": "Code "}, "surface")
    # the owner's own research asks
    assert not is_background({"x-pronis-kind": "research"}, "surface")
    assert not is_background({}, "surface")


def test_only_a_person_principal_or_the_owner_mark_counts_as_a_person():
    """A request counts as the owner only by intent: a principal a person drives (the cockpit,
    the phone, Jarvis, the owner's door) or `x-pronis-priority: owner`. Anything else waits as
    background, so a caller whose mark is lost (the lane's omp, 2026-12-12) never passes as him."""
    from context.gate import is_background

    # `redteam`: a scan he starts from the Red Team addon (its terminal or Talk), never a bench.
    people = ("surface", "cockpit", "phone", "gateway", "jarvis", "research", "redteam")
    for who in (*people, "tailnet:someone@github"):
        assert not is_background({}, who), who
        assert is_background({"x-pronis-priority": "background"}, who), who
    for who in ("omp", "claude-code", "evals", "scheduler", "a-new-caller", None):
        assert is_background({}, who), who
    assert not is_background({"x-pronis-priority": "owner"}, "omp")  # his own omp terminal
    assert not is_background({"x-pronis-priority": "Owner "}, "claude-code")
    assert is_background({"x-pronis-priority": "owner", "x-pronis-kind": "code"}, "omp")
