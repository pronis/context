"""Background requests at a model's gate: held behind the owner's own requests and, as
`sharing.json` `background_yield` says, guests'; one at a time."""

from __future__ import annotations

import asyncio
import json

import pytest

from pronis_context.gate import Gate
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
