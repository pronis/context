"""Who holds a model, and in what order guests wait for it.

One gate per model: this card's, and one per box (`boxes.py`). Owner requests are never
held here: the model server queues them itself in arrival order (llama-server `-np 1`; a
Tiiny sends a second request behind the first, seen 2026-11-08). The gate decides when a
guest request is sent: one guest at a time, logins taking turns, and behind the owner as
`sharing.json` `priority` says: `strict`, never while an owner request is in flight, or
`turns`, also after `guest_turn_after` owner requests started while a guest waited.

A background request (`x-pronis-priority: background`, sent by the owner's scheduled jobs) is
held here before it is sent, one at a time, behind whom `sharing.json` `background_yield`
says: `everyone` (no owner request in flight, no guest running or waiting), `owner` (no owner
request in flight; guests wait behind it as behind one), or `nobody` (an owner request). A
running one is cut when an owner request arrives, only while `sharing.json` `owner_first` is
true (D.166; off unless the owner turns it on): `background_start` hands back an event that
`owner_start` sets, and the box lane closes the upstream call on it and answers 503
`owner_first`. Under `nobody` a background request is an owner request and is never cut.
Under `sharing.json` `background_wait` `absolute` a background request also waits until no owner
request has started or ended for `OWNER_HOLD_S`, so an owner job made of many requests finishes
before background work gets a turn between them; `turns` (the default) lets it in at once.
A box request from the `evals` or `scheduler` principal is background without the header,
since a bench sent none and held the box for hours (2026-11-26).

A lease (`lease`) takes the whole card for work that needs the model unloaded: it waits for
every request in flight to end, holds back new ones (`clear` for the owner's, the queue for
guests') while it is held, and lets them go on release.

A box's gate also holds its `Pace`: whoever the marks above let through, the box itself
answers one request at a time, then rests (`Pace.take`). The Tiiny dropped off USB twice on
2026-11-12, each time after about 15 minutes of two to four owner requests in flight with no
gap between them, and was hot to the touch.
"""

from __future__ import annotations

import asyncio
import itertools
import time
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

PRIORITY_STRICT = "strict"
PRIORITY_TURNS = "turns"
OWNER = "owner"
PRIORITY_HEADER = "x-pronis-priority"
KIND_HEADER = "x-pronis-kind"
CODE_KIND = "code"
BACKGROUND = "background"
YIELD_EVERYONE = "everyone"
YIELD_OWNER = "owner"
YIELD_NOBODY = "nobody"
WAIT_TURNS = "turns"
WAIT_ABSOLUTE = "absolute"
# Under `absolute`, how long the owner must have sent nothing before a background request goes.
# A sequential owner job (a meeting worker transcribing locally between pieces) leaves gaps of
# seconds to a minute between its requests; two minutes spans them.
OWNER_HOLD_S = 120.0
# How often a guest's waiting model swap looks again whether the owner has left the box.
SWAP_POLL_S = 5.0
# The principals a person drives: the cockpit, the phone, Jarvis's turns, a research run (one
# runs only when a person asks, from the cockpit or Jarvis). The owner's door
# (`tailnet:<login>`) is his too. Any other principal counts as him only when it sends
# `x-pronis-priority: owner`: the lane's omp lost its background mark once and, counted as
# him by default, skipped every rest until the Tiiny owed four hours (2026-12-12). `redteam`
# is a scan he starts from the Red Team addon: on `evals` it waited behind the lane as a bench.
PERSON_PRINCIPALS = frozenset(
    {"surface", "cockpit", "phone", "gateway", "jarvis", "research", "redteam"})
DOOR_PREFIX = "tailnet:"


def is_background(headers, who: str | None) -> bool:
    """Whether a request waits as a background job. It does when its headers ask, when it is
    coding work (only the coding lane and scheduled jobs send `x-pronis-kind: code`), and
    unless a person sent it on purpose: a principal in `PERSON_PRINCIPALS`, the owner's door,
    or `x-pronis-priority: owner`."""
    priority = headers.get(PRIORITY_HEADER, "").strip().lower()
    if priority == BACKGROUND or headers.get(KIND_HEADER, "").strip().lower() == CODE_KIND:
        return True
    if priority == OWNER:
        return False
    return not (who in PERSON_PRINCIPALS or (who or "").startswith(DOOR_PREFIX))


def _guests():
    # Imported when called: guests imports this module for the door's gate.
    from context import guests

    return guests


class Pace:
    """One request at a time on a box, in arrival order, and a rest after each one.

    The rest is `pause_s`, or `rest_ratio` times as long as the box worked when that is
    longer: at 1.0 the box rests as long as it worked, so it is busy at most half the time.
    Owner, background, guest and voice requests all take it, so no caller's load adds to
    another's. Release never awaits, as the gate's do.

    A person waiting (the owner or a guest, `person`) waits only part of the rest: `ratio`
    of it, at most `most` seconds, never less than the pause, and nothing at all right after
    another person's request while the box has worked under `run` seconds since it last rested,
    so one turn's calls run back to back and its rest comes after them; they go ahead of background
    requests still resting, and what they skipped is added to the rest after their request.
    That added part is owed before background work only: the next person waits a share of the
    last request's own rest, never of rest an earlier person already skipped. What is owed is at
    most the longest single rest among those skipped, so a run of person requests never piles up
    more than one rest.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic, rest_until: float = 0.0,
                 on_rest: Callable[[float], None] | None = None) -> None:
        """`rest_until` (epoch seconds) is a rest a previous run started; `on_rest` is told
        each new rest's end, in epoch seconds, to keep it across a restart."""
        self._clock = clock
        self._busy = False
        self._free_at = clock() + max(0.0, rest_until - time.time())
        self._rest_from = clock()  # when the rest under way began
        self._own = self._free_at - self._rest_from  # the last request's rest, nothing carried
        self._pause = 0.0  # the shortest rest the last release asked for
        self._carried = 0.0  # rest a person skipped, owed after their request
        self._holder_person = False  # the request holding the box is a person's
        self._person_last = False  # the last request that worked was a person's
        self._run_from = clock()  # when the box last began working after a rest
        self._longest = self._own  # the longest single rest since the box last rested in full
        self._on_rest = on_rest
        self._waiting: deque[tuple[asyncio.Future[float], tuple[float, ...] | None]] = deque()
        self._timer: asyncio.TimerHandle | None = None

    def _person_at(self, ratio: float, most: float, run: float = float("inf")) -> float:
        # The rest belongs after a person's run of calls, not inside it; a run past `run`
        # seconds rests once (the Tiiny dropped off USB after 15 minutes without a gap).
        if self._person_last and self._rest_from - self._run_from < run:
            return self._rest_from
        return min(self._free_at, self._rest_from + max(self._pause, min(self._own * ratio, most)))

    def _next(self) -> None:
        if self._busy:
            return
        self._waiting = deque(w for w in self._waiting if not w[0].done())  # left while waiting
        if not self._waiting:
            return
        now = self._clock()
        pick, wake = None, self._free_at
        if now >= self._free_at:
            pick = self._waiting[0]
        else:
            person = next((w for w in self._waiting if w[1] is not None), None)
            if person is not None:
                at = self._person_at(*person[1])  # type: ignore[misc]
                if now >= at:
                    pick = person
                wake = min(wake, at)
        if pick is None:
            if self._timer is not None:
                self._timer.cancel()
            self._timer = asyncio.get_running_loop().call_later(wake - now, self._wake)
            return
        self._waiting.remove(pick)
        self._busy = True
        # Owed rest never compounds past one rest: back-to-back person requests each skipping
        # the last one's rest grew it past four hours, and the box then took no call (2026-12-12).
        self._carried = min(max(0.0, self._free_at - now), self._longest)
        if now >= self._free_at:  # the box rested in full: a new run of work starts
            self._run_from = now
        self._holder_person = pick[1] is not None
        pick[0].set_result(now)

    def _wake(self) -> None:
        self._timer = None
        self._next()

    async def take(
        self, pause_s: float = 0.0, rest_ratio: float = 0.0, front: bool = False,
        person: tuple[float, ...] | None = None, rest_max: float = float("inf"),
    ) -> Callable[..., None]:
        """Wait for the box, then hold it; the returned release is idempotent and starts the
        rest. Settings come from the caller per request, so an edit applies to the next one.
        `front` goes ahead of those already waiting: a guest the gate let in, whose turn the
        owner requests queued here would otherwise take back. `person` is (ratio, most): see
        the class. No rest runs past `rest_max` seconds, a saved one included."""
        self._free_at = min(self._free_at, self._clock() + rest_max)
        waiter: asyncio.Future[float] = asyncio.get_running_loop().create_future()
        if front:
            self._waiting.appendleft((waiter, person))
        else:
            self._waiting.append((waiter, person))
        self._next()
        try:
            started = await waiter
        except BaseException:
            if waiter.done() and not waiter.cancelled():
                started = waiter.result()  # let in just as it left: give the box back
                self._release(started, pause_s, rest_ratio, rest_max)
            else:
                waiter.cancel()
                self._next()
            raise
        released = False

        def release(worked: bool = True) -> None:
            nonlocal released
            if not released:
                released = True
                if worked:
                    self._release(started, pause_s, rest_ratio, rest_max)
                else:  # nothing was sent: the rest it waited out still stands
                    self._busy = False
                    self._carried = 0.0
                    self._next()

        return release

    def _release(self, started: float, pause_s: float, rest_ratio: float,
                 rest_max: float = float("inf")) -> None:  # fmt: skip
        now = self._clock()
        self._own = min(max(pause_s, (now - started) * rest_ratio), rest_max)
        self._longest = max(self._longest, self._own) if self._carried else self._own
        self._free_at = now + min(self._own + self._carried, rest_max)
        self._rest_from, self._pause, self._carried = now, pause_s, 0.0
        self._person_last = self._holder_person
        self._busy = False
        if self._on_rest is not None:
            self._on_rest(time.time() + self._free_at - now)
        self._next()

    def snapshot(self) -> dict:
        return {"busy": self._busy, "waiting": sum(not w.done() for w, _ in self._waiting),
                "rest_s": max(0.0, round(self._free_at - self._clock(), 1))}  # fmt: skip


@dataclass(eq=False)
class Ticket:
    """One guest request waiting for the model, then holding it."""

    login: str
    seq: int
    ready: asyncio.Future[None]
    cancel: asyncio.Event = field(default_factory=asyncio.Event)
    turn: bool = False  # sent on its turn past the owner, so an owner request does not cut it
    # Needs another model than the box runs, asked at each look since the box's model may change
    # while it waits: waits while a job holds the box.
    swap: Callable[[], bool] = lambda: False
    # Seconds until the owner has left the box alone long enough for this swap; 0 is now.
    owner_wait: Callable[[], float] | None = None

    def waits_owner(self) -> bool:
        return self.owner_wait is not None and self.owner_wait() > 0


class Gate:
    """Owner requests in flight, and the guests waiting behind them.

    Shared by both apps. Release never awaits: it runs in a stream's `finally`, where a
    cancelled client disconnect would raise at any await and leak the mark forever.
    """

    def __init__(self, poll_s: float | None = None) -> None:
        self._owners = 0
        self._owner_seen = float("-inf")  # loop time an owner request last started or ended
        self._background = False  # a background request in flight
        self._background_cut: asyncio.Event | None = None  # set when an owner request arrives
        self._running: Ticket | None = None
        self._queue: list[Ticket] = []
        self._seq = itertools.count()
        self._served: dict[str, int] = {}  # login -> when it last ran, for taking turns
        self._streak = 0  # owner requests started since a guest last ran, while one waited
        self._poll_s = _guests().GPU_POLL_S if poll_s is None else poll_s
        self._watch: asyncio.Task[None] | None = None
        self._leased = False
        self._busy_until: float | None = None  # epoch seconds, a long job's declared end
        self._busy_label = ""
        self._busy_models: frozenset[str] | None = None  # what the job needs; None: not said
        self._waiters: list[asyncio.Future[None]] = []  # woken at every change, they re-check
        self._held_until: float | None = None  # epoch seconds: a job's cell runs (`hold`)
        self._held_timer: asyncio.TimerHandle | None = None
        self._swap_timer: asyncio.TimerHandle | None = None
        self.pace = Pace()

    @property
    def _cancel(self) -> asyncio.Event | None:
        return self._running.cancel if self._running is not None else None

    async def gpu_busy(self) -> bool:
        """Another program is on the card and the owner lets that hold guests back."""
        guests = _guests()
        sharing = guests.read_sharing()
        return sharing.gpu_yield and bool(await guests._card_users(sharing))

    async def watch_card(self, unload: Callable[[], Awaitable[None]]) -> None:
        """Unload the model when another program takes the card, once per stretch of play:
        whatever loads it again meanwhile (the owner asking) stays loaded. An answer in
        flight ends first; under `stop` a guest's is cut by `_yield_to_gpu`."""
        guests = _guests()
        playing = False
        while True:
            await asyncio.sleep(self._poll_s)
            sharing = guests.read_sharing()
            if not (sharing.gpu_unload and await guests._card_users(sharing)):
                playing = False
            elif not playing and not self._owners and self._cancel is None:
                playing = True
                await unload()

    async def _yield_to_gpu(self, held: asyncio.Event) -> None:
        """Under `stop`, cut the running guest answer once another program takes the card."""
        guests = _guests()
        while self._cancel is held:
            await asyncio.sleep(self._poll_s)
            stop = guests.read_sharing().policy == guests.POLICY_STOP
            if self._cancel is held and stop and await self.gpu_busy():
                held.set()
                return

    def owner_start(self, counted: bool = True) -> Callable[[], None]:
        """Mark an owner request to the model in flight; the release is idempotent. A mark
        taken early for a request that marks itself again later is not `counted` as a call."""
        guests = _guests()
        self._owners += 1
        if counted:
            self._owner_seen = asyncio.get_running_loop().time()
        if counted and self._background_cut is not None:
            self._background_cut.set()
        if counted and self._due():
            self._streak += 1
        running = self._running
        if running is not None and not running.turn and \
                guests.read_sharing().policy == guests.POLICY_STOP:  # fmt: skip
            running.cancel.set()
        self._pump()  # this call may be the one that makes a waiting guest's turn
        released = False

        def release() -> None:
            nonlocal released
            if released:
                return
            released = True
            self._owners -= 1
            if counted:
                self._owner_seen = asyncio.get_running_loop().time()
            self._pump()

        return release

    @asynccontextmanager
    async def owner(self) -> AsyncIterator[None]:
        release = self.owner_start()
        try:
            yield
        finally:
            release()

    def _turns_after(self) -> int | None:
        sharing = _guests().read_sharing()
        return sharing.guest_turn_after if sharing.priority == PRIORITY_TURNS else None

    def _due(self) -> list[Ticket]:
        """The waiting guests who hold others back: a swap that waits for the owner to leave
        the box may wait for hours, and no job or cell waits behind it."""
        return [t for t in self._queue if not t.waits_owner()]

    def order(self) -> list[Ticket]:
        """The waiting guests in the order they will go: each login's first request, the
        login that ran longest ago first, then each login's second, and so on."""
        rank: dict[Ticket, int] = {}
        count: dict[str, int] = {}
        for ticket in self._queue:
            rank[ticket] = count.get(ticket.login, 0)
            count[ticket.login] = rank[ticket] + 1
        return sorted(self._queue,
                      key=lambda t: (rank[t], self._served.get(t.login, -1), t.seq))  # fmt: skip

    async def _until(self, ready: Callable[[], bool]) -> None:
        while not ready():
            waiter = asyncio.get_running_loop().create_future()
            self._waiters.append(waiter)
            try:
                await waiter
            finally:
                if waiter in self._waiters:
                    self._waiters.remove(waiter)

    async def _owner_quiet(self) -> None:
        """Wait until no owner request is in flight and none has started or ended for
        `OWNER_HOLD_S`: the owner's whole job goes first (`background_wait` `absolute`). The
        hold ends on a timer, not on an event, so it pumps the waiters itself."""
        loop = asyncio.get_running_loop()
        while True:
            await self._until(lambda: not self._owners)
            left = self._owner_seen + OWNER_HOLD_S - loop.time()
            if left <= 0:
                return
            seen = self._owner_seen
            timer = loop.call_later(left, self._pump)
            try:
                await self._until(lambda seen=seen: bool(
                    self._owners or self._owner_seen != seen
                    or loop.time() >= seen + OWNER_HOLD_S))  # fmt: skip
            finally:
                timer.cancel()

    async def background_start(self) -> tuple[Callable[[], None], asyncio.Event]:
        """Wait for a background request's turn, then mark it in flight: the release, which is
        idempotent, and an event an owner request sets while it runs, for the caller to cut
        the call on. Under `nobody` it is an owner request and the event is never set."""
        sharing = _guests().read_sharing()
        level = sharing.background_yield
        if level == YIELD_NOBODY:
            await self.clear()
            return self.owner_start(), asyncio.Event()
        absolute = sharing.background_wait == WAIT_ABSOLUTE
        loop = asyncio.get_running_loop()
        while True:
            if absolute:
                await self._owner_quiet()
            if level == YIELD_OWNER:
                # The owner mark it takes keeps the next background request out too.
                await self._until(lambda: not self._leased and not self._owners)
            else:
                await self._until(
                    lambda: not self._leased and not self._owners and not self._background
                    and self._running is None and not self._due()
                )  # fmt: skip
            # An owner request that came and went during that wait (behind a lease or a guest)
            # starts the hold again; nothing awaits between this check and taking the box.
            if not absolute or loop.time() >= self._owner_seen + OWNER_HOLD_S:
                break
        self._background = True
        cut = asyncio.Event()
        self._background_cut = cut if sharing.owner_first else None
        release_owner = self.owner_start(counted=False) if level == YIELD_OWNER else None
        released = False

        def release() -> None:
            nonlocal released
            if released:
                return
            released = True
            self._background = False
            self._background_cut = None
            if release_owner is not None:
                release_owner()  # pumps
            else:
                self._pump()

        return release, cut

    async def clear(self) -> None:
        """Owner requests call this before `owner_start`: wait while a lease holds the card."""
        await self._until(lambda: not self._leased)

    @asynccontextmanager
    async def lease(self) -> AsyncIterator[None]:
        """The whole card, once no owner or guest request is in flight. Guests stay queued and
        owner requests wait in `clear` until the block ends; release never awaits."""
        await self._until(lambda: not self._leased)
        self._leased = True
        try:
            await self._until(
                lambda: not self._owners and self._running is None and not self._background
            )
            yield
        finally:
            self._leased = False
            self._pump()

    def _pump(self) -> None:
        waiters, self._waiters = self._waiters, []
        for waiter in waiters:
            if not waiter.done():
                waiter.set_result(None)
        if self._swap_timer is not None:
            self._swap_timer.cancel()
            self._swap_timer = None
        if len(self._due()) < len(self._queue):
            # Nothing calls when the owner has been quiet long enough, or his models are back.
            self._swap_timer = asyncio.get_running_loop().call_later(SWAP_POLL_S, self._pump)
        if self._leased or self._running is not None or not self._queue:
            return
        after = self._turns_after()
        turn = after is not None and self._streak >= after
        if self._owners and not turn:
            return
        held = self.held()
        ready = [t for t in self.order() if not (held and t.swap()) and not t.waits_owner()]
        if not ready:
            return
        ticket = ready[0]
        self._queue.remove(ticket)
        self._running = ticket
        ticket.turn = bool(self._owners)
        self._served[ticket.login] = ticket.seq
        self._streak = 0
        self._watch = asyncio.get_running_loop().create_task(self._yield_to_gpu(ticket.cancel))
        ticket.ready.set_result(None)

    def enqueue_guest(self, login: str = "", swap: Callable[[], bool] = lambda: False,
                      owner_wait: Callable[[], float] | None = None) -> Ticket:  # fmt: skip
        """Join the queue; `admitted` waits for the turn. A `swap` ticket also waits while a
        job holds the box (`hold`), and while `owner_wait` says the owner uses it."""
        ticket = Ticket(login, next(self._seq), asyncio.get_running_loop().create_future(),
                        swap=swap, owner_wait=owner_wait)  # fmt: skip
        self._queue.append(ticket)
        self._pump()
        return ticket

    async def admitted(self, ticket: Ticket, timeout: float | None = None) -> asyncio.Event:
        """Wait for the ticket's turn, then hold the model. The returned event fires when the
        owner needs it back under `stop`. Raises TimeoutError past `timeout`, out of the queue."""
        try:
            await asyncio.wait_for(asyncio.shield(ticket.ready), timeout)
        except BaseException:
            # Gone or timed out while queued, or let in just as it left: either way, not held.
            self.leave(ticket)
            raise
        return ticket.cancel

    async def admit_guest(self, login: str = "", timeout: float | None = None) -> asyncio.Event:
        return await self.admitted(self.enqueue_guest(login), timeout)

    def leave(self, ticket: Ticket) -> None:
        """Out of the queue, or the model given back if the ticket already holds it."""
        if ticket in self._queue:
            self._queue.remove(ticket)
        elif self._running is ticket:
            self.release_guest(ticket.cancel)

    def release_guest(self, held: asyncio.Event) -> None:
        """Give back the hold `admitted` returned. Only that hold: a late second release
        must not free the model from the next guest admitted in between."""
        if self._cancel is not held:
            return
        self._running = None
        if self._watch is not None:
            self._watch.cancel()
            self._watch = None
        self._pump()

    def ahead(self, ticket: Ticket) -> int:
        """Requests before this one: owner requests and a guest in flight, guests ahead."""
        if ticket not in self._queue:
            return 0
        return self._owners_before(ticket) + (self._running is not None) \
            + self.order().index(ticket)

    def _owners_before(self, ticket: Ticket | None) -> int:
        """Owner requests ahead; the owner counts as one while a swap waits for him to leave
        the box, so the friend's app says why it waits."""
        return self._owners or int(ticket is not None and ticket.waits_owner())

    def declare_busy(self, until: float | None, label: str = "",
                     models: Iterable[str] | None = None) -> None:
        """A long job (a bench chain, a rerun) states when it expects to free this model, as
        epoch seconds; None clears it. It is only ever that declared end: nothing estimates
        one, and a time in the past reads as none (`busy_until`). `models` are the ones the
        job will run there; a job that names none may need any (`busy_needs`)."""
        self._busy_until, self._busy_label = until, label if until is not None else ""
        self._busy_models = frozenset(models) if until is not None and models is not None \
            else None

    def held(self) -> bool:
        """A job's cell runs on this box: a guest who needs another model waits for the gap."""
        return self._held_until is not None and self._held_until > time.time()

    async def hold(self, until: float | None) -> None:
        """A job (a bench) holds the box for one cell, until it clears the hold (None) or
        `until` (epoch seconds) passes, so a killed job frees it by itself. A new hold waits
        until every guest who was waiting for a model swap has had its answer: that is the gap
        between two cells, and the next cell starts after it."""
        if until is not None:
            await self._until(lambda: not any(t.swap() for t in self._due())
                              and not (self._running is not None and self._running.swap()))
        self._held_until = until
        if self._held_timer is not None:
            self._held_timer.cancel()
            self._held_timer = None
        if until is not None:
            loop = asyncio.get_running_loop()
            self._held_timer = loop.call_later(max(0.0, until - time.time()), self._pump)
        self._pump()

    def busy_needs(self, model: str) -> bool:
        """Whether the declared job may need `model`: always while it named no models."""
        if self.busy_until() is None:
            return False
        return self._busy_models is None or model in self._busy_models

    def busy_until(self) -> float | None:
        """The declared end in epoch seconds while it is in the future, else None: the
        declaration expires by itself."""
        if self._busy_until is not None and self._busy_until > time.time():
            return self._busy_until
        return None

    def _declared(self) -> dict:
        end = self.busy_until()
        return {} if end is None else {"busy_until": end}

    def owner_holds(self) -> bool:
        """Whether a background request sent now would wait for the owner: one of his is in
        flight, or under `background_wait` `absolute` one started or ended under
        `OWNER_HOLD_S` ago. The job runner reads it to start no model job behind him."""
        sharing = _guests().read_sharing()
        if sharing.background_yield == YIELD_NOBODY:
            return False
        if self._owners:
            return True
        # loop.time() is time.monotonic() on asyncio's default loop
        held_until = self._owner_seen + OWNER_HOLD_S
        return sharing.background_wait == WAIT_ABSOLUTE and time.monotonic() < held_until

    def snapshot(self) -> dict:
        """Who holds the model and who waits, by login; never what they asked. Owner-only: the
        declared job's label is here and never on the guest door."""
        return {
            "owner_requests": self._owners,
            "background": self._background,
            "running": self._running.login if self._running is not None else None,
            "waiting": [t.login for t in self.order()],
            **({"busy_label": self._busy_label} if self.busy_until() is not None else {}),
            **self._declared(),
            # A job's cell holds the box (`hold`), and the guests waiting for the gap after it.
            **({"held_until": self._held_until} if self.held() else {}),
            **({"gap_waiting": n} if (n := sum(t.swap() for t in self._queue)) else {}),
        }

    def load(self) -> dict:
        """How busy this gate is, as the door tells another of the owner's boxes choosing where
        to send a job: `running` is 1 while the owner or a guest holds the model, else 0;
        `queued` the guests waiting. Counts only."""
        held = self._owners > 0 or self._running is not None
        return {"running": int(held), "queued": len(self.order()), **self._declared()}

    def counts(self, ticket: Ticket | None = None) -> dict:
        """What a waiting friend may be told: numbers and one flag, never a login. With a
        ticket, `friends_ahead` is the friends in front of it; without, all those waiting."""
        waiting = self.order()
        return {
            "owner_requests": self._owners_before(ticket),
            "friend_answered": self._running is not None,
            "friends_ahead": waiting.index(ticket) if ticket in waiting else len(waiting),
            **self._declared(),  # `busy_until` (epoch s): only while a declared end is ahead
        }

    @asynccontextmanager
    async def guest(self, login: str = "") -> AsyncIterator[asyncio.Event]:
        cancel = await self.admit_guest(login)
        try:
            yield cancel
        finally:
            self.release_guest(cancel)
