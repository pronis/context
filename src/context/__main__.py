"""`pronis-context` — run the proxy on :18701 and the guest door on 127.0.0.1:18710, and on
`PRONIS_WEB_PORT` too when the browser site is set up (D.209)."""

from __future__ import annotations

import asyncio
import logging
import resource
import signal
import socket
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import uvicorn
from uvicorn.protocols.http.auto import AutoHTTPProtocol

from context import guest_confine
from context.app import create_app
from context.config import Config, ConfigError
from context.guests import confined_door, create_guest_app, web_door
from context.own import OwnerDoor


class _QuietServer(uvicorn.Server):
    """Signals are `run_both`'s. uvicorn's own capture re-raises SIGTERM once a server ends,
    which killed the process before the door could drain its chats."""

    #: Sockets bound before serving: the door listens on its tailnet port and the web port.
    sockets: list[socket.socket] | None = None

    @contextmanager
    def capture_signals(self) -> Iterator[None]:
        yield

    async def serve(self, sockets: list[socket.socket] | None = None) -> None:
        await super().serve(sockets or self.sockets)


class _UnloggedProtocol(AutoHTTPProtocol):  # type: ignore[misc, valid-type]
    """No access line: each would be a time and the friend's tailnet address, a record of their
    activity the door promises not to keep (docs/sharing.md). `access_log=False` is not enough:
    it empties the process-wide `uvicorn.access` logger, which the owner's server then fills
    again, and every connection logs whenever that logger has a handler."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.access_log = False
        self._headers_due: asyncio.TimerHandle | None = None

    # uvicorn has no header timeout: a guest's sandboxed program reaching the confined port could
    # hold connections half-sent for ever, each a file descriptor the owner's proxy shares.
    def _await_headers(self, waiting_on) -> None:
        """Close the connection unless a request after `waiting_on` began within HEADER_S.
        A websocket upgrade hands the transport to another protocol: then nothing waits."""
        if self._headers_due is not None:
            self._headers_due.cancel()

        def due() -> None:
            if self.cycle is waiting_on and self.transport.get_protocol() is self:
                self.transport.close()

        self._headers_due = self.loop.call_later(HEADER_S, due)

    def connection_made(self, transport) -> None:  # type: ignore[override]
        super().connection_made(transport)
        self._await_headers(None)

    def on_response_complete(self) -> None:
        done = self.cycle  # a pipelined request starts its own cycle inside super()
        super().on_response_complete()
        if not self.transport.is_closing():
            self._await_headers(done)

    def connection_lost(self, exc) -> None:
        if self._headers_due is not None:
            self._headers_due.cancel()
        super().connection_lost(exc)


#: Seconds a door connection may take to send a request's headers.
HEADER_S = 30.0

#: Seconds a stop waits for open requests before cancelling them. The cockpit's backend holds
#: `/v1/chat/reasoning` open forever, so uvicorn's default (wait for all) never finished a stop:
#: systemd killed every restart after 90 s, and the cockpit lost its box models meanwhile.
GRACE_S = 5


#: Seconds a stop waits for model calls in flight (`calls_in_flight`) before it closes the owner's
#: server. Under the unit's TimeoutStopSec, with room for the door's own drain beside it.
OWNER_DRAIN_S = 60.0
DRAIN_POLL_S = 0.25


def calls_in_flight(app) -> bool:
    """Whether a model call is running or held on any lane (the card's, a box's) or in the cloud,
    or a coding session's memory call, whose page write pulls and pushes: what a stop would cut.
    Reads only the counts, never what was asked."""
    from context.boxes import read_boxes

    lanes = [app.state.gate, *(app.state.boxes.gate(name) for name in read_boxes())]
    if app.state.boxes.tidying():  # a box would be left without the models it ran
        return True
    return app.state.memory_slots.borrowed_tokens > 0 or app.state.ledger.in_flight() > 0 or any(
        (s := lane.snapshot())["owner_requests"] or s["background"] or s["running"]
        for lane in lanes)


def owner_config(app, host: str, port: int) -> uvicorn.Config:
    # lifespan off: `run_both` runs the app's lifespan around both servers.
    return uvicorn.Config(app, host=host, port=port, log_level="info", lifespan="off",
                          timeout_graceful_shutdown=GRACE_S)


def door_config(app, port: int, drain_s: float = GRACE_S) -> uvicorn.Config:
    """The door's stop is `drain_s`, not GRACE_S: a guest's chat runs longer than 5 s, and a
    restart cut it. The door holds no stream that never ends, so an idle door still stops at
    once; `Config.door_drain_s` sets the limit, which the unit's TimeoutStopSec must exceed."""
    return uvicorn.Config(app, host="127.0.0.1", port=port, log_level="info",
                          http=_UnloggedProtocol, timeout_graceful_shutdown=drain_s)


def listen(port: int, what: str) -> socket.socket | None:
    """A loopback listener for `what`, or None, with one warning, when the port is taken."""
    try:
        return socket.create_server(("127.0.0.1", port))
    except OSError as exc:
        logging.getLogger("context").warning(
            "%s is not served: port %d: %s; the rest of context runs without it", what, port, exc)
        return None


def confined_listener(port: int) -> socket.socket | None:
    """The listener guest programs reach, or None; then every guest program is refused, since
    whatever holds the port would get each engine's key."""
    if not 0 < port < 65536:  # 0 would bind any free port while every engine's config names :0
        guest_confine.door_missing = f"PRONIS_CONFINED_PORT={port} is not a port, so the guest" \
                                     " programs have no door"
        return None
    sock = listen(port, "the guest programs' door")
    if sock is None:
        guest_confine.door_missing = f"port {port}, the guest programs' door, is held by another" \
                                     " program"
    return sock


async def serve(config: Config) -> None:
    # A guest's program can still send a body slowly, a descriptor each; at the default 1024
    # that also starves the owner's proxy, which shares this process.
    _, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    wanted = 65536 if hard == resource.RLIM_INFINITY else min(hard, 65536)
    resource.setrlimit(resource.RLIMIT_NOFILE, (wanted, hard))
    app = create_app(config)
    # Same gate and client as the owner's app: the door sees the owner's requests through
    # the one, and reaches the model, with the llama key, through the other.
    owner = OwnerDoor(config, app.state.gate, app.state.client, app.state.boxes,
                      app.state.tailnet, app.state.own)
    guests = create_guest_app(config, app.state.gate, app.state.client, boxes=app.state.boxes,
                              owner=owner)  # fmt: skip
    # Each extra listener is optional to the service: a port someone else holds costs that
    # listener, never the model proxy.
    web = listen(config.web_port, "the web door") if config.web_port else None
    confined = confined_listener(config.confined_port)
    if web:
        guests = web_door(guests, config.web_port, config.web_origin, owner,
                          config.web_door_secret, google=config.google_on,
                          sign_ins_per_login=config.web_google_sign_ins_per_login,
                          devices=app.state.devices, body_seconds=config.web_app_body_seconds)
    if confined:
        guests = confined_door(guests, config.confined_port)
    door = _QuietServer(door_config(guests, config.guest_port, config.door_drain_s))
    if web or confined:
        # One server, so one drain and one lifespan, on every port; the wrappers tell them apart.
        door.sockets = [door.config.bind_socket(), *filter(None, [web, confined])]
    await run_both(app, _QuietServer(owner_config(app, config.host, config.port)), door,
                   busy=lambda: calls_in_flight(app))


async def run_both(app, owner: uvicorn.Server, door: uvicorn.Server, *,
                   busy: Callable[[], bool] = lambda: False,
                   drain_s: float = OWNER_DRAIN_S) -> None:
    """Serve both until SIGTERM or SIGINT, which stops them together: the owner's server waits
    GRACE_S, the door lets guest chats finish for its drain, and a second signal cuts both. The
    app's lifespan closes the model client the door's chats stream through, so it ends only
    after both servers, never at the owner's GRACE_S.

    A first signal while `busy()` keeps the owner's server answering until the calls in flight
    end, at most `drain_s`: GRACE_S alone cut each of them (a restart under a scheduled job's
    model call, 2026-12-12). The open streams that never end are not calls, so they hold nothing."""
    loop = asyncio.get_running_loop()
    draining: list[asyncio.Future] = []

    async def drain() -> None:
        deadline = loop.time() + drain_s
        while busy() and loop.time() < deadline:
            await asyncio.sleep(DRAIN_POLL_S)
        owner.should_exit = True

    def stop() -> None:
        if draining:  # a second signal while draining cuts both
            draining.pop().cancel()
            for server in (owner, door):
                server.force_exit = server.should_exit = True
            return
        if not owner.should_exit and busy():
            door.should_exit = True
            draining.append(asyncio.ensure_future(drain()))
            return
        for server in (owner, door):
            server.force_exit = server.should_exit
            server.should_exit = True

    signals = (signal.SIGTERM, signal.SIGINT)
    for sig in signals:
        loop.add_signal_handler(sig, stop)
    try:
        async with app.router.lifespan_context(app):
            door_task = asyncio.ensure_future(door.serve())
            try:
                await owner.serve()
            finally:
                door.should_exit = True
                await door_task
    finally:
        for sig in signals:
            loop.remove_signal_handler(sig)


def log_to_journal() -> None:
    """context's info lines go to stderr, the journal; uvicorn sets up only its own loggers."""
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(levelname)s:     %(name)s: %(message)s"))
    ours = logging.getLogger("context")
    ours.setLevel(logging.INFO)
    ours.addHandler(handler)


def main() -> int:
    log_to_journal()
    try:
        config = Config.from_env()
    except ConfigError as exc:
        print(f"context: {exc}", file=sys.stderr)
        return 1
    asyncio.run(serve(config))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
