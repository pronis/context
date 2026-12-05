"""`hai-context` — run the proxy on :18701 and the guest door on 127.0.0.1:18710."""

from __future__ import annotations

import asyncio
import logging
import signal
import sys
from collections.abc import Iterator
from contextlib import contextmanager

import uvicorn
from uvicorn.protocols.http.auto import AutoHTTPProtocol

from pronis_context.app import create_app
from pronis_context.config import Config, ConfigError
from pronis_context.guests import create_guest_app
from pronis_context.own import OwnerDoor


class _QuietServer(uvicorn.Server):
    """Signals are `run_both`'s. uvicorn's own capture re-raises SIGTERM once a server ends,
    which killed the process before the door could drain its chats."""

    @contextmanager
    def capture_signals(self) -> Iterator[None]:
        yield


class _UnloggedProtocol(AutoHTTPProtocol):  # type: ignore[misc, valid-type]
    """No access line: each would be a time and the friend's tailnet address, a record of their
    activity the door promises not to keep (docs/sharing.md). `access_log=False` is not enough:
    it empties the process-wide `uvicorn.access` logger, which the owner's server then fills
    again, and every connection logs whenever that logger has a handler."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.access_log = False


#: Seconds a stop waits for open requests before cancelling them. The cockpit's backend holds
#: `/v1/chat/reasoning` open forever, so uvicorn's default (wait for all) never finished a stop:
#: systemd killed every restart after 90 s, and the cockpit lost its box models meanwhile.
GRACE_S = 5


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


async def serve(config: Config) -> None:
    app = create_app(config)
    # Same gate and client as the owner's app: the door sees the owner's requests through
    # the one, and reaches the model, with the llama key, through the other.
    door = _QuietServer(
        door_config(
            create_guest_app(
                config, app.state.gate, app.state.client, boxes=app.state.boxes,
                owner=OwnerDoor(config, app.state.gate, app.state.client, app.state.boxes,
                                app.state.tailnet, app.state.own),
            ),
            config.guest_port,
            config.door_drain_s,
        )
    )
    await run_both(app, _QuietServer(owner_config(app, config.host, config.port)), door)


async def run_both(app, owner: uvicorn.Server, door: uvicorn.Server) -> None:
    """Serve both until SIGTERM or SIGINT, which stops them together: the owner's server waits
    GRACE_S, the door lets guest chats finish for its drain, and a second signal cuts both. The
    app's lifespan closes the model client the door's chats stream through, so it ends only
    after both servers, never at the owner's GRACE_S."""
    loop = asyncio.get_running_loop()

    def stop() -> None:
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
    """hai-context's info lines go to stderr, the journal; uvicorn sets up only its own loggers."""
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(levelname)s:     %(name)s: %(message)s"))
    ours = logging.getLogger("pronis_context")
    ours.setLevel(logging.INFO)
    ours.addHandler(handler)


def main() -> int:
    log_to_journal()
    try:
        config = Config.from_env()
    except ConfigError as exc:
        print(f"hai-context: {exc}", file=sys.stderr)
        return 1
    asyncio.run(serve(config))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
