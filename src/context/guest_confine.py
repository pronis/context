"""The composition's one sandbox, for what a guest's question starts on the owner's box.

A web or phone friend's engine and the research their question starts run code and fetch
pages on the owner's box as the owner's user. They run instead inside the bwrap that the
coding lane, the scout and the trust check already use (`machine/bench/sandbox.py`): the
folder they write is the only writable mount, the engine or research program is mounted
read-only, nothing else of the owner's home exists inside, and the internet comes through
pasta, whose network holds none of the host's loopback services. Only the loopback ports a
caller names reach the host, through the bridge (`machine/bench/bridge.py`).

There is no fallback. A box without bwrap, or with a pasta that cannot hold the network,
answers `Refused`, and the caller tells the guest.

`sandbox.py` lives in the composition root, not in this repo, and imports `bridge` and
`vault_paths` from there. It is loaded by path here, in this process, because the bridge's
relay threads must live as long as the engine does, which a subprocess could not hold; the
`sys.path` entries it needs are taken back out after the import.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import importlib.util
import inspect
import logging
import os
import shutil
import sys
import tempfile
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType

from context import pronis

logger = logging.getLogger(__name__)

#: Said to the guest, and logged, whenever a box cannot confine what a guest starts.
REFUSAL = "this box cannot run guest assistants safely: {reason}"
#: bwrap's `--setenv`-free allowlist argument: the internet is open, filtered by nobody
#: (`sandbox.py` says why); only a non-empty list puts the sandbox on pasta's network.
INTERNET = ("*",)


class Refused(Exception):
    """The box cannot confine this program; `str` is what the guest is told."""

    def __init__(self, reason: str) -> None:
        super().__init__(REFUSAL.format(reason=reason))


def pronis_root() -> Path:
    """The composition root: `PRONIS_ROOT`, else the folder holding this checkout, which is
    where `DEFAULT_COMMAND`'s `../engine` already points."""
    given = pronis.env("PRONIS_ROOT")
    return Path(given).expanduser().absolute() if given else Path(__file__).resolve().parents[3]


#: Queue polls load from worker threads; sys.path and sys.modules are process-wide.
_LOAD_LOCK = threading.Lock()


def _usable(module: ModuleType) -> bool:
    argv = getattr(module, "bwrap_argv", None)
    try:
        return (
            callable(argv)
            and hasattr(module, "pasta_problem")
            and ("listen" in inspect.signature(argv).parameters)
        )
    except (TypeError, ValueError):
        return False


@functools.cache
def _load(root: Path) -> ModuleType:
    path = root / "machine" / "bench" / "sandbox.py"
    if not path.is_file():
        raise Refused(f"the composition's sandbox ({path.name}) is not at {path.parent}")
    with _LOAD_LOCK:
        # Another poll may have loaded it while this one waited: functools.cache missed for both.
        loaded = sys.modules.get("pronis_sandbox")
        if loaded is not None and getattr(loaded, "__file__", None) == str(path):
            return loaded
        spec = importlib.util.spec_from_file_location("pronis_sandbox", path)
        module = importlib.util.module_from_spec(spec)
        saved = list(sys.path)
        sys.path.append(str(path.parent))
        sys.path.append(str(root / "background"))
        try:
            sys.modules["pronis_sandbox"] = module
            spec.loader.exec_module(module)
        except Exception as exc:  # noqa: BLE001 - another repo's module, maybe caught mid-update: any error refuses
            sys.modules.pop("pronis_sandbox", None)
            raise Refused(f"the composition's sandbox did not load ({exc})") from exc
        finally:
            sys.path[:] = saved
        if not _usable(module):
            # The root and this repo update separately; until the root's own update lands, refuse.
            sys.modules.pop("pronis_sandbox", None)
            raise Refused("the composition's sandbox is older than this door; update the box")
    return module


#: Set at start-up when context could not open the confined listener: a confined program
#: would bridge a port another program holds, handing it the engine's key.
door_missing: str | None = None


def problem() -> str | None:
    """Why this box cannot confine a guest's program, or None when it can. Read at every
    start: a pasta upgraded or removed since the last one changes the answer."""
    if door_missing:
        return door_missing
    if shutil.which("bwrap") is None:
        return "bwrap is not installed"
    try:
        return _load(pronis_root()).pasta_problem()
    except Refused as exc:
        return str(exc).removeprefix(REFUSAL.format(reason=""))
    except Exception as exc:  # noqa: BLE001 - the answer is read on every queue poll: never a 500
        return f"the composition's sandbox check failed ({exc})"


#: One guest program's ceiling, so a friend's fork bomb or runaway allocation stops at its own
#: limit, never the owner's box: a systemd scope of the user manager around the sandbox.
LIMITS = ("MemoryMax=1G", "MemorySwapMax=0", "TasksMax=512", "CPUQuota=200%")
#: Every friend's program together sits in this slice, so a few friends at once take at most
#: PRONIS_GUEST_MEMORY_MAX of the box. The owner's own engine runs outside every limit.
GUEST_SLICE = "pronis-guests.slice"


def limits_usable() -> bool:
    runtime = os.environ.get("XDG_RUNTIME_DIR", "")
    return bool(shutil.which("systemd-run") and runtime and os.path.exists(f"{runtime}/bus"))


async def _set_shared_slice() -> bool:
    """Set the guests' slice ceilings, at every start: `--runtime` values last only as long as
    the user manager, and a manager that does not answer here would not start a scope either."""
    memory = os.environ.get("PRONIS_GUEST_MEMORY_MAX", "2G")
    argv = ["systemctl", "--user", "set-property", "--runtime", GUEST_SLICE,
            f"MemoryMax={memory}", "MemorySwapMax=0", "TasksMax=1024", "CPUQuota=300%"]  # fmt: skip
    try:
        proc = await asyncio.create_subprocess_exec(
            *argv, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE)
    except OSError as exc:
        logger.warning("guest slice not limited: %s", exc)
        return False
    try:
        _, err = await asyncio.wait_for(proc.communicate(), 10)
    except TimeoutError:
        logger.warning("guest slice not limited: the user manager did not answer in 10 s")
        return False
    finally:  # a hung manager leaves no systemctl behind, timed out or cancelled
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
    if proc.returncode != 0:
        logger.warning("guest slice not limited: %s", err.decode(errors="replace").strip()[-200:])
    return proc.returncode == 0


@dataclass(eq=False)
class Confined:
    """The argv to run, the environment to start it with, and the bridge held until `close`.
    The environment is only what finds `bwrap` and `pasta`: the program's own is in the argv."""

    argv: list[str]
    env: dict[str, str]
    _scope: contextlib.ExitStack = field(default_factory=contextlib.ExitStack, repr=False)

    def close(self) -> None:
        self._scope.close()

    async def limited(self) -> tuple[list[str], dict[str, str]]:
        """A friend's program to start: under LIMITS, inside the guests' shared slice, where the
        box has a user manager that answers; otherwise as it is, with a warning.
        `systemd-run --scope` execs the sandbox itself: the pid and session stay the caller's."""
        env_program = shutil.which("env")
        if not (limits_usable() and env_program and await _set_shared_slice()):
            logger.warning("no systemd user manager answers: a guest program runs without limits")
            return self.argv, self.env
        run = [shutil.which("systemd-run") or "systemd-run", "--user", "--scope", "--quiet",
               "--collect", f"--slice={GUEST_SLICE}",
               *(f"--property={p}" for p in LIMITS)]  # fmt: skip
        # systemd-run finds the user manager through XDG_RUNTIME_DIR; the program never sees it.
        run += ["--", env_program, "-u", "XDG_RUNTIME_DIR"]
        return run + self.argv, {**self.env, "XDG_RUNTIME_DIR": os.environ["XDG_RUNTIME_DIR"]}


def runtime_binds(program: str) -> list[Path]:
    """What a program installed in a uv venv needs read-only to run: the venv, the source
    folders its `.pth` files name (an editable install), and the interpreter root the venv
    links into. Never the whole project: its `.git` holds every branch, private ones too."""
    exe = Path(program)
    binds: list[Path] = []
    if exe.parent.name == "bin" and (exe.parent.parent / "pyvenv.cfg").is_file():
        venv = exe.parent.parent
        binds.append(venv)
        for pth in sorted(venv.glob("lib/python*/site-packages/*.pth")):
            for line in pth.read_text(encoding="utf-8", errors="replace").splitlines():
                line = line.strip()
                if line and not line.startswith(("#", "import ", "import\t")):
                    folder = (pth.parent / line).resolve()
                    # never a folder holding the venv: that is the checkout, `.git` and all
                    if folder.is_dir() and not venv.is_relative_to(folder):
                        binds.append(folder)
        cfg = (venv / "pyvenv.cfg").read_text(encoding="utf-8").splitlines()
        home = next((v.strip() for k, _, v in (line.partition("=") for line in cfg)
                     if k.strip() == "home"), "")  # fmt: skip
        if home and Path(home).parent.parent.is_relative_to(Path.home()):
            binds.append(Path(home).parent.parent)
    elif exe.parent != Path("/usr/bin"):
        binds.append(exe.parent)
    return binds


def confine(
    cmd: Sequence[str],
    *,
    writable: Path,
    mount_at: str | None = None,
    env: Mapping[str, str],
    ro_binds: Iterable[Path] = (),
    ports: Sequence[int] = (),
    listen: int | None = None,
) -> Confined:
    """`cmd` under the sandbox over `writable`: `ports` are the host loopback ports it may
    call, `listen` the one port it serves, forwarded to the host's loopback alone (it must
    bind 0.0.0.0, since pasta delivers from its own address, never 127.0.0.1)."""
    reason = problem()
    if reason:
        raise Refused(reason)
    sb = _load(pronis_root())
    binds = [(p, str(p)) for p in dict.fromkeys(ro_binds)]
    scope = contextlib.ExitStack()
    try:
        from_bridge = scope.enter_context(sb.port_bridge(list(ports)))
        argv = sb.bwrap_argv(
            list(cmd), writable, INTERNET, env=dict(env), ro_binds=binds,
            bridge=(from_bridge, list(ports)),
            mount_at=mount_at or sb.SANDBOX_ROOT, home=mount_at or "/tmp", listen=listen,
        )  # fmt: skip
    except BaseException as exc:
        scope.close()
        if isinstance(exc, sb.SandboxRefused):
            raise Refused(str(exc)) from exc
        raise
    return Confined(argv, {"PATH": os.environ.get("PATH", "")}, scope)


async def confine_off_loop(*args, **kwargs) -> Confined:
    """`confine` in a thread. A thread cannot be stopped: when the caller is cancelled meanwhile
    (the guest left), the bridge it makes is closed as soon as it exists."""
    made = asyncio.ensure_future(asyncio.to_thread(confine, *args, **kwargs))
    try:
        return await asyncio.shield(made)
    except asyncio.CancelledError:
        made.add_done_callback(
            lambda done: done.cancelled() or done.exception() or done.result().close())
        raise


async def spawn(
    cmd: Sequence[str], *, env: Mapping[str, str], ports: Sequence[int] = (), **popen
) -> tuple[asyncio.subprocess.Process, Callable[[], None]]:
    """`asyncio.create_subprocess_exec` for a guest's program, confined over a scratch folder
    that is its only writable place. The second value ends the bridge and removes the
    folder; call it once the process is done. Raises `Refused`."""
    scratch = Path(tempfile.mkdtemp(prefix="pronis-guest-"))
    confined = None

    def cleanup() -> None:
        if confined is not None:
            confined.close()
        shutil.rmtree(scratch, ignore_errors=True)

    try:
        confined = await confine_off_loop(
            cmd, writable=scratch, env=env, ports=ports, ro_binds=runtime_binds(cmd[0])
        )  # fmt: skip
        argv, run_env = await confined.limited()
        proc = await asyncio.create_subprocess_exec(
            *argv, env=run_env, start_new_session=True, **popen
        )  # fmt: skip
    except BaseException:
        cleanup()
        raise
    return proc, cleanup
