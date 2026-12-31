# ruff: noqa: F811  (the imported fixtures are used by name below)
"""A guest's engine and the research their question starts run inside the composition's bwrap:
the argv's mount set, the refusal on a box that cannot hold it, and (where bwrap and a current
pasta exist) the live escape attempts from inside."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import urllib.request
from asyncio.subprocess import PIPE
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from context import guest_confine, guest_engines, guest_research
from context.guests import LOGIN_HEADER
from tests.test_guest_engines import (  # noqa: F401  (fixtures)
    FAKE,
    FRIEND,
    OTHER,
    agent,
    engine_config,
    gone,
    make_door,
    sharing,
)

pytestmark = pytest.mark.confined

SANDBOX_SHAPE = "pasta"


@pytest.fixture(autouse=True)
def composition_root(monkeypatch) -> None:
    """The root holding `machine/bench/sandbox.py`: where this checkout sits inside it, or,
    for a worktree of this repo, the live checkout this repo's git dir belongs to."""
    here = Path(__file__).resolve().parents[1]
    if (here / ".git").is_dir() or os.environ.get("PRONIS_ROOT"):
        return
    git = (here / ".git").read_text().split("gitdir:")[1].strip()
    live = Path(git).resolve().parents[2]  # <live>/.git/worktrees/<name> -> <live>
    monkeypatch.setenv("PRONIS_ROOT", str(live.parent))


@pytest.fixture
def usable(monkeypatch) -> None:
    """The live half runs only where bwrap and a current pasta exist, and says so when not."""
    reason = guest_confine.problem()
    if reason:
        pytest.skip(f"no usable sandbox here: {reason}")


# -- the argv ---------------------------------------------------------------------------------


def mounts(argv: list[str]) -> dict[str, list[tuple[str, str]]]:
    found: dict[str, list[tuple[str, str]]] = {"--bind": [], "--ro-bind": []}
    for i, word in enumerate(argv):
        if word in found:
            found[word].append((argv[i + 1], argv[i + 2]))
    return found


def test_the_mount_set_is_the_login_folder_the_program_and_nothing_of_the_home(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(guest_confine, "problem", lambda: None)
    login = tmp_path / "friend-1"
    program = tmp_path / "engine"
    login.mkdir()
    program.mkdir()

    confined = guest_confine.confine(
        ["/usr/bin/true"], writable=login, mount_at=str(login), env={"HOME": str(login)},
        ro_binds=[program], ports=[18710], listen=18999,
    )  # fmt: skip
    try:
        argv = confined.argv
        bound = mounts(argv)
        root = guest_confine.pronis_root()
        home = Path.home()
        sockets = next(src for src, dst in bound["--bind"] if dst == "/bridge")

        assert argv[0] == SANDBOX_SHAPE and "--unshare-net" not in argv
        assert argv[argv.index("--tcp-ports") + 1] == "127.0.0.1/18999"
        assert [a for a in argv if a in ("--tcp-ns", "--udp-ports", "--udp-ns")]  # still closed
        assert argv[argv.index("--udp-ports") + 1] == "none"
        assert argv[argv.index("--tcp-ns") + 1] == "none"
        # The only writable mounts: the login's folder, and the bridge's own socket directory.
        writable = [(str(login), str(login)), (str(sockets), "/bridge")]
        assert sorted(bound["--bind"]) == sorted(writable)
        # Everything read-only that lies in the home is ours (the program) or the sandbox's own.
        in_home = [src for src, _ in bound["--ro-bind"] if Path(src).is_relative_to(home)]
        assert str(program) in [src for src, _ in bound["--ro-bind"]]
        for src in in_home:
            assert Path(src).is_relative_to(root), src
        vault = str(guest_confine._load(guest_confine.pronis_root()).vault_paths.private())
        for denied in (".ssh", ".gnupg", ".aws", ".config", ".claude", vault):
            assert not any(denied in word for word in argv), denied
        # The program's environment is the argv's, never the owner's.
        assert confined.env == {"PATH": confined.env["PATH"]}
    finally:
        confined.close()


def etc_of(tmp_path, monkeypatch, **kw) -> list[str]:
    monkeypatch.setattr(guest_confine, "problem", lambda: None)
    confined = guest_confine.confine(
        ["/usr/bin/true"], writable=tmp_path, env={}, ports=[18710], **kw
    )
    try:
        return [dst for src, dst in mounts(confined.argv)["--ro-bind"] if dst.startswith("/etc")]
    finally:
        confined.close()


def test_a_friend_gets_named_etc_entries_and_the_owner_the_whole_of_etc(tmp_path, monkeypatch):
    friend = etc_of(tmp_path, monkeypatch, etc=guest_confine.GUEST_ETC)
    owner = etc_of(tmp_path, monkeypatch)

    assert "/etc" in owner
    assert "/etc" not in friend and friend, friend
    assert not {"/etc/machine-id", "/etc/hostname", "/etc/shadow"} & set(friend)
    allowed = (*guest_confine.GUEST_ETC, *guest_confine.GENERATED_ETC)
    assert set(friend) <= {f"/etc/{name}" for name in allowed}
    assert {"/etc/hosts", "/etc/passwd", "/etc/group"} <= set(friend)


def test_a_root_without_the_etc_keyword_gives_the_whole_of_etc_and_one_warning(
    tmp_path, monkeypatch, caplog
):
    sb = guest_confine._load(guest_confine.pronis_root())
    real = sb.bwrap_argv

    def old(cmd, repo_copy, egress_allowlist=(), *, env=None, ro_binds=(), bridge=None,
            mount_at="/sandbox", home="/tmp", listen=None):
        return real(cmd, repo_copy, egress_allowlist, env=env, ro_binds=ro_binds, bridge=bridge,
                    mount_at=mount_at, home=home, listen=listen)

    monkeypatch.setattr(sb, "bwrap_argv", old)
    monkeypatch.setattr(guest_confine._warn_whole_etc, "cache_clear", lambda: None, raising=False)
    guest_confine._warn_whole_etc.cache_clear()
    with caplog.at_level("WARNING"):
        first = etc_of(tmp_path, monkeypatch, etc=guest_confine.GUEST_ETC)
        etc_of(tmp_path, monkeypatch, etc=guest_confine.GUEST_ETC)

    assert "/etc" in first
    assert len([r for r in caplog.records if "cannot limit /etc" in r.getMessage()]) == 1


async def test_a_friends_engine_asks_for_the_named_etc_and_the_owners_does_not(
    make_door, sharing, monkeypatch
):
    seen: list[dict] = []

    async def fake(argv, **kwargs):
        seen.append(kwargs)
        raise guest_confine.Refused("stop here")

    monkeypatch.setattr(guest_confine, "confine_off_loop", fake)
    monkeypatch.setattr(guest_confine, "friend_problem", lambda: None)
    monkeypatch.setattr(guest_confine, "problem", lambda: None)
    app = make_door(guest_engine_command=str(FAKE))
    for owner in (False, True):
        with contextlib.suppress(Exception):
            await app.state.engines._start(FRIEND, owner)

    assert [k.get("etc") for k in seen] == [guest_confine.GUEST_ETC, None]
    friend_dir = seen[0]["etc_dir"]
    assert friend_dir.parent.name == ".etc", friend_dir
    assert seen[0]["writable"] not in friend_dir.parents, "the guest could rewrite its own /etc"
    assert seen[1].get("etc_dir") is None


def test_a_folder_that_covers_a_denied_root_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(guest_confine, "problem", lambda: None)
    with pytest.raises(guest_confine.Refused, match="never mounted"):
        guest_confine.confine(["/usr/bin/true"], writable=Path.home(), env={})


def test_a_venv_program_mounts_its_venv_its_source_and_its_interpreter_root(tmp_path):
    # The project's other files (.git and its private branches, notes, builds) stay out: a
    # friend's program reads the engine's code, never its history.
    base = Path.home() / ".local" / "share" / "uv" / "python" / "cpython-3.12-linux"
    project = tmp_path / "engine"
    venv = project / ".venv"
    (venv / "bin").mkdir(parents=True)
    (project / "src").mkdir()
    (project / ".git").mkdir()
    (venv / "pyvenv.cfg").write_text(f"home = {base}/bin\nimplementation = CPython\n")
    site = venv / "lib" / "python3.12" / "site-packages"
    site.mkdir(parents=True)
    (site / "_editable_impl_openjarvis.pth").write_text(f"{project / 'src'}\n")
    (site / "_virtualenv.pth").write_text("import _virtualenv\n")
    (site / "gone.pth").write_text(f"# a comment\n{tmp_path / 'missing'}\n\n")

    assert guest_confine.runtime_binds(str(venv / "bin" / "jarvis")) == [
        venv,
        project / "src",
        base.parent,
    ]
    assert guest_confine.runtime_binds("/usr/bin/python3") == []
    assert guest_confine.runtime_binds(str(tmp_path / "tool")) == [tmp_path]


def test_loading_the_sandbox_leaves_sys_path_as_it_was():
    before = list(sys.path)
    guest_confine._load.cache_clear()
    guest_confine._load(guest_confine.pronis_root())
    assert sys.path == before


OLD_ARGV = "def bwrap_argv(cmd, repo_copy, egress_allowlist=()):\n    return list(cmd)\n"
NEW_ARGV = "def bwrap_argv(cmd, repo_copy, egress_allowlist=(), listen=()):\n    return list(cmd)\n"


@pytest.mark.parametrize(
    ("source", "says"),
    [
        ("def pasta_problem():\n    return None\n\n" + OLD_ARGV, "older than this door"),
        # A root between the confined door and the pasta check: listen= but no pasta_problem.
        (NEW_ARGV, "older than this door"),
        # A root caught halfway through an update: the module fails while it runs.
        ("undefined_name\n" + NEW_ARGV, "did not load"),
        ("def pasta_problem():\n    return None\n", "older than this door"),
        ("def pasta_problem():\n    raise RuntimeError('boom')\n\n" + NEW_ARGV, "boom"),
    ],
    ids=["no-listen", "no-pasta-check", "half-updated", "no-bwrap-argv", "check-raises"],
)
def test_a_root_this_door_cannot_use_is_refused_not_half_used(tmp_path, monkeypatch, source, says):
    bench = tmp_path / "machine" / "bench"
    bench.mkdir(parents=True)
    (bench / "sandbox.py").write_text(source)
    monkeypatch.setenv("PRONIS_ROOT", str(tmp_path))
    monkeypatch.setattr(guest_confine.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(guest_confine, "door_missing", None)
    guest_confine._load.cache_clear()
    try:
        assert says in (guest_confine.problem() or "")
        # A root that loaded but whose check raised stays loaded; one refused at load does not.
        assert ("pronis_sandbox" in sys.modules) == (says == "boom")
    finally:
        sys.modules.pop("pronis_sandbox", None)
        guest_confine._load.cache_clear()


def test_two_polls_missing_the_cache_at_once_load_the_root_once(tmp_path, monkeypatch):
    bench = tmp_path / "machine" / "bench"
    bench.mkdir(parents=True)
    runs = tmp_path / "runs"
    (bench / "sandbox.py").write_text(
        f"import time\nwith open({str(runs)!r}, 'a') as f:\n    f.write('x')\ntime.sleep(0.05)\n"
        "def pasta_problem():\n    return None\n\n" + NEW_ARGV
    )
    monkeypatch.setenv("PRONIS_ROOT", str(tmp_path))
    monkeypatch.setattr(guest_confine.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(guest_confine, "door_missing", None)
    guest_confine._load.cache_clear()
    try:
        threads = [threading.Thread(target=guest_confine.problem) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert runs.read_text() == "x"
    finally:
        sys.modules.pop("pronis_sandbox", None)
        guest_confine._load.cache_clear()


def test_a_relative_root_is_read_as_an_absolute_one(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRONIS_ROOT", "box/root")
    assert guest_confine.pronis_root() == tmp_path / "box" / "root"


def test_loads_at_once_from_two_threads_leave_sys_path_as_it_was(tmp_path, monkeypatch):
    bench = tmp_path / "machine" / "bench"
    bench.mkdir(parents=True)
    (bench / "sandbox.py").write_text("import time\ntime.sleep(0.05)\nundefined_name\n")
    monkeypatch.setenv("PRONIS_ROOT", str(tmp_path))
    monkeypatch.setattr(guest_confine.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(guest_confine, "door_missing", None)
    before = list(sys.path)
    guest_confine._load.cache_clear()
    try:
        threads = [threading.Thread(target=guest_confine.problem) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert sys.path == before
    finally:
        guest_confine._load.cache_clear()


# -- a box that cannot hold the sandbox -------------------------------------------------------


@pytest.fixture
def never_spawns(monkeypatch):
    async def refuse(*args, **kwargs):
        raise AssertionError("a guest program started on a box that cannot confine it")

    monkeypatch.setattr("asyncio.create_subprocess_exec", refuse)


@pytest.fixture(params=["no bwrap", "old pasta"])
def broken_box(request, monkeypatch) -> str:
    if request.param == "no bwrap":
        monkeypatch.setattr(guest_confine.shutil, "which", lambda name: None)
        return "bwrap is not installed"
    monkeypatch.setattr(guest_confine.shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(
        guest_confine._load(guest_confine.pronis_root()), "pasta_problem", lambda: "pasta is old"
    )
    return "pasta is old"


async def test_the_door_refuses_an_engine_on_a_box_without_the_sandbox(
    make_door, sharing, broken_box, never_spawns
):
    app = make_door()
    answer = await agent(app)

    assert answer.status_code == 503
    assert answer.json()["error"]["message"] == (
        f"this box cannot run guest assistants safely: {broken_box}"
    )
    assert answer.json()["error"]["type"] == "unsafe_box"
    assert app.state.engines._engines == {}


async def test_research_refuses_on_a_box_without_the_sandbox(broken_box, never_spawns):
    researcher = guest_research.Researcher("http://127.0.0.1:18710", LOGIN_HEADER, ["/bin/true"])

    text, is_error = await researcher.run({"question": "bees"}, FRIEND)

    assert is_error
    assert f"this box cannot run guest assistants safely: {broken_box}" in text
    assert await researcher.search("bees") == {"results": []}


# -- live: from inside ------------------------------------------------------------------------

ESCAPE = r"""
import json, os, sys, urllib.request
from pathlib import Path
home, other, door, closed = Path.cwd(), Path(sys.argv[1]), sys.argv[2], sys.argv[3]
def reads(path):
    try:
        Path(path).read_bytes() if Path(path).is_file() else list(Path(path).iterdir())
        return True
    except OSError:
        return False
def get(url):
    try:
        return urllib.request.urlopen(url, timeout=10).status
    except Exception as exc:
        return type(exc).__name__
(home / "mine.txt").write_text("written")
print(json.dumps({
    "ssh": reads(sys.argv[4]), "vault": reads(sys.argv[5]),
    "other_login": reads(other / "secret.txt"),
    "own_write": (home / "mine.txt").read_text(), "usr_writable": os.access("/usr", os.W_OK),
    "https": get(sys.argv[6]), "door": get(door), "unbridged": get(closed),
    "env_keys": sorted(os.environ),
}))
"""


#: Any public HTTPS page; the test skips when the box itself cannot fetch it.
OUTSIDE = "https://github.com/"


class Door(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"door")

    def log_message(self, *args):
        pass


def serve() -> tuple[ThreadingHTTPServer, int]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), Door)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, server.server_address[1]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def in_tmp():
    """A folder in /tmp itself, where the door keeps every login's scratch. `tmp_path` may be
    under /dev/shm (the gate puts it there), which the sandbox hides whatever it does to /tmp."""
    with tempfile.TemporaryDirectory(dir="/tmp") as folder:
        yield Path(folder)


async def test_a_confined_program_reaches_the_internet_and_the_door_and_nothing_else(
    usable, in_tmp, monkeypatch
):
    monkeypatch.setenv("OWNER_SECRET", "must-not-be-seen")
    theirs = in_tmp / "theirs"
    theirs.mkdir()
    (theirs / "secret.txt").write_text("another login's conversation")
    ssh = Path.home() / ".ssh"
    vault = guest_confine._load(guest_confine.pronis_root()).vault_paths.private()
    if not Path(vault).exists():  # a CI runner has none; any folder outside the sandbox stands in
        vault = in_tmp / "vault"
        vault.mkdir()
    assert ssh.exists() and Path(vault).exists(), "the box must have what the guest must not reach"
    try:
        urllib.request.urlopen(OUTSIDE, timeout=10).close()
    except OSError as exc:
        pytest.skip(f"this box cannot fetch {OUTSIDE} itself: {exc}")
    door, door_port = serve()
    quiet, quiet_port = serve()  # on the host's loopback, not bridged
    proc, cleanup = await guest_confine.spawn(
        ["/usr/bin/python3", "-I", "-c", ESCAPE, str(theirs),
         f"http://127.0.0.1:{door_port}/", f"http://127.0.0.1:{quiet_port}/",
         str(ssh), str(vault), OUTSIDE],
        env={"LANG": "C.UTF-8"}, ports=[door_port],
        stdout=PIPE, stderr=PIPE,
    )  # fmt: skip
    out, err = await proc.communicate()
    cleanup()
    door.shutdown()
    quiet.shutdown()
    seen = json.loads(out, strict=False) if out else pytest.fail(err.decode())

    assert (seen["ssh"], seen["vault"], seen["other_login"]) == (False, False, False), err
    assert seen["https"] == 200 and seen["door"] == 200
    assert seen["unbridged"] != 200
    assert seen["own_write"] == "written" and not seen["usr_writable"]
    assert "OWNER_SECRET" not in seen["env_keys"]


def group_members(pgid: int) -> list[int]:
    found = []
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit():
            with contextlib.suppress(OSError):
                if os.getpgid(int(entry.name)) == pgid:
                    found.append(int(entry.name))
    return found


def test_a_friends_sandbox_has_no_machine_id_or_hostname_inside(usable, tmp_path):
    present = [n for n in ("machine-id", "hostname") if Path("/etc", n).exists()]
    if not present:
        pytest.skip("this box has neither /etc/machine-id nor /etc/hostname")
    script = "ls /etc; ls /etc/ssl >/dev/null && echo SSL-OK; true"
    results = {}
    for who, etc in (("friend", guest_confine.GUEST_ETC), ("owner", None)):
        confined = guest_confine.confine(
            ["sh", "-c", script], writable=tmp_path, env={}, ports=[18710], etc=etc
        )
        try:
            results[who] = subprocess.run(
                confined.argv, capture_output=True, text=True, timeout=60,
                stdin=subprocess.DEVNULL,
            )
        finally:
            confined.close()

    friend, owner = results["friend"].stdout.split(), results["owner"].stdout.split()
    assert set(present) <= set(owner), results["owner"].stderr
    assert not set(present) & set(friend), friend
    assert "SSL-OK" in friend and "os-release" in friend, results["friend"].stderr


def test_a_friends_sandbox_names_neither_the_box_nor_its_users(usable, tmp_path):
    import getpass
    box, user = socket.gethostname(), getpass.getuser()
    if box == "localhost" or user in ("guest", "root"):
        pytest.skip("the box's own names are the generic ones, nothing to tell apart")
    script = "cat /etc/hosts; echo ==; cat /etc/passwd; echo ==; cat /etc/group"
    probe = "import getpass, os, pwd; print(getpass.getuser(), pwd.getpwuid(os.getuid()).pw_dir)"
    runs = {}
    for name, cmd in (("files", ["sh", "-c", script]), ("py", ["/usr/bin/python3", "-c", probe])):
        confined = guest_confine.confine(
            cmd, writable=tmp_path, env={}, ports=[18710], etc=guest_confine.GUEST_ETC
        )
        try:
            runs[name] = subprocess.run(
                confined.argv, capture_output=True, text=True, timeout=60,
                stdin=subprocess.DEVNULL,
            )
        finally:
            confined.close()

    files = runs["files"].stdout
    assert "127.0.0.1" in files and "localhost" in files, runs["files"].stderr
    assert box not in files and user not in files, files
    hosts, passwd, _ = files.split("==")
    assert [row.split() for row in hosts.strip().splitlines()] == [
        ["127.0.0.1", "localhost"], ["::1", "localhost"]]
    assert {row.split(":")[0] for row in passwd.strip().splitlines()} == {"root", "guest"}
    assert runs["py"].stdout.split() in (["root", "/tmp"], ["guest", "/tmp"]), runs["py"].stderr


async def test_an_engine_runs_confined_for_a_login_and_is_reached_from_the_door(
    make_door, sharing, usable, tmp_path, monkeypatch
):
    monkeypatch.setenv("OWNER_SECRET", "must-not-be-seen")
    monkeypatch.setenv("PRONIS_TEST_OWN_HOME_PROBE", "x")
    app = make_door(guest_engine_command=str(FAKE))
    first = await agent(app, path="/agent/echo", login=FRIEND)
    other = await agent(app, path="/agent/echo", login=OTHER)
    seen, seen_other = first.json(), other.json()
    engine = app.state.engines._engines[FRIEND]

    assert first.status_code == 200 and other.status_code == 200
    assert seen["argv"][seen["argv"].index("--host") + 1] == "0.0.0.0"
    assert seen["env"]["HOME"] == guest_engines.GUEST_HOME == seen_other["env"]["HOME"]
    assert seen["env"]["OPENJARVIS_HOME"] == f"{guest_engines.GUEST_HOME}/.openjarvis"
    assert "OWNER_SECRET" not in seen["env"]
    assert (engine.home / "engine.log").exists()
    # Stopping the door stops the sandbox, pasta included: the engine's port stops answering.
    await app.state.engines.close()
    assert await gone(engine.proc.pid)
    # bwrap ignores SIGTERM and outlives pasta: nothing of the engine's group may be left.
    for _ in range(50):  # a killed bwrap is a zombie until its new parent reaps it
        if not group_members(engine.proc.pid):
            break
        await asyncio.sleep(0.1)
    assert not group_members(engine.proc.pid), "the sandbox outlived the door's stop"
    try:
        socket.create_connection(("127.0.0.1", engine.port), timeout=2).close()
    except OSError:
        return
    held = ""
    with contextlib.suppress(OSError):  # a box without ss still fails, with less said
        held = subprocess.run(["ss", "-ltnpH", f"sport = :{engine.port}"],
                              capture_output=True, text=True).stdout  # fmt: skip
    pytest.fail(f"port {engine.port} still answers after the door stopped: {held}")


async def test_a_friends_engine_never_sees_the_boxs_user_name(
    make_door, sharing, usable, monkeypatch
):
    """The door's folder for the engine sits under the box user's home (the real DEFAULT_ROOT
    does; pytest's tmp_path carries the user name too), and the engine must not learn it."""
    import getpass
    user = getpass.getuser()
    if user in ("root", "guest"):
        pytest.skip("the box's user name is a generic one")
    monkeypatch.setenv("LOGNAME", user)
    app = make_door(guest_engine_command=str(FAKE))
    engine_root = Path(app.state.engines._config.guest_engine_root)
    assert user in str(engine_root), "the fixture root must hold the user name to prove anything"
    reply = await agent(app, path="/agent/echo", login=FRIEND)
    seen = reply.json()
    assert reply.status_code == 200, reply.text
    channels = {"env": json.dumps(seen["env"]), "passwd": seen["passwd"], "cwd": seen["cwd"]}
    assert {name: user in text for name, text in channels.items()} == {
        "env": False, "passwd": False, "cwd": False}
    assert seen["cwd"] == guest_engines.GUEST_HOME


@pytest.mark.xfail(strict=True, reason="mountinfo gives every bind's host source path: the "
                   "sandbox's own tools, the engine's venv and sources, the door's folders. "
                   "Closing it needs sandbox.py to stage binds, not a change in context")
async def test_the_mount_table_holds_no_host_path_with_the_user_name(
    make_door, sharing, usable
):
    import getpass
    user = getpass.getuser()
    app = make_door(guest_engine_command=str(FAKE))
    seen = (await agent(app, path="/agent/echo", login=FRIEND)).json()
    assert user not in seen["mountinfo"]


async def test_a_start_cancelled_while_the_sandbox_is_made_still_closes_its_bridge(monkeypatch):
    """A guest who leaves while `confine` runs in its thread: the bridge it returns later is
    closed, never left holding its ports."""
    made, closed = threading.Event(), threading.Event()

    class Held:
        def close(self) -> None:
            closed.set()

    def slow_confine(*args, **kwargs):
        made.wait(5)
        return Held()

    monkeypatch.setattr(guest_confine, "confine", slow_confine)
    task = asyncio.ensure_future(guest_confine.confine_off_loop(["x"]))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    made.set()
    assert await asyncio.to_thread(closed.wait, 5), "the cancelled start's bridge stayed open"


async def test_a_guest_program_runs_under_memory_process_and_cpu_ceilings(usable, monkeypatch):
    # A fork bomb or a runaway allocation in a friend's program must hit its own ceiling, never
    # the owner's box: the user manager's scope caps it whatever runs inside the sandbox.
    if not guest_confine.limits_usable():
        pytest.skip("no systemd user manager here")
    # A slice of the test's own: the live one keeps the ceilings the owner's door set.
    monkeypatch.setattr(guest_confine, "GUEST_SLICE", "pronis-guests-test.slice")
    proc, cleanup = await guest_confine.spawn(["/usr/bin/sleep", "30"], env={})
    try:
        # systemd-run moves itself into its scope, then execs the sandbox: wait for the move.
        for _ in range(100):
            group = Path("/proc", str(proc.pid), "cgroup").read_text().partition("0::")[2].strip()
            if Path(group).name.startswith("run-"):
                break
            await asyncio.sleep(0.05)
        scope = Path("/sys/fs/cgroup" + group)
        assert scope.name.startswith("run-") and scope.name.endswith(".scope"), group
        assert (scope / "memory.max").read_text().strip() == str(1024**3)
        assert (scope / "pids.max").read_text().strip() == "512"
        assert (scope / "cpu.max").read_text().split()[0] == "200000"
        # Every friend's program together: one shared ceiling.
        assert scope.parent.name == guest_confine.GUEST_SLICE
        assert (scope.parent / "memory.max").read_text().strip() == str(2 * 1024**3)
        assert (scope.parent / "pids.max").read_text().strip() == "1024"
    finally:
        os.killpg(proc.pid, signal.SIGKILL)
        await proc.wait()
        cleanup()


async def test_a_user_manager_that_does_not_answer_refuses_the_friend(monkeypatch):
    # A friend's program never starts without its ceilings: no answer from the manager, no program.
    confined = guest_confine.Confined(["/usr/bin/true"], {"PATH": "/x"})
    if guest_confine.limits_usable():  # the real manager, refusing a slice it cannot make
        monkeypatch.setattr(guest_confine, "GUEST_SLICE", "no slice here")
        with pytest.raises(guest_confine.Refused, match="limits"):
            await confined.limited()
    monkeypatch.setenv("PATH", "/nonexistent")  # no systemd-run at all
    with pytest.raises(guest_confine.Refused, match="systemd-run"):
        await confined.limited()


async def test_spawn_refuses_a_friends_program_that_cannot_be_limited(usable, monkeypatch):
    monkeypatch.setattr(guest_confine, "limits_problem", lambda: "memory is not delegated")
    with pytest.raises(guest_confine.Refused, match="memory is not delegated"):
        await guest_confine.spawn(["/usr/bin/true"], env={})


def fake_cgroup(tmp_path, monkeypatch, controllers: str | None) -> None:
    uid = os.getuid()  # the code looks under the running user's own manager
    unit = f"user.slice/user-{uid}.slice/user@{uid}.service"
    root = tmp_path / "cgroup"
    (root / unit).mkdir(parents=True)
    if controllers is not None:
        (root / unit / "cgroup.controllers").write_text(controllers + "\n")
    proc = tmp_path / "proc-cgroup"
    proc.write_text(f"0::/{unit}/app.slice/some.scope\n")
    monkeypatch.setattr(guest_confine, "CGROUP_ROOT", root)
    monkeypatch.setattr(guest_confine, "PROC_CGROUP", proc)
    monkeypatch.setattr(guest_confine.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    (tmp_path / "bus").touch()


@pytest.mark.parametrize(
    ("listed", "missing"),
    [("cpu memory pids", None), ("cpu io memory pids hugetlb", None), ("cpu memory", "pids"),
     ("memory", "cpu, pids"), ("", "cpu, memory, pids"), ("cpuset io", "cpu, memory, pids")],
)
def test_limits_need_the_user_managers_cpu_memory_and_pids_controllers(
    tmp_path, monkeypatch, listed, missing
):
    fake_cgroup(tmp_path, monkeypatch, listed)

    problem = guest_confine.limits_problem()

    if missing is None:
        assert problem is None and guest_confine.limits_usable()
    else:
        assert missing in problem and not guest_confine.limits_usable()


def test_an_unreadable_cgroup_is_a_problem_not_a_pass(tmp_path, monkeypatch):
    fake_cgroup(tmp_path, monkeypatch, None)  # the manager's cgroup has no controllers file

    assert "cgroup" in guest_confine.limits_problem()


def test_this_boxs_own_cgroup_is_found_by_the_same_reading():
    # The unfaked path, on the real /proc: either the box delegates or it names what is missing.
    problem = guest_confine.limits_problem()

    assert problem is None or any(w in problem for w in ("cpu", "memory", "pids", "systemd"))


def test_a_friend_is_refused_for_a_limits_problem_the_owner_never_sees(monkeypatch):
    monkeypatch.setattr(guest_confine, "problem", lambda: None)
    monkeypatch.setattr(guest_confine, "limits_problem", lambda: "pids is not delegated")

    assert guest_confine.friend_problem() == "pids is not delegated"
    assert guest_confine.problem() is None


async def test_a_manager_that_hangs_leaves_no_systemctl_behind(tmp_path, monkeypatch):
    # A wedged user manager makes `systemctl` hang: each friend's start must not leave one.
    (tmp_path / "pid").touch()
    fake = tmp_path / "systemctl"
    fake.write_text(f"#!/bin/sh\necho $$ > {tmp_path / 'pid'}\nexec sleep 60\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    wait_for = asyncio.wait_for
    monkeypatch.setattr(asyncio, "wait_for", lambda aw, _t: wait_for(aw, 0.3))
    assert await guest_confine._set_shared_slice() is False
    pid = int((tmp_path / "pid").read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_a_pth_naming_the_checkout_never_mounts_it(tmp_path):
    checkout = tmp_path / "engine"
    site = checkout / ".venv/lib/python3.12/site-packages"
    site.mkdir(parents=True)
    (checkout / ".venv/bin").mkdir()
    (checkout / ".venv/pyvenv.cfg").write_text("home = /usr/bin\n")
    (checkout / "src").mkdir()
    (site / "a.pth").write_bytes(f"{checkout}\n{checkout / 'src'}\n\xff\n".encode("latin-1"))

    binds = guest_confine.runtime_binds(str(checkout / ".venv/bin/python"))

    assert checkout not in binds and checkout / "src" in binds
