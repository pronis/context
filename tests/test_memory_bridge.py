"""One memory server for every coding session: `pronis-memory serve` asks context's `POST /mcp`,
and serves the message itself whenever context did nothing with it.

The first test is the journey: the real command in its own process against a real context on a
socket. The rest drive `bridge.serve` in-process against that context or a stand-in.
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer

import httpx
import pytest
import uvicorn

from context.__main__ import calls_in_flight
from context.app import create_app
from context.auth import CLAUDE_CODE
from context.memory import bridge, mcp_server, memoryfield
from tests.support.fake_embedder import embed
from tests.test_memory_mcp import INITIALIZE, INITIALIZED, TOOLS_LIST, _call, _text

SESSION_TOKEN = "coding-session-secret"


@pytest.fixture(autouse=True)
def box(tmp_path, monkeypatch):
    """A home with the session's token, a field of its own and an embedder that never listens."""
    for name in list(bridge.settings()):
        monkeypatch.delenv(name)
    monkeypatch.delenv("PRONIS_MEMORY_TOOLS", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    tokens = tmp_path / "home" / ".config" / "pronis" / "tokens"
    tokens.mkdir(parents=True)
    (tokens / "claude-code").write_text(SESSION_TOKEN + "\n")
    monkeypatch.setenv("PRONIS_MEMORYFIELD_ROOT", str(tmp_path / "field"))
    monkeypatch.setenv("PRONIS_MEMORYFIELD_INDEX_ROOT", str(tmp_path / "index"))
    monkeypatch.setenv("PRONIS_MEMORYFIELD_SHARED_ROOT", str(tmp_path / "no-shared"))
    monkeypatch.setenv("PRONIS_PROPOSALS_DIR", str(tmp_path / "proposals"))
    monkeypatch.setenv("PRONIS_LLAMACPP_EMBED_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("PRONIS_CONTEXT_URL", "http://127.0.0.1:1")


@pytest.fixture
def opened(tmp_path, monkeypatch):
    """The field as context opens it, with an embedder: only context's side can search."""
    calls = []

    def field_from_env(*, heal=True):
        calls.append(heal)
        return memoryfield.MemoryField(tmp_path / "field", embed, index_root=tmp_path / "index")

    monkeypatch.setattr(mcp_server, "field_from_env", field_from_env)
    return calls


@pytest.fixture
def context(config, opened, monkeypatch):
    """A real context on a socket."""
    app = create_app(replace(config, tokens={**config.tokens, CLAUDE_CODE: SESSION_TOKEN}))
    listener = socket.create_server(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
    thread = threading.Thread(target=server.run, args=([listener],), daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline, "context did not start"
        time.sleep(0.01)
    url = f"http://127.0.0.1:{listener.getsockname()[1]}"
    monkeypatch.setenv("PRONIS_CONTEXT_URL", url)
    yield url
    server.should_exit = True
    thread.join(10)


@pytest.fixture
def stand_in(monkeypatch):
    """Something on context's port that answers every message with `status`, or hangs up on it."""
    seen, servers = [], []

    def start(status):
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                seen.append(self.rfile.read(int(self.headers["content-length"])))
                if status:
                    self.send_response(status)
                    self.send_header("content-length", "0")
                    self.end_headers()

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        servers.append(server)
        threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
        monkeypatch.setenv("PRONIS_CONTEXT_URL", f"http://127.0.0.1:{server.server_port}")
        return seen

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def session(*messages):
    out = io.StringIO()
    bridge.serve([m if isinstance(m, str) else json.dumps(m) for m in messages], out)
    return [json.loads(line) for line in out.getvalue().splitlines()]


def test_a_session_writes_finds_and_reads_a_page_through_context(context, tmp_path):
    """Its own embedder is unreachable, so an answer to the search can only be context's."""
    messages = [INITIALIZE, INITIALIZED, TOOLS_LIST,
                _call(3, "memory_write", content="The kettle hums at noon.", title="Kettle"),
                _call(4, "memory_search", query="kettle hums")]
    proc = subprocess.run(
        [sys.executable, "-X", "importtime", "-m", "context.memory.bridge", "serve"],
        input="".join(json.dumps(m) + "\n" for m in messages),
        capture_output=True, text=True, timeout=60, env=dict(os.environ))

    assert proc.returncode == 0, proc.stderr[-2000:]
    replies = [json.loads(line) for line in proc.stdout.splitlines()]
    assert [r["id"] for r in replies] == [1, 2, 3, 4]
    assert [t["name"] for t in replies[1]["result"]["tools"]] == list(mcp_server.HANDLERS)
    assert not replies[2]["result"]["isError"] and "Kettle" in _text(replies[3])
    assert len(list((tmp_path / "proposals").iterdir())) == 1, "not in the evening review"
    heavy = [m for m in ("httpx", "starlette", "sqlite3", "context.memory.mcp_server")
             if f" {m}\n" in proc.stderr]
    assert "http.client" in proc.stderr and not heavy, "the session's process loaded the field"


def test_sessions_calling_at_once_each_get_their_own_answer(context):
    def one(n):
        [wrote, read] = [session(_call(n, "memory_write", content=f"fact {n}", title=f"T{n}"))[0],
                         session(_call(n, "memory_search", query=f"fact {n}", top_k=20))[0]]
        return wrote["id"], wrote["result"]["isError"], f"fact {n}" in _text(read)

    with ThreadPoolExecutor(6) as pool:
        assert list(pool.map(one, range(6))) == [(n, False, True) for n in range(6)]


def test_a_launcher_that_narrows_the_tools_is_obeyed_by_context(context, monkeypatch):
    monkeypatch.setenv("PRONIS_MEMORY_TOOLS", "memory_search,memory_read")
    listed, refused = session(TOOLS_LIST, _call(3, "memory_write", content="c", title="t"))
    assert [t["name"] for t in listed["result"]["tools"]] == ["memory_search", "memory_read"]
    assert "unknown tool" in _text(refused)


def test_a_line_that_is_not_json_is_answered_and_the_next_one_too(context):
    replies = session("{broken", TOOLS_LIST)
    assert replies[0]["error"]["code"] == -32700 and replies[1]["id"] == 2


def ask_context(url, token, **headers):
    return httpx.post(url + bridge.PATH, json=TOOLS_LIST, headers={
        "authorization": f"Bearer {token}", **headers}).status_code


def test_context_answers_only_a_coding_session_with_its_own_settings(context, config, opened):
    mine = {bridge.SETTINGS_HEADER: json.dumps({"settings": bridge.settings(), "tools": None})}
    other = {bridge.SETTINGS_HEADER: json.dumps({"settings": {}, "tools": None})}
    assert httpx.post(context + bridge.PATH, json=TOOLS_LIST, headers=mine).status_code == 401
    assert ask_context(context, "wrong", **mine) == 401
    assert ask_context(context, next(iter(config.tokens.values())), **mine) == 403
    assert ask_context(context, SESSION_TOKEN) == 400
    assert ask_context(context, SESSION_TOKEN, **other) == 409
    assert opened == [], "a refused call opened the field"
    assert ask_context(context, SESSION_TOKEN, **mine) == 200


@pytest.mark.parametrize("status", [401, 403, 404, 409, 413, 424])
def test_context_that_refuses_leaves_the_session_to_serve_itself(
        stand_in, opened, status, capsys):
    seen = stand_in(status)
    [reply] = session(_call(3, "memory_write", content="kept", title="Kept"))
    assert len(seen) == 1 and not reply["result"]["isError"]
    assert str(status) in capsys.readouterr().err, "nothing says why this session saves nothing"


def test_context_down_or_no_token_leaves_the_session_to_serve_itself(opened, tmp_path):
    [reply] = session(_call(3, "memory_write", content="kept", title="Kept"))
    assert not reply["result"]["isError"]
    (tmp_path / "home/.config/pronis/tokens/claude-code").unlink()
    [found] = session(_call(4, "memory_search", query="kept"))
    assert "Kept" in _text(found)


def test_the_token_and_the_pages_never_leave_the_box(opened, monkeypatch):
    dialled = []
    monkeypatch.setattr(bridge.http.client, "HTTPConnection", lambda *a, **k: dialled.append(a))
    monkeypatch.setenv("PRONIS_CONTEXT_URL", "http://box.example:18701")
    [reply] = session(_call(3, "memory_write", content="kept", title="Kept"))
    assert dialled == [] and not reply["result"]["isError"]


def test_context_going_away_mid_session_loses_no_call(context, opened, monkeypatch):
    def lines():
        yield json.dumps(_call(1, "memory_write", content="before", title="Before"))
        monkeypatch.setenv("PRONIS_CONTEXT_URL", "http://127.0.0.1:1")
        yield json.dumps(_call(2, "memory_search", query="before"))
        monkeypatch.setenv("PRONIS_CONTEXT_URL", context)
        yield json.dumps(_call(3, "memory_search", query="before"))

    out = io.StringIO()
    bridge.serve(lines(), out)
    replies = [json.loads(line) for line in out.getvalue().splitlines()]
    assert not replies[0]["result"]["isError"]
    assert "Before" in _text(replies[1]) and "Before" in _text(replies[2])
    assert opened == [False, True, False], "context, then this process, then context again"


@pytest.mark.parametrize("status", [None, 500, 503])
def test_a_lost_write_is_reported_never_repeated_and_a_lost_search_is_asked_again(
        stand_in, opened, tmp_path, status):
    seen = stand_in(status)
    [write, search] = session(_call(3, "memory_write", content="once", title="Once"),
                              _call(4, "memory_search", query="once"))
    assert len(seen) == 2
    assert write["id"] == 3 and write["result"]["isError"]
    assert "may or may not be written" in _text(write)
    assert not list((tmp_path / "field").rglob("*.md")), "the write ran a second time here"
    assert search["id"] == 4 and not search["result"]["isError"]


def test_every_other_command_is_the_servers_own(monkeypatch):
    monkeypatch.setattr(mcp_server, "main", lambda args: ("ran", args))
    assert bridge.main(["search", "x"]) == ("ran", ["search", "x"])
    monkeypatch.delenv("PRONIS_MEMORYFIELD_ROOT")
    assert bridge.main(["serve"]) == ("ran", ["serve"])


def test_a_page_in_any_script_reaches_a_session_whose_output_is_ascii(context):
    page = "caf\u00e9 \u2014 \u65e5\u672c\nsecond line"
    lines = [_call(1, "memory_write", content=page, title="Accents"),
             _call(2, "memory_search", query="second line")]
    proc = subprocess.run([sys.executable, "-m", "context.memory.bridge", "serve"],
                          input="".join(json.dumps(m) + "\n" for m in lines), timeout=60,
                          capture_output=True, text=True,
                          env={**os.environ, "PYTHONIOENCODING": "ascii"})
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "caf\u00e9 \u2014 \u65e5\u672c" in _text(json.loads(proc.stdout.splitlines()[1]))


def test_a_field_that_does_not_open_is_an_answer_and_the_session_goes_on(context, monkeypatch):
    def broken(*, heal=True):
        raise PermissionError("the pages folder")

    monkeypatch.setattr(mcp_server, "field_from_env", broken)
    replies = session(_call(3, "memory_write", content="c", title="t"), INITIALIZED, TOOLS_LIST)
    assert [r["id"] for r in replies] == [3, 2]
    assert all("did not open" in r["error"]["message"] for r in replies)
    # With context down too, a line that is not JSON has no id to answer and ends nothing.
    monkeypatch.setattr(bridge, "ask", lambda line: (False, ""))
    assert [r["id"] for r in session("not json", TOOLS_LIST)] == [2]


async def test_a_stop_waits_for_a_page_being_written(config, monkeypatch):
    """The write pulls and pushes for longer than the few seconds a stop gives other requests."""
    app = create_app(replace(config, tokens={CLAUDE_CODE: SESSION_TOKEN}))
    writing, finish = threading.Event(), threading.Event()

    def answer(message, tools):
        writing.set()
        assert finish.wait(10)
        return {"jsonrpc": "2.0", "id": message["id"], "result": {}}

    monkeypatch.setattr(mcp_server, "answer", answer)
    assert not calls_in_flight(app)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url="http://ctx") as client:
        call = asyncio.ensure_future(client.post(bridge.PATH, json=TOOLS_LIST, headers={
            "authorization": f"Bearer {SESSION_TOKEN}",
            bridge.SETTINGS_HEADER: json.dumps({"settings": bridge.settings(), "tools": None})}))
        while not writing.is_set():
            await asyncio.sleep(0.01)
        assert calls_in_flight(app)
        finish.set()
        assert (await call).status_code == 200
    assert not calls_in_flight(app)


def test_sessions_writing_at_once_all_reach_the_shared_checkout(context, tmp_path, monkeypatch):
    """The field context really opens, on a git checkout: each write commits and pushes."""
    def git(*args):
        return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout

    remote, shared = tmp_path / "remote.git", tmp_path / "shared"
    git("init", "-q", "--bare", "-b", "main", str(remote))
    git("init", "-q", "-b", "main", str(shared))
    for name, value in (("user.name", "t"), ("user.email", "t")):
        git("-C", str(shared), "config", name, value)
    git("-C", str(shared), "commit", "-q", "--allow-empty", "-m", "start")
    git("-C", str(shared), "remote", "add", "origin", str(remote))
    git("-C", str(shared), "push", "-q", "-u", "origin", "main")
    monkeypatch.setenv("PRONIS_MEMORYFIELD_SHARED_ROOT", str(shared))
    monkeypatch.setattr(mcp_server, "field_from_env", memoryfield.field_from_env)
    monkeypatch.setitem(memoryfield._EMBEDDERS, "llamacpp", lambda model: embed)

    with ThreadPoolExecutor(4) as pool:
        replies = list(pool.map(lambda n: session(
            _call(n, "memory_write", content=f"fact {n}", title=f"T{n}"))[0], range(4)))
    assert all(_text(r).startswith("wrote ") for r in replies), [_text(r) for r in replies]
    assert git("--git-dir", str(remote), "log", "--format=%s", "main").count("\n") == 5
