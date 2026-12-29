"""The guest door's `research` tool at `POST /mcp`: the owner's research run as a subprocess,
web only, nothing saved, no critic, its model calls sent back through the door as the guest,
one run at a time, and a failure told without the CLI's own text."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import shlex
import sys

import httpx
import pytest

from context import guest_research
from context.guests import LOGIN_HEADER, Gate, create_guest_app

MCP = "/mcp"
LOGIN = {LOGIN_HEADER: "friend@github"}
SHARING = {"on": True, "models": ["model-a"], "guests": {"friend@github": {"daily_tokens": 100}}}
RESULT = {
    "digest": "Bees dance to show where food is.",
    "claims": [
        {"text": "The waggle run points at the food.", "url": "https://a.example/bees",
         "quote": "the waggle run points"},
        {"text": "Its length gives the distance.", "url": "https://b.example/dist", "quote": None},
    ],
    "angles": ["how bees signal direction", "how bees signal distance"],
    "sources": [{"url": "https://a.example/bees"}, {"url": "https://b.example/dist"}],
    "tokens": {"prompt": 12000, "completion": 345, "total": 12345},
}  # fmt: skip

# A stand-in for research's CLI: records its argv and the door's variables, then answers.
FAKE = """
import json, os, sys, time
record, mode = sys.argv[1], sys.argv[2]
with open(record, "a") as out:
    out.write(json.dumps({"argv": sys.argv[3:], "proxy": os.environ.get("PRONIS_RESEARCH_PROXY"),
                          "headers": os.environ.get("PRONIS_RESEARCH_HEADERS"),
                          "searxng": os.environ.get("PRONIS_RESEARCH_SEARXNG_URL")}) + "\\n")
if os.environ.get("PRONIS_RESEARCH_PROGRESS"):
    print("progress: Searching the web: bees", file=sys.stderr, flush=True)
    print("progress: Reading https://a.example/bees", file=sys.stderr, flush=True)
if mode == "slow":
    time.sleep(30)
if mode == "fail":
    print(json.dumps({"error": "context proxy at http://127.0.0.1:18710 did not answer: "
                               "HTTP Error 503: Service Unavailable"}))
    sys.exit(1)
print(json.dumps(THE_RESULT))
""".replace("THE_RESULT", repr(RESULT))


@pytest.fixture
def sharing(sharing_file):
    def write(**changes) -> None:
        sharing_file.write_text(json.dumps({**SHARING, **changes}))

    write()
    return write


@pytest.fixture
def fake_cli(tmp_path):
    script = tmp_path / "fake_research.py"
    script.write_text(FAKE)
    record = tmp_path / "calls.jsonl"

    def base(mode: str = "ok") -> list[str]:
        return [sys.executable, str(script), str(record), mode]

    base.calls = lambda: [json.loads(line) for line in record.read_text().splitlines()]
    return base


def door(config, base: list[str]):
    model = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: pytest.fail("model hit")))
    researcher = guest_research.Researcher("http://127.0.0.1:18710", LOGIN_HEADER, base)
    return create_guest_app(config, Gate(), model, pages_field=lambda: None, researcher=researcher)


def talk(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://ctx", timeout=60
    )


def call(request_id, **arguments) -> dict:
    params = {"name": "research", "arguments": arguments}
    return {"jsonrpc": "2.0", "id": request_id, "method": "tools/call", "params": params}


def listing(request_id) -> dict:
    return {"jsonrpc": "2.0", "id": request_id, "method": "tools/list", "params": {}}


async def names(guest) -> list[str]:
    reply = (await guest.post(MCP, headers=LOGIN, json=listing(1))).json()
    return [tool["name"] for tool in reply["result"]["tools"]]


async def test_research_is_listed_beside_the_pages_and_follows_both_switches(
    config, sharing, fake_cli
):
    async with talk(door(config, fake_cli())) as guest:
        assert await names(guest) == ["pages_search", "pages_read", "research"]
        sharing(research=False)
        assert await names(guest) == ["pages_search", "pages_read"]
        sharing(pages=[])
        assert await names(guest) == ["pages_read", "research"]
        sharing(pages=[], research=False)
        assert await names(guest) == ["pages_read"]  # the app's guides


async def test_a_run_is_web_only_unsaved_without_critic_and_calls_the_model_as_the_guest(
    config, sharing, fake_cli
):
    async with talk(door(config, fake_cli())) as guest:
        reply = (
            await guest.post(MCP, headers=LOGIN, json=call(7, question="-how do bees dance?"))
        ).json()
    [run] = fake_cli.calls()
    assert run["argv"] == [
        "ask", "--no-save", "--no-critic", "--where", "web", "--depth", "normal",
        "--max-sources", "6", "--", "-how do bees dance?",
    ]  # fmt: skip
    assert run["proxy"].startswith("http://127.0.0.1:18710/as/")
    headers = json.loads(run["headers"])
    assert headers.pop(guest_research.KEY_HEADER)  # the door's own key, see test_guest_door
    assert headers == {LOGIN_HEADER: "friend@github"}
    assert reply["id"] == 7
    assert reply["result"]["isError"] is False
    text = reply["result"]["content"][0]["text"]
    assert text.startswith("Bees dance to show where food is.")
    # Each page once, cited by number; the quote that restated each finding is gone.
    assert "Findings:\n1. The waggle run points at the food. [1]\n" in text
    assert "2. Its length gives the distance. [2]\n" in text
    assert "Sources:\n[1] https://a.example/bees\n[2] https://b.example/dist\n" in text
    assert "the waggle run points" not in text
    assert text.endswith("Pages read: 2. Angles searched: 2. Model tokens used: 12,345.")


async def test_the_door_built_as_served_hands_the_run_its_searxng(
    config, sharing, fake_cli, monkeypatch
):
    """The door as `create_guest_app` builds it in production (no researcher passed): the CLI
    from `PRONIS_RESEARCH_CLI`, and the door's own SearXNG handed on. Without it research fell
    back to DuckDuckGo, which blocks this box: every lent run on 2026-11-08 failed."""
    monkeypatch.setenv("PRONIS_RESEARCH_CLI", shlex.join(fake_cli()))
    monkeypatch.delenv("PRONIS_RESEARCH_SEARXNG_URL", raising=False)
    monkeypatch.delenv("HAI_RESEARCH_SEARXNG_URL", raising=False)
    config = dataclasses.replace(config, searxng="http://searx.invalid:8888", research_sources=9)
    model = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: pytest.fail("model hit")))
    app = create_guest_app(config, Gate(), model, pages_field=lambda: None)
    async with talk(app) as guest:
        reply = (await guest.post(MCP, headers=LOGIN, json=call(1, question="bees"))).json()
    assert reply["result"]["isError"] is False
    [run] = fake_cli.calls()
    assert run["searxng"] == "http://searx.invalid:8888"
    # The owner found 3 pages too few for a research (2026-11-08); the door's setting decides.
    assert run["argv"][7:9] == ["--max-sources", "9"]
    assert run["proxy"].startswith(f"http://127.0.0.1:{config.confined_port}/as/")


async def test_extended_depth_is_passed_and_bad_arguments_are_refused_before_any_run(
    config, sharing, fake_cli
):
    async with talk(door(config, fake_cli())) as guest:
        await guest.post(MCP, headers=LOGIN, json=call(1, question="bees", depth="Extended"))
        refused = [
            (await guest.post(MCP, headers=LOGIN, json=call(n, **args))).json()["result"]
            for n, args in enumerate(
                [{"question": " "}, {"question": "x" * 501}, {"question": "q", "depth": "deep"}]
            )
        ]
    [run] = fake_cli.calls()
    assert run["argv"][6] == "extended"
    assert all(r["isError"] for r in refused)
    assert [r["content"][0]["text"] for r in refused] == [
        "question is empty",
        "question is over 500 characters; ask it shorter",
        "depth must be one of normal, extended",
    ]


async def test_the_off_switch_answers_without_running(config, sharing, fake_cli):
    sharing(research=False)
    async with talk(door(config, fake_cli())) as guest:
        reply = (await guest.post(MCP, headers=LOGIN, json=call(1, question="bees"))).json()
    assert reply["result"]["isError"] is True
    assert "does not lend his research" in reply["result"]["content"][0]["text"]
    with pytest.raises(FileNotFoundError):  # the record file was never written: no run
        fake_cli.calls()


async def test_a_second_run_while_one_runs_is_told_busy(config, sharing, fake_cli):
    app = door(config, fake_cli("slow"))
    async with talk(app) as guest:
        first = asyncio.ensure_future(
            guest.post(MCP, headers=LOGIN, json=call(1, question="bees"))
        )
        for _ in range(100):  # until the first run's process has started
            await asyncio.sleep(0.05)
            try:
                if fake_cli.calls():
                    break
            except FileNotFoundError:
                continue
        second = (await guest.post(MCP, headers=LOGIN, json=call(2, question="ants"))).json()
        first.cancel()
        await asyncio.gather(first, return_exceptions=True)
    assert second["result"]["content"][0]["text"] == guest_research.BUSY
    assert second["result"]["isError"] is True


async def test_a_second_run_that_reads_progress_waits_its_turn(
    config, sharing, fake_cli, monkeypatch
):
    monkeypatch.setattr(guest_research, "WAITING_EVERY_S", 0.02)
    runner = guest_research.Researcher("http://127.0.0.1:18710", LOGIN_HEADER, fake_cli())
    await runner._lock.acquire()  # another friend's run
    steps = []

    async def step(text: str) -> None:
        steps.append(text)

    second = asyncio.ensure_future(runner.run({"question": "ants"}, "ben", step))
    gone = asyncio.ensure_future(runner.run({"question": "wasps"}, "cat", step))
    await asyncio.sleep(0.1)
    assert not second.done() and set(steps) == {guest_research.WAITING}
    gone.cancel()  # a friend who leaves the line does not block it
    await asyncio.gather(gone, return_exceptions=True)
    runner._lock.release()
    _, is_error = await asyncio.wait_for(second, 30)
    assert is_error is False
    assert not runner._lock.locked()


async def test_a_run_past_its_time_is_stopped(config, sharing, fake_cli, monkeypatch):
    monkeypatch.setitem(guest_research.TIMEOUT_S, "normal", 0.5)
    async with talk(door(config, fake_cli("slow"))) as guest:
        reply = (await guest.post(MCP, headers=LOGIN, json=call(1, question="bees"))).json()
    assert reply["result"]["isError"] is True
    assert "was stopped" in reply["result"]["content"][0]["text"]


async def test_a_failure_is_told_without_the_clis_text(config, sharing, fake_cli):
    async with talk(door(config, fake_cli("fail"))) as guest:
        reply = (await guest.post(MCP, headers=LOGIN, json=call(1, question="bees"))).json()
    text = reply["result"]["content"][0]["text"]
    assert reply["result"]["isError"] is True
    assert text == f"The owner's model was busy, so the research stopped. {guest_research.REPORT}"
    assert "127.0.0.1" not in text


def test_the_default_command_is_the_checkouts_pronis_research(monkeypatch, tmp_path):
    monkeypatch.delenv("PRONIS_RESEARCH_CLI", raising=False)
    monkeypatch.delenv("PRONIS_RESEARCH_CLI", raising=False)
    assert guest_research.command(tmp_path / "context") == [
        str(tmp_path / "research" / ".venv" / "bin" / "pronis-research")
    ]


async def test_a_caller_with_a_progress_token_gets_each_step_then_the_result(
    config, sharing, fake_cli
):
    """The phone app's Deep Research waited minutes with nothing shown (2026-11-11): a call
    carrying `_meta.progressToken` is answered as a stream, a step per notification."""
    async with talk(door(config, fake_cli())) as guest:
        plain = await guest.post(MCP, headers=LOGIN, json=call(1, question="bees"))
        asked = call(2, question="bees")
        asked["params"]["_meta"] = {"progressToken": "t1"}
        streamed = await guest.post(MCP, headers=LOGIN, json=asked)
    assert plain.headers["content-type"].startswith("application/json")
    assert streamed.headers["content-type"].startswith("text/event-stream")
    events = [json.loads(line[len("data: "):]) for line in streamed.text.splitlines()
              if line.startswith("data: ")]
    assert [e["params"] for e in events[:-1]] == [
        {"progressToken": "t1", "progress": 1, "message": "Searching the web: bees"},
        {"progressToken": "t1", "progress": 2, "message": "Reading https://a.example/bees"},
    ]
    assert events[-1]["id"] == 2
    assert events[-1]["result"] == plain.json()["result"]
    assert not events[-1]["result"]["isError"]


@pytest.mark.parametrize(
    "error", ["HTTP 503", "HTTP 429", "nothing readable", "presenter reply was not JSON"])
def test_every_failed_run_tells_the_agent_to_report_it_not_to_run_again(error):
    # 2026-11-11: "try again later" made the owner's phone agent start a second 10-minute run
    text = guest_research.failure(error)
    assert text.endswith(guest_research.REPORT)
    assert "try again later" not in text


async def test_a_stopped_run_tells_the_agent_to_report_it(config, sharing, fake_cli, monkeypatch):
    monkeypatch.setitem(guest_research.TIMEOUT_S, "normal", 0.5)
    async with talk(door(config, fake_cli("slow"))) as guest:
        reply = (await guest.post(MCP, headers=LOGIN, json=call(1, question="bees"))).json()
    assert reply["result"]["content"][0]["text"].endswith(guest_research.REPORT)


def test_a_page_cited_twice_is_listed_once_and_a_finding_without_one_has_no_number():
    text = guest_research.answer({
        "digest": "D.",
        "claims": [{"text": "A.", "url": "https://a.example"}, {"text": "B.", "url": None},
                   {"text": "C.", "url": "https://a.example"}],
        "sources": [{"url": "https://a.example"}],
    })  # fmt: skip
    assert text == (
        "D.\n\nFindings:\n1. A. [1]\n2. B.\n3. C. [1]\n\nSources:\n[1] https://a.example"
        "\n\nPages read: 1."
    )


def test_a_weak_finding_ends_with_the_mark_research_lends_and_an_old_research_is_unchanged():
    # research's `plugin.lent_answer` writes this suffix; its own test pins the same literal.
    mark = " (Limited support in the sources checked: an opinion)"
    claims = [{"text": "A.", "url": "https://a.example"},
              {"text": "B.", "url": "https://b.example", "weak": True},
              {"text": "C.", "url": None, "weak": True},
              {"text": "D.", "url": "https://a.example", "weak": False}]
    new = guest_research.answer({"digest": "D.", "claims": claims, "sources": []})
    assert new == (
        f"D.\n\nFindings:\n1. A. [1]\n2. B. [2]{mark}\n3. C.{mark}\n4. D. [1]"
        "\n\nSources:\n[1] https://a.example\n[2] https://b.example\n\nPages read: 0."
    )
    # research without the `weak` key at all gives today's text, unmarked
    plain = [{k: v for k, v in c.items() if k != "weak"} for c in claims]
    assert guest_research.answer({"digest": "D.", "claims": plain, "sources": []}) == (
        "D.\n\nFindings:\n1. A. [1]\n2. B. [2]\n3. C.\n4. D. [1]"
        "\n\nSources:\n[1] https://a.example\n[2] https://b.example\n\nPages read: 0."
    )


def test_the_weak_mark_matches_the_one_research_lends():
    """Both repos spell the weak mark; research's copy is the source.

    Research's file is read as text (its imports are not available here). It is looked for in
    ``PRONIS_RESEARCH_SRC`` (the research repo's root), then beside the main checkout of this repo
    (also from a worktree), then beside this directory; the test skips only when none exists.
    """
    import ast
    import os
    import subprocess
    from pathlib import Path

    here = Path(__file__).resolve()
    override = os.environ.get("PRONIS_RESEARCH_SRC")
    roots = [Path(override)] if override else []
    try:
        common = subprocess.run(
            ["git", "-C", str(here.parent), "rev-parse", "--path-format=absolute",
             "--git-common-dir"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip()
        roots.append(Path(common).parent.parent / "research")
    except (OSError, subprocess.SubprocessError):
        pass
    roots.append(here.parents[2] / "research")
    tried = [root / "src" / "research" / "plugin.py" for root in roots]
    plugin = next((p for p in tried if p.is_file()), None)
    if plugin is None:
        pytest.skip("research's plugin.py not found; tried " + ", ".join(map(str, tried)))
    lent = [
        ast.literal_eval(node.value)
        for node in ast.parse(plugin.read_text()).body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "LENT_WEAK" for t in node.targets)
    ]
    assert lent, "research's plugin.py no longer defines LENT_WEAK"
    assert guest_research.WEAK == lent[0]
