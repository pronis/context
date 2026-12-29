"""The owner's research, lent to guests at `POST /mcp` as one more tool, `research`.

A run is research's own CLI in a subprocess (the pattern surface's research tab uses),
never an import: `ask --no-save --no-critic --where web --depth <d>`. So a lent run reads the
web only (never the owner's code, docs or vault), writes nothing on this box, and never calls
the critic, which is a cloud model: a guest's question does not leave the box or spend the
owner's budget. Its model calls go back through this door as the guest (`PRONIS_RESEARCH_PROXY`,
`PRONIS_RESEARCH_HEADERS`), so they wait at the same gate, count against the guest's daily
tokens, and are refused while another program holds the graphics card.

One run at a time across every guest: a run is minutes of the model. A second one waits its
turn, and is told so, when its caller reads progress; one that reads none would only see its
tool call time out, so it is told to try again.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import secrets
import shlex
import signal
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from context import guest_confine, pronis

logger = logging.getLogger(__name__)

DEPTHS = ("normal", "extended")
#: research's own cap on a question (`cli.MAX_QUESTION_CHARS`), restated: sidecars
#: integrate over the wire, not over cross-repo imports.
MAX_QUESTION_CHARS = 500
#: A normal run is about one model call per page read (`Config.research_sources`, 6 by default);
#: an extended one splits the question into up to four angles of that many pages each.
TIMEOUT_S = {"normal": 600.0, "extended": 1500.0}
# The run's model calls carry this header with the door's per-process key, so the door can
# tell them from the same guest's chats: Tailscale Serve passes a client's own headers through,
# so the header alone proves nothing, the key does.
KEY_HEADER = "x-pronis-lent-research"
#: From `context/`, the checkout layout the composition runs from.
DEFAULT_COMMAND = "../research/.venv/bin/pronis-research"
#: The door's search fallback, `research search`: one ddgs query takes about two seconds.
SEARCH_TIMEOUT_S = 20.0
SEARCH_RESULTS = 10
#: Findings handed back, so the answer stays small enough for the guest's model to use.
MAX_CLAIMS = 20
#: Ends a finding the run's source rating called weak (only sources of a weak kind back it), as
#: research's `plugin.lent_answer` writes it: the digest calls those opinions, so the numbered
#: list must not present them as plain findings. An older research sends no `weak` key.
WEAK = " (Limited support in the sources checked: an opinion)"

TOOL = {
    "name": "research",
    "description": (
        "Research a question on the web and get cited findings: the owner's research method "
        "searches, reads several pages and keeps only what a page actually says. Use it when "
        "the user asks you to research, look into or find sources on something (recherche, "
        "sources). Takes one to several minutes. depth 'extended' splits the question into "
        "several angles and reads more pages; use it for broad questions or when the user "
        "asks for deep or thorough research (recherche approfondie)."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "question": {"type": "string", "description": "The question, in the user's words."},
            "depth": {"type": "string", "enum": list(DEPTHS), "default": "normal"},
        },
        "required": ["question"],
    },
}

#: research prints each step on stderr behind this prefix when `PROGRESS_ENV` is set
#: (`synth.progress`); the run's caller sees them as MCP progress notifications.
PROGRESS_ENV = "PRONIS_RESEARCH_PROGRESS"
PROGRESS_PREFIX = "progress: "
Progress = Callable[[str], Awaitable[None]]

#: One step of a run that waits for another friend's, and how often it is said again: under the
#: 60 s without a word after which the app's MCP client gives up.
WAITING = "Waiting for another friend's research to finish"
WAITING_EVERY_S = 30.0
BUSY = "Another research is running for someone right now; try again in a few minutes."
# Said after every failed run. "Try again later" alone made an agent start a second
# 10-minute run on its own (owner's phone, 2026-11-11).
REPORT = ("Tell the person the research failed and why; do not run the research again"
          " unless they ask.")  # fmt: skip


def command(repo_root: Path | None = None) -> list[str]:
    """The CLI's argv: `PRONIS_RESEARCH_CLI` (the name surface reads), else the checkout's."""
    argv = shlex.split(pronis.env("PRONIS_RESEARCH_CLI") or DEFAULT_COMMAND)
    root = repo_root or Path(__file__).resolve().parents[2]
    if argv and not Path(argv[0]).is_absolute():
        argv[0] = os.path.normpath(root / argv[0])
    return argv


def arguments(args: dict[str, Any]) -> tuple[str, str]:
    """The question and depth, or ValueError with a message the guest's model can act on."""
    question = str(args.get("question", "")).strip()
    if not question:
        raise ValueError("question is empty")
    if len(question) > MAX_QUESTION_CHARS:
        raise ValueError(f"question is over {MAX_QUESTION_CHARS} characters; ask it shorter")
    depth = str(args.get("depth") or "normal").strip().lower()
    if depth not in DEPTHS:
        raise ValueError(f"depth must be one of {', '.join(DEPTHS)}")
    return question, depth


def argv(question: str, depth: str, base: list[str] | None = None, sources: int = 6) -> list[str]:
    # `--` so a question that starts with a dash is still the question.
    return [
        *(base or command()), "ask", "--no-save", "--no-critic", "--where", "web",
        "--depth", depth, "--max-sources", str(sources), "--", question,
    ]  # fmt: skip


def child_env(
    door_url: str, login_header: str, login: str, searxng: str = "", key: str = ""
) -> dict[str, str]:
    """The run's model calls come back through the door; its searches go to the door's own
    SearXNG first, then research's ddgs fallback."""
    headers = {login_header: login, **({KEY_HEADER: key} if key else {})}
    # Nothing of the owner's environment: the run is confined and has no use for it.
    env = {
        "LANG": os.environ.get("LANG", "C.UTF-8"),
        "PRONIS_RESEARCH_PROXY": door_url,
        "PRONIS_RESEARCH_HEADERS": json.dumps(headers),
    }
    if searxng:
        env["PRONIS_RESEARCH_SEARXNG_URL"] = searxng
    return env


def loopback_ports(*urls: str) -> list[int]:
    """The host ports a confined run reaches by loopback: those of the loopback URLs given."""
    ports = []
    for url in urls:
        parts = urlsplit(url)
        if url and parts.hostname in ("127.0.0.1", "localhost", "::1") and parts.port:
            ports.append(parts.port)
    return sorted(set(ports))


def answer(result: dict[str, Any]) -> str:
    """The digest, the findings citing their pages by number, then each page once."""
    lines = [str(result.get("digest") or "").strip()]
    claims = [c for c in result.get("claims") or [] if isinstance(c, dict) and c.get("text")]
    # Each page is listed once and cited by number: a URL and a quote under every finding made
    # the answer twice as long and said each thing twice (friend's report, 2026-12-24).
    cited: dict[str, int] = {}
    if claims:
        lines += ["", "Findings:"]
        for n, claim in enumerate(claims[:MAX_CLAIMS], 1):
            url = claim.get("url")
            mark = f" [{cited.setdefault(url, len(cited) + 1)}]" if url else ""
            weak = WEAK if claim.get("weak") else ""
            lines.append(f"{n}. {claim['text']}{mark}{weak}")
    if cited:
        lines += ["", "Sources:", *(f"[{n}] {url}" for url, n in cited.items())]
    footer = [f"Pages read: {len(result.get('sources') or [])}."]
    angles = [a for a in result.get("angles") or [] if isinstance(a, str)]
    if len(angles) > 1:
        footer.append(f"Angles searched: {len(angles)}.")
    tokens = result.get("tokens")
    if isinstance(tokens, dict) and isinstance(tokens.get("total"), int) and tokens["total"] > 0:
        footer.append(f"Model tokens used: {tokens['total']:,}.")
    lines += ["", " ".join(footer)]
    return "\n".join(lines).strip()


def failure(error: str) -> str:
    """What the guest is told when a run fails: never the CLI's text, which can name a path
    or this box's addresses."""
    if "503" in error:
        why = "The owner's model was busy, so the research stopped."
    elif "429" in error:
        why = "Today's allowance on the owner's model is used up; the research stopped."
    elif "nothing readable" in error or "no claim" in error:
        why = "The research found no page it could cite for this question; other words may work."
    else:
        why = "The research did not finish."
    return f"{why} {REPORT}"


async def _stop(proc: asyncio.subprocess.Process) -> None:
    # pasta, bwrap and the program share the session `spawn` started: kill them all.
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGKILL)
    await proc.wait()


class Researcher:
    """Runs one lent research at a time."""

    def __init__(
        self,
        door_url: str,
        login_header: str,
        base: list[str] | None = None,
        searxng: str = "",
        sources: int = 6,
    ) -> None:
        self._door_url = door_url
        self._searxng = searxng
        self._sources = sources
        self._login_header = login_header
        self._base = base
        self._lock = asyncio.Lock()
        self.key = secrets.token_urlsafe(24)
        self._runs: dict[str, str] = {}  # run key -> login, only while that run lasts

    async def run(
        self, args: dict[str, Any], login: str, on_progress: Progress | None = None
    ) -> tuple[str, bool]:
        """`(text, is_error)` for the MCP result; ``on_progress`` gets each step as it happens."""
        question, depth = arguments(args)
        if self._lock.locked() and on_progress is None:
            return BUSY, True
        # The confined run reaches the door only as `/as/<run key>`: a login it names is ignored.
        run_key = secrets.token_urlsafe(24)
        env = child_env(f"{self._door_url}/as/{run_key}", self._login_header, login,
                        self._searxng, self.key)  # fmt: skip
        if on_progress is not None:
            env[PROGRESS_ENV] = "1"
        async with self._turn(on_progress):
            self._runs[run_key] = login
            try:
                return await self._invoke(
                    argv(question, depth, self._base, self._sources),
                    env,
                    TIMEOUT_S[depth],
                    on_progress,
                )
            finally:
                del self._runs[run_key]

    @contextlib.asynccontextmanager
    async def _turn(self, on_progress: Progress | None) -> AsyncIterator[None]:
        """The run lock, first come first served, saying every `WAITING_EVERY_S` that it waits:
        the steps are also what keeps the caller's connection open."""
        got = asyncio.ensure_future(self._lock.acquire())
        try:
            await asyncio.wait({got}, timeout=0.01)
            while not got.done():
                if on_progress is not None:
                    await on_progress(WAITING)
                await asyncio.wait({got}, timeout=WAITING_EVERY_S)
            yield
        finally:
            if got.done():
                self._lock.release()
            else:
                got.cancel()

    def login_for(self, run_key: str) -> str | None:
        return self._runs.get(run_key)

    async def search(self, query: str) -> dict[str, Any]:
        """research's search chain for a query the door's SearXNG failed or found nothing
        for: `{"results": [{title, url, content}]}`, empty on any failure. Not under the run
        lock: a search is seconds and spends no model."""
        cmd = [*(self._base or command()), "search", "--max-results", str(SEARCH_RESULTS),
               "--", query]  # fmt: skip
        # The door has just tried its SearXNG: straight to ddgs, so none of its URL is passed.
        env = {"LANG": os.environ.get("LANG", "C.UTF-8")}
        try:
            proc, cleanup = await guest_confine.spawn(
                cmd, env=env, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL
            )
        except guest_confine.Refused as exc:
            logger.warning("the search fallback not started: %s", exc)
            return {"results": []}
        except OSError as exc:
            logger.warning("the search fallback could not start %s: %s", cmd[0], exc)
            return {"results": []}
        try:
            out, _ = await asyncio.wait_for(proc.communicate(), SEARCH_TIMEOUT_S)
        except TimeoutError:
            await _stop(proc)
            return {"results": []}
        except asyncio.CancelledError:
            await asyncio.shield(_stop(proc))
            raise
        finally:
            cleanup()
        try:
            parsed = json.loads(out.decode(errors="replace").strip() or "null")
        except ValueError:
            parsed = None
        hits = parsed.get("results") if isinstance(parsed, dict) else None
        return {
            "results": [
                {**hit, "content": hit.get("snippet", "")}
                for hit in (hits if isinstance(hits, list) else [])
                if isinstance(hit, dict)
            ]
        }

    async def _invoke(
        self,
        cmd: list[str],
        env: dict[str, str],
        timeout: float,
        on_progress: Progress | None = None,
    ) -> tuple[str, bool]:
        ports = loopback_ports(self._door_url, self._searxng)
        try:
            proc, cleanup = await guest_confine.spawn(
                cmd, env=env, ports=ports,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            )  # fmt: skip
        except guest_confine.Refused as exc:
            logger.warning("lent research not started: %s", exc)
            return str(exc), True
        except OSError as exc:
            logger.warning("lent research could not start %s: %s", cmd[0], exc)
            return "The owner's research tool is not installed right now.", True

        async def errors() -> bytes:
            kept = []
            async for raw in proc.stderr:
                line = raw.decode(errors="replace").rstrip()
                if on_progress is not None and line.startswith(PROGRESS_PREFIX):
                    await on_progress(line.removeprefix(PROGRESS_PREFIX))
                else:
                    kept.append(raw)
            return b"".join(kept)

        async def finish() -> tuple[bytes, bytes]:
            out, err = await asyncio.gather(proc.stdout.read(), errors())
            await proc.wait()
            return out, err

        try:
            out, err = await asyncio.wait_for(finish(), timeout)
        except TimeoutError:
            await _stop(proc)
            minutes = f"{timeout / 60:.0f}"
            return f"The research ran past {minutes} minutes and was stopped. {REPORT}", True
        except asyncio.CancelledError:
            # The guest left: the model must not keep working for nobody.
            await asyncio.shield(_stop(proc))
            raise
        finally:
            cleanup()
        try:
            parsed = json.loads(out.decode(errors="replace").strip() or "null")
        except ValueError:
            parsed = None
        if proc.returncode != 0 or not isinstance(parsed, dict) or "error" in parsed:
            detail = parsed.get("error") if isinstance(parsed, dict) else None
            detail = str(detail or err.decode(errors="replace").strip()[-500:])
            logger.warning("lent research failed: %s", detail)
            return failure(detail), True
        return answer(parsed), False
