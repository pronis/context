"""Whether the local model thinks, per lane, as the owner switched it in the cockpit.

llama-server runs with thinking off (`--reasoning off`, DECISIONS D.22), but a request
carrying `chat_template_kwargs.enable_thinking: true` still thinks. So the server keeps
the default for every caller, and this module turns thinking on only for the lanes the
owner switched on in `thinking.json`, which surface writes. A body that already names
`enable_thinking` keeps it: the lanes that need a bare JSON reply send `false` themselves.

With thinking on, the model can leave the whole answer inside an unclosed thinking block,
so `content` comes back empty. `empty_reply` and `stream_reply_empty` spot that, and the
proxy asks once more with thinking off (`without_thinking`).

The chat lane's whole replies are streamed from llama-server all the same (`gather`), so
the reasoning can be shown while it is written and a hang-up reaches the model.
"""

from __future__ import annotations

import codecs
import json
import logging
import re
from collections.abc import AsyncIterator, Callable
from pathlib import Path

from context import pronis
from context.auth import GATEWAY, SURFACE

logger = logging.getLogger(__name__)

CHAT = "chat"
RESEARCH = "research"
LANES = (CHAT, RESEARCH)
LINE_BREAK = re.compile(r"\r\n|\r|\n")


async def sse_lines(response) -> AsyncIterator[str]:
    """An event stream's lines, split only at CRLF, CR or LF as the format says. httpx's
    `aiter_lines` also splits at U+2028 and U+0085, which a model's JSON may hold raw."""
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    # Only new text is split, so a long line read in small pieces costs linear time.
    pending: list[str] = []
    after_cr = False  # a CR ended the last text: an LF starting the next one belongs to it

    def lines(text: str) -> list[str]:
        nonlocal after_cr
        if after_cr and text:
            after_cr = False
            text = text[1:] if text.startswith("\n") else text
        if not text:
            return []
        after_cr = text.endswith("\r")
        *done, rest = LINE_BREAK.split(text)
        if done:
            done[0] = "".join(pending) + done[0]
            pending.clear()
        pending.append(rest)
        return done

    async for chunk in response.aiter_bytes():
        for line in lines(decoder.decode(chunk)):
            yield line
    for line in lines(decoder.decode(b"", final=True)):
        yield line
    if tail := "".join(pending):
        yield tail


def settings_file() -> Path:
    return Path(
        pronis.env("PRONIS_THINKING_FILE") or Path.home() / ".config/pronis/thinking.json"
    )


def switched_on(path: Path | None = None) -> frozenset[str]:
    """The lanes the owner turned thinking on for. No file is the normal state: none.
    An unreadable file is logged and also read as none, since thinking off is the
    behaviour every caller already copes with."""
    path = path or settings_file()
    try:
        raw = json.loads(path.read_text())
    except FileNotFoundError:
        return frozenset()
    except (OSError, ValueError) as exc:
        logger.warning("thinking settings %s unreadable (%s); thinking stays off", path, exc)
        return frozenset()
    if not isinstance(raw, dict):
        logger.warning("thinking settings %s is not an object; thinking stays off", path)
        return frozenset()
    return frozenset(lane for lane in LANES if raw.get(lane) is True)


def lane_of(who: str, task: str) -> str | None:
    """The engine names no task, so `gateway` with none is its chat (Talk panel, voice);
    the gateway's other callers (the coder's judge, the vault's research) name theirs."""
    if who == RESEARCH or task == RESEARCH:
        return RESEARCH
    if (who == GATEWAY and not task) or (who == SURFACE and task == CHAT):
        return CHAT
    return None


def names_thinking(payload: dict) -> bool:
    kwargs = payload.get("chat_template_kwargs")
    return isinstance(kwargs, dict) and "enable_thinking" in kwargs


def turn_on(payload: dict, who: str, task: str, path: Path | None = None) -> bool:
    """Set thinking on in `payload` when its lane is switched on and the caller named
    nothing itself; True when it did, which is what makes the reply worth checking."""
    if names_thinking(payload):
        return False
    lane = lane_of(who, task)
    if lane is None or lane not in switched_on(path):
        return False
    kwargs = payload.get("chat_template_kwargs")
    payload["chat_template_kwargs"] = {
        **(kwargs if isinstance(kwargs, dict) else {}),
        "enable_thinking": True,
    }
    return True


def not_streamed(body: bytes) -> bytes:
    payload = json.loads(body)
    payload["stream"] = False
    payload.pop("stream_options", None)
    payload.pop("return_progress", None)
    return json.dumps(payload).encode()


def without_thinking(body: bytes) -> bytes:
    """The same request with thinking off and not streamed: the retry is read whole."""
    payload = json.loads(not_streamed(body))
    payload["chat_template_kwargs"] = {
        **(payload.get("chat_template_kwargs") or {}),
        "enable_thinking": False,
    }
    return json.dumps(payload).encode()


def _message_is_empty(message: object) -> bool:
    if not isinstance(message, dict):
        return True
    return not str(message.get("content") or "").strip() and not message.get("tool_calls")


def empty_reply(answer: bytes) -> bool:
    """A whole reply whose first choice says nothing and calls no tool. A body that is
    not a completion at all (an error, not JSON) is not this failure and is left alone."""
    try:
        payload = json.loads(answer)
    except ValueError:
        return False
    if not isinstance(payload, dict) or not isinstance(payload.get("choices"), list):
        return False
    choices = payload["choices"]
    return not choices or _message_is_empty(choices[0].get("message"))


def reply_content(answer: bytes) -> str:
    payload = json.loads(answer)
    return str((payload["choices"][0].get("message") or {}).get("content") or "")


class StreamWatch:
    """Reads a streamed reply's SSE lines and says when one first carries content or a
    tool call. Until then the proxy holds the lines back (thinking only, or the end of a
    reply that never said anything), so a retry can replace them whole."""

    def __init__(self) -> None:
        self.said_something = False
        self.reply_id: str | None = None
        self.model: str | None = None

    def feed(self, line: str) -> None:
        if self.said_something or not line.startswith("data:"):
            return
        data = line[len("data:"):].strip()
        if data == "[DONE]":
            return
        try:
            chunk = json.loads(data)
        except ValueError:
            return
        if not isinstance(chunk, dict):
            return
        self.reply_id = self.reply_id or chunk.get("id")
        self.model = self.model or chunk.get("model")
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") if isinstance(choice, dict) else None
            if isinstance(delta, dict) and (
                str(delta.get("content") or "").strip() or delta.get("tool_calls")
            ):
                self.said_something = True


class StreamFailed(Exception):
    """llama-server opened the stream 200, then sent an error in it."""

    def __init__(self, body: bytes) -> None:
        super().__init__(body.decode("utf-8", "replace")[:200])
        self.body = body


async def gather(
    lines: AsyncIterator[str],
    on_reasoning: Callable[[str], None],
    on_reading: Callable[[int], None] = lambda percent: None,
) -> bytes:
    """A streamed reply read to its end, as the whole reply a non-streaming caller asked
    for. Each piece of reasoning goes to `on_reasoning` as it arrives, and how much of the
    prompt the model has read to `on_reading`, a percentage, since that can take a minute."""
    reply: dict = {"object": "chat.completion"}
    content, reasoning = "", ""
    calls: dict[int, dict] = {}
    finish = None
    async for line in lines:
        data = line[len("data:"):].strip() if line.startswith("data:") else ""
        if not data or data == "[DONE]":
            continue
        chunk = json.loads(data)
        if "error" in chunk:
            raise StreamFailed(data.encode())
        progress = chunk.get("prompt_progress") or {}
        if progress.get("total"):
            on_reading(min(100, 100 * progress.get("processed", 0) // progress["total"]))
        for field in ("id", "created", "model", "system_fingerprint", "usage", "timings"):
            if chunk.get(field) is not None:
                reply[field] = chunk[field]
        for choice in chunk.get("choices") or []:
            finish = choice.get("finish_reason") or finish
            delta = choice.get("delta") or {}
            content += delta.get("content") or ""
            if piece := delta.get("reasoning_content"):
                reasoning += piece
                on_reasoning(piece)
            for call in delta.get("tool_calls") or []:
                held = calls.setdefault(call.get("index", 0), {
                    "type": "function", "function": {"name": "", "arguments": ""},
                })
                held["id"] = call.get("id") or held.get("id", "")
                function = call.get("function") or {}
                held["function"]["name"] += function.get("name") or ""
                held["function"]["arguments"] += function.get("arguments") or ""
    message: dict = {"role": "assistant", "content": content or None}
    if reasoning:
        message["reasoning_content"] = reasoning
    if calls:
        message["tool_calls"] = [calls[index] for index in sorted(calls)]
    reply["choices"] = [{"index": 0, "finish_reason": finish or "stop", "message": message}]
    return json.dumps(reply).encode()


def as_stream(text: str, reply_id: str | None, model: str | None) -> bytes:
    """`text` as a whole streamed reply, shaped like llama-server's: content, stop, done."""

    def chunk(delta: dict, finish: str | None) -> str:
        return "data: " + json.dumps({
            "id": reply_id or "chatcmpl-thinking-retry",
            "object": "chat.completion.chunk",
            "model": model or "",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }) + "\n\n"

    return (
        chunk({"role": "assistant", "content": text}, None) + chunk({}, "stop") + "data: [DONE]\n\n"
    ).encode()
