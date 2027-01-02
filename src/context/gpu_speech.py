"""Transcription on this machine's GPU: the pronis-whisper worker, socket-activated on 18714.

The worker keeps one Whisper model on the card. A small model fits beside the chat model; one
that does not makes the door take a lease on the card gate (`Gate.lease`): requests in flight
end, new ones wait, llama-server is unloaded and the clip is transcribed. The lease and the warm
worker are kept for `whisper_keep_s` after the last clip, so live captions (a clip every ~11 s)
pay one swap per meeting rather than one per clip; then the worker is stopped, the queue goes on
and llama-server loads again when asked.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging

import httpx

from context import guests
from context.config import Config
from context.gate import Gate

logger = logging.getLogger(__name__)

PATH = "/v1/audio/transcriptions"
WARM_PATH = PATH + "/warm"
# MiB on the card per model, measured 2026-11-10 on an RTX 4050 (int8_float16): turbo peaked at
# 1,455, large-v3 at 4,928; the table rounds up. Any other name is taken as a large one.
NEED_MIB = {"large-v3-turbo": 1600, "large-v3": 5000}
DEFAULT_NEED_MIB = 5000
# Covers a cold start and a long clip; the worker answers one request at a time.
TIMEOUT = httpx.Timeout(120.0, connect=5.0)
# Stopped after a swap, so the chat model can load again into the room the worker held.
WHISPER_UNITS = ("pronis-whisper-proxy.service", "pronis-whisper.service")


async def free_mib() -> int | None:
    """Free memory on the card, or None when `nvidia-smi` cannot say. Only asked while
    llama-server is awake, so the card is awake anyway."""
    try:
        proc = await asyncio.create_subprocess_exec(
            "nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits",
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
        )  # fmt: skip
        out, _ = await proc.communicate()
        return int(out.decode().split()[0]) if proc.returncode == 0 else None
    except (OSError, ValueError, IndexError):
        return None


class GpuSpeech:
    def __init__(self, config: Config, gate: Gate, client: httpx.AsyncClient) -> None:
        self._config = config
        self._gate = gate
        self._client = client
        # The held lease, between a swap and `whisper_keep_s` after the last clip.
        self._held: contextlib.AsyncExitStack | None = None
        # The worker took its model beside the chat model and may still hold it.
        self._beside = False
        self._taking = asyncio.Lock()
        self._busy = 0
        self._last = 0.0
        self._watch: asyncio.Task | None = None

    @property
    def model(self) -> str:
        return self._config.whisper_model

    def need_mib(self) -> int:
        return self._config.whisper_need_mib or NEED_MIB.get(self.model, DEFAULT_NEED_MIB)

    async def fits(self) -> bool:
        """Room for the model beside what the card holds now, its own copy there included: the
        free memory no longer counts it. An unreadable card is no room."""
        if await guests._asleep(self._config.llama_backend):
            return True
        if self._beside and await asyncio.to_thread(guests.whisper_on_card):
            return True
        free = await free_mib()
        return free is not None and free >= self.need_mib()

    async def _post(self, form: dict, upload: tuple) -> httpx.Response:
        return await self._client.post(self._config.speech_gpu_url + PATH, data=form,
                                       files={"file": upload}, timeout=TIMEOUT)  # fmt: skip

    async def send(self, form: dict, upload: tuple) -> httpx.Response:
        """The clip to the worker, with the card cleared first when the model needs it.
        Raises httpx.HTTPError when the worker cannot be reached."""
        form = {**form, "model": self.model}
        if self._held is None and not self._taking.locked() and await self.fits():
            response = await self._post(form, upload)
            self._beside = response.status_code == 200
            return response
        self._beside = False
        await self._lease()
        self._busy += 1
        try:
            return await self._post(form, upload)
        finally:
            self._busy -= 1
            self._last = asyncio.get_running_loop().time()
            if self._config.whisper_keep_s <= 0:
                if not self._busy:
                    await self._give_back()
            elif self._watch is None:
                self._watch = asyncio.get_running_loop().create_task(self._idle())

    async def warm(self) -> bool:
        """The model on the card before a clip comes. Never at the chat model's cost: with no
        room beside it nothing is loaded, and the clip itself asks for the swap."""
        if self._held is not None or self._taking.locked() or not await self.fits():
            return False
        try:
            response = await self._client.post(
                self._config.speech_gpu_url + WARM_PATH, json={"model": self.model}, timeout=TIMEOUT
            )
        except httpx.HTTPError as exc:
            logger.info("the GPU transcriber was not warmed: %s", type(exc).__name__)
            return False
        if response.status_code != 200:  # a voice addon from before this route: 404
            return False
        self._beside = True
        return True

    async def _lease(self) -> None:
        async with self._taking:
            if self._held is not None:
                return
            stack = contextlib.AsyncExitStack()
            await stack.enter_async_context(self._gate.lease())
            logger.info("%s does not fit beside the model; leasing the card", self.model)
            try:
                await guests.unload_model()
            except BaseException:
                await stack.aclose()
                raise
            self._held = stack

    async def _give_back(self) -> None:
        """The worker off the card, then the lease released, so the chat model reloads into room."""
        async with self._taking:
            stack, self._held = self._held, None
            if stack is None:
                return
            try:
                await guests.unload_model(WHISPER_UNITS)
            finally:
                await stack.aclose()

    async def _idle(self) -> None:
        loop = asyncio.get_running_loop()
        keep = self._config.whisper_keep_s
        try:
            while self._busy or loop.time() < self._last + keep:
                await asyncio.sleep(max(self._last + keep - loop.time(), 0.05))
            await self._give_back()
        finally:
            self._watch = None
