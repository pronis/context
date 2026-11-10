"""Transcription on this machine's GPU: the hai-whisper worker, socket-activated on 18714.

The worker keeps one Whisper model on the card. A small model fits beside the chat model; one
that does not makes the door take a lease on the card gate (`Gate.lease`): requests in flight
end, new ones wait, llama-server is unloaded, the clip is transcribed, the worker is stopped,
the queue goes on and llama-server loads again when asked.
"""

from __future__ import annotations

import asyncio
import logging

import httpx

from hai_context import guests
from hai_context.config import Config
from hai_context.gate import Gate

logger = logging.getLogger(__name__)

PATH = "/v1/audio/transcriptions"
# MiB on the card per model, measured 2026-11-10 on an RTX 4050 (int8_float16): turbo peaked at
# 1,455, large-v3 at 4,928; the table rounds up. Any other name is taken as a large one.
NEED_MIB = {"large-v3-turbo": 1600, "large-v3": 5000}
DEFAULT_NEED_MIB = 5000
# Covers a cold start and a long clip; the worker answers one request at a time.
TIMEOUT = httpx.Timeout(120.0, connect=5.0)
# Stopped after a swap, so the chat model can load again into the room the worker held.
WHISPER_UNITS = ("hai-whisper-proxy.service", "hai-whisper.service")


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

    @property
    def model(self) -> str:
        return self._config.whisper_model

    def need_mib(self) -> int:
        return self._config.whisper_need_mib or NEED_MIB.get(self.model, DEFAULT_NEED_MIB)

    async def fits(self) -> bool:
        """Room for the model beside what the card holds now. An unreadable card is no room."""
        if await guests._asleep(self._config.llama_backend):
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
        if await self.fits():
            return await self._post(form, upload)
        logger.info("%s does not fit beside the model; leasing the card", self.model)
        async with self._gate.lease():
            await guests.unload_model()
            try:
                return await self._post(form, upload)
            finally:
                await guests.unload_model(WHISPER_UNITS)
