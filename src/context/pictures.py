"""A picture a caller hands the door as a `data:image/...;base64,` URI (a video's first or last
frame): checked, decoded and measured with the stdlib only, so the door never forwards bytes it
has not looked at."""

from __future__ import annotations

import base64
import binascii
import math
import re
import struct
from dataclasses import dataclass

_URI = re.compile(r"data:image/(png|jpeg|webp);base64,(.*)", re.DOTALL)
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
# A JPEG marker that starts a frame header (SOFn) but is not DHT, JPG or DAC.
_JPEG_FRAMES = frozenset(range(0xC0, 0xD0)) - {0xC4, 0xC8, 0xCC}
# The frame header sits after the JPEG's metadata segments, which a photo can make hundreds of
# kilobytes long and which the scan skips by their length. The scan is a Python loop on the
# event loop, so it is bounded by its work (byte-wise resync steps, segments) rather than by
# the offset it reaches: a flood of garbage still ends fast.
JPEG_RESYNC_STEPS = 64 * 1024
JPEG_SEGMENTS = 4096
DEFAULT_MAX_SIDE = 8192


class PictureError(Exception):
    def __init__(self, status: int, message: str, code: str) -> None:
        super().__init__(message)
        self.status, self.message, self.code = status, message, code


@dataclass(frozen=True)
class Picture:
    width: int
    height: int


def b64_len(raw_bytes: int) -> int:
    """The base64 text length of `raw_bytes` bytes."""
    return 4 * math.ceil(raw_bytes / 3)


def dimensions(data: bytes) -> tuple[int, int] | None:
    """(width, height) from a PNG, JPEG or WebP header, or None when it cannot be read."""
    try:
        if data.startswith(PNG_MAGIC) and data[12:16] == b"IHDR":
            return struct.unpack(">II", data[16:24])
        if data.startswith(b"\xff\xd8\xff"):
            return _jpeg(data)
        if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
            return _webp(data)
    except (struct.error, IndexError):
        return None
    return None


def _jpeg(data: bytes) -> tuple[int, int] | None:
    i = 2
    end = len(data)
    steps = segments = 0
    while i + 4 <= end and steps < JPEG_RESYNC_STEPS and segments < JPEG_SEGMENTS:
        if data[i] != 0xFF:
            i += 1
            steps += 1
            continue
        marker = data[i + 1]
        if marker == 0xFF:
            i += 1
            steps += 1
        elif marker in (0x01, 0xD8) or 0xD0 <= marker <= 0xD7:
            i += 2
        elif marker in _JPEG_FRAMES:
            height, width = struct.unpack(">HH", data[i + 5 : i + 9])
            return width, height
        else:
            i += 2 + struct.unpack(">H", data[i + 2 : i + 4])[0]
            segments += 1
    return None


def _webp(data: bytes) -> tuple[int, int] | None:
    kind = data[12:16]
    if kind == b"VP8 " and data[23:26] == b"\x9d\x01\x2a":
        w, h = struct.unpack("<HH", data[26:30])
        return w & 0x3FFF, h & 0x3FFF
    if kind == b"VP8L" and data[20] == 0x2F:
        bits = struct.unpack("<I", data[21:25])[0]
        return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
    if kind == b"VP8X":
        return (int.from_bytes(data[24:27], "little") + 1,
                int.from_bytes(data[27:30], "little") + 1)  # fmt: skip
    return None


def read_picture(value: object, field: str, max_bytes: int,
                 max_side: int = DEFAULT_MAX_SIDE) -> Picture:
    """`value` is a `data:image/(png|jpeg|webp);base64,` URI decoding to at most `max_bytes`
    bytes whose magic matches the declared type and whose sides are at most `max_side` pixels;
    raises PictureError (400, or 413 when too big)."""
    match = _URI.fullmatch(value) if isinstance(value, str) else None
    if match is None:
        raise PictureError(400, f"`{field}` must be a data:image/png, jpeg or webp;base64, URI",
                           "invalid_request")  # fmt: skip
    kind, text = match.groups()
    if len(text) > b64_len(max_bytes) + 64:  # slack for line breaks, before decoding a flood
        raise PictureError(413, f"`{field}` is over {max_bytes} bytes", "too_large")
    try:
        data = base64.b64decode("".join(text.split()), validate=True)
    except (binascii.Error, ValueError):
        raise PictureError(400, f"`{field}` is not valid base64", "invalid_request") from None
    if len(data) > max_bytes:
        raise PictureError(413, f"`{field}` is over {max_bytes} bytes", "too_large")
    magic = {"png": data.startswith(PNG_MAGIC), "jpeg": data.startswith(b"\xff\xd8\xff"),
             "webp": data[:4] == b"RIFF" and data[8:12] == b"WEBP"}  # fmt: skip
    if not magic[kind]:
        raise PictureError(400, f"`{field}` is not a {kind} picture, whatever its type says",
                           "invalid_request")  # fmt: skip
    size = dimensions(data)
    if size is None or not all(size):
        raise PictureError(400, f"`{field}` is not a readable picture", "invalid_request")
    if max(size) > max_side:
        raise PictureError(400, f"`{field}` is over {max_side} pixels on a side", "invalid_request")
    return Picture(*size)
