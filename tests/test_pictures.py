"""The picture a video starts from: its data URI checked and its size read from the header."""

from __future__ import annotations

import base64
import struct
import zlib

import pytest

from context.pictures import PictureError, dimensions, read_picture


def chunk(kind: bytes, body: bytes) -> bytes:
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))


def png(w: int, h: int) -> bytes:
    row = b"\x00" + b"\x00\x00\x00" * w
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(row * h)) + chunk(b"IEND", b""))  # fmt: skip


def jpeg(w: int, h: int) -> bytes:
    app0 = b"\xff\xe0" + struct.pack(">H", 16) + b"JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
    dqt = b"\xff\xdb" + struct.pack(">H", 67) + b"\x00" + b"\x10" * 64
    sof = b"\xff\xc0" + struct.pack(">HBHHB", 11, 8, h, w, 1) + b"\x01\x11\x00"
    return b"\xff\xd8" + app0 + dqt + sof + b"\xff\xd9"


def riff(body: bytes) -> bytes:
    return b"RIFF" + struct.pack("<I", 4 + len(body)) + b"WEBP" + body


def webp_lossy(w: int, h: int) -> bytes:
    frame = b"\x10\x02\x00" + b"\x9d\x01\x2a" + struct.pack("<HH", w, h) + b"\x00" * 8
    return riff(b"VP8 " + struct.pack("<I", len(frame)) + frame)


def webp_lossless(w: int, h: int) -> bytes:
    frame = b"\x2f" + struct.pack("<I", (w - 1) | ((h - 1) << 14)) + b"\x00" * 8
    return riff(b"VP8L" + struct.pack("<I", len(frame)) + frame)


def webp_extended(w: int, h: int) -> bytes:
    frame = b"\x00" * 4 + (w - 1).to_bytes(3, "little") + (h - 1).to_bytes(3, "little")
    return riff(b"VP8X" + struct.pack("<I", len(frame)) + frame)


def uri(data: bytes, kind: str = "png") -> str:
    return f"data:image/{kind};base64,{base64.b64encode(data).decode()}"


@pytest.mark.parametrize("make", [png, jpeg, webp_lossy, webp_lossless, webp_extended])
@pytest.mark.parametrize("size", [(640, 480), (480, 640), (1, 1), (16383, 9)])
def test_a_header_gives_its_width_and_height(make, size):
    if make is webp_lossy and max(size) > 16383:
        pytest.skip("VP8 has 14 bits")
    assert dimensions(make(*size)) == size


@pytest.mark.parametrize("data", [b"", b"GIF89a....", b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff\xe0",
                                  riff(b"JUNK\x00\x00\x00\x00")])  # fmt: skip
def test_a_header_that_is_cut_or_unknown_has_no_size(data):
    assert dimensions(data) is None


def test_a_picture_is_read_with_its_size():
    got = read_picture(uri(jpeg(832, 480), "jpeg"), "image", 10_000)
    assert (got.width, got.height) == (832, 480)


@pytest.mark.parametrize(
    "value",
    [42, None, "https://example.com/a.png", "data:image/gif;base64,R0lGOD", "data:text/plain,hi",
     "data:image/png;base64", "data:image/png,AAAA"],
)  # fmt: skip
def test_anything_but_a_base64_png_jpeg_or_webp_uri_is_refused(value):
    with pytest.raises(PictureError) as err:
        read_picture(value, "image", 10_000)
    assert (err.value.status, err.value.code) == (400, "invalid_request")
    assert err.value.message == "`image` must be a data:image/png, jpeg or webp;base64, URI"


def test_bad_base64_is_refused():
    with pytest.raises(PictureError) as err:
        read_picture("data:image/png;base64,@@@@", "last_frame", 10_000)
    assert err.value.message == "`last_frame` is not valid base64"


def test_a_picture_whose_bytes_are_another_type_is_refused():
    with pytest.raises(PictureError) as err:
        read_picture(uri(png(8, 8), "jpeg"), "image", 10_000)
    assert err.value.status == 400
    assert err.value.message == "`image` is not a jpeg picture, whatever its type says"


def test_a_picture_with_no_readable_header_is_refused():
    with pytest.raises(PictureError) as err:
        read_picture(uri(png(8, 8)[:20]), "image", 10_000)
    assert err.value.message == "`image` is not a readable picture"


def test_a_picture_over_the_limit_is_too_large_before_and_after_decoding():
    big = png(300, 300)
    assert len(big) > 300
    for limit in (len(big) - 1, 100):
        with pytest.raises(PictureError) as err:
            read_picture(uri(big), "image", limit)
        assert (err.value.status, err.value.code) == (413, "too_large")
        assert err.value.message == f"`image` is over {limit} bytes"
    assert read_picture(uri(big), "image", len(big)).width == 300
