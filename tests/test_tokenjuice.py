"""TokenJuice's contract: stash verbatim over the floor, never grow, round-trip exact."""

from __future__ import annotations

import pytest

from pronis_context.tokenjuice import FLOOR_BYTES, MARKER_RE, JuiceStash, parse_range, squeeze


@pytest.fixture
def stash(tmp_path) -> JuiceStash:
    store = JuiceStash(tmp_path / "juice.sqlite3")
    yield store
    store.close()


def test_text_at_or_under_the_floor_is_returned_unchanged(stash):
    exactly_at_floor = "x" * FLOOR_BYTES
    just_under = "x" * (FLOOR_BYTES - 1)

    assert squeeze(exactly_at_floor, stash) == exactly_at_floor
    assert squeeze(just_under, stash) == just_under


def test_text_over_the_floor_is_squeezed_and_carries_a_marker(stash):
    big = "the quick brown fox jumps over the lazy dog. " * 100

    squeezed = squeeze(big, stash)

    assert squeezed != big
    match = MARKER_RE.search(squeezed)
    assert match is not None


@pytest.mark.parametrize(
    "text",
    [
        "a" * (FLOOR_BYTES + 1),
        "y" * 5000,
        "\n".join(f"row {i}: some tool output value" for i in range(300)),
        "🚀" * 1500,  # dense multi-byte content
        "mixed ascii and 日本語 " * 200,
    ],
)
def test_squeezed_output_is_never_bigger_than_the_input(stash, text):
    raw_len = len(text.encode("utf-8"))

    squeezed = squeeze(text, stash)

    assert len(squeezed.encode("utf-8")) <= raw_len


def test_the_stashed_original_round_trips_byte_for_byte(stash):
    big = "".join(f"tool output line {i}\n" for i in range(200))

    squeezed = squeeze(big, stash)
    digest = MARKER_RE.search(squeezed).group(1)

    assert stash.get(digest) == big.encode("utf-8")


def test_the_same_content_stashed_twice_is_one_row(stash):
    big = "repeat me " * 400

    d1 = stash.put(big.encode("utf-8"))
    d2 = stash.put(big.encode("utf-8"))

    assert d1 == d2


def test_get_on_an_unknown_digest_is_none(stash):
    assert stash.get("0" * 64) is None


def test_ranged_get_returns_the_requested_slice(stash):
    content = bytes(range(256)) * 10
    digest = stash.put(content)

    assert stash.get(digest, 10, 20) == content[10:20]
    assert stash.get(digest, 0, None) == content
    assert stash.get(digest, len(content) - 5, 10_000) == content[-5:]


def test_parse_range_reads_start_end_and_suffix_forms():
    assert parse_range("bytes=0-9", 100) == (0, 10)
    assert parse_range("bytes=90-", 100) == (90, 100)
    assert parse_range("bytes=-10", 100) == (90, 100)
    assert parse_range("bytes=200-300", 100) is None
    assert parse_range("garbage", 100) is None
