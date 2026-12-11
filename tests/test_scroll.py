"""The scroll's contract: verbatim in, evicted by span, expandable back out."""

from __future__ import annotations

import pytest

from context.scroll import EVICT_AT, ScrollStore, Turn, session_key

SESSION = "s1"


@pytest.fixture
def scroll(tmp_path) -> ScrollStore:
    store = ScrollStore(tmp_path / "scroll.sqlite3", window_tokens=1000)
    yield store
    store.close()


def fill(scroll: ScrollStore, count: int, tokens: int = 100) -> None:
    for i in range(1, count + 1):
        scroll.append(
            SESSION,
            Turn(
                role="user" if i % 2 else "assistant",
                content=f"turn {i} said something worth keeping",
                tokens=tokens,
                token_source="estimate",
            ),
        )


def test_an_explicit_session_header_wins():
    messages = [{"role": "user", "content": "hi"}]

    assert session_key({"x-pronis-session": " chat-7 "}, messages) == "chat-7"


def test_the_derived_key_survives_the_core_truncating_its_own_history():
    """The core drops the middle of the history it resends; the opening it keeps identifies it."""
    opening = [
        {"role": "system", "content": "you are an assistant"},
        {"role": "user", "content": "first question"},
    ]
    full = opening + [{"role": "assistant", "content": "an answer"}] * 3
    truncated = opening + [{"role": "user", "content": "much later"}]

    assert session_key({}, full) == session_key({}, truncated)
    assert session_key({}, full).startswith("auto-")


def test_a_different_conversation_gets_a_different_key():
    a = session_key({}, [{"role": "user", "content": "about cats"}])
    b = session_key({}, [{"role": "user", "content": "about dogs"}])

    assert a != b


def test_only_the_messages_not_already_on_the_scroll_are_new(scroll):
    history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    for turn in scroll.unrecorded(SESSION, history):
        scroll.append(SESSION, Turn(turn.role, turn.content, tokens=1, token_source="estimate"))

    fresh = scroll.unrecorded(SESSION, history + [{"role": "user", "content": "again"}])

    assert [(t.role, t.content) for t in fresh] == [("user", "again")]


def test_a_genuinely_repeated_message_is_recorded_twice(scroll):
    scroll.append(SESSION, Turn("user", "ok", tokens=1, token_source="estimate"))

    (turn,) = scroll.unrecorded(SESSION, [{"role": "user", "content": "ok"}] * 2)
    assert (turn.role, turn.content) == ("user", "ok")


def test_nothing_is_evicted_below_the_threshold(scroll):
    fill(scroll, 8)  # 800 tokens, exactly 80% of a 1000-token window

    assert scroll.evict_above == int(1000 * EVICT_AT)
    assert scroll.evict_to_budget(SESSION) is None
    assert len(scroll.live_turns(SESSION)) == 8


def test_eviction_leaves_one_headline_and_the_span_expands_back(scroll):
    fill(scroll, 10)
    before = [(row["seq"], row["role"], row["content"]) for row in scroll.turns(SESSION)]

    span_id = scroll.evict_to_budget(SESSION)

    assert span_id is not None
    span = scroll.span(span_id)
    assert (span["first_seq"], span["last_seq"]) == (1, 2)
    assert scroll.live_tokens(SESSION) <= scroll.evict_above

    view = scroll.view(SESSION)
    assert view[0]["kind"] == "headline"
    assert view[0]["span"] == span_id
    assert f"/v1/context/spans/{span_id}" in view[0]["text"]
    assert "\n" not in view[0]["text"]
    assert [entry["seq"] for entry in view[1:]] == list(range(3, 11))

    expanded = [(row["seq"], row["role"], row["content"]) for row in scroll.span_turns(span_id)]
    assert expanded == before[:2]
    assert [(row["seq"], row["role"], row["content"]) for row in scroll.turns(SESSION)] == before


def test_eviction_never_takes_the_newest_turns(scroll):
    fill(scroll, 4, tokens=10_000)

    scroll.evict_to_budget(SESSION)

    assert [row["seq"] for row in scroll.live_turns(SESSION)] == [3, 4]


def test_repeated_eviction_walks_forward_in_contiguous_spans(scroll):
    fill(scroll, 10)
    first = scroll.evict_to_budget(SESSION)
    fill(scroll, 4)

    second = scroll.evict_to_budget(SESSION)

    spans = scroll.spans(SESSION)
    assert [s["id"] for s in spans] == [first, second]
    assert spans[1]["first_seq"] == spans[0]["last_seq"] + 1
    assert len(scroll.span_turns(first)) + len(scroll.span_turns(second)) + len(
        scroll.live_turns(SESSION)
    ) == 14


def test_an_evicted_turn_is_still_found_by_full_text_search(scroll):
    scroll.append(SESSION, Turn("user", "the aardvark ate the ants", 400, "estimate"))
    fill(scroll, 8)
    scroll.evict_to_budget(SESSION)

    (hit,) = scroll.search("aardvark")

    assert hit["seq"] == 1
    assert hit["span_id"] is not None
    assert hit["content"] == "the aardvark ate the ants"


def test_search_can_be_confined_to_one_session(scroll):
    scroll.append(SESSION, Turn("user", "aardvark", 1, "estimate"))
    scroll.append("other", Turn("user", "aardvark", 1, "estimate"))

    assert len(scroll.search("aardvark")) == 2
    assert len(scroll.search("aardvark", session_key="other")) == 1
