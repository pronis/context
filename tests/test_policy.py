"""The policy table in action: pinned blocks stay, sections drain in order, headlines fold into
a visible compaction marker, and restore puts the pre-compaction history back."""

from __future__ import annotations

import httpx
import pytest

from context.policy import HISTORY, IDENTITY, POLICY, RETRIEVED, TASK, section_of
from context.scroll import KEEP_LATEST, ScrollStore, Turn
from tests.conftest import TOKEN

SESSION = "s1"
WINDOW = 1000


@pytest.fixture
def scroll(tmp_path) -> ScrollStore:
    store = ScrollStore(tmp_path / "scroll.sqlite3", window_tokens=WINDOW)
    yield store
    store.close()


def test_a_message_names_its_section_or_its_role_decides():
    assert section_of({"role": "system", "content": "you are an assistant"}) == IDENTITY
    assert section_of({"role": "system", "name": "task", "content": "fix the bug"}) == TASK
    assert section_of({"role": "tool", "content": "{...}"}) == RETRIEVED
    assert section_of({"role": "user", "content": "hi"}) == HISTORY
    assert section_of({"role": "user", "name": "nobody", "content": "hi"}) == HISTORY


def test_the_budget_table_gives_history_what_is_left_under_the_threshold(scroll):
    budgets = scroll.budgets

    assert budgets == {IDENTITY: 100, TASK: 100, RETRIEVED: 150, HISTORY: 450}
    assert sum(budgets.values()) == scroll.evict_above == 800


def scripted_session(scroll: ScrollStore, turns: int) -> list[tuple]:
    """Identity and task first, then a long chat with a tool result every fifth turn; the
    policy runs after every turn as the proxy does. Returns every invariant break."""
    scroll.append(SESSION, Turn("system", "you are an assistant", 80, "estimate", IDENTITY))
    scroll.append(SESSION, Turn("system", "today: land the policy", 60, "estimate", TASK))
    breaks = []
    for i in range(1, turns + 1):
        if i % 5 == 0:
            turn = Turn("tool", f"tool result {i} " + "x" * 400, 120, "estimate", RETRIEVED)
        else:
            role = "user" if i % 2 else "assistant"
            turn = Turn(role, f"turn {i} said something worth keeping", 100, "estimate")
        scroll.append(SESSION, turn)
        scroll.evict_to_budget(SESSION)
        live = scroll.live_turns(SESSION)
        sections = scroll.section_tokens(SESSION)
        if scroll.live_tokens(SESSION) > scroll.evict_above:
            breaks.append(("total", i, scroll.live_tokens(SESSION)))
        if sections.get(RETRIEVED, 0) > scroll.budgets[RETRIEVED]:
            breaks.append(("retrieved", i, sections[RETRIEVED]))
        if [row["seq"] for row in live[:2]] != [1, 2]:
            breaks.append(("pinned", i, [row["seq"] for row in live[:3]]))
    return breaks


def test_a_long_session_stays_under_budget_with_its_pinned_blocks_in_place(scroll):
    breaks = scripted_session(scroll, 60)

    assert breaks == []
    live = scroll.live_turns(SESSION)
    assert [row["section"] for row in live[:2]] == [IDENTITY, TASK]
    assert len(live) >= 2 + KEEP_LATEST
    assert len(scroll.turns(SESSION)) == 62  # nothing was deleted or rewritten


def test_retrieved_material_drains_before_history(scroll):
    scroll.append(SESSION, Turn("user", "first", 300, "estimate"))
    scroll.append(SESSION, Turn("tool", "big result", 200, "estimate", RETRIEVED))
    scroll.append(SESSION, Turn("assistant", "then", 300, "estimate"))
    scroll.append(SESSION, Turn("user", "now", 100, "estimate"))

    span_id = scroll.evict_to_budget(SESSION)

    assert [row["seq"] for row in scroll.span_turns(span_id)] == [2]
    assert [row["seq"] for row in scroll.live_turns(SESSION)] == [1, 3, 4]


def test_a_pinned_block_is_never_evicted_even_over_its_budget(scroll):
    scroll.append(SESSION, Turn("system", "a long identity", 500, "estimate", IDENTITY))
    for i in range(6):
        scroll.append(SESSION, Turn("user", f"turn {i}", 100, "estimate"))

    scroll.evict_to_budget(SESSION)

    assert scroll.live_turns(SESSION)[0]["section"] == IDENTITY
    assert IDENTITY in POLICY.over_budget(scroll.section_tokens(SESSION), WINDOW)


def test_loose_headlines_fold_into_one_visible_marker_that_restores(scroll):
    scripted_session(scroll, 60)
    before = [tuple(row) for row in scroll.turns(SESSION)]
    view = scroll.view(SESSION)
    markers = [e for e in view if e["kind"] == "compaction"]
    headlines = [e for e in view if e["kind"] == "headline"]

    (marker,) = markers  # one marker per session: a new one takes over the last
    assert len(headlines) <= POLICY.compact_after
    assert marker["text"].startswith("[compacted] turns 3-")
    assert f"/v1/context/compactions/{marker['compaction']}/restore" in marker["text"]
    assert view[0]["seq"] == 1 and view[1]["seq"] == 2  # pinned blocks stay ahead of it

    folded = scroll.compaction_turns(marker["compaction"])
    assert len(folded) == sum(
        len(scroll.span_turns(s["id"])) for s in scroll.compaction_spans(marker["compaction"])
    )
    folded_ids = {row["id"] for row in folded}
    assert [tuple(row) for row in folded] == [t for t in before if t[0] in folded_ids]

    restored = scroll.restore_compaction(marker["compaction"])

    assert restored["restored_at"] is not None
    after = scroll.view(SESSION)
    assert [e for e in after if e["kind"] == "compaction"] == []
    assert len([e for e in after if e["kind"] == "headline"]) == len(scroll.spans(SESSION))
    assert len(scroll.spans(SESSION)) > POLICY.compact_after
    assert [tuple(row) for row in scroll.turns(SESSION)] == before


def test_a_superseded_marker_stays_on_record_but_off_the_view(scroll):
    scripted_session(scroll, 60)

    (marker,) = [e for e in scroll.view(SESSION) if e["kind"] == "compaction"]
    older = scroll.compaction(1)
    assert older["superseded_by"] is not None
    assert marker["compaction"] > older["id"]
    assert scroll.compaction_spans(older["id"]) == []


def test_restoring_twice_is_harmless_and_unknown_is_none(scroll):
    scripted_session(scroll, 60)
    (marker,) = [e for e in scroll.view(SESSION) if e["kind"] == "compaction"]

    first = scroll.restore_compaction(marker["compaction"])
    second = scroll.restore_compaction(marker["compaction"])

    assert first["restored_at"] == second["restored_at"]
    assert scroll.restore_compaction(999) is None


async def test_the_marker_is_on_the_port_and_restore_needs_the_token(config, upstream):
    from dataclasses import replace

    from context.app import create_app

    app = create_app(replace(config, window_tokens=20), httpx.AsyncClient(transport=upstream))
    auth = {"x-pronis-token": TOKEN, "x-pronis-session": "chat-1"}
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://ctx") as talk:
        for i in range(8):
            body = {
                "model": "qwen3",
                "messages": [
                    {"role": "system", "content": "you are an assistant"},
                    {"role": "user", "content": f"question number {i} with some length"},
                ],
            }
            await talk.post("/v1/chat/completions", json=body, headers=auth)
        view = (await talk.get("/v1/context/sessions/chat-1", headers=auth)).json()
        assert view["entries"][0]["section"] == IDENTITY
        assert view["policy"]["pinned"] == [IDENTITY, TASK]
        assert view["live_tokens"] <= view["evict_above"]
        (marker,) = [e for e in view["entries"] if e["kind"] == "compaction"]

        shown = await talk.get(f"/v1/context/compactions/{marker['compaction']}", headers=auth)
        refused = await talk.post(f"/v1/context/compactions/{marker['compaction']}/restore")
        restored = await talk.post(
            f"/v1/context/compactions/{marker['compaction']}/restore", headers=auth
        )
        after = (await talk.get("/v1/context/sessions/chat-1", headers=auth)).json()
        missing = await talk.get("/v1/context/compactions/99", headers=auth)

    assert shown.json()["turns"][0]["content"] == "question number 0 with some length"
    assert refused.status_code == 401
    assert restored.json()["compaction"]["restored_at"] is not None
    assert [e["kind"] for e in after["entries"]].count("compaction") == 0
    assert len([e for e in after["entries"] if e["kind"] == "headline"]) > POLICY.compact_after
    assert missing.status_code == 404


def test_a_scroll_written_before_the_policy_gets_its_columns_on_open(tmp_path):
    import sqlite3

    path = tmp_path / "old.sqlite3"
    old = sqlite3.connect(path)
    old.executescript(
        "CREATE TABLE spans (id INTEGER PRIMARY KEY, session_key TEXT, first_seq INTEGER,"
        " last_seq INTEGER, tokens INTEGER, headline TEXT, evicted_at TEXT);"
        "CREATE TABLE turns (id INTEGER PRIMARY KEY, session_key TEXT, seq INTEGER, role TEXT,"
        " content TEXT, digest TEXT, tokens INTEGER, token_source TEXT, created_at TEXT,"
        " span_id INTEGER, UNIQUE (session_key, seq));"
        "INSERT INTO turns VALUES (1, 's', 1, 'user', 'old turn', 'd', 2, 'estimate', 't', NULL);"
    )
    old.commit()
    old.close()

    scroll = ScrollStore(path)
    try:
        (row,) = scroll.live_turns("s")
        assert row["section"] == HISTORY
        assert scroll.view("s")[0]["kind"] == "turn"
    finally:
        scroll.close()
