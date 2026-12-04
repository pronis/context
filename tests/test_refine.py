"""The refiner seam (refine.py): an optional smarter headline, the same verbatim restore."""

from __future__ import annotations

import pytest

from pronis_context.cloud import CloudConfig
from pronis_context.egress import LocalOnlyError, Privacy
from pronis_context.refine import CloudRefiner, StubRefiner
from pronis_context.scroll import ScrollStore, Turn, headline_for

SESSION = "s1"


def test_privacy_mode_refuses_to_construct_a_cloud_refiner():
    """Same rule as CloudUpstream (cloud.py): privacy mode refuses at construction, never
    merely at call time, so a private box fails at boot rather than at the first refine."""
    config = CloudConfig(api_key="sk-or-v1-fake", privacy=Privacy(local_only=True))

    with pytest.raises(LocalOnlyError):
        CloudRefiner(config)


def test_privacy_mode_exempting_the_service_still_constructs():
    config = CloudConfig(
        api_key="sk-or-v1-fake", privacy=Privacy(local_only=True, exempt=("openrouter.ai",))
    )

    CloudRefiner(config)


def test_refine_with_no_route_for_the_purpose_names_it_in_the_error():
    config = CloudConfig(api_key="sk-or-v1-fake", routes=())
    refiner = CloudRefiner(config, purpose="reason")

    with pytest.raises(RuntimeError, match="reason"):
        refiner.refine([])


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


def test_with_a_refiner_configured_the_window_headline_is_its_condensation(tmp_path):
    scroll = ScrollStore(tmp_path / "scroll.sqlite3", window_tokens=1000, refiner=StubRefiner())
    fill(scroll, 10)

    span_id = scroll.evict_to_budget(SESSION)

    span = scroll.span(span_id)
    rows = scroll.span_turns(span_id)
    assert span["headline"] == StubRefiner().refine(rows)
    assert span["headline"] != headline_for(rows)
    scroll.close()


def test_with_no_refiner_the_headline_is_exactly_headline_for(tmp_path):
    """Regression guard: today's default behaviour is byte-identical."""
    scroll = ScrollStore(tmp_path / "scroll.sqlite3", window_tokens=1000)
    fill(scroll, 10)

    span_id = scroll.evict_to_budget(SESSION)

    span = scroll.span(span_id)
    rows = scroll.span_turns(span_id)
    assert span["headline"] == headline_for(rows).replace("{span}", str(span_id))
    scroll.close()


def test_span_turns_restores_the_evicted_turns_byte_for_byte_with_a_refiner(tmp_path):
    scroll = ScrollStore(tmp_path / "scroll.sqlite3", window_tokens=1000, refiner=StubRefiner())
    fill(scroll, 10)
    before = [(row["seq"], row["role"], row["content"]) for row in scroll.turns(SESSION)]

    span_id = scroll.evict_to_budget(SESSION)

    expanded = [(row["seq"], row["role"], row["content"]) for row in scroll.span_turns(span_id)]
    assert expanded == before[:2]
    assert [(row["seq"], row["role"], row["content"]) for row in scroll.turns(SESSION)] == before
    scroll.close()


def test_span_turns_restores_the_evicted_turns_byte_for_byte_without_a_refiner(tmp_path):
    scroll = ScrollStore(tmp_path / "scroll.sqlite3", window_tokens=1000)
    fill(scroll, 10)
    before = [(row["seq"], row["role"], row["content"]) for row in scroll.turns(SESSION)]

    span_id = scroll.evict_to_budget(SESSION)

    expanded = [(row["seq"], row["role"], row["content"]) for row in scroll.span_turns(span_id)]
    assert expanded == before[:2]
    assert [(row["seq"], row["role"], row["content"]) for row in scroll.turns(SESSION)] == before
    scroll.close()
