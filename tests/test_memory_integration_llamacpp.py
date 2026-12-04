"""Real round trip through memoryfield's default embedder (D.42) — no fakes.

Mirrors test_memory_integration.py, against `llamacpp_embedder()` instead of
`ollama_embedder()`: a second llama-server instance, `--embeddings` only,
serving the embedding GGUF (`hai-llama-embed.service`, :18706 by default —
`machine/boot/units/hai-llama-embed.service`, installed by
`machine/install/model-backend.sh`). Nothing in this repo starts that service
for a task (RULES.md — installers never enable/start anything themselves), so
this is skipped, not failed, on a box where it is not already running; it
passed here 2026-09-18 against a llama-server started by hand for this task,
serving nomic-ai/nomic-embed-text-v1.5-GGUF's Q8_0 quant.
"""

from __future__ import annotations

import httpx
import pytest

from pronis_context.memory.memoryfield import (
    DEFAULT_LLAMACPP_EMBED_URL,
    PAGE_SOFT_CAP,
    MemoryField,
    Provenance,
    llamacpp_embedder,
)


def _llamacpp_embed_unavailable_reason() -> str | None:
    try:
        response = httpx.get(f"{DEFAULT_LLAMACPP_EMBED_URL}/health", timeout=3.0)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        return f"no llama-server embedding backend at {DEFAULT_LLAMACPP_EMBED_URL}: {exc!r}"
    return None


pytestmark = pytest.mark.skipif(
    (reason := _llamacpp_embed_unavailable_reason()) is not None,
    reason=reason or "",
)


@pytest.fixture(autouse=True)
def backend_key_file():
    """Overrides conftest's empty key file: this module talks only to the box's live embedder,
    which since the llama key (D.17) refuses a request without the box's own key."""


@pytest.fixture
def field(tmp_path):
    mf = MemoryField(tmp_path / "memoryfield", llamacpp_embedder())
    yield mf
    mf.close()


def test_a_paraphrased_query_finds_the_right_page_after_a_real_reindex(field):
    """Same proof as the Ollama integration test: write with the real
    embedder, drop the index, rebuild from pages alone, and retrieve by a
    query that shares almost no words with the page."""
    field.write(
        "Brussels is home; the owner decided replies stay terse in the morning.",
        provenance=Provenance.OWNER_DECISION,
        metadata={"title": "morning replies"},
    )
    field.write(
        "The llama-server slot cache was warm on the last run.",
        provenance=Provenance.TOOL_OBSERVED,
    )
    field.write(
        "Nemotron 3 Nano is the default local model as of 2026-09-04.",
        provenance=Provenance.MODEL_INFERRED,
    )

    field.index.drop()
    assert field.index.page_ids() == set()  # a search would heal it first

    rebuilt = field.reindex()
    assert rebuilt == 3

    [top, *_] = field.search("keep morning messages short, the owner chose this", top_k=3)
    assert top[0].body.startswith("Brussels is home")
    assert top[1] > 0.6


def test_the_meta_table_records_this_backend_and_model(field):
    # Stamped at open, by `_heal_stale_index` — a fresh index has no meta row,
    # which the identity check treats the same as a mismatch (D.42).
    assert field.index.get_meta("embedder") == "llamacpp:nomic-embed-text"


def test_a_page_longer_than_the_model_window_still_indexes(field):
    """The page cap is a warning and the model's window is not: 2048 tokens,
    and the request must fit in one batch. Without `EMBED_CHAR_BUDGET` this
    500s — and the page is on disk by then, so every later open fails on it
    again when the catch-up retries the pages the index is missing."""
    body = "The owner keeps a long note about the composition. " * 400
    assert len(body) > PAGE_SOFT_CAP

    page = field.write(body, provenance=Provenance.OWNER_DECISION,
                       metadata={"title": "a very long page"})
    assert page.path.read_text().count("long note") == 400

    [top, *_] = field.search("a long note about the composition", top_k=1)
    assert top[0].page_id == page.page_id
