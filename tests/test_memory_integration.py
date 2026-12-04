"""Real round trip through memoryfield's own components — no fakes.

Every other memoryfield test (test_memoryfield.py, test_code_seed.py, ...)
embeds with tests/support/fake_embedder.py, a hashed bag-of-words: a real
vector space, but not a semantic model, so it cannot prove retrieval works
the way it actually will once the tier is deployed (write, throw the index
away, rebuild from the pages alone, and find a *paraphrased* query by real
cosine similarity over real embeddings).

This module drives `ollama_embedder()` for real, against the Ollama already
running on this machine (`ollama serve`, `nomic-embed-text` pulled) — no new
dependency: `httpx` is already declared in pyproject.toml and is all
`ollama_embedder` uses. If Ollama is not reachable, the whole module is
skipped with the exact connection error rather than silently substituting a
fake and calling it real.
"""

from __future__ import annotations

import httpx
import pytest

from pronis_context.memory.memoryfield import MemoryField, Provenance, ollama_embedder

OLLAMA_URL = "http://127.0.0.1:11434"


def _ollama_unavailable_reason() -> str | None:
    try:
        response = httpx.get(f"{OLLAMA_URL}/api/tags", timeout=3.0)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        return f"Ollama not reachable at {OLLAMA_URL}: {exc!r}"
    if "nomic-embed-text" not in response.text:
        return f"Ollama at {OLLAMA_URL} has no nomic-embed-text model pulled"
    return None


pytestmark = pytest.mark.skipif(
    (reason := _ollama_unavailable_reason()) is not None,
    reason=reason or "",
)


@pytest.fixture
def field(tmp_path):
    mf = MemoryField(tmp_path / "memoryfield", ollama_embedder())
    yield mf
    mf.close()


def test_a_paraphrased_query_finds_the_right_page_after_a_real_reindex(field):
    """Write with the real embedder, drop the index, rebuild from pages alone,
    and retrieve by a query that shares almost no words with the page — only
    a real semantic model, not the fake bag-of-words, can rank this correctly.
    """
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

    # The index is disposable by design (memoryfield.py's own docstring) —
    # prove the disposal, not just the write.
    field.index.drop()
    assert field.index.page_ids() == set()  # a search would heal it first

    rebuilt = field.reindex()
    assert rebuilt == 3

    [top, *_] = field.search(
        "keep morning messages short, the owner chose this", top_k=3
    )
    assert top[0].body.startswith("Brussels is home")
    assert top[1] > 0.6
