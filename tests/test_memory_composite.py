"""The `composite` backend over the three memory tiers.

Fakes stand in for all three: the real tiers are covered by their own suites,
and what is under test here is the routing rule, the merge order, degradation
when a tier raises, and delete/clear honesty.
"""

from __future__ import annotations

import pytest

from tests.support.fake_openjarvis import install as install_fake_openjarvis


@pytest.fixture
def registry(monkeypatch):
    # The merge's tests ask "q" of made-up hits; the floor's own tests set it back.
    monkeypatch.setenv("PRONIS_SQLITE_MIN_WORDS", "0")
    return install_fake_openjarvis(monkeypatch)


class FakeTier:
    """A tier that records its writes and answers a fixed, pre-ranked list."""

    def __init__(self, name, hits=(), *, fails=False, deletable=True):
        self.name = name
        self.hits = list(hits)
        self.fails = fails
        self.deletable = deletable
        self.written: list[tuple[str, str, dict]] = []
        self.deleted: list[str] = []
        self.cleared = 0

    def store(self, content, *, source="", metadata=None):
        self.written.append((content, source, dict(metadata or {})))
        return f"{self.name}-doc{len(self.written)}"

    def retrieve(self, query, *, top_k=5, **kwargs):
        if self.fails:
            raise RuntimeError(f"{self.name} is dead")
        return self.hits[:top_k]

    def delete(self, doc_id):
        if not self.deletable:
            raise NotImplementedError(f"{self.name} is append-only")
        self.deleted.append(doc_id)
        return doc_id.startswith("known")

    def clear(self):
        self.cleared += 1


def _hit(content, score, source=""):
    from openjarvis.tools.storage._stubs import RetrievalResult

    return RetrievalResult(content=content, score=score, source=source)


def build(registry, key="composite", **tiers):
    """Register the given fake tiers, then create the composite over them under `key`."""
    from context.memory.composite import register

    for name, tier in tiers.items():
        registry.register_value(name, lambda _t=tier, **_: _t)
    register()
    return registry.create(key)


# --- store() routing -------------------------------------------------------


def test_a_write_with_no_hint_goes_to_sqlite_and_nowhere_else(registry):
    anneal, memoryfield, sqlite = FakeTier("anneal"), FakeTier("memoryfield"), FakeTier("sqlite")
    backend = build(registry, anneal=anneal, memoryfield=memoryfield, sqlite=sqlite)

    doc_id = backend.store("a chunk of a document", source="notes.md")

    assert doc_id == "sqlite:sqlite-doc1"
    assert len(sqlite.written) == 1
    assert anneal.written == [] and memoryfield.written == []


def test_episode_type_routes_to_anneal_and_provenance_to_memoryfield(registry):
    anneal, memoryfield, sqlite = FakeTier("anneal"), FakeTier("memoryfield"), FakeTier("sqlite")
    backend = build(registry, anneal=anneal, memoryfield=memoryfield, sqlite=sqlite)

    assert backend.store("we decided", metadata={"episode_type": "decision"}).startswith("anneal:")
    assert backend.store("a page", metadata={"provenance": "owner_decision"}).startswith(
        "memoryfield:"
    )
    assert sqlite.written == []
    # The tier's own kwarg is passed through, not swallowed by the routing.
    assert anneal.written[0][2] == {"episode_type": "decision"}
    assert memoryfield.written[0][2] == {"provenance": "owner_decision"}


def test_an_explicit_tier_wins_and_is_not_forwarded_as_metadata(registry):
    anneal, sqlite = FakeTier("anneal"), FakeTier("sqlite")
    backend = build(registry, anneal=anneal, sqlite=sqlite)

    backend.store("said out loud", metadata={"tier": "anneal", "episode_type": "outcome"})

    assert anneal.written[0][2] == {"episode_type": "outcome"}
    with pytest.raises(ValueError, match="not one of"):
        backend.store("x", metadata={"tier": "nowhere"})


def test_a_write_to_a_missing_tier_is_refused_not_diverted(registry):
    sqlite = FakeTier("sqlite")
    backend = build(registry, sqlite=sqlite)

    with pytest.raises(RuntimeError, match="not available"):
        backend.store("an episode", metadata={"episode_type": "decision"})
    assert sqlite.written == []


# --- retrieve() merge ------------------------------------------------------


def test_the_merge_interleaves_by_rank_and_never_sorts_by_the_tiers_scores(registry):
    """anneal's 1/(rank+1) must not outrank memoryfield's real cosine, or the
    other way round: rank 0 of every tier comes before rank 1 of any tier."""
    memoryfield = FakeTier("memoryfield", [_hit("mf best", 0.31), _hit("mf second", 0.29)])
    anneal = FakeTier("anneal", [_hit("an best", 1.0), _hit("an second", 0.5)])
    sqlite = FakeTier("sqlite", [_hit("sq best", 8.4)])
    backend = build(registry, memoryfield=memoryfield, anneal=anneal, sqlite=sqlite)

    hits = backend.retrieve("q", top_k=5)

    assert [h.content for h in hits] == ["mf best", "an best", "sq best", "mf second", "an second"]
    # One comparable scale downstream: the composite position.
    assert [h.score for h in hits] == [1.0, 0.5, 1 / 3, 0.25, 0.2]
    # The tier's own number is kept, it is just not what ranks the list.
    assert [h.metadata["tier"] for h in hits[:3]] == ["memoryfield", "anneal", "sqlite"]
    assert hits[2].metadata["tier_score"] == 8.4
    assert hits[3].metadata["tier_rank"] == 1


def test_a_document_sharing_one_word_with_the_question_is_not_context(registry, monkeypatch):
    """The sqlite tier ORs the question's words, so one shared word is a hit, and its
    bm25 runs from 1e-6 on one row to 30 on 180: no score floor holds across sizes."""
    monkeypatch.delenv("PRONIS_SQLITE_MIN_WORDS", raising=False)
    monkeypatch.delenv("HAI_SQLITE_MIN_WORDS", raising=False)
    sqlite = FakeTier("sqlite", [_hit("How the sync job carries a store across boxes.", 1.0)])
    backend = build(registry, sqlite=sqlite)

    assert backend.retrieve("what is the sync situation?", top_k=5) == []
    assert [h.content for h in backend.retrieve("does the sync job run?", top_k=5)] == [
        "How the sync job carries a store across boxes."
    ]
    # A one-word question can share no more than that word.
    assert len(backend.retrieve("sync", top_k=5)) == 1
    # Words like these match any note, so a question made of them reaches nothing.
    assert backend.retrieve("how is this for the store?", top_k=5)
    assert backend.retrieve("what is this?", top_k=5) == []
    monkeypatch.setenv("PRONIS_SQLITE_MIN_WORDS", "1")
    assert len(backend.retrieve("what is the sync situation?", top_k=5)) == 1


def test_the_docs_tier_comes_second_and_needs_shared_words(registry, monkeypatch):
    """hai-os registers `docs` (its pages, keyword search): it ranks after memoryfield's
    real semantic match and before anneal, under the same word floor as sqlite."""
    monkeypatch.delenv("PRONIS_SQLITE_MIN_WORDS", raising=False)
    monkeypatch.delenv("HAI_SQLITE_MIN_WORDS", raising=False)
    memoryfield = FakeTier("memoryfield", [_hit("mf best", 0.4)])
    docs = FakeTier("docs", [_hit("The omp launcher opens a terminal tab.", 3.0)])
    anneal = FakeTier("anneal", [_hit("an best", 1.0)])
    backend = build(registry, anneal=anneal, docs=docs, memoryfield=memoryfield)

    hits = backend.retrieve("how does the omp launcher work?", top_k=5)
    assert [h.metadata["tier"] for h in hits] == ["memoryfield", "docs", "anneal"]
    assert [h.metadata["tier"] for h in backend.retrieve("good morning", top_k=5)] == [
        "memoryfield", "anneal"]


def test_the_floor_leaves_the_other_tiers_alone(registry, monkeypatch):
    monkeypatch.delenv("PRONIS_SQLITE_MIN_WORDS", raising=False)
    monkeypatch.delenv("HAI_SQLITE_MIN_WORDS", raising=False)
    memoryfield = FakeTier("memoryfield", [_hit("nothing in common", 0.7)])
    backend = build(registry, memoryfield=memoryfield)
    assert len(backend.retrieve("what is the sync situation?", top_k=5)) == 1


def test_top_k_is_respected_across_the_merged_list(registry):
    memoryfield = FakeTier("memoryfield", [_hit(f"mf{i}", 0.9) for i in range(5)])
    anneal = FakeTier("anneal", [_hit(f"an{i}", 0.9) for i in range(5)])
    backend = build(registry, memoryfield=memoryfield, anneal=anneal)

    hits = backend.retrieve("q", top_k=3)

    assert [h.content for h in hits] == ["mf0", "an0", "mf1"]


def test_a_dead_tier_degrades_the_answer_instead_of_raising(registry):
    anneal = FakeTier("anneal", fails=True)  # the MCP subprocess is gone
    sqlite = FakeTier("sqlite", [_hit("still here", 0.4, source="notes.md")])
    backend = build(registry, anneal=anneal, sqlite=sqlite)

    hits = backend.retrieve("q", top_k=5)

    assert [h.content for h in hits] == ["still here"]
    assert hits[0].source == "notes.md"


def test_every_tier_dead_returns_nothing_rather_than_raising(registry):
    backend = build(
        registry,
        anneal=FakeTier("anneal", fails=True),
        sqlite=FakeTier("sqlite", fails=True),
    )

    assert backend.retrieve("q") == []


# --- delete() / clear() honesty -------------------------------------------


def test_delete_routes_a_composite_id_back_to_the_tier_that_minted_it(registry):
    memoryfield, sqlite = FakeTier("memoryfield"), FakeTier("sqlite")
    backend = build(registry, memoryfield=memoryfield, sqlite=sqlite)

    assert backend.delete("memoryfield:known-page") is True
    assert memoryfield.deleted == ["known-page"]
    assert sqlite.deleted == []
    assert backend.delete("memoryfield:missing-page") is False


def test_deleting_an_anneal_id_surfaces_the_refusal_it_does_not_report_success(registry):
    anneal = FakeTier("anneal", deletable=False)
    sqlite = FakeTier("sqlite")
    backend = build(registry, anneal=anneal, sqlite=sqlite)

    with pytest.raises(NotImplementedError):
        backend.delete("anneal:known-episode")
    # An id from elsewhere is offered around; anneal's refusal is skipped, not
    # turned into a delete that never happened.
    assert backend.delete("known-doc") is True
    assert sqlite.deleted == ["known-doc"]


def test_clear_refuses_rather_than_wiping_only_the_tier_that_can_be_wiped(registry):
    sqlite = FakeTier("sqlite")
    backend = build(registry, anneal=FakeTier("anneal"), sqlite=sqlite)

    with pytest.raises(NotImplementedError, match="never cleared"):
        backend.clear()
    assert sqlite.cleared == 0


# --- construction ----------------------------------------------------------


def test_db_path_reaches_sqlite_only_and_a_broken_tier_is_skipped(registry, tmp_path):
    """`cli/serve.py` and `system/builder.py` pass db_path whatever the key is."""
    from context.memory.composite import open_tiers

    seen: dict = {}

    def sqlite_factory(**kwargs):
        seen.update(kwargs)
        return FakeTier("sqlite")

    def broken_factory(**_):
        raise RuntimeError("anneal MCP command is unset")

    registry.register_value("sqlite", sqlite_factory)
    registry.register_value("anneal", broken_factory)

    tiers = open_tiers(db_path=str(tmp_path / "memory.db"))

    assert seen == {"db_path": str(tmp_path / "memory.db")}
    assert list(tiers) == ["sqlite"]


# --- what the engine calls on a backend besides store/retrieve -------------
#
# `/v1/memory/stats` and `sdk.py` call `count()` and `close()` straight on the
# backend. Without them the composite raised AttributeError and the stats
# endpoint answered 500 — seen live on 2026-09-14 after the engine was pointed
# at this backend.


class CountingTier(FakeTier):
    def __init__(self, name, n, **kwargs):
        super().__init__(name, **kwargs)
        self.n = n
        self.closed = 0

    def count(self):
        return self.n

    def close(self):
        self.closed += 1


def test_count_adds_up_the_tiers_that_can_be_counted(registry):
    backend = build(
        registry,
        sqlite=CountingTier("sqlite", 7),
        memoryfield=CountingTier("memoryfield", 2),
        anneal=FakeTier("anneal"),  # no count(), like the real one
    )
    # A floor, not a census: anneal cannot be counted and contributes nothing.
    assert backend.count() == 9


def test_a_tier_that_raises_while_counting_never_takes_the_endpoint_down(registry):
    class Broken(CountingTier):
        def count(self):
            raise RuntimeError("store is gone")

    backend = build(
        registry, sqlite=CountingTier("sqlite", 4), memoryfield=Broken("memoryfield", 0)
    )
    assert backend.count() == 4


def test_close_reaches_every_tier_that_has_one(registry):
    sqlite = CountingTier("sqlite", 1)
    field = CountingTier("memoryfield", 1)
    backend = build(registry, sqlite=sqlite, memoryfield=field, anneal=FakeTier("anneal"))
    backend.close()
    assert (sqlite.closed, field.closed) == (1, 1)


def test_a_tier_that_will_not_close_does_not_stop_the_shutdown(registry):
    class Stuck(CountingTier):
        def close(self):
            raise RuntimeError("busy")

    sqlite = CountingTier("sqlite", 1)
    backend = build(registry, memoryfield=Stuck("memoryfield", 0), sqlite=sqlite)
    backend.close()
    assert sqlite.closed == 1


@pytest.mark.parametrize("key", ["composite", "hai"])
def test_the_composite_is_built_under_its_plain_key_and_the_old_one(registry, key):
    """A box holds `hai` until its setup run rewrites it; a fresh one holds `composite`."""
    sqlite = FakeTier("sqlite")
    backend = build(registry, key=key, sqlite=sqlite)
    assert backend.store("a chunk", source="notes.md") == "sqlite:sqlite-doc1"


def test_registering_twice_keeps_each_key_once(registry):
    from context.memory.composite import KEYS, register

    register()
    register()
    assert all(registry.contains(key) for key in KEYS) and KEYS[0] == "composite"
