"""Concept composition (concepts.py): the seam is stateless and evidence-driven —
a concept loads only when an enabled source names it, never from a model, and two
sources agreeing about the same concept still yields one message, one decision."""

from __future__ import annotations

from pronis_context.concepts import ConceptDecision, compose_concepts, lexical_source, summarize

CATALOG = {
    "commit-hygiene": "Commit locally, never push without asking.",
    "root-cause": "Fix the root cause, not the symptom.",
}


def _messages(user_text: str) -> list[dict]:
    return [{"role": "user", "content": user_text}]


def test_lexical_source_matches_a_concept_named_in_the_task_text():
    assert lexical_source(_messages("follow commit-hygiene here"), CATALOG) == {"commit-hygiene"}


def test_lexical_source_does_not_match_an_unnamed_concept():
    assert lexical_source(_messages("just ship it"), CATALOG) == set()


def test_compose_concepts_adds_a_message_and_names_the_source():
    added, decisions = compose_concepts(
        _messages("follow commit-hygiene here"), CATALOG, {"lexical": lexical_source}
    )
    assert added == [
        {
            "role": "system",
            "name": "concept:commit-hygiene",
            "content": CATALOG["commit-hygiene"],
        }
    ]
    assert decisions == {"commit-hygiene": ConceptDecision(("lexical",))}


def test_compose_concepts_with_no_match_loads_nothing():
    added, decisions = compose_concepts(
        _messages("just ship it"), CATALOG, {"lexical": lexical_source}
    )
    assert added == []
    assert decisions == {}


def test_two_agreeing_sources_load_the_concept_once():
    def other_source(messages: list[dict], catalog: dict[str, str]) -> set[str]:
        return {"commit-hygiene"}

    added, decisions = compose_concepts(
        _messages("follow commit-hygiene here"),
        CATALOG,
        {"lexical": lexical_source, "other": other_source},
    )
    assert len(added) == 1
    assert decisions == {"commit-hygiene": ConceptDecision(("lexical", "other"))}


def test_a_resident_concept_is_not_added_again():
    messages = [
        {"role": "system", "name": "concept:commit-hygiene", "content": CATALOG["commit-hygiene"]},
        {"role": "user", "content": "follow commit-hygiene here"},
    ]
    added, decisions = compose_concepts(messages, CATALOG, {"lexical": lexical_source})
    assert added == []
    assert decisions == {}


def test_no_sources_or_empty_catalog_loads_nothing():
    empty_catalog = compose_concepts(_messages("commit-hygiene"), {}, {"lexical": lexical_source})
    assert empty_catalog == ([], {})
    assert compose_concepts(_messages("commit-hygiene"), CATALOG, {}) == ([], {})
    assert compose_concepts(None, CATALOG, {"lexical": lexical_source}) == ([], {})


def test_summarize_names_the_source_that_fired():
    _, decisions = compose_concepts(
        _messages("follow commit-hygiene here"), CATALOG, {"lexical": lexical_source}
    )
    assert summarize(decisions) == '{"commit-hygiene": ["lexical"]}'


def test_summarize_of_nothing_loaded_is_the_explicit_none_tag():
    assert summarize({}) == "none"
