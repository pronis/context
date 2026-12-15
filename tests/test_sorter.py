"""The rules sorter (pronis D.200, plan chunk 4): a turn's text to one of the fixed kinds and
weights, in code. These cases are written here, apart from the battery's labelled set, so the
battery still grades the rules on turns they were not tuned on."""

from __future__ import annotations

import pytest

from context.identity import KINDS
from context.route import WEIGHTS
from context.sorter import sort

FENCE = "```"


@pytest.mark.parametrize("text, kind", [
    (f"why does this crash?\n{FENCE}python\nprint(items[3])\n{FENCE}", "code"),
    ("Traceback (most recent call last): KeyError: 'user' in views.py", "code"),
    ("how do I rebase my branch onto main with git?", "code"),
    ("écris une fonction JavaScript qui trie un tableau", "code"),
    ("schrijf een SQL-query die dubbele rijen verwijdert", "code"),
    ("what did I decide about the heating last week?", "memory"),
    ("rappelle-moi ce que j'ai noté sur le rendez-vous du dentiste", "memory"),
    ("wat had ik in mijn notities over de verhuizing gezet?", "memory"),
    ("look up the opening hours of the Brussels town hall", "research"),
    ("cherche les dernières nouvelles sur la grève SNCB", "research"),
    ("zoek bronnen over de geschiedenis van de Atomium", "research"),
    ("what is 17% of 2340?", "reasoning"),
    ("combien de façons de ranger 5 livres sur une étagère ?", "reasoning"),
    ("bereken hoeveel liter verf ik nodig heb voor 42 m² bij 0,12 l per m²", "reasoning"),
    ("I feel low today, can we just talk for a bit?", "human"),
    ("aide-moi à répondre gentiment à ma tante", "human"),
    ("hoi, hoe gaat het?", "human"),
])
def test_each_kind_is_named_by_its_words(text, kind):
    assert sort(text)[0] == kind


@pytest.mark.parametrize("text, weight", [
    ("hi!", "light"),
    ("what's the capital of Peru?", "light"),
    ("design the database schema for a small library app, step by step, with the trade-offs",
     "heavy"),
    ("compare three heat pumps for an old Brussels house and explain which to pick and why",
     "heavy"),
    ("analyse ce contrat et dis-moi en détail ce qui pose problème", "heavy"),
    ("word " * 120, "heavy"),
])
def test_weight_reads_length_and_asked_depth(text, weight):
    assert sort(text)[1] == weight


def test_a_long_pasted_traceback_is_heavy_code():
    trace = "\n".join(f'  File "app/mod{i}.py", line {i}, in run' for i in range(30))
    assert sort(f"this fails, fix it\nTraceback (most recent call last):\n{trace}\nValueError") == (
        "code", "heavy")


def test_an_image_with_no_words_is_a_human_turn_never_empty():
    assert sort("", image=True)[0] == "human"


@pytest.mark.parametrize("text", ["", "   ", "🙂", "?" * 5000, "\x00\x01", "a" * 100_000])
def test_any_text_sorts_into_the_fixed_words(text):
    kind, weight = sort(text)
    assert kind in KINDS and weight in WEIGHTS


@pytest.mark.parametrize("text, kind", [
    ("remind me about the meeting on 2026-12-11", "memory"),
    ("Call me at 0470-12-34-56", "human"),
    ("What is the weather like on 3/4?", "research"),
    ("Is the 3/4 of the group coming?", "human"),
])
def test_dates_phone_numbers_and_fractions_are_not_sums(text, kind):
    assert sort(text)[0] == kind


@pytest.mark.parametrize("text", ["what is 17 * 23", "12 + 30", "3 / 4 of 120", "9 - 4", "17*23"])
def test_a_sum_is_reasoning(text):
    assert sort(text)[0] == "reasoning"


@pytest.mark.parametrize("text", [
    "Explain quantum physics to my kid",
    "Can you help me draft a reply to my boss?",
])
def test_a_preposition_and_my_is_not_a_memory_cue(text):
    assert sort(text)[0] == "human"


def test_a_tie_goes_to_the_kind_that_needs_the_bigger_model():
    # modeltier floors: code 24B, reasoning 14B, the rest 3B.
    assert sort("I went to my friend's place. Prove that sqrt 2 is irrational")[0] == "reasoning"
    assert sort("remind me to solve this equation")[0] == "reasoning"
    assert sort("remember the git commit")[0] == "code"


@pytest.mark.parametrize("apostrophe", ["'", "’"])
def test_french_cues_accept_a_straight_or_a_curly_apostrophe(apostrophe):
    assert sort(f"Qu{apostrophe}est-ce que j{apostrophe}avais noté hier ?")[0] == "memory"
    assert sort(f"je t{apostrophe}avais dit quoi ?")[0] == "memory"
