"""A text is read by a voice of its own language (`context.voices`)."""

from __future__ import annotations

import pytest

from context.voices import language_of, voice_for

ENGLISH = "You have two things today. At ten you meet the design team."
FRENCH = "Vous avez deux rendez-vous aujourd'hui. Il fera gris dans la matinée."


@pytest.mark.parametrize(("text", "language"), [
    (ENGLISH, "en"),
    (FRENCH, "fr"),
    ("Mañana estará nublado en Bruselas, con lluvia por la tarde.", "es"),
    ("Domani sarà nuvoloso a Bruxelles, con pioggia nel pomeriggio.", "it"),
    ("Amanhã estará nublado em Bruxelas, com chuva à tarde.", "pt"),
    ("10:00 - 16:00", None),
    ("", None),
    ("No que", None),  # as much one language as another
])  # fmt: skip
def test_the_language_is_read_off_the_small_words(text, language):
    assert language_of(text) == language


@pytest.mark.parametrize(("text", "asked", "configured", "voice"), [
    (ENGLISH, None, "ff_siwis", "af_heart"),  # the accent this exists for
    (FRENCH, None, "ff_siwis", "ff_siwis"),
    (ENGLISH, None, "bf_emma", "bf_emma"),
    (ENGLISH, "bm_george", "ff_siwis", "bm_george"),
    (FRENCH, "bm_george", "ff_siwis", "ff_siwis"),
    (FRENCH, "bm_george", "bf_emma", "ff_siwis"),
    ("10:00", "bm_george", "ff_siwis", "bm_george"),
    ("10:00", None, "ff_siwis", "ff_siwis"),
    (ENGLISH, "nova", "bf_emma", "bf_emma"),  # an engine's own default
    (ENGLISH, {"a": 1}, "bf_emma", "bf_emma"),
    (ENGLISH, "af_heart", "serena", "serena"),  # another model's voice is the owner's word
])  # fmt: skip
def test_the_voice_speaks_the_texts_language(text, asked, configured, voice):
    assert voice_for(text, asked, configured) == voice
