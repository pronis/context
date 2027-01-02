"""Which Kokoro voice reads a text. Each voice speaks one language, named by its first letter, and
reads any other with its own accent: a French voice on an English answer sounds like a parody."""

from __future__ import annotations

import re

VOICE = re.compile(r"[abefip][fm]_[a-z]{2,20}")
LANGUAGE = {"a": "en", "b": "en", "e": "es", "f": "fr", "i": "it", "p": "pt"}
SPEAKS = {"en": "af_heart", "es": "ef_dora", "fr": "ff_siwis", "it": "if_sara", "pt": "pf_dora"}
# The small words of a language: nearly every sentence has one, and few are shared.
WORDS = {
    "en": (
        "the and is are was were of to in you your it its this that with for on at have "
        "has not be will can do does there they we my what how yes hello here today "
        "tomorrow"
    ),
    "es": (
        "el los las una y es son está están que en con por para del al se su tu no pero "
        "como más hay lo muy hola sí hoy mañana"
    ),
    "fr": (
        "le les des une et est sont dans avec pour sur pas vous votre tu je il elle nous "
        "ce cette qui que du au aux mais plus bonjour salut oui voici aujourd hui demain"
    ),
    "it": (
        "il gli una e è sono di che con per non del della nel si ma più ho questo "
        "questa ciao sì oggi domani alle"
    ),
    "pt": (
        "o os uma e é são está que com para não do da dos das em no na um você seu sua "
        "mas mais olá sim hoje amanhã às"
    ),
}
_WORDS = {language: frozenset(words.split()) for language, words in WORDS.items()}


def language_of(text: str) -> str | None:
    """The language whose small words the text has most of; None when none leads."""
    said = re.findall(r"[^\W\d_]+", text.lower())
    counts = {language: sum(w in words for w in said) for language, words in _WORDS.items()}
    best = max(counts.values())
    leading = [language for language, n in counts.items() if n == best]
    return leading[0] if best and len(leading) == 1 else None


def voice_for(text: str, asked: object, configured: str) -> str:
    """The voice asked for, else the owner's, as long as it speaks the text's language; else that
    language's own. A name no Kokoro voice has (an engine sends OpenAI's "nova") asks for none,
    and an owner whose voice is not Kokoro's keeps it for everything."""
    if not VOICE.fullmatch(configured):
        return configured
    wanted = [asked] if isinstance(asked, str) and VOICE.fullmatch(asked) else []
    language = language_of(text)
    if language is None:
        return (wanted or [configured])[0]
    return next((v for v in [*wanted, configured] if LANGUAGE[v[0]] == language), SPEAKS[language])
