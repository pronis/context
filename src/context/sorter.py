"""The sorter for "best" (pronis D.200, plan `docs/plans/2026-12-11-best-model-routing.md`
chunk 4): a turn's text to one of identity.KINDS and one of route.WEIGHTS, by rules in code.

It names what the turn is, never which model takes it or how smart that model must be (the
line D.150 drew); route.choose picks the model. Rules are the default until the routing
battery shows a sorter model that names kind and weight better on the owner's fleet. Words are
English, French and Dutch, the languages the owner's turns come in.
"""

from __future__ import annotations

import re

from context.route import WEIGHTS

#: Kinds in the order a tie is broken: the kind that needs the bigger model first (modeltier's
#: floors: code 24B, reasoning 14B, the rest 3B), a talk last.
_ORDER = ("code", "reasoning", "memory", "research")


def _words(*alternatives: str) -> re.Pattern[str]:
    return re.compile(r"(?<!\w)(?:" + "|".join(alternatives) + r")(?!\w)")


_KIND_WORDS = {
    "code": _words(
        r"code", r"function", r"bug", r"exception", r"compile[sd]?", r"script", r"regex",
        r"git", r"commit", r"branch", r"rebase", r"merge", r"sql", r"query", r"api",
        r"endpoint", r"refactor", r"unit tests?", r"python", r"javascript", r"typescript",
        r"java", r"rust", r"golang", r"bash", r"docker", r"css", r"html", r"react", r"npm",
        r"pip", r"stack trace", r"traceback", r"segfault", r"repo(?:sitory)?", r"database",
        r"schema", r"fonction", r"programme", r"bogue", r"functie", r"programma",
    ),
    "memory": _words(
        r"remember", r"remind me", r"my notes", r"i noted", r"i wrote", r"did i", r"had i",
        r"last (?:week|month|time|year)", r"we (?:talked|discussed|said)", r"my journal",
        r"my vault", r"rappelle", r"souviens", r"mes notes", r"j['’]ai noté", r"j['’]avais",
        r"la semaine dernière", r"on a parlé", r"mon journal", r"onthoud", r"herinner",
        r"mijn notities", r"had ik", r"heb ik", r"vorige week", r"we bespraken",
        r"mijn dagboek",
        # The owner's own stores: a list, the calendar, his tasks, what he wrote or said.
        r"my (?:calendar|agenda|list|shopping list|tasks?|to-?dos?)",
        r"save this", r"everything i(?:['’]ve)? (?:written|said)", r"every (?:note|conversation)",
        r"conversations? we(?:['’]ve)? had", r"mon (?:agenda|calendrier)",
        r"mes (?:tâches|rendez-vous)", r"je t['’]avais dit",
        r"mijn (?:agenda|lijst|boodschappenlijst|taken)", r"gesprekken over mijn",
    ),
    "reasoning": _words(
        r"calculate", r"compute", r"how many", r"probability", r"prove", r"solve",
        r"puzzle", r"riddle", r"percent(?:age)?", r"equation", r"calcule[rz]?", r"combien",
        r"probabilité", r"démontre", r"résous", r"énigme", r"pourcentage", r"bereken",
        r"hoeveel", r"kans", r"bewijs", r"los op", r"puzzel", r"raadsel",
        r"convert", r"convertis", r"omrekenen", r"prime", r"work out", r"reken uit",
    ),
    "research": _words(
        r"look up", r"search", r"find (?:me )?(?:sources|articles|papers|the docs|out)",
        r"sources?", r"latest", r"news", r"official docs", r"documentation", r"wikipedia",
        r"cherche[rz]?", r"recherche", r"trouve", r"dernières nouvelles", r"actualités?",
        r"zoek", r"opzoeken", r"bronnen", r"nieuws", r"laatste", r"documentatie",
        r"current", r"weather", r"forecast", r"météo", r"weerbericht", r"population",
        r"who won", r"qui a gagné", r"wie won",
    ),
}
#: Signs no word list carries: a fenced block, a file name, a pasted trace, sums, a link.
_KIND_SIGNS = {
    "code": re.compile(r"```|traceback \(most recent call last\)|\w\.(?:py|js|ts|tsx|rs|go|"
                       r"java|c|cpp|sh|sql|json|ya?ml|toml)\b"),
    "reasoning": re.compile(r"\d\s*(?:[+*×÷^]\s*\d|%)|\d\s+[-/]\s+\d"),
    "research": re.compile(r"https?://"),
}
#: A turn that asks for depth or for a piece of work made, whatever its length.
_DEPTH = _words(
    r"step by step", r"in detail", r"detailed", r"thorough(?:ly)?", r"explain (?:why|which|how)",
    r"trade-?offs?", r"design", r"architecture", r"analy[sz]e", r"compare", r"review",
    r"rewrite", r"essay", r"report", r"make a plan", r"étape par étape", r"en détail",
    r"détaillée?", r"explique pourquoi", r"analyse", r"compare[rz]?", r"stap voor stap",
    r"uitgebreid", r"analyseer", r"vergelijk", r"ontwerp", r"leg uit waarom",
    r"write", r"draft", r"implement", r"build", r"refactor", r"migrate", r"summari[sz]e",
    r"collect", r"plan", r"walk me through", r"help me", r"talk it through", r"every",
    r"écris", r"rédige", r"implémente", r"migre", r"résume", r"rassemble", r"planifie",
    r"aide-moi", r"revois", r"toutes? les", r"schrijf", r"bouw", r"vat .{0,40} samen",
    r"verzamel", r"denk met me mee", r"alle",
)
#: Asks that spell out several parts run longer than a question; the safe side is heavy.
HEAVY_WORDS = 20
HEAVY_LINES = 15
# shortcut: the rules read the first 20,000 characters; a longer paste is heavy by its length
# alone and its kind shows in its opening. Upgrade if a long turn's kind sits only at its end.
_READ = 20_000


def sort(text: str, *, image: bool = False) -> tuple[str, str]:
    """The kind and weight the rules read in `text`. Always an answer from the fixed words: no
    sign of any kind is a talk (`human`), including an image sent with no words."""
    del image  # a picture does not change the kind; route picks among models that read images
    head = text[:_READ].casefold()
    scores = {kind: len(_KIND_WORDS[kind].findall(head))
              + 2 * len(_KIND_SIGNS[kind].findall(head) if kind in _KIND_SIGNS else ())
              for kind in _ORDER}  # fmt: skip
    best = max(_ORDER, key=lambda kind: scores[kind])  # max keeps the first of a tie
    kind = best if scores[best] else "human"
    deep = (len(text.split()) >= HEAVY_WORDS or text.count("\n") + 1 >= HEAVY_LINES
            or _DEPTH.search(head) is not None)
    return kind, WEIGHTS[1] if deep else WEIGHTS[0]


__all__ = ["HEAVY_LINES", "HEAVY_WORDS", "sort"]
