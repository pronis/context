"""No tracked file says `hai` (rename plan F7b) except where it is data or a live name.

A hit is a line where `hai` stands as a word, a prefix or a suffix (`hai-os`, `HAI_X`, `x-hai-`,
`hai_context`, `.hai-shared`), in any case, or a file path that does. Each ALLOWED row names the
files it covers, the lines it forgives and why; a line outside every row fails the test.
"""

from __future__ import annotations

import re
import subprocess
from fnmatch import fnmatch
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OLD = re.compile(r"(?<![A-Za-z])hai(?![A-Za-z])|(?<![A-Za-z])Hai(?=[A-Z])|haictl", re.IGNORECASE)
NODE = r"(?<![\w-])hai(?![\w-])"

ALLOWED: list[tuple[str, str, str]] = [
    ("*", r"hai-local",
     "the model alias the llama unit serves; the engine's config, a guest app and a friend's door"
     " name it"),
    ("tests/test_no_old_name.py", r".", "this list names what it forgives"),
    ("src/context/memory/proposals.py", r"\.hai-shared",
     "the shared folder of a box that has not run the move: read per use beside the new name"),
    ("tests/test_memory_proposals.py", r"\.hai-shared", "the same pick, tested"),
    ("tests/test_*.py", NODE,
     "`hai`, the owner's laptop on the tailnet (remotes.json, `shared/hai/...`): a node name"),
    ("tests/test_wire.py", r"x-hai-|X-Hai-|hai\b",
     "the old spelling is the fixture of `both` and of the masked-credential list"),
    ("src/context/wire.py", r"x-hai-|hai_|older",
     "`both` sends the old header too on a hop to a friend's door, which an older box reads"),
    ("src/context/guests.py", r"x-hai-|hai_|older",
     "the door still honours the old strict header of a friend's box older than the rename"),
    ("src/context/egress.py", r"HAI_CONTEXT_LOCAL_ONLY",
     "privacy mode only refuses, so the old spelling a box may still set keeps it on"),
    ("tests/test_egress_descriptor.py", r"OLD_LOCAL_ONLY_ENV|old name",
     "the test that privacy mode set under the old name still refuses"),
    ("src/context/auth.py", r"x-hai-token",
     "the list that masks a credential keeps both spellings: a list that protects is never"
     " narrowed"),
    ("src/context/egress.py", r"x-hai-taint",
     "the label that keeps private text off the cloud; a check that only refuses is never"
     " narrowed"),
    ("src/context/guest_research.py", r"HAI_RESEARCH_SEARXNG_URL",
     "the variable stripped from a child's environment keeps both names: an old env file may"
     " still hold it"),
    ("tests/test_guest_research.py", r"HAI_RESEARCH",
     "the same strip, tested with the old name"),
    ("tests/test_pronis_env.py", r"HAI_X",
     "proves the old spelling no longer answers"),
    ("src/context/guests.py", r"hai-whisper",
     "the Whisper worker of a voice addon pinned before the rename; an exemption from the GPU"
     " check only lets a known worker share the card"),
    ("tests/test_gpu_speech.py", r"hai-whisper", "the same pinned worker, tested"),
    ("src/context/guests.py", r"HAI-OS_latest\.apk",
     "a link already mailed to a guest names this installer and must keep resolving"),
    ("tests/test_guest_updates.py", r"HAI-OS",
     "the same stable installer name and the files behind it"),
    ("src/context/memory/memoryfield.py", r"hai\.push",
     "a box's own git setting that git_sync and install.sh still read; renamed here it would"
     " publish for a box that opted out"),
    ("tests/test_memoryfield_shared.py", r"hai\.push", "the same git setting"),
    ("tests/test_guest_talk.py", r"hai\.invalid",
     "the loopback harness login the root contract names, on the reserved `hai.invalid` domain"),
    ("scripts/check_talk_door.py", r"hai\.invalid", "the same harness login"),
    ("scripts/r10_benchmark.py", r"You are HAI",
     "the prompt of a recorded benchmark: changing it would change what the figures measured"),
    ("examples/memory.toml", r"project-name",
     "the anneal project name, a store key the root keeps"),
    ("PROGRESS.md", r".", "a dated log of what was done, as it was worded then"),
    ("BATCH.md", r".", "a dated batch report, as it was worded then"),
]


def tracked() -> list[str]:
    done = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )
    return done.stdout.splitlines()


def forgiven(path: str, line: str) -> bool:
    return any(
        fnmatch(path, glob) and re.search(rx, line, re.IGNORECASE) for glob, rx, _ in ALLOWED
    )


def test_nothing_says_hai_beyond_the_allowed_rows() -> None:
    files = tracked()
    assert len(files) > 100
    found = []
    for path in files:
        if OLD.search(path) and not forgiven(path, path):
            found.append(f"{path}: the path")
        try:
            text = (ROOT / path).read_text(encoding="utf-8")
        except (UnicodeDecodeError, FileNotFoundError):
            continue
        found += [
            f"{path}:{n}: {line.strip()[:110]}"
            for n, line in enumerate(text.splitlines(), 1)
            if OLD.search(line) and not forgiven(path, line)
        ]
    assert not found, f"{len(found)} places still say hai:\n" + "\n".join(found[:60])


def test_every_allowed_row_still_covers_something() -> None:
    files = tracked()
    hits = [
        (glob, rx)
        for glob, rx, _ in ALLOWED
        for path in files
        if fnmatch(path, glob)
        and (ROOT / path).is_file()
        and any(
            re.search(rx, line, re.IGNORECASE)
            for line in (ROOT / path).read_text().splitlines()
        )
    ]
    stale = {(g, r) for g, r, _ in ALLOWED} - set(hits)
    assert not stale, f"a row that forgives nothing is stale: {stale}"
