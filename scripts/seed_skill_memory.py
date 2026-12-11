#!/usr/bin/env python3
"""Seed the memoryfield tier with one page per skill under `~/.claude/skills`
and every installed plugin's own `skills/` dir — see
`context.memory.skill_seed` for the discovery and idempotency rules.

Needs a real embedder: this writes real pages, so unlike the test suite it
calls the deployment's `nomic-embed-text` over Ollama, not a fake. Run it
whenever the skill set changes; it is safe to re-run.

    PRONIS_MEMORYFIELD_ROOT=~/.pronis/memoryfield python3 scripts/seed_skill_memory.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from context import pronis  # noqa: E402
from context.memory.memoryfield import ollama_embedder, open_field  # noqa: E402
from context.memory.skill_seed import DEFAULT_CLAUDE_DIR, seed  # noqa: E402


def main() -> int:
    root = pronis.env("PRONIS_MEMORYFIELD_ROOT")
    if not root:
        print(
            "seed_skill_memory: set PRONIS_MEMORYFIELD_ROOT to the memoryfield directory",
            file=sys.stderr,
        )
        return 1

    field = open_field(
        root,
        ollama_embedder(
            model=pronis.env("PRONIS_MEMORYFIELD_EMBED_MODEL", "nomic-embed-text"),
            url=pronis.env("PRONIS_OLLAMA_URL", "http://127.0.0.1:11434"),
        ),
    )
    try:
        result = seed(field, DEFAULT_CLAUDE_DIR)
    finally:
        field.close()

    print(f"wrote {len(result.written)} skill pages, removed {len(result.removed_stale)} stale")
    for path in result.skipped:
        print(f"skipped (no name/description): {path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
