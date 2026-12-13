"""Record an agent's memoryfield write for the owner's evening review (D.83).

Restates the contract of `machine/proposals.py` in the composition root (record keys,
id scheme, atomic write, directory) because context must not import the composition code;
`tests/test_memory_proposals.py` loads a record written here with that file.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import os
import socket
import time
from pathlib import Path

from context import pronis

from .memoryfield import DEFAULT_SHARED_ROOT

#: Same cut as machine/proposals.py: the review shows a diff, nobody reads more.
MAX_DIFF = 200_000


def shared_folder(root: Path) -> Path:
    """The Syncthing folder in the composition root, picked at each use: `.pronis-shared` when
    it exists (a link counts), else `.hai-shared` on a box that has not run the move, else the
    new name."""
    new, old = root / ".pronis-shared", root / ".hai-shared"
    return old if not os.path.lexists(new) and os.path.lexists(old) else new


def proposals_dir() -> Path:
    """Read when called, never at import. The shared memoryfield checkout sits in the
    composition root, which is where the shared folder lives."""
    shared = Path(pronis.env("PRONIS_MEMORYFIELD_SHARED_ROOT") or DEFAULT_SHARED_ROOT)
    return Path(pronis.env("PRONIS_PROPOSALS_DIR") or shared_folder(shared.parent) / "proposals")


def record(args: dict, state: str, page_id: str | None = None, before: str | None = None) -> dict:
    """Write one `page` proposal: `pending` (not written) or `applied` (written as `page_id`).
    `before` is the text of the page it replaces, so the diff shows only what changed."""
    change = {"type": "page", "page": args}
    digest = hashlib.sha256(json.dumps(change, sort_keys=True).encode()).hexdigest()[:8]
    title = str(args.get("title", ""))
    text = f"# {title}\n\n{args.get('content', '')}\n"
    name = args.get("category") or "page"
    diff = "".join(difflib.unified_diff(
        (before or "").splitlines(keepends=True), text.splitlines(keepends=True),
        fromfile="/dev/null" if before is None else f"a/{name}", tofile=f"b/{name}"))
    if len(diff) > MAX_DIFF:
        diff = diff[:MAX_DIFF] + f"\n... cut at {MAX_DIFF} characters\n"
    rec = {
        "id": f"page-{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}-{digest}",
        "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": socket.gethostname(),
        "kind": "page",
        "state": state,
        "title": title,
        "why": str(args.get("why") or "an agent wrote this through memory_write"),
        "source": str(args.get("source", "")),
        "change": {**change, "page_id": page_id} if page_id else change,
        "diff": diff,
        "evidence": {},
        "history": [],
    }
    folder = proposals_dir()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{rec['id']}.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rec, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    return rec
