"""Memoryfield: semantic recall over agent-written memory (Blueprint slot 4, fourth tier).

The format is calpaterson.com/memoryfields.html — agent-written Markdown pages
with YAML frontmatter, a soft cap near 8 KB a page, and a *disposable* vector
index beside them. Recall is at most two steps: search the index, then read the
hits. No graph walk, no extraction pipeline, and no fourth database to back up —
the pages are the store, the index is derived and can be deleted at any time
(`MemoryFieldIndex.drop`) and rebuilt from the pages alone.

Registered under its own key, `"memoryfield"`, **never** as
`tools.storage.default_backend`, for the same reason as `anneal_backend`: the
`MemoryBackend` ABC is a document-chunk store, so as the default it would turn
`jarvis memory index` output into agent memory pages.

Who may write here is the load-bearing boundary, and it is enforced in
`store()` rather than documented: a memoryfield cannot tell a legitimate page
from an adversarial one (the article says so itself), so externally authored
text — connector output, message exports, anything a stranger wrote — never
becomes a page. It is refused and staged instead. Externally authored text has
a home already: KnowledgeStore, which carries provenance columns and is never
injected wholesale.
"""

from __future__ import annotations

import contextlib
import fcntl
import getpass
import hashlib
import json
import logging
import math
import os
import re
import sqlite3
import subprocess
import unicodedata
from array import array
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from context import pronis
from context.name import NAME

log = logging.getLogger(__name__)

#: Soft, not enforced: the article's page budget, the size above which a page
#: should have been two pages. Crossing it is logged, never refused — a
#: truncated memory is worse than a long one.
PAGE_SOFT_CAP = 8192

#: What is sent to the embedder, which is a smaller ceiling than the page's own.
#: `PAGE_SOFT_CAP` is a warning, not a limit, and nomic-embed-text-v1.5 — both
#: backends serve it — has a 2048-token window a request must fit in one piece.
#: Measured 2026-09-18 on this field's own pages: 3499 bytes tokenised to 1104,
#: so ~3.2 bytes a token. Remeasured 2026-11-08 over all 139 pages: pages
#: dense with JSON and paths run to 2.82 characters a token, so 6000 reached
#: 2128 tokens and three pages never indexed; 5000 is 1773 there, with room
#: down to 2.44. An over-long page would otherwise be written to disk and then
#: fail to index — and fail again at every later open, since the catch-up
#: retries exactly the pages the index is missing.
EMBED_CHAR_BUDGET = 5000

#: The four provenance labels of the composition `memory/memory_policy.py` (task Memory
#: W2), which owns the shared version. Mirrored here as plain values rather
#: than imported: the composition is a separate repo, and lanes integrate over the
#: contract at runtime, never over imports across lane directories (RULES.md).
#: Keep the strings identical to W2's `Provenance` — they cross the wire.


class Provenance(StrEnum):
    OWNER_DECISION = "owner_decision"
    EXTERNAL_UNTRUSTED = "external_untrusted"
    TOOL_OBSERVED = "tool_observed"
    MODEL_INFERRED = "model_inferred"


#: This tier is agent-written or owner-written only. W2's policy refuses
#: `external_untrusted` for instruction-grade targets; here the refusal is
#: wider, covering every page, because a page is read back verbatim into a
#: prompt and nothing downstream can re-establish who wrote it.
REFUSED_PROVENANCE = frozenset({Provenance.EXTERNAL_UNTRUSTED})

#: A write that declares nothing is treated as the model's own inference — the
#: weakest label an agent write can honestly carry, never the owner's.
DEFAULT_PROVENANCE = Provenance.MODEL_INFERRED

#: The cosine below which a page is not offered as context, overridable with
#: `PRONIS_MEMORYFIELD_MIN_SCORE`. Without it every turn got the nearest page however
#: far: "hello how are you" pulled a bunx page into the prompt. Measured
#: 2026-10-07 on this field's 178 pages with nomic-embed-text-v1.5 (no task
#: prefix): 14 unrelated questions topped out at 0.524, 9 on-topic ones started
#: at 0.680, and the 0.55-0.60 band held vague questions' mostly wrong pages. It
#: is a property of the embedder, so a different model needs it measured again.
MIN_SCORE = 0.60

#: `embed(texts) -> one vector per text`. `nomic-embed-text` via llama.cpp in a
#: deployment (see `llamacpp_embedder`, the default, or `ollama_embedder`), a
#: stand-in in tests.
Embedder = Callable[[Sequence[str]], list[list[float]]]


class ExternalWriteRefused(Exception):
    """Raised after the write has been staged instead of becoming a page."""

    def __init__(self, staged: StagedWrite) -> None:
        super().__init__(staged.reason)
        self.staged = staged


class PersonalPageRefused(ValueError):
    """A shared page named this box or its owner; nothing was written."""


#: Hostnames and usernames that are an OS default or a distro's name: a page about
#: Ubuntu is not about a box called `ubuntu`. shortcut: a fixed list, grow it when a
#: default hostname blocks a fair page.
_GENERIC_NAMES = frozenset({
    "localhost", "linux", "ubuntu", "debian", "fedora", "arch", "archlinux", "omarchy",
    "manjaro", "pop-os", "mint", "raspberrypi", "user", "admin", "root",
})


def _private_words() -> list[tuple[str, str]]:
    """(label, word) pairs a shared page must not carry, read on every write.

    `PRONIS_PRIVATE_WORDS` (default `~/.config/pronis/private-words.txt`) is the owner's own
    list, one word or name per line, `#` for a comment: people, a bank, other boxes."""
    path = Path(pronis.env("PRONIS_PRIVATE_WORDS")
                or Path.home() / ".config" / "pronis" / "private-words.txt")
    pairs = [("this box's hostname", os.uname().nodename),
             ("this box's username", getpass.getuser())]
    pairs = [(label, word) for label, word in pairs if word.lower() not in _GENERIC_NAMES]
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        lines = []
    return pairs + [(f"{line.strip()!r} from {path.name}", line.strip())
                    for line in lines if line.strip() and not line.lstrip().startswith("#")]


def _push_login(repo: Path) -> tuple[str, str]:
    """The account this box pushes the shared pages as, and the noreply address naming it.

    Read through `git credential fill` for the checkout's `origin` (GitHub), so the
    token never leaves git's own helper; prompts are off, so a box with no stored
    credential gets ("", "") rather than a password window. The address is
    `<login>@users.noreply.github.com`: GitHub links a commit to the account only with the
    numeric-id form `<id>+<login>@...`, which needs a network call, so the author name
    carries the attribution."""
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_ASKPASS": "true",
           "SSH_ASKPASS": "true"}
    try:
        url = subprocess.run(
            ["git", "-C", str(repo), "config", "--get", "remote.origin.url"],
            capture_output=True, text=True, timeout=10).stdout.strip()
        if not url.startswith(("http://", "https://")):
            return "", ""
        filled = subprocess.run(["git", "-C", str(repo), "credential", "fill"],
                                input=f"url={url}\n\n", capture_output=True, text=True,
                                timeout=10, env=env).stdout
    except (OSError, subprocess.SubprocessError):
        return "", ""
    login = next((line.removeprefix("username=") for line in filled.splitlines()
                  if line.startswith("username=")), "")
    return login, f"{login}@users.noreply.github.com" if login else ""


def personal_mark(text: str) -> str | None:
    """What in `text` names this box or its owner, or None. Mirrors the composition
    `machine/proposals.py` `_personal`, which guards a shared skill the same way."""
    home = str(Path.home())
    if home not in ("", "/") and home in text:
        return "a home path"
    for label, word in _private_words():
        if word and re.search(rf"(?<![\w.-]){re.escape(word)}(?![\w-])", text, re.IGNORECASE):
            return label
    return None


@dataclass(frozen=True)
class StagedWrite:
    """A refused write, parked as JSON for the owner. Never a page, never indexed."""

    content: str
    provenance: str
    reason: str
    source: str
    metadata: dict[str, Any]
    staged_at: str
    path: Path | None = None


@dataclass(frozen=True)
class Page:
    """One memoryfield page: frontmatter plus the body the agent wrote."""

    page_id: str
    frontmatter: dict[str, Any]
    body: str
    path: Path | None = None
    #: False when the page is on disk but its commit in the shared checkout failed.
    published: bool = True

    def render(self) -> str:
        return f"---\n{_dump_frontmatter(self.frontmatter)}---\n\n{self.body.strip()}\n"


def _slug(text: str, limit: int = 48) -> str:
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_text.lower()).strip("-")
    return slug[:limit].strip("-") or "page"


def _page_id(title: str, content: str) -> str:
    return f"{_slug(title)}-{hashlib.sha256(content.encode()).hexdigest()[:8]}"


def _category(value: Any) -> str:
    """A page's category as a folder path: `skills/dev`, `code/local-repo`.

    Each segment is slugged and an empty one (`..`, `.`) dropped, so a category
    can never climb out of the pages directory or name a hidden one."""
    parts = (_slug(part, limit=40) for part in str(value or "").split("/"))
    return "/".join(part for part in parts if part != "page")


def category_within(filed: str, wanted: str) -> bool:
    """Whether a page filed under `filed` is `wanted` or below it."""
    return not wanted or filed == wanted or filed.startswith(f"{wanted}/")


def _dump_frontmatter(data: dict[str, Any]) -> str:
    """Emit the flat scalar/list-of-scalars YAML subset a page needs.

    Deliberately not a YAML library: pages carry a handful of known keys, and
    the parser below reads back exactly what this writes. Anything richer
    belongs in the body.
    """
    lines = []
    for key, value in data.items():
        if isinstance(value, (list, tuple)):
            items = ", ".join(json.dumps(str(item)) for item in value)
            lines.append(f"{key}: [{items}]")
        else:
            lines.append(f"{key}: {json.dumps(str(value))}")
    return "".join(line + "\n" for line in lines)


def _parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """Split a page into (frontmatter, body). A page without frontmatter is all body."""
    if not text.startswith("---\n"):
        return {}, text.strip()
    _, _, rest = text.partition("---\n")
    block, sep, body = rest.partition("\n---")
    if not sep:
        return {}, text.strip()
    data: dict[str, Any] = {}
    for line in block.splitlines():
        key, colon, raw = line.partition(":")
        if not colon:
            continue
        raw = raw.strip()
        if raw.startswith("[") and raw.endswith("]"):
            inner = raw[1:-1].strip()
            parts = [_scalar(part.strip()) for part in inner.split(",")] if inner else []
            data[key.strip()] = parts
        else:
            data[key.strip()] = _scalar(raw)
    return data, body.lstrip("\n").strip()


def _scalar(raw: str) -> str:
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return raw
    return value if isinstance(value, str) else raw


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


INDEX_SCHEMA = """
CREATE TABLE IF NOT EXISTS pages (
    page_id   TEXT PRIMARY KEY,
    path      TEXT NOT NULL,
    dim       INTEGER NOT NULL,
    embedding BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


class MemoryFieldIndex:
    """The disposable half: one SQLite file of page vectors, rebuildable from the pages.

    Brute-force cosine, like OpenJarvis's own KnowledgeStore — fine at the size
    an agent's own memory reaches, and it keeps the index a single file with no
    extension to load. Deleting the file loses nothing.
    """

    def __init__(self, path: Path, embed: Embedder) -> None:
        self.path = path
        self._embed = embed
        if str(path) != ":memory:":
            path.parent.mkdir(parents=True, exist_ok=True)
        # Every `pronis-memory serve` (one per Claude session), the gateway and `seed` share this
        # file: WAL lets a write land while a search reads; the timeout waits out another writer.
        self._db = sqlite3.connect(path, check_same_thread=False, timeout=30)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(INDEX_SCHEMA)
        self._db.commit()

    def close(self) -> None:
        self._db.close()

    def drop(self) -> None:
        """Forget everything indexed. The pages on disk are untouched."""
        self._db.execute("DELETE FROM pages")
        self._db.commit()

    def add(self, page_id: str, path: Path, text: str) -> None:
        # Truncated for the embedder only; the page on disk keeps every byte.
        [vector] = self._embed([text[:EMBED_CHAR_BUDGET]])
        self._db.execute(
            "INSERT OR REPLACE INTO pages (page_id, path, dim, embedding) VALUES (?, ?, ?, ?)",
            (page_id, str(path), len(vector), array("f", vector).tobytes()),
        )
        self._db.commit()

    def remove(self, page_id: str) -> bool:
        cur = self._db.execute("DELETE FROM pages WHERE page_id = ?", (page_id,))
        self._db.commit()
        return cur.rowcount > 0

    def page_ids(self) -> set[str]:
        return {row[0] for row in self._db.execute("SELECT page_id FROM pages")}

    def get_meta(self, key: str) -> str | None:
        row = self._db.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def set_meta(self, key: str, value: str) -> None:
        self._db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, value))
        self._db.commit()

    def rebuild(self, pages: Iterable[tuple[str, Path, str]]) -> int:
        pages = list(pages)
        self.drop()
        if not pages:
            return 0
        vectors = self._embed([text for _, _, text in pages])
        self._db.executemany(
            "INSERT OR REPLACE INTO pages (page_id, path, dim, embedding) VALUES (?, ?, ?, ?)",
            [
                (page_id, str(path), len(vector), array("f", vector).tobytes())
                for (page_id, path, _), vector in zip(pages, vectors, strict=True)
            ],
        )
        self._db.commit()
        return len(pages)

    def search(self, query: str, top_k: int | None) -> list[tuple[str, Path, float]]:
        [vector] = self._embed([query])
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        hits = []
        for page_id, path, blob in self._db.execute("SELECT page_id, path, embedding FROM pages"):
            stored = array("f")
            stored.frombytes(blob)
            if len(stored) != len(vector):
                continue
            stored_norm = math.sqrt(sum(value * value for value in stored)) or 1.0
            score = sum(a * b for a, b in zip(vector, stored, strict=True)) / (norm * stored_norm)
            hits.append((page_id, Path(path), score))
        hits.sort(key=lambda hit: hit[2], reverse=True)
        return hits[:top_k]


@dataclass
class MemoryField:
    """Pages on disk plus their index — the tier itself, usable without OpenJarvis.

    `root` (pages, staged writes) and `index_root` (the disposable vector
    index) split in two (D.35) because they now travel differently: pages are
    small, named-once Markdown files that sync fine across boxes (distinct
    filenames per page — the same conflict-free shape as `.pronis-shared/` and
    `~/.claude/projects`); the index is a live SQLite file, which Syncthing
    cannot carry without losing whatever sits in its `-wal`. `index_root`
    defaults to `root`, so a caller that only ever gave one directory (every
    existing test, every direct `MemoryField(...)` construction) keeps the
    pre-split layout unchanged; only `field_from_env` picks a different
    default for the two.
    """

    root: Path
    embed: Embedder
    #: Where a refused write goes. Written as JSON beside the pages, never as
    #: a page: it must not be indexed and must not read back as memory.
    staged_dir: Path | None = None
    #: Where `index.sqlite3` lives; None nests it under `root` (pre-split
    #: behavior, and what every direct construction still gets).
    index_root: Path | None = None
    #: Skip the open-time catch-up below. Only `mcp_server.py` ever passes
    #: False, as its fallback when a first open raised (embedder unreachable
    #: and the index needs work) — pages are still readable without it, and
    #: this is what lets `memory_read` survive that case (see `_heal_stale_index`).
    heal: bool = True
    #: A git checkout (the `memoryfield` repository on GitHub, D.52) that
    #: holds every learned page — one without `generated_by:` — so it reaches
    #: every instance that pulls the repository. Generated pages describe one
    #: box (D.41) and stay under `root`. None keeps every page under `root`.
    shared_root: Path | None = None
    #: Asked on every use, so a switch flipped under a running gateway or agent session
    #: counts at once: True keeps learned pages under `root` and leaves the shared ones
    #: unread. The checkout itself stays, since the coding agents' kit lives in it too.
    shared_off: Callable[[], bool] = lambda: False
    index: MemoryFieldIndex = field(init=False)
    staged: list[StagedWrite] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        self.root = Path(self.root)
        self.pages_dir = self.root / "pages"
        self.pages_dir.mkdir(parents=True, exist_ok=True)
        self.staged_dir = Path(self.staged_dir) if self.staged_dir else self.root / "staged"
        self.index_root = Path(self.index_root) if self.index_root else self.root
        self._shared_pages = None
        if self.shared_root:
            self.shared_root = Path(self.shared_root)
            # Not cloned yet: writing pages into the empty directory would make
            # the later `git clone` into it fail, so they stay local until it is.
            if (self.shared_root / ".git").exists():
                self._shared_pages = self.shared_root / "pages"
            else:
                log.warning("memoryfield: %s is not a git checkout; learned pages stay local",
                            self.shared_root)
        self.index = MemoryFieldIndex(self.index_root / "index.sqlite3", self.embed)
        if self.heal:
            self._heal_stale_index()

    @property
    def shared_dir(self) -> Path | None:
        """The shared pages' directory; None with no checkout, or while Shared memory is off."""
        return None if self._shared_pages is None or self.shared_off() else self._shared_pages

    def _heal_stale_index(self) -> None:
        """Catch the index up to the pages directory, at open and per search (D.35, D.52).

        Pages now arrive here two ways an index build never used to: a peer
        box's write syncing in, or a one-time migration moving the pages
        root while the index (per-box, never synced) stays where it was. In
        either case the index can hold rows for page_ids that no longer
        exist, or be missing ones that now do; answering from either is
        answering from stale rows. Only the difference is (re)embedded, and
        never per write, so an unchanged box pays one directory listing and
        one query per search, never an embedding call.

        A third case joined it (D.42): the embedder itself can change — Ollama
        today, llama.cpp tomorrow, a different model either way. Two
        embedders put the same page at different coordinates, so an index
        built by one and queried through the other returns nonsense rather
        than an error. `meta.embedder` is the vector space's own fingerprint
        (`ollama_embedder`/`llamacpp_embedder` stamp their `embed` closure
        with `.embedder_identity`); a mismatch forces every page through the
        same diff-and-embed path below, once, exactly like a stale index.
        """
        identity = getattr(self.embed, "embedder_identity", None)
        if identity is not None and self.index.get_meta("embedder") != identity:
            self.index.drop()
            self.index.set_meta("embedder", identity)
        on_disk = set(self.page_ids())
        indexed = self.index.page_ids()
        if on_disk == indexed:
            return
        # A shared page hidden by the switch keeps its row (`search` skips it), so switching
        # back on embeds only what was pulled meanwhile.
        hidden = {p.stem for p in self._shared_pages.rglob("*.md")} if self._shared_pages else set()
        for page_id in indexed - on_disk - hidden:
            self.index.remove(page_id)
        for page_id in on_disk - indexed:
            page = self.read(page_id)
            if page is not None:
                title = str(page.frontmatter.get("title", ""))
                self.index.add(page_id, page.path, f"{title}\n\n{page.body}")

    def close(self) -> None:
        self.index.close()

    def _dirs(self) -> list[Path]:
        shared = self.shared_dir
        return [self.pages_dir] + ([shared] if shared else [])

    def page_path(self, page_id: str) -> Path:
        """Where a page lives, in whichever category folder it was filed under."""
        name = f"{page_id}.md"
        for directory in reversed(self._dirs()):
            if (directory / name).exists():
                return directory / name
            found = next(directory.rglob(name), None) if directory.exists() else None
            if found is not None:
                return found
        return self.pages_dir / name

    def read(self, page_id: str) -> Page | None:
        path = self.page_path(page_id)
        if not path.exists():
            return None
        frontmatter, body = _parse_frontmatter(path.read_text())
        return Page(page_id=page_id, frontmatter=frontmatter, body=body, path=path)

    def page_ids(self) -> list[str]:
        return sorted({path.stem for d in self._dirs() if d.exists() for path in d.rglob("*.md")})

    def write(
        self,
        content: str,
        *,
        provenance: Provenance | str = DEFAULT_PROVENANCE,
        source: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> Page:
        """Write one page, or stage the write and raise when its provenance forbids one."""
        metadata = dict(metadata or {})
        label = _provenance(provenance)
        if label in REFUSED_PROVENANCE:
            raise ExternalWriteRefused(
                self.stage(
                    content,
                    label,
                    f"{label.value} text is never a memoryfield page — a page cannot be told "
                    "apart from an adversarial one once written; staged for the owner instead",
                    source=source,
                    metadata=metadata,
                )
            )

        title = str(metadata.pop("title", "")) or content.strip().splitlines()[0][:80]
        category = _category(metadata.pop("category", ""))
        page_id = _page_id(title, content)
        frontmatter: dict[str, Any] = {
            "title": title,
            "provenance": label.value,
            "written_at": _now(),
        }
        shared_dir = self.shared_dir
        shared = shared_dir is not None and "generated_by" not in metadata
        if shared:
            # The person (D.52) by the account the shared repository already
            # shows on every push (D.147): a hostname or login would name this box
            # on every box that pulls the page.
            if login := _push_login(self.shared_root)[0]:
                frontmatter["author"] = login
        else:
            # The box that wrote it (D.35): a page seeded from local repos or
            # installed tools describes this box. `metadata` can still override it.
            frontmatter["host"] = os.uname().nodename
            frontmatter["author"] = getpass.getuser()
        if source:
            frontmatter["source"] = source
        if category:
            frontmatter["category"] = category
        frontmatter.update(metadata)
        # Off, too: the page can still sync to the owner's other boxes or be lent to a guest.
        checked = self._shared_pages is not None and "generated_by" not in metadata
        if checked and (found := personal_mark("\n".join((title, content, source)))):
            raise PersonalPageRefused(
                f"this page holds {found}; a learned page can reach other "
                f"people's {NAME} boxes, so write the fact as it holds on any box (or keep it in "
                "private memory) and write again"
            )
        # A page is filed under its category so a person browsing the pages
        # sees a tree rather than one flat directory; its id stays the stem.
        directory = (shared_dir if shared else self.pages_dir) / category
        directory.mkdir(parents=True, exist_ok=True)
        page = Page(page_id, frontmatter, content, directory / f"{page_id}.md")
        rendered = page.render()
        if len(rendered.encode()) > PAGE_SOFT_CAP:
            log.warning(
                "memoryfield page %s is %d bytes, over the %d-byte soft cap — split it",
                page_id,
                len(rendered.encode()),
                PAGE_SOFT_CAP,
            )
        with self._publishing(shared):
            tmp = page.path.with_name(f".{page.path.name}.tmp")
            tmp.write_text(rendered)
            os.replace(tmp, page.path)
            if shared and not self._commit(page.path, f"memoryfield: add {page_id}"):
                page = replace(page, published=False)
        self.index.add(page_id, page.path, f"{title}\n\n{content}")
        return page

    def stage(
        self,
        content: str,
        provenance: Provenance,
        reason: str,
        *,
        source: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> StagedWrite:
        staged_at = _now()
        self.staged_dir.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(content.encode()).hexdigest()[:8]
        path = self.staged_dir / f"{staged_at.replace(':', '')}-{digest}.json"
        staged = StagedWrite(
            content=content,
            provenance=provenance.value,
            reason=reason,
            source=source,
            metadata=dict(metadata or {}),
            staged_at=staged_at,
            path=path,
        )
        path.write_text(
            json.dumps(
                {
                    "content": staged.content,
                    "provenance": staged.provenance,
                    "reason": staged.reason,
                    "source": staged.source,
                    "metadata": staged.metadata,
                    "staged_at": staged.staged_at,
                },
                indent=2,
            )
            + "\n"
        )
        self.staged.append(staged)
        return staged

    def search(
        self, query: str, top_k: int = 5, category: str = ""
    ) -> list[tuple[Page, float]]:
        """The `top_k` pages nearest `query`, only from `category` and the ones
        under it when one is given (`skills` also matches `skills/dev`)."""
        # A long-lived field (the gateway's, the MCP server's) sees pages arrive
        # under it — git_sync pulling a collaborator's, a peer box's through
        # Syncthing — so the catch-up runs before every search, not only at open.
        self._heal_stale_index()
        wanted = _category(category)
        hits = []
        # Every row when some may be skipped: another category's, or a shared page while it is off.
        every = bool(wanted) or self.shared_dir != self._shared_pages
        for page_id, _, score in self.index.search(query, None if every else top_k):
            page = self.read(page_id)
            if page is None:
                continue
            filed = str(page.frontmatter.get("category", ""))
            if not category_within(filed, wanted):
                continue
            hits.append((page, score))
            if len(hits) == top_k:
                break
        return hits

    def delete(self, page_id: str) -> bool:
        path = self.page_path(page_id)
        existed = path.exists()
        path.unlink(missing_ok=True)
        if existed and self._shared_pages is not None and self._shared_pages in path.parents:
            self._commit(path, f"memoryfield: delete {page_id}")
        if existed:  # else the row is a hidden shared page's, or one the next search drops
            self.index.remove(page_id)
        return existed

    def replace_generated(
        self, marker: str, entries: Iterable[dict[str, Any]]
    ) -> tuple[list[Page], list[str]]:
        """Make `marker`'s generated pages exactly `entries` (keyword arguments of `write`).

        Returns the current pages and the ids removed. The pages root is shared between one
        owner's boxes by Syncthing, and a page id is its title and content, so two boxes
        describing the same script write the same file: a page already saying the same is left
        alone (no second embedding, no sync conflict), and only this box's own leftovers are
        deleted, never the other box's. Written before anything is deleted, so a search during
        a seed, or an embedder that dies half way, never finds the pages gone.
        """
        here = os.uname().nodename
        current: dict[str, Page] = {}
        for entry in entries:
            metadata = {**entry.get("metadata", {}), "generated_by": marker}
            content = entry["content"]
            page_id = _page_id(str(metadata["title"]), content)
            if page_id in current:  # one skill installed in two places is one page, the first
                continue
            page = self.read(page_id)
            # Another box's checkout may sit at another path: its page saying the same is the same
            # page, or the two boxes would rewrite it back and forth over Syncthing.
            foreign = page is not None and page.frontmatter.get("host", here) != here
            local = {"source", "pointer"} if foreign else set()
            same = page is not None and page.body.strip() == content.strip() and all(
                str(page.frontmatter.get(key, "")) == str(value)  # a page reads back as text
                for key, value in {**metadata, "category": _category(metadata.get("category", "")),
                                   "source": entry.get("source", "")}.items()
                if key not in local
            )
            if page is None or not same:
                old = page and page.path
                page = self.write(**{**entry, "metadata": metadata})
                if old and old != page.path:  # the same page, filed under another category
                    old.unlink(missing_ok=True)
            current[page_id] = page
        removed = []
        for page_id in self.page_ids():
            if page_id in current or (page := self.read(page_id)) is None:
                continue
            found = page.frontmatter
            if found.get("generated_by") == marker and found.get("host", here) == here:
                self.delete(page_id)
                removed.append(page_id)
        return list(current.values()), removed

    @contextlib.contextmanager
    def _publishing(self, shared: bool):
        """Serialise write + commit across threads and processes: two agents committing at
        once collide on git's index lock or a rebase. The lock file sits beside the
        checkout, never inside the tracked tree."""
        if not shared:
            yield
            return
        lock = self.shared_root.parent / f".{self.shared_root.name}.lock"
        with open(lock, "a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            yield

    def _commit(self, path: Path, message: str) -> bool:
        """Commit one page file in the shared checkout and publish it (D.52).

        Only this file is staged and committed, so nothing else in the checkout
        rides along. Then `pull --rebase` and `push`, here rather than in
        `git_sync`: several instances commit on `main` at once, which `git_sync`
        (never rebases) would report as diverged forever — but every commit here
        adds or removes its own file, so replaying ours on top of theirs cannot
        conflict. Offline, the commit waits and the next write publishes it.

        A failure is logged, never raised: the page is already on disk, and
        whatever state is left, `git_sync` reports rather than pulls over. Returns
        whether the page was published, so the caller can say so.
        """
        repo = str(self.shared_root)
        # The commit names the same account as the page (D.147), not the box's git
        # identity, which carries a personal email into every box's history.
        login, email = _push_login(Path(repo))
        who = ["-c", f"user.name={login}", "-c", f"user.email={email}"] if login else []
        steps = [
            ["add", "-A", "--", str(path)],
            [*who, "commit", "-q", "-m", message, "--", str(path)],
            ["pull", "-q", "--rebase"],
        ]
        try:
            # A box whose account may read the shared pages but not write them says
            # so with `git config hai.push false` (git_sync honours the same setting):
            # its pages stay committed here, and no push the server refuses is tried.
            opted = subprocess.run(["git", "-C", repo, "config", "--bool", "--get",
                                    "hai.push"], capture_output=True, text=True, timeout=30)
            for step in steps:
                subprocess.run(["git", "-C", repo, *step], check=True, capture_output=True,
                               timeout=30)
            if opted.stdout.strip() == "false":
                return True
            # A rule, hook or skill committed here reaches the server only through a pull
            # request (pronis D.185); while one waits, a push would carry it along, so the
            # page waits for git_sync, which pushes the pages alone.
            held = subprocess.run(["git", "-C", repo, "diff", "--name-only", "@{u}", "HEAD",
                                   "--", ".", ":(exclude)pages"],
                                  capture_output=True, text=True, timeout=30)
            if held.returncode == 0 and held.stdout.strip():
                log.info("memoryfield: %s waits for git_sync, beside changes outside pages/",
                         path.name)
                return False
            subprocess.run(["git", "-C", repo, "push", "-q"], check=True, capture_output=True,
                           timeout=30)
        except (OSError, subprocess.SubprocessError) as exc:
            stderr = getattr(exc, "stderr", b"") or b""
            log.warning("memoryfield: could not commit %s in %s: %s %s",
                        path.name, repo, exc, stderr.decode(errors="replace").strip())
            return False
        return True

    def reindex(self) -> int:
        """Rebuild the index from the pages — the recovery path when it is thrown away."""
        pages = []
        for page_id in self.page_ids():
            page = self.read(page_id)
            if page is not None:
                title = str(page.frontmatter.get("title", ""))
                pages.append((page_id, page.path, f"{title}\n\n{page.body}"))
        count = self.index.rebuild(pages)
        identity = getattr(self.embed, "embedder_identity", None)
        if identity is not None:
            self.index.set_meta("embedder", identity)
        return count


def _provenance(value: Provenance | str) -> Provenance:
    if isinstance(value, Provenance):
        return value
    try:
        return Provenance(value)
    except ValueError:
        raise ValueError(
            f"unknown provenance {value!r}; the composition memory_policy defines "
            f"{', '.join(p.value for p in Provenance)}"
        ) from None


def ollama_embedder(
    *,
    model: str = "nomic-embed-text",
    url: str = "http://127.0.0.1:11434",
    timeout: float = 30.0,
) -> Embedder:
    """The optional embedder: the same local model OpenJarvis's own KnowledgeStore
    uses, for a box that already runs Ollama for other reasons. `llamacpp_embedder`
    is the default (D.42) — a fresh box gets no second model runtime for this."""

    def embed(texts: Sequence[str]) -> list[list[float]]:
        import httpx

        with httpx.Client(base_url=url, timeout=timeout) as client:
            response = client.post("/api/embed", json={"model": model, "input": list(texts)})
            response.raise_for_status()
            return response.json()["embeddings"]

    # Read by `_heal_stale_index` (which embedder built this index) and by
    # `mcp_server.call_tool` (where to name in the degrade message). Plain
    # function attributes rather than a dataclass: `Embedder` stays the bare
    # callable every test's fake embedder already is, and a fake without these
    # two attributes just means the meta check and the friendly message both
    # no-op (`getattr(..., None)`), not that anything breaks.
    embed.embedder_identity = f"ollama:{model}"
    embed.embedder_url = url
    return embed


#: `pronis-llama-embed.service` (D.42) — a second llama-server instance, `--embeddings`
#: only, dedicated to the embedding GGUF. Not 18703 (the chat model) or 11434
#: (ollama, RULES.md's `MultiEngine` discovery port): see `machine/boot/units/`.
DEFAULT_LLAMACPP_EMBED_URL = "http://127.0.0.1:18706"


def llamacpp_embedder(
    *,
    model: str = "nomic-embed-text",
    url: str = DEFAULT_LLAMACPP_EMBED_URL,
    timeout: float = 30.0,
) -> Embedder:
    """The default embedder (D.42): llama-server's own OpenAI-compatible
    `/v1/embeddings`, so a fresh box needs no model runtime beyond llama.cpp,
    which the composition already ships for chat (`pronis-llama-server.service`).

    Verified against the real binary 2026-09-18: `POST /v1/embeddings` with
    `{"model", "input": [...]}` answers `{"model", "object": "list", "usage",
    "data": [{"embedding": [...], "index", "object": "embedding"}, ...]}` —
    sorted by `index` here since nothing in the OpenAI shape promises order.
    """

    def embed(texts: Sequence[str]) -> list[list[float]]:
        import httpx

        from context.config import backend_key

        key = backend_key()
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        with httpx.Client(base_url=url, timeout=timeout, headers=headers) as client:
            response = client.post("/v1/embeddings", json={"model": model, "input": list(texts)})
            response.raise_for_status()
            rows = sorted(response.json()["data"], key=lambda row: row["index"])
            return [row["embedding"] for row in rows]

    embed.embedder_identity = f"llamacpp:{model}"
    embed.embedder_url = url
    return embed


def build_backend_class() -> type:
    """Build `MemoryFieldBackend`, importing OpenJarvis's ABC lazily."""
    from openjarvis.tools.storage._stubs import MemoryBackend, RetrievalResult

    class MemoryFieldBackend(MemoryBackend):
        """Routes the `MemoryBackend` ABC to a memoryfield.

        `store` refuses `external_untrusted` writes and stages them; `clear` is
        unsupported, because the generic document-chunk contract must not be
        able to wipe the agent's own memory. Throwing away the *index* is free
        and is what `MemoryFieldIndex.drop` is for.
        """

        backend_id = "memoryfield"

        def __init__(self, memoryfield: MemoryField) -> None:
            self.memoryfield = memoryfield

        def store(
            self,
            content: str,
            *,
            source: str = "",
            metadata: dict[str, Any] | None = None,
        ) -> str:
            metadata = dict(metadata or {})
            provenance = metadata.pop("provenance", DEFAULT_PROVENANCE)
            page = self.memoryfield.write(
                content, provenance=provenance, source=source, metadata=metadata
            )
            return page.page_id

        def retrieve(
            self,
            query: str,
            *,
            top_k: int = 5,
            **kwargs: Any,
        ) -> list[RetrievalResult]:
            # Here and not in `MemoryField.search`: this is the path that injects
            # into a prompt, while `memory_search` shows the agent every score.
            floor = float(pronis.env("PRONIS_MEMORYFIELD_MIN_SCORE", MIN_SCORE))
            return [
                RetrievalResult(
                    content=page.body,
                    score=score,
                    source=str(page.frontmatter.get("source", "") or f"memoryfield:{page.page_id}"),
                    metadata=dict(page.frontmatter),
                )
                for page, score in self.memoryfield.search(query, top_k)
                if score >= floor
            ]

        def delete(self, doc_id: str) -> bool:
            return self.memoryfield.delete(doc_id)

        def clear(self) -> None:
            raise NotImplementedError(
                "memoryfield pages are the agent's own memory; the document-chunk contract "
                "never wipes them — drop the index instead"
            )

    return MemoryFieldBackend


def register(memoryfield: MemoryField) -> None:
    """Register the memoryfield under the fixed key `"memoryfield"`.

    The key is not a parameter, and `tools.storage.default_backend` is never
    touched: a document-chunk indexer pointed here would fill the tier with
    text no agent wrote, which is the one thing it must not hold.
    """
    from openjarvis.core.registry import MemoryRegistry

    if MemoryRegistry.contains("memoryfield"):
        return
    backend_cls = build_backend_class()
    MemoryRegistry.register_value("memoryfield", lambda **_: backend_cls(memoryfield))


#: Where the index lives when `PRONIS_MEMORYFIELD_INDEX_ROOT` names none — the
#: pre-split default location, kept per-box (D.35: the index is a live
#: SQLite file, never synced, regardless of where the pages root points).
DEFAULT_INDEX_ROOT = Path.home() / ".local" / "state" / "pronis" / "memoryfield"

#: Where the shared `memoryfield` checkout lives when
#: `PRONIS_MEMORYFIELD_SHARED_ROOT` names none (D.52) — beside the sidecars in the
#: composition root, where `install.sh` clones it and every unit already
#: assumes the root is. A box without the clone keeps its pages local: `MemoryField`
#: ignores a shared root that is not a git checkout.
DEFAULT_SHARED_ROOT = Path.home() / ".local" / "share" / "pronis" / "root" / "memoryfield"


def open_field(
    root: Path | str,
    embed: Embedder | None = None,
    *,
    index_root: Path | str | None = None,
    heal: bool = True,
    shared_root: Path | str | None = None,
    shared_off: Callable[[], bool] = lambda: False,
) -> MemoryField:
    return MemoryField(
        Path(root), embed or llamacpp_embedder(), index_root=index_root, heal=heal,
        shared_root=Path(shared_root) if shared_root else None, shared_off=shared_off,
    )


#: `PRONIS_MEMORYFIELD_EMBED_BACKEND` values, each a factory of the same `Embedder`
#: shape. llamacpp first (D.42): it needs no configuration on a fresh box.
_EMBEDDERS: dict[str, Callable[[str], Embedder]] = {
    "llamacpp": lambda model: llamacpp_embedder(
        model=model, url=pronis.env("PRONIS_LLAMACPP_EMBED_URL", DEFAULT_LLAMACPP_EMBED_URL)
    ),
    "ollama": lambda model: ollama_embedder(
        model=model, url=pronis.env("PRONIS_OLLAMA_URL", "http://127.0.0.1:11434")
    ),
}


def _default_index_root(root: Path) -> Path:
    """The box's index for the box's own pages; any other pages root gets its own.

    Opening a field makes its index match its pages, so a test or a worktree that named
    another root and shared this index deleted every live row, and the engine's next start
    embedded hundreds of pages before it answered (2026-12-17).
    """
    root = root.expanduser().resolve()
    if root.is_relative_to(DEFAULT_SHARED_ROOT.parent.resolve()):
        return DEFAULT_INDEX_ROOT
    return DEFAULT_INDEX_ROOT / "other-roots" / hashlib.sha256(str(root).encode()).hexdigest()[:12]


def field_from_env(*, heal: bool = True) -> MemoryField | None:
    """The field `PRONIS_MEMORYFIELD_ROOT` names, or None when it names none.

    A deployment that has not chosen where its pages live gets no field,
    rather than a default directory nobody asked for. Nothing is embedded
    here: the embedder call happens on the first write, search, or (when the
    index needs catching up) open.

    The index root is a separate, optional setting (`PRONIS_MEMORYFIELD_INDEX_ROOT`):
    unset, it needs no configuration and lands at `DEFAULT_INDEX_ROOT`, per-box, or in
    a folder of its own under it when the pages root is not this box's own.
    `PRONIS_MEMORYFIELD_SHARED_ROOT` names the git checkout that learned pages
    are written to and committed in (D.52); unset, it is `DEFAULT_SHARED_ROOT`.
    While the owner has the Shared memory addon off, those pages are neither read nor written.

    `PRONIS_MEMORYFIELD_EMBED_BACKEND` (`llamacpp`, the default, or `ollama`)
    picks the embedder; `PRONIS_MEMORYFIELD_EMBED_MODEL` names the model to
    either (default `nomic-embed-text` either way — the same underlying model,
    served differently). `heal=False` is `mcp_server.py`'s own fallback, never
    a deployment setting.
    """
    root = pronis.env("PRONIS_MEMORYFIELD_ROOT")
    if not root:
        return None
    index_root = pronis.env("PRONIS_MEMORYFIELD_INDEX_ROOT") or _default_index_root(Path(root))
    shared_root = pronis.env("PRONIS_MEMORYFIELD_SHARED_ROOT") or DEFAULT_SHARED_ROOT
    backend = pronis.env("PRONIS_MEMORYFIELD_EMBED_BACKEND", "llamacpp")
    make_embedder = _EMBEDDERS.get(backend)
    if make_embedder is None:
        raise ValueError(
            f"PRONIS_MEMORYFIELD_EMBED_BACKEND={backend!r}; use one of {sorted(_EMBEDDERS)}"
        )
    model = pronis.env("PRONIS_MEMORYFIELD_EMBED_MODEL", "nomic-embed-text")
    return open_field(
        root, make_embedder(model), index_root=index_root, heal=heal, shared_root=shared_root,
        shared_off=lambda: pronis.addon_off("memory"),
    )


def register_from_env() -> MemoryField | None:
    """Register the tier when `PRONIS_MEMORYFIELD_ROOT` names one; a no-op when it does not."""
    memoryfield = field_from_env()
    if memoryfield is not None:
        register(memoryfield)
    return memoryfield


__all__ = [
    "DEFAULT_INDEX_ROOT",
    "DEFAULT_LLAMACPP_EMBED_URL",
    "DEFAULT_PROVENANCE",
    "EMBED_CHAR_BUDGET",
    "PAGE_SOFT_CAP",
    "REFUSED_PROVENANCE",
    "Embedder",
    "ExternalWriteRefused",
    "MemoryField",
    "MemoryFieldIndex",
    "Page",
    "Provenance",
    "StagedWrite",
    "build_backend_class",
    "field_from_env",
    "llamacpp_embedder",
    "ollama_embedder",
    "open_field",
    "register",
    "register_from_env",
]
