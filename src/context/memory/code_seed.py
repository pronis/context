"""Seed the memoryfield tier with a descriptor page per code capability on this box.

Sibling of `skill_seed`: same tier, same descriptor-page-plus-embedding
machinery, a different corpus. Where `skill_seed` catalogs *skills* (things an
agent can run), this catalogs *code* (things that already exist and could be
reused instead of rebuilt) — local repos, installed tools, and the owner's own
scripts. The rule is the same one memoryfield already enforces for skills:
never hold the code itself, only a small page carrying its usefulness, its
pointer, and whether that pointer still resolves. R4's "reuse existing" arm
queries this catalog (`query`) the same way it queries the skill library,
before deciding build-vs-reuse-vs-mix.

Corpus is enumerated from what is actually on this machine, never guessed:
`~/Documents/GitHub` (git repos only — a stray report or installer file at
that top level is not a capability), `~/.local/bin` and `~/.bun/bin`
(installed tools), `~/.claude/scripts` (the owner's own wrapper scripts), and
the hand-written shelf pages under research's `seed/shelf/` — each of
those already names a crystallized pathway and where it lives, so seeding
turns that page into the same descriptor shape instead of leaving it in a
different format only a human reads.

Hard boundary: this module never crawls GitHub. `add_external_candidate` is
the *only* way an `external-repo` entry is created, and `seed()` never calls
it — an external candidate reaches the field from R2/R3 research output or an
explicit owner add, always `model_inferred` and low priority, and nothing
here promotes one to a used/owned capability.

Every page this module writes carries `generated_by: code_library_seed` in
its frontmatter, the idempotency key: re-running `seed()` writes what changed
and deletes this box's pages carrying that marker that the inventory no longer
names. A hand-authored page — no
marker — is never read for deletion and never overwritten.
"""

from __future__ import annotations

import ast
import os
import re
from dataclasses import dataclass
from pathlib import Path

from .memoryfield import MemoryField, Page, Provenance

GENERATED_BY = "code_library_seed"

DEFAULT_GITHUB_DIR = Path.home() / "Documents" / "GitHub"
DEFAULT_TOOL_DIRS = (Path.home() / ".local" / "bin", Path.home() / ".bun" / "bin")
DEFAULT_CLAUDE_SCRIPTS_DIR = Path.home() / ".claude" / "scripts"
DEFAULT_SHELF_DIR = DEFAULT_GITHUB_DIR / "pronis" / "research" / "seed" / "shelf"

#: RULES.md / CLAUDE.md's own curation: repos on this box the owner cloned and
#: is never credited for, never his own work. Everything else under
#: `~/Documents/GitHub` defaults to authored-by-owner — the common case for a
#: personal GitHub directory — rather than guessing per repo from its remote.
KNOWN_CLONES = frozenset({"Agent-Reach", "OpenJarvis", "llmfit", "libcamera", "endless-sky"})

#: Installed tools the owner authored himself (Levain project); every other
#: installed binary is third-party, origin "external", even when used daily.
OWNER_AUTHORED_TOOLS = frozenset({"anneal-memory", "levain"})

#: Short usefulness notes for tools named explicitly in the seeding brief —
#: known ground truth, not invented. Anything else installed gets a generic
#: descriptor rather than a guessed one.
KNOWN_TOOL_NOTES = {
    "anneal-memory": "Owner's cross-session self-model memory (Levain project): "
    "record/recall episodes, wrap continuity between sessions.",
    "codegraph": "Local code-graph indexer/query tool for a repo carrying a "
    "`.codegraph/` directory — symbol and reference lookups without grep.",
    "dsh": "DeepSeek CLI shell wrapper.",
    "graphify": "Local graph-building CLI/MCP tool (`graphify` and `graphify-mcp`).",
    "levain": "Owner's own tool (Levain project), companion to anneal-memory.",
    "opencode": "OpenCode AI coding agent CLI.",
    "omp": "oh-my-pi coding agent CLI (`@oh-my-pi/pi-coding-agent`), invoked as `omp acp`.",
    "uv": "Astral's Python package/venv manager — `uv sync --locked` / `uv run` "
    "is how every sidecar's own gate runs.",
    "lyria-music.sh": "Wrapper invoking Google Lyria 3 for local music generation "
    "(clip ~30s / pro full song); billing linked.",
}

#: A script's docstring carries what, how, why and what running it taught, so it gets more room than
#: a README paragraph; still well under `memoryfield.PAGE_SOFT_CAP`.
SCRIPT_DOC_LIMIT = 3000

#: Not scripts a person or agent runs: a test file or a fixture file describes nothing to reuse.
_NOT_SCRIPTS = re.compile(r"(test_.*|.*_test|conftest|__init__|__main__)\.(py|sh)")

#: Bytes: keep a generated page comfortably under `memoryfield.PAGE_SOFT_CAP`.
USEFULNESS_LIMIT = 1200
SELF_CHECK_LIMIT = 400


@dataclass(frozen=True)
class CodeCapability:
    """One discovered capability: never the code, only how to find and judge it."""

    name: str
    kind: str  # local-repo | local-script | installed-tool | external-repo
    pointer: str  # absolute path (local) or URL (external)
    usefulness: str
    origin: str  # authored-by-owner | cloned | external
    provenance: Provenance
    priority: str  # high | low
    self_check: str = ""
    verified: bool = False


@dataclass(frozen=True)
class SeedResult:
    written: list[Page]
    removed_stale: list[str]


def _readme_paragraph(repo_dir: Path, limit: int = USEFULNESS_LIMIT) -> str | None:
    """The first real paragraph of a repo's README, skipping a title/badge line."""
    for candidate in ("README.md", "README", "readme.md", "Readme.md"):
        readme = repo_dir / candidate
        if readme.is_file():
            break
    else:
        return None
    try:
        text = readme.read_text(errors="replace")
    except OSError:
        return None
    for para in re.split(r"\n\s*\n", text.strip()):
        para = para.strip()
        if not para or para.startswith("#") or para.startswith(("[![", "![")):
            continue
        return " ".join(para.split())[:limit]
    return None


def _section(text: str, heading: str, limit: int) -> str:
    """The paragraph following a Markdown `## heading`, up to the next heading."""
    match = re.search(rf"^##\s+{re.escape(heading)}\s*$", text, re.MULTILINE)
    if not match:
        return ""
    rest = text[match.end() :]
    rest = re.split(r"\n##\s", rest, maxsplit=1)[0]
    for para in re.split(r"\n\s*\n", rest.strip()):
        para = para.strip()
        if para:
            return " ".join(para.split())[:limit]
    return ""


def _git_repos(parent: Path) -> list[Path]:
    """Git repos directly under `parent` — a stray file or dotdir is not one."""
    if not parent.is_dir():
        return []
    return [entry for entry in sorted(parent.iterdir()) if _is_repo(entry)]


def _is_repo(entry: Path) -> bool:
    # A folder this user may not read (root's 0700 keys folder) is not a repo, not a crash.
    try:
        return entry.is_dir() and not entry.name.startswith(".") and (entry / ".git").exists()
    except PermissionError:
        return False


def _repo_capability(repo: Path) -> CodeCapability:
    usefulness = _readme_paragraph(repo) or (
        f"Local git repository at {repo}; no README present to summarize."
    )
    return CodeCapability(
        name=repo.name,
        kind="local-repo",
        pointer=str(repo),
        usefulness=usefulness,
        origin="cloned" if repo.name in KNOWN_CLONES else "authored-by-owner",
        provenance=Provenance.OWNER_DECISION,
        priority="high",
        self_check=".conductor-check present" if (repo / ".conductor-check").is_file() else "",
        verified=repo.exists(),
    )


def discover_local_repos(github_dir: Path = DEFAULT_GITHUB_DIR) -> list[CodeCapability]:
    """Every git repo under `github_dir`, and every repo directly inside one of those.

    One level down, because a composition root keeps its sidecars as nested
    checkouts (the composition holds context, voice, engine and the rest,
    since 2026-09-08), and each is a capability of its own.
    """
    capabilities = []
    for repo in _git_repos(github_dir):
        capabilities.append(_repo_capability(repo))
        capabilities.extend(_repo_capability(child) for child in _git_repos(repo))
    return capabilities


def discover_local_tools(tool_dirs: tuple[Path, ...] = DEFAULT_TOOL_DIRS) -> list[CodeCapability]:
    """Every executable directly under the given bin dirs (`~/.local/bin`, `~/.bun/bin`)."""
    capabilities = []
    seen: set[str] = set()
    for tool_dir in tool_dirs:
        if not tool_dir.is_dir():
            continue
        for entry in sorted(tool_dir.iterdir()):
            if entry.name in seen or not entry.is_file() or not os.access(entry, os.X_OK):
                continue
            seen.add(entry.name)
            origin = "authored-by-owner" if entry.name in OWNER_AUTHORED_TOOLS else "external"
            usefulness = KNOWN_TOOL_NOTES.get(
                entry.name,
                f"Installed executable at {entry}; run `{entry.name} --help` "
                "to learn its interface.",
            )
            capabilities.append(
                CodeCapability(
                    name=entry.name,
                    kind="installed-tool",
                    pointer=str(entry),
                    usefulness=usefulness,
                    origin=origin,
                    provenance=Provenance.TOOL_OBSERVED,
                    priority="high",
                    verified=entry.exists(),
                )
            )
    return capabilities


def _script_description(path: Path) -> str | None:
    """A script's own words about itself: a Python docstring or a shell script's opening comment.

    The file is read as text and parsed, never imported or run. None when it says nothing
    or cannot be read (a syntax error, not UTF-8): the caller records that it is undocumented.
    """
    try:
        text = path.read_bytes().decode("utf-8")
        if path.suffix == ".py":
            described = ast.get_docstring(ast.parse(text))
        else:
            block = []
            for line in text.splitlines():
                if line.startswith("#!") and not block:
                    continue
                if not line.startswith("#"):
                    break
                if line.lstrip("# ").lower().startswith(("shellcheck", "shfmt", "vim:", "-*-")):
                    continue  # a linter directive, not a description
                block.append(line[2:] if line.startswith("# ") else line[1:])
            described = "\n".join(block).strip()
    except (OSError, UnicodeDecodeError, SyntaxError, ValueError, RecursionError):
        return None
    if not described:
        return None
    if len(described) <= SCRIPT_DOC_LIMIT:
        return described
    return described[:SCRIPT_DOC_LIMIT].rstrip() + " …"


def _undocumented(path: Path) -> str:
    return (
        f"Script at {path}; it has no description in its docstring or opening comment, "
        "so no description is recorded."
    )


def discover_repo_scripts(root: Path) -> list[CodeCapability]:
    """The scripts a composition checkout keeps, described by their own docstring or comment.

    One folder deep in `machine/evals`, `background/` and every `<sidecar>/scripts` (that
    includes `machine/scripts`). It replaces the hand-written page per script, which went
    stale the day a script changed. Named by the path under `root`, so two sidecars'
    `build.sh` stay two pages.
    """
    folders = [root / "machine" / "evals", root / "background"]
    if root.is_dir():
        # A real folder before a link to it, so a script is named by its folder, never an old name.
        sidecars = sorted((d for d in root.iterdir() if d.is_dir() and not d.name.startswith(".")),
                          key=lambda d: (d.is_symlink(), d.name))
        folders += [d / "scripts" for d in sidecars]
    capabilities = []
    seen: set[Path] = set()
    for folder in folders:
        # A sidecar can sit under two names (`engine` links to `EvolveJarvis`): one page per script.
        if not folder.is_dir() or folder.resolve() in seen:
            continue
        seen.add(folder.resolve())
        for entry in sorted(folder.iterdir()):
            if not entry.is_file() or entry.suffix not in {".sh", ".py"}:
                continue
            if _NOT_SCRIPTS.fullmatch(entry.name):
                continue
            capabilities.append(
                CodeCapability(
                    name=entry.relative_to(root).as_posix(),
                    kind="local-script",
                    pointer=str(entry),
                    usefulness=_script_description(entry) or _undocumented(entry),
                    origin="authored-by-owner",
                    provenance=Provenance.TOOL_OBSERVED,
                    priority="high",
                    verified=True,
                )
            )
    return capabilities


def discover_claude_scripts(
    claude_scripts_dir: Path = DEFAULT_CLAUDE_SCRIPTS_DIR,
) -> list[CodeCapability]:
    """The owner's own wrapper scripts directly under `~/.claude/scripts`."""
    capabilities = []
    if not claude_scripts_dir.is_dir():
        return capabilities
    for entry in sorted(claude_scripts_dir.iterdir()):
        if not entry.is_file() or entry.suffix not in {".sh", ".py"}:
            continue
        # The table is hand-checked ground truth and keeps winning; only a script it does
        # not name is described by its own docstring.
        usefulness = KNOWN_TOOL_NOTES.get(entry.name) or _script_description(entry) or (
            f"Owner's own script at {entry}; no description recorded."
        )
        capabilities.append(
            CodeCapability(
                name=entry.name,
                kind="local-script",
                pointer=str(entry),
                usefulness=usefulness,
                origin="authored-by-owner",
                provenance=Provenance.OWNER_DECISION,
                priority="high",
                verified=entry.exists(),
            )
        )
    return capabilities


def _shelf_table_descriptions(shelf_dir: Path) -> dict[str, str]:
    """`{page filename: one-line description}` from `README.md`'s own table.

    The README is still never turned into a page — it is the index — but its
    table already carries the one line a human would use to recall why a page
    exists, and a shelf page's own body does not always repeat it verbatim, so
    read it as data for the pages it indexes rather than let the words be
    written twice by hand.
    """
    readme = shelf_dir / "README.md"
    if not readme.is_file():
        return {}
    descriptions = {}
    for match in re.finditer(
        r"^\|\s*\[[^\]]+\]\(([^)]+)\)\s*\|\s*(.+?)\s*\|\s*$", readme.read_text(errors="replace"),
        re.MULTILINE,
    ):
        descriptions[match.group(1)] = match.group(2).strip()
    return descriptions


def discover_shelf_pages(shelf_dir: Path = DEFAULT_SHELF_DIR) -> list[CodeCapability]:
    """Upgrade research's hand-written shelf pages into the descriptor shape.

    Each page already names the one thing that was crystallized and the path
    it lives at (`README.md`'s own line: "the repos are not copied here, each
    page names where the thing lives") — this reads that back rather than
    re-deriving it, so `README.md` itself is skipped, it is the index, not an
    entry.
    """
    capabilities = []
    if not shelf_dir.is_dir():
        return capabilities
    table_descriptions = _shelf_table_descriptions(shelf_dir)
    for entry in sorted(shelf_dir.glob("*.md")):
        if entry.name == "README.md":
            continue
        text = entry.read_text(errors="replace")
        title_match = re.search(r"^#\s+(.+)$", text, re.MULTILINE)
        name = title_match.group(1).strip() if title_match else entry.stem
        pointer_match = re.search(r"`(~[^`\n]+|/home[^`\n]+)`", text)
        pointer = str(Path(pointer_match.group(1)).expanduser()) if pointer_match else str(entry)
        section = _section(text, "What it crystallized", USEFULNESS_LIMIT)
        one_liner = table_descriptions.get(entry.name, "")
        if one_liner and section:
            usefulness = f"{one_liner}. {section}"
        else:
            usefulness = one_liner or section or f"Crystallized pathway documented at {entry}."
        self_check = _section(text, "Its self-check", SELF_CHECK_LIMIT)
        capabilities.append(
            CodeCapability(
                name=name,
                kind="local-script",
                pointer=pointer,
                usefulness=usefulness,
                origin="authored-by-owner",
                provenance=Provenance.OWNER_DECISION,
                priority="high",
                self_check=self_check,
                verified=Path(pointer).exists(),
            )
        )
    return capabilities


def add_external_candidate(
    name: str,
    url: str,
    usefulness: str,
    *,
    source: str = "",
) -> CodeCapability:
    """The only path that creates an `external-repo` entry.

    `seed()` never calls this and never reaches the network itself — a
    candidate enters only when R2/R3 research names one, or the owner adds it
    by hand. Always `model_inferred`, always low priority, never verified
    (there is no local pointer to stat): nothing here can graduate an
    unvetted candidate into a used/owned capability.
    """
    return CodeCapability(
        name=name,
        kind="external-repo",
        pointer=url,
        usefulness=usefulness,
        origin="external",
        provenance=Provenance.MODEL_INFERRED,
        priority="low",
        verified=False,
    )


def _entry(capability: CodeCapability) -> dict:
    body = capability.usefulness
    if capability.self_check:
        body = f"{body}\n\nSelf-check: {capability.self_check}"
    return {
        "content": body,
        "provenance": capability.provenance,
        "source": capability.pointer,
        "metadata": {
            "title": f"code: {capability.name}",
            "capability_name": capability.name,
            "kind": capability.kind,
            "pointer": capability.pointer,
            "origin": capability.origin,
            "priority": capability.priority,
            "verified": capability.verified,
            "category": f"code/{capability.kind}",
        },
    }


def seed(
    field: MemoryField,
    *,
    github_dir: Path = DEFAULT_GITHUB_DIR,
    tool_dirs: tuple[Path, ...] = DEFAULT_TOOL_DIRS,
    claude_scripts_dir: Path = DEFAULT_CLAUDE_SCRIPTS_DIR,
    shelf_dir: Path = DEFAULT_SHELF_DIR,
    composition: Path | None = None,
) -> SeedResult:
    """Bring the generated code-capability pages level with the current inventory.

    One page per discovered capability, and a removed repo, tool or script leaves no orphan
    (`MemoryField.replace_generated`). Never touches a hand-authored page, and never adds an
    `external-repo` entry: that only ever comes from `add_external_candidate`.
    `composition` is the composition root whose scripts get pages, `github_dir/pronis` when unset.
    """
    capabilities = [
        *discover_local_repos(github_dir),
        *discover_local_tools(tool_dirs),
        *discover_claude_scripts(claude_scripts_dir),
        *discover_repo_scripts(composition or github_dir / "pronis"),
        *discover_shelf_pages(shelf_dir),
    ]
    return SeedResult(*field.replace_generated(GENERATED_BY, map(_entry, capabilities)))


def query(field: MemoryField, need: str, top_k: int = 5) -> list[dict]:
    """R4's reuse-before-build entrypoint: rank cataloged capabilities against a need.

    Search-then-read like every memoryfield recall — no separate index format
    for R4 to learn. Returns plain dicts (name/kind/pointer/origin/priority/
    verified/usefulness/score) rather than `Page` objects, so a caller in
    another repo (R4's own lane) never needs to import `memoryfield` types to
    read the answer.
    """
    return [
        {
            "name": page.frontmatter.get("capability_name", page.frontmatter.get("title", "")),
            "kind": page.frontmatter.get("kind", ""),
            "pointer": page.frontmatter.get("pointer", ""),
            "origin": page.frontmatter.get("origin", ""),
            "priority": page.frontmatter.get("priority", ""),
            "verified": page.frontmatter.get("verified", False),
            "usefulness": page.body,
            "score": score,
        }
        for page, score in field.search(need, top_k)
    ]


__all__ = [
    "GENERATED_BY",
    "CodeCapability",
    "SeedResult",
    "add_external_candidate",
    "discover_claude_scripts",
    "discover_local_repos",
    "discover_local_tools",
    "discover_repo_scripts",
    "discover_shelf_pages",
    "query",
    "seed",
]
