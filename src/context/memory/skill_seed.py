"""Seed the memoryfield tier with one page per Claude Code skill the owner uses.

The four-tier memory system (Blueprint slot 4) starts empty until something
writes to it. Skills are the one part of the owner's toolset that already has
a name, a location and a one-line description on disk — `~/.claude/skills/*/
SKILL.md` and each installed plugin's own `skills/*/SKILL.md` — so recall can
know about them from day one instead of only after they come up in a session.

The seed also reads hai-research R8's agent skill library (`~/.agents/skills`,
or the directory `PRONIS_AGENT_SKILLS` names), so recall knows those skills exist
too and the learning chain does not draft one again. R8 lets an agent *run* a
skill; this lets memoryfield *recall* that one exists and when it applies, and
no page here ever runs as a skill.

Every page this module writes carries `generated_by: skill_library_seed` in
its frontmatter, which is also the idempotency key: re-running `seed()`
deletes exactly the pages carrying that marker and rewrites them from the
current skill set, so a removed skill's page disappears and an edited one's
page is replaced rather than duplicated. A page without the marker — anything
the owner or the agent wrote by hand — is never touched.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from context import pronis

from .memoryfield import MemoryField, Page, Provenance

GENERATED_BY = "skill_library_seed"

#: Keep comfortably under `PAGE_SOFT_CAP` (8192 bytes) once frontmatter and
#: the description are added on top.
BODY_EXCERPT_LIMIT = 3000

#: The Claude configuration directory skills and plugins are read from: one setting, shared
#: with the coding lane (`background/coder.py`), so a separate Claude Code profile
#: (CLAUDE_CONFIG_DIR, e.g. ~/.claude-hai) seeds the same pages the lane searches.
CLAUDE_CONFIG_DIR_ENV = "PRONIS_CLAUDE_CONFIG_DIR"

#: The agents' skill library (the coding lane's `AGENT_SKILLS`); read when called.
AGENT_SKILLS_ENV = "PRONIS_AGENT_SKILLS"


def default_agent_skills_dir() -> Path:
    return Path(pronis.env(AGENT_SKILLS_ENV) or Path.home() / ".agents" / "skills").expanduser()


def default_claude_dir() -> Path:
    return Path(pronis.env(CLAUDE_CONFIG_DIR_ENV) or Path.home() / ".claude").expanduser()


@dataclass(frozen=True)
class SkillDoc:
    """One discovered `SKILL.md`: its declared name/description plus a source label."""

    name: str
    description: str
    body: str
    source: str
    path: Path
    #: The plugin the skill ships in, or the package of the kit a personal
    #: skill links into; `personal` when it belongs to neither.
    package: str = "personal"


def _package_of(skill_md: Path) -> str:
    """`dev` for a skill that resolves to `…/plugins/dev/skills/<name>/`
    — a personal skill linked into the kit in the hai-memoryfield checkout."""
    parts = skill_md.resolve().parts
    if len(parts) >= 5 and parts[-3] == "skills" and parts[-5] == "plugins":
        return parts[-4]
    return "personal"


@dataclass(frozen=True)
class SeedResult:
    written: list[Page]
    removed_stale: list[str]
    skipped: list[Path]


def _unquote(raw: str) -> str:
    raw = raw.strip()
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in "\"'":
        try:
            return json.loads(raw) if raw[0] == '"' else raw[1:-1]
        except json.JSONDecodeError:
            return raw[1:-1]
    return raw


def _parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Minimal YAML-subset reader for the flat `key: value` frontmatter a SKILL.md
    carries, including the `key: |`/`key: >` folded-block form some plugin skills use.

    Not a YAML library: SKILL.md frontmatter is a handful of scalar keys, and this
    reads back exactly the shapes seen in `~/.claude/skills` and the plugin cache
    (see caveman/ghost/ponytail/dora for the block form).
    """
    if not text.startswith("---"):
        return {}, text
    lines = text.splitlines()
    end = next((i for i in range(1, len(lines)) if lines[i].strip() == "---"), None)
    if end is None:
        return {}, text
    body = "\n".join(lines[end + 1 :]).lstrip("\n")

    data: dict[str, str] = {}
    key: str | None = None
    block: list[str] | None = None
    for line in lines[1:end]:
        indented = line.startswith(" ") or line.startswith("\t")
        if block is not None and (indented or not line.strip()):
            block.append(line.strip())
            continue
        if key is not None and block is not None:
            data[key] = " ".join(part for part in block if part)
            key, block = None, None

        stripped_key, colon, rest = line.partition(":")
        if not colon or indented:
            continue
        rest = rest.strip()
        if rest in ("|", ">", "|-", ">-"):
            key, block = stripped_key.strip(), []
        else:
            data[stripped_key.strip()] = _unquote(rest)
    if key is not None and block is not None:
        data[key] = " ".join(part for part in block if part)
    return data, body


def _excerpt(body: str, skill_name: str) -> str:
    """The first substantive section of the skill's own body, bounded in length.

    Many skills go straight from an `# H1` title into a `## ` subsection with
    no intro paragraph, so a plain "everything before the first `## `" cut
    would leave only the title. Fall back to the first subsection's own text
    when the intro is empty, rather than shipping a near-blank page.
    """
    lines = body.strip().splitlines()
    title_forms = {skill_name.lower(), skill_name.replace("-", " ").replace("_", " ").lower()}
    if lines and lines[0].strip().lstrip("#").strip().lower() in title_forms | {""}:
        lines = lines[1:]
    text = "\n".join(lines).strip()
    sections = text.split("\n## ")
    intro = sections[0].strip()
    if not intro and len(sections) > 1:
        intro = f"## {sections[1]}".strip()
    excerpt = intro or text
    return excerpt[:BODY_EXCERPT_LIMIT].strip()


def _plugin_skill_dirs(claude_dir: Path) -> list[tuple[Path, str]]:
    """`(skills_dir, plugin_key)` for every plugin the owner has installed,
    read from `plugins/installed_plugins.json` rather than the whole plugin
    cache — a cache directory keeps every version ever downloaded, and only
    the pinned `installPath` per plugin is one the owner actually runs.
    """
    manifest = claude_dir / "plugins" / "installed_plugins.json"
    if not manifest.exists():
        return []
    data = json.loads(manifest.read_text())
    out: list[tuple[Path, str]] = []
    seen: set[Path] = set()
    for plugin_key, installs in data.get("plugins", {}).items():
        for install in installs:
            install_path = install.get("installPath")
            if not install_path:
                continue
            skills_dir = Path(install_path) / "skills"
            if skills_dir not in seen and skills_dir.is_dir():
                seen.add(skills_dir)
                out.append((skills_dir, plugin_key))
    return out


def discover_skills(claude_dir: Path | None = None) -> tuple[list[SkillDoc], list[Path]]:
    """Every skill under `claude_dir/skills`, each installed plugin's own
    `skills/` dir, then the agents' skill library. A library skill whose name an
    earlier source already carries is left out (the first source wins, as in the
    coding lane's catalogue). Returns `(docs, skipped)` — `skipped` is a SKILL.md that
    parsed with no `name` or `description`, never silently invented.
    """
    claude_dir = claude_dir or default_claude_dir()
    candidates: list[tuple[Path, str, str]] = []
    personal_dir = claude_dir / "skills"
    if personal_dir.is_dir():
        for skill_md in sorted(personal_dir.glob("*/SKILL.md")):
            candidates.append((skill_md, f"skill:{skill_md.parent.name}", _package_of(skill_md)))
    for skills_dir, plugin_key in _plugin_skill_dirs(claude_dir):
        for skill_md in sorted(skills_dir.glob("*/SKILL.md")):
            candidates.append((skill_md, f"skill:{plugin_key}:{skill_md.parent.name}",
                               plugin_key.partition("@")[0]))

    agent_dir = default_agent_skills_dir()
    first_agent = len(candidates)
    if agent_dir.is_dir():
        for skill_md in sorted(agent_dir.glob("*/SKILL.md")):
            candidates.append((skill_md, f"skill:agents:{skill_md.parent.name}", "agents"))

    docs: list[SkillDoc] = []
    skipped: list[Path] = []
    for index, (skill_md, source, package) in enumerate(candidates):
        frontmatter, body = _parse_frontmatter(skill_md.read_text())
        name = frontmatter.get("name", "").strip()
        description = frontmatter.get("description", "").strip()
        if not name or not description:
            skipped.append(skill_md)
            continue
        if index >= first_agent and any(doc.name == name for doc in docs):
            continue
        docs.append(
            SkillDoc(name=name, description=description, body=body, source=source,
                     path=skill_md, package=package)
        )
    return docs, skipped


def _stale_generated_page_ids(field: MemoryField) -> list[str]:
    stale = []
    for page_id in field.page_ids():
        page = field.read(page_id)
        if page is not None and page.frontmatter.get("generated_by") == GENERATED_BY:
            stale.append(page_id)
    return stale


def seed(field: MemoryField, claude_dir: Path | None = None) -> SeedResult:
    """Rewrite every generated skill page from the current skill set.

    Deletes stale generated pages first so a skill that was removed or
    renamed leaves no orphan behind, then writes one page per discovered
    skill. Hand-authored pages (no `generated_by` marker) are never read for
    deletion and never overwritten.
    """
    removed_stale = _stale_generated_page_ids(field)
    claude_dir = claude_dir or default_claude_dir()
    for page_id in removed_stale:
        field.delete(page_id)

    docs, skipped = discover_skills(claude_dir)
    written = []
    for doc in docs:
        body = f"{doc.description}\n\n{_excerpt(doc.body, doc.name)}".strip()
        page = field.write(
            body,
            provenance=Provenance.OWNER_DECISION,
            source=doc.source,
            metadata={
                "title": f"skill: {doc.name}",
                "description": doc.description,
                "skill_name": doc.name,
                "category": f"skills/{doc.package}",
                "generated_by": GENERATED_BY,
            },
        )
        written.append(page)
    return SeedResult(written=written, removed_stale=removed_stale, skipped=skipped)


__all__ = ["GENERATED_BY", "SeedResult", "SkillDoc", "discover_skills", "seed"]
