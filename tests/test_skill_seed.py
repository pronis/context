"""Skill-library seeding for the memoryfield tier.

Synthetic fixture skill dirs only — never the owner's real `~/.claude/skills`
(machine-specific, would make the suite flaky elsewhere) and never anything
under a vault or `Data Mining/`. Embeddings come from
tests/support/fake_embedder.py, never a real Ollama.
"""

from __future__ import annotations

import json
import textwrap

import pytest

from context.memory import memoryfield, skill_seed
from tests.support.fake_embedder import embed


def _write_skill(
    root, name: str, description: str, body: str, *, plugin: str | None = None
) -> None:
    skills_dir = root / "plugin" / plugin / "skills" if plugin else root / "skills"
    skill_dir = skills_dir / name
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        f'---\nname: {name}\ndescription: "{description}"\n---\n\n{body.strip()}\n'
    )


@pytest.fixture(autouse=True)
def agent_skills(tmp_path, monkeypatch):
    """The agents' skill library, empty and in tmp: never the real `~/.agents/skills`."""
    library = tmp_path / "agent_skills"
    monkeypatch.setenv("PRONIS_AGENT_SKILLS", str(library))
    return library


def _write_agent_skill(
    library, name: str, description: str, *, dir_name: str | None = None
) -> None:
    skill_dir = library / (dir_name or name)
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        f'---\nname: {name}\ndescription: "{description}"\n---\n\nSteps.\n'
    )


@pytest.fixture
def claude_dir(tmp_path):
    root = tmp_path / "claude_home"
    _write_skill(
        root,
        "systematic-debugging",
        "Use when encountering any bug before proposing fixes",
        "# Systematic Debugging\n\nFind root cause before attempting fixes.\n\n"
        "## Phase 1\nMore detail.",
    )
    _write_skill(
        root,
        "verification-before-completion",
        "Verify a claim before stating it; evidence before assertions always",
        "# Verification\n\nRun the command, read the output, then claim.",
        plugin="superpowers",
    )
    (root / "plugins").mkdir()
    (root / "plugins" / "installed_plugins.json").write_text(
        json.dumps(
            {
                "plugins": {
                    "superpowers@superpowers-marketplace": [
                        {"installPath": str(root / "plugin" / "superpowers")}
                    ]
                }
            }
        )
    )
    return root


@pytest.fixture
def field(tmp_path):
    mf = memoryfield.MemoryField(tmp_path / "memoryfield", embed)
    yield mf
    mf.close()


def test_discovers_personal_and_plugin_skills(claude_dir):
    docs, skipped = skill_seed.discover_skills(claude_dir)

    names = {doc.name for doc in docs}
    assert names == {"systematic-debugging", "verification-before-completion"}
    assert skipped == []
    plugin_doc = next(doc for doc in docs if doc.name == "verification-before-completion")
    assert plugin_doc.source == (
        "skill:superpowers@superpowers-marketplace:verification-before-completion"
    )


def test_the_default_claude_dir_follows_the_setting(claude_dir, monkeypatch):
    monkeypatch.setenv("PRONIS_CLAUDE_CONFIG_DIR", str(claude_dir))
    docs, _ = skill_seed.discover_skills()
    assert {doc.name for doc in docs} == {"systematic-debugging", "verification-before-completion"}


def test_a_skill_md_without_frontmatter_fields_is_skipped_not_invented(tmp_path):
    root = tmp_path / "claude_home"
    skill_dir = root / "skills" / "broken"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text("no frontmatter here, just a paragraph.\n")

    docs, skipped = skill_seed.discover_skills(root)

    assert docs == []
    assert skipped == [skill_dir / "SKILL.md"]


def test_seed_writes_one_retrievable_page_per_skill(field, claude_dir):
    result = skill_seed.seed(field, claude_dir)

    assert len(result.written) == 2
    assert result.removed_stale == []
    [top, *_] = field.search("find root cause before proposing a fix", top_k=2)
    page, score = top
    assert page.frontmatter["skill_name"] == "systematic-debugging"
    assert page.frontmatter["generated_by"] == skill_seed.GENERATED_BY
    assert page.frontmatter["provenance"] == "owner_decision"
    assert "Use when encountering any bug" in page.body
    assert score > 0


def test_page_body_never_exceeds_the_soft_cap(field, claude_dir):
    long_body = "# huge\n\n" + ("filler line that repeats.\n" * 2000)
    _write_skill(claude_dir, "oversized", "A skill with an enormous body", long_body)

    skill_seed.seed(field, claude_dir)

    pages = (field.read(pid) for pid in field.page_ids())
    page = next(p for p in pages if p.frontmatter["skill_name"] == "oversized")
    assert len(page.render().encode()) <= memoryfield.PAGE_SOFT_CAP


def test_rerunning_seed_overwrites_generated_pages_without_duplicating(field, claude_dir):
    first = skill_seed.seed(field, claude_dir)
    first_ids = {page.page_id for page in first.written}

    second = skill_seed.seed(field, claude_dir)

    assert {page.page_id for page in second.written} == first_ids
    assert second.removed_stale == [], "nothing changed, so nothing is written again"
    assert len(field.page_ids()) == 2
    names = {field.read(pid).frontmatter["skill_name"] for pid in field.page_ids()}
    assert names == {"systematic-debugging", "verification-before-completion"}


def test_rerunning_seed_drops_a_page_for_a_skill_that_no_longer_exists(field, claude_dir):
    skill_seed.seed(field, claude_dir)
    _write_skill(claude_dir, "new-skill", "Something new", "does a new thing")
    import shutil

    shutil.rmtree(claude_dir / "skills" / "systematic-debugging")

    skill_seed.seed(field, claude_dir)

    names = {field.read(pid).frontmatter["skill_name"] for pid in field.page_ids()}
    assert names == {"verification-before-completion", "new-skill"}


def test_seed_never_touches_a_hand_authored_page(field, claude_dir):
    hand_written = field.write(
        "The owner decided the standing rules for this project live here.",
        provenance=memoryfield.Provenance.OWNER_DECISION,
        metadata={"title": "hand-authored note"},
    )

    skill_seed.seed(field, claude_dir)
    skill_seed.seed(field, claude_dir)

    assert field.read(hand_written.page_id) is not None
    assert "generated_by" not in field.read(hand_written.page_id).frontmatter


def test_excerpt_falls_back_to_the_first_subsection_when_the_intro_is_empty(field, tmp_path):
    root = tmp_path / "claude_home"
    _write_skill(
        root,
        "no-intro",
        "A skill whose body has no text between the title and its first heading",
        "# No Intro\n\n## Overview\n\nThe iron law: no fixes without root cause investigation.",
    )

    skill_seed.seed(field, root)

    [page] = [field.read(pid) for pid in field.page_ids()]
    assert "iron law" in page.body.lower()


def test_frontmatter_block_scalar_description_is_read(tmp_path):
    root = tmp_path / "claude_home"
    skill_dir = root / "skills" / "block-style"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        textwrap.dedent(
            """\
            ---
            name: block-style
            description: |
              Line one of the description.
              Line two continues it.
            ---

            Body text.
            """
        )
    )

    [doc] = skill_seed.discover_skills(root)[0]

    assert doc.description == "Line one of the description. Line two continues it."


def test_each_skill_page_is_filed_under_its_package(field, claude_dir, tmp_path):
    """A personal skill linked into the kit (memoryfield `plugins/<package>/`)
    files under that package; a plugin's skill under the plugin; a link whose
    target is not on this box yields no page at all."""
    kit_skill = tmp_path / "memoryfield" / "plugins" / "dev" / "skills" / "writing-code"
    kit_skill.mkdir(parents=True)
    (kit_skill / "SKILL.md").write_text(
        '---\nname: writing-code\ndescription: "Use for any code work"\n---\n\nPhases.\n'
    )
    (claude_dir / "skills" / "writing-code").symlink_to(kit_skill)
    (claude_dir / "skills" / "gone").symlink_to(tmp_path / "not-on-this-box")

    result = skill_seed.seed(field, claude_dir)

    filed = {p.frontmatter["skill_name"]: p.frontmatter["category"] for p in result.written}
    assert filed == {
        "writing-code": "skills/dev",
        "systematic-debugging": "skills/personal",
        "verification-before-completion": "skills/superpowers",
    }
    page = next(p for p in result.written if p.frontmatter["skill_name"] == "writing-code")
    assert page.path.parent == tmp_path / "memoryfield" / "pages" / "skills" / "dev"


def test_an_agent_library_skill_gets_a_page_under_skills_agents(field, claude_dir, agent_skills):
    _write_agent_skill(agent_skills, "pdf-extract", "Use when text must come out of a PDF")

    result = skill_seed.seed(field, claude_dir)

    page = next(p for p in result.written if p.frontmatter["skill_name"] == "pdf-extract")
    assert page.frontmatter["category"] == "skills/agents"
    assert page.frontmatter["source"] == "skill:agents:pdf-extract"
    assert len(result.written) == 3


def test_an_agent_library_skill_an_earlier_source_has_is_not_seeded_twice(
    field, claude_dir, agent_skills
):
    _write_agent_skill(
        agent_skills, "systematic-debugging", "A copy in the library", dir_name="debug-copy"
    )

    docs, _ = skill_seed.discover_skills(claude_dir)
    result = skill_seed.seed(field, claude_dir)

    [kept] = [d for d in docs if d.name == "systematic-debugging"]
    assert kept.package == "personal"
    assert len(result.written) == 2


def test_a_missing_agent_library_changes_nothing(claude_dir, agent_skills):
    assert not agent_skills.exists()

    docs, skipped = skill_seed.discover_skills(claude_dir)

    assert {doc.name for doc in docs} == {"systematic-debugging", "verification-before-completion"}
    assert skipped == []


def test_a_page_filed_under_the_old_package_name_is_replaced_not_duplicated(
    field, claude_dir, tmp_path
):
    kit_skill = tmp_path / "memoryfield" / "plugins" / "dev" / "skills" / "writing-code"
    kit_skill.mkdir(parents=True)
    (kit_skill / "SKILL.md").write_text(
        '---\nname: writing-code\ndescription: "Use for any code work"\n---\n\nPhases.\n'
    )
    (claude_dir / "skills" / "writing-code").symlink_to(kit_skill)
    old = field.write("old", metadata={
        "title": "skill: writing-code", "skill_name": "writing-code",
        "category": "skills/dev", "generated_by": skill_seed.GENERATED_BY})

    result = skill_seed.seed(field, claude_dir)

    assert old.page_id in result.removed_stale
    filed = [field.read(i).frontmatter for i in field.page_ids()
             if field.read(i).frontmatter.get("skill_name") == "writing-code"]
    assert [f["category"] for f in filed] == ["skills/dev"]
