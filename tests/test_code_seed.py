"""Code-capability seeding for the memoryfield tier.

Synthetic fixture directories only — never the owner's real `~/Documents/GitHub`,
`~/.local/bin`, or `~/.claude/scripts` (machine-specific, would make the suite
flaky elsewhere and would drag a network-shaped external-repo scan into a test).
Embeddings come from tests/support/fake_embedder.py, never a real Ollama.
"""

from __future__ import annotations

import os
import stat
import textwrap

import pytest

from context.memory import code_seed, memoryfield
from tests.support.fake_embedder import embed


def _make_repo(root, name: str, *, readme: str | None = None, conductor_check: bool = False):
    repo = root / name
    (repo / ".git").mkdir(parents=True)
    if readme is not None:
        (repo / "README.md").write_text(readme)
    if conductor_check:
        (repo / ".conductor-check").write_text("#!/bin/sh\nexit 0\n")
    return repo


def _make_executable(root, name: str) -> None:
    path = root / name
    path.write_text("#!/bin/sh\necho hi\n")
    path.chmod(path.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)


@pytest.fixture
def github_dir(tmp_path):
    root = tmp_path / "GitHub"
    root.mkdir()
    _make_repo(
        root,
        "context",
        readme=textwrap.dedent(
            """\
            # context

            An OpenAI-compatible recording proxy in front of the model server.

            ## More
            """
        ),
        conductor_check=True,
    )
    _make_repo(root, "llmfit", readme="# llmfit\n\nSome upstream project.\n")
    _make_repo(root, "no-readme")
    (root / "not-a-repo").mkdir()  # no .git — must be skipped
    (root / "stray-report.md").write_text("not a repo\n")  # a file, not a dir
    (root / ".hidden").mkdir()
    (root / ".hidden" / ".git").mkdir()
    return root


@pytest.fixture
def tool_dir(tmp_path):
    root = tmp_path / "bin"
    root.mkdir()
    _make_executable(root, "uv")
    _make_executable(root, "some-random-tool")
    (root / "data.zip").write_text("not executable")
    return (root,)


@pytest.fixture
def claude_scripts_dir(tmp_path):
    root = tmp_path / "scripts"
    root.mkdir()
    (root / "lyria-music.sh").write_text("#!/bin/sh\necho music\n")
    (root / "notes.txt").write_text("not a script\n")
    return root


@pytest.fixture
def shelf_dir(tmp_path):
    root = tmp_path / "shelf"
    root.mkdir()
    (root / "README.md").write_text(
        "# Script shelf\n\nAn index, not an entry.\n\n"
        "| Page | Crystallized |\n"
        "|---|---|\n"
        "| [conductor.md](conductor.md) | a queue of unattended agent tasks, gated per repo |\n"
    )
    (root / "conductor.md").write_text(
        textwrap.dedent(
            """\
            # conductor

            `~/Documents/GitHub/conductor/conductor.py` — one file, stdlib only.

            ## What it crystallized

            Running a queue of unattended agent tasks: run each once, record what happened.

            ## Its self-check

            `.conductor-check` — reverts the commit on failure.
            """
        )
    )
    return root


@pytest.fixture
def field(tmp_path):
    mf = memoryfield.MemoryField(tmp_path / "memoryfield", embed)
    yield mf
    mf.close()


def test_discovers_only_real_git_repos(github_dir):
    capabilities = code_seed.discover_local_repos(github_dir)

    names = {c.name for c in capabilities}
    assert names == {"context", "llmfit", "no-readme"}


def test_a_repo_directly_inside_a_repo_is_its_own_capability(tmp_path):
    root = tmp_path / "GitHub"
    composition = _make_repo(root, "pronis")
    _make_repo(composition, "voice", readme="# voice\n\nThe box's own voice.\n")
    (composition / "machine").mkdir()
    _make_repo(composition / "machine", "too-deep")

    by_name = {c.name: c for c in code_seed.discover_local_repos(root)}

    assert set(by_name) == {"pronis", "voice"}
    assert by_name["voice"].pointer == str(composition / "voice")
    assert by_name["voice"].usefulness == "The box's own voice."


def test_a_folder_it_may_not_read_is_skipped_not_fatal(tmp_path):
    root = tmp_path / "GitHub"
    composition = _make_repo(root, "artex")
    locked = composition / "keys"
    locked.mkdir()
    locked.chmod(0)
    try:
        names = {c.name for c in code_seed.discover_local_repos(root)}
    finally:
        locked.chmod(0o700)

    assert names == {"artex"}


def test_curated_clone_is_marked_cloned_not_authored(github_dir):
    capabilities = code_seed.discover_local_repos(github_dir)

    by_name = {c.name: c for c in capabilities}
    assert by_name["llmfit"].origin == "cloned"
    assert by_name["context"].origin == "authored-by-owner"


def test_readme_paragraph_used_when_present_else_generic_fallback(github_dir):
    capabilities = code_seed.discover_local_repos(github_dir)

    by_name = {c.name: c for c in capabilities}
    assert "OpenAI-compatible recording proxy" in by_name["context"].usefulness
    assert "no README present" in by_name["no-readme"].usefulness


def test_conductor_check_presence_becomes_the_self_check(github_dir):
    capabilities = code_seed.discover_local_repos(github_dir)

    by_name = {c.name: c for c in capabilities}
    assert by_name["context"].self_check == ".conductor-check present"
    assert by_name["llmfit"].self_check == ""


def test_discovers_only_executables(tool_dir):
    capabilities = code_seed.discover_local_tools(tool_dir)

    names = {c.name for c in capabilities}
    assert names == {"uv", "some-random-tool"}
    by_name = {c.name: c for c in capabilities}
    assert "Astral" in by_name["uv"].usefulness
    assert "some-random-tool --help" in by_name["some-random-tool"].usefulness


def test_owner_authored_tool_vs_external(tmp_path):
    root = tmp_path / "bin"
    root.mkdir()
    _make_executable(root, "anneal-memory")
    _make_executable(root, "codegraph")

    capabilities = code_seed.discover_local_tools((root,))

    by_name = {c.name: c for c in capabilities}
    assert by_name["anneal-memory"].origin == "authored-by-owner"
    assert by_name["codegraph"].origin == "external"
    assert by_name["codegraph"].priority == "high"  # used locally, regardless of origin


def test_discovers_only_scripts(claude_scripts_dir):
    capabilities = code_seed.discover_claude_scripts(claude_scripts_dir)

    assert [c.name for c in capabilities] == ["lyria-music.sh"]
    assert "Lyria" in capabilities[0].usefulness


def test_shelf_readme_is_the_index_not_an_entry(shelf_dir):
    capabilities = code_seed.discover_shelf_pages(shelf_dir)

    assert [c.name for c in capabilities] == ["conductor"]
    capability = capabilities[0]
    assert capability.pointer.endswith("conductor/conductor.py")
    # the README's own table line is folded into the page's usefulness
    assert "a queue of unattended agent tasks, gated per repo" in capability.usefulness
    assert "reverts the commit" in capability.self_check


def test_add_external_candidate_is_always_low_priority_model_inferred_unverified():
    capability = code_seed.add_external_candidate(
        "some-oss-project", "https://github.com/example/some-oss-project", "Does a thing."
    )

    assert capability.kind == "external-repo"
    assert capability.origin == "external"
    assert capability.provenance == memoryfield.Provenance.MODEL_INFERRED
    assert capability.priority == "low"
    assert capability.verified is False


def test_seed_writes_one_page_per_capability_and_is_queryable(
    field, github_dir, tool_dir, claude_scripts_dir, shelf_dir
):
    result = code_seed.seed(
        field,
        github_dir=github_dir,
        tool_dirs=tool_dir,
        claude_scripts_dir=claude_scripts_dir,
        shelf_dir=shelf_dir,
    )

    assert len(result.written) == 3 + 2 + 1 + 1  # repos + tools + script + shelf entry
    assert result.removed_stale == []

    hits = code_seed.query(field, "run a queue of unattended agent tasks", top_k=3)
    assert hits[0]["name"] == "conductor"
    assert hits[0]["kind"] == "local-script"
    assert hits[0]["pointer"].endswith("conductor/conductor.py")


def test_seed_never_touches_a_hand_authored_page(field, github_dir):
    hand_written = field.write(
        "The owner decided this note stands on its own.",
        provenance=memoryfield.Provenance.OWNER_DECISION,
        metadata={"title": "hand-authored note"},
    )

    no_shelf = github_dir.parent / "no-shelf"
    code_seed.seed(
        field, github_dir=github_dir, tool_dirs=(), claude_scripts_dir=github_dir.parent,
        shelf_dir=no_shelf,
    )
    code_seed.seed(
        field, github_dir=github_dir, tool_dirs=(), claude_scripts_dir=github_dir.parent,
        shelf_dir=no_shelf,
    )

    assert field.read(hand_written.page_id) is not None
    assert "generated_by" not in field.read(hand_written.page_id).frontmatter


def test_rerunning_seed_refreshes_verified_without_duplicating(field, tmp_path):
    root = tmp_path / "GitHub"
    root.mkdir()
    repo = _make_repo(root, "goes-away")

    no_shelf = tmp_path / "no-shelf"
    code_seed.seed(
        field, github_dir=root, tool_dirs=(), claude_scripts_dir=tmp_path / "none",
        shelf_dir=no_shelf,
    )
    assert os.path.exists(repo)
    import shutil

    shutil.rmtree(repo)

    result = code_seed.seed(
        field, github_dir=root, tool_dirs=(), claude_scripts_dir=tmp_path / "none",
        shelf_dir=no_shelf,
    )

    assert len(result.removed_stale) == 1
    assert field.page_ids() == []


def test_a_synthetic_external_candidate_ranks_below_a_used_local_capability(field, github_dir):
    code_seed.seed(
        field, github_dir=github_dir, tool_dirs=(), claude_scripts_dir=github_dir.parent,
        shelf_dir=github_dir.parent / "no-shelf",
    )
    used_page = _write(
        field,
        code_seed.CodeCapability(
            name="context",
            kind="local-repo",
            pointer=str(github_dir / "context"),
            usefulness="An OpenAI-compatible recording proxy in front of the model server, "
            "used daily as the context sidecar.",
            origin="authored-by-owner",
            provenance=memoryfield.Provenance.OWNER_DECISION,
            priority="high",
            verified=True,
        ),
    )
    candidate = code_seed.add_external_candidate(
        "unrelated-recording-proxy-clone",
        "https://github.com/example/unrelated-recording-proxy-clone",
        "An OpenAI-compatible recording proxy, unvetted external candidate, never run here.",
    )
    _write(field, candidate)

    hits = code_seed.query(field, "OpenAI-compatible recording proxy in front of a model server")

    ranked_names = [hit["name"] for hit in hits]
    used_rank = ranked_names.index("context")
    candidate_rank = ranked_names.index("unrelated-recording-proxy-clone")
    assert used_rank < candidate_rank
    assert hits[used_rank]["priority"] == "high"
    assert hits[candidate_rank]["priority"] == "low"
    assert used_page.frontmatter["priority"] == "high"


@pytest.fixture
def pronis_root(tmp_path):
    root = tmp_path / "GitHub" / "pronis"
    (root / "machine" / "scripts").mkdir(parents=True)
    (root / "machine" / "evals").mkdir(parents=True)
    (root / "background").mkdir()
    (root / "surface" / "scripts").mkdir(parents=True)
    (root / "machine" / "scripts" / "activity.py").write_text(
        '#!/usr/bin/env python3\n"""Look up one line of the Activity panel.\n\n'
        'Run it with the line\'s text; '
        'it exists because the owner asks about a notification.\n"""\n'
        'import sys\nraise SystemExit("never run")\n'
    )
    (root / "machine" / "scripts" / "doctor.sh").write_text(
        "#!/bin/sh\n# shellcheck disable=SC2034\n# Check the box and print red lines.\n#\n"
        "# Run: doctor [--fast]\nset -e\necho never run\n"
    )
    (root / "machine" / "scripts" / "bare.py").write_text("import os\n")
    (root / "machine" / "scripts" / "broken.py").write_text('"""Never parsed."""\ndef (:\n')
    (root / "machine" / "scripts" / "latin.py").write_bytes(b'"""caf\xe9"""\n')
    (root / "machine" / "scripts" / "test_activity.py").write_text('"""A test."""\n')
    (root / "machine" / "scripts" / "conftest.py").write_text('"""A fixture file."""\n')
    (root / "machine" / "scripts" / "notes.txt").write_text("not a script\n")
    (root / "machine" / "evals" / "score.py").write_text('"""Score the eval runs."""\n')
    (root / "background" / "coder.py").write_text('"""The coding lane."""\n')
    (root / "surface" / "scripts" / "build.sh").write_text(
        "#!/bin/sh\n# Build the cockpit bundle.\n"
    )
    (root / "surface" / "src").mkdir()
    (root / "surface" / "src" / "deep.py").write_text('"""Not in a scanned folder."""\n')
    return root


def test_the_repo_scripts_are_described_by_their_own_docstring_or_comment(pronis_root):
    by_name = {c.name: c for c in code_seed.discover_repo_scripts(pronis_root)}

    assert set(by_name) >= {
        "machine/scripts/activity.py", "machine/scripts/doctor.sh", "machine/evals/score.py",
        "background/coder.py", "surface/scripts/build.sh",
    }
    assert not any(part in n for n in by_name for part in ("test_", "conftest", ".txt", "deep"))
    activity = by_name["machine/scripts/activity.py"]
    assert activity.usefulness.startswith("Look up one line of the Activity panel.")
    assert "notification" in activity.usefulness
    doctor = by_name["machine/scripts/doctor.sh"].usefulness
    assert doctor.startswith("Check the box and print red lines.") and "doctor [--fast]" in doctor
    assert "shellcheck" not in doctor
    assert by_name["surface/scripts/build.sh"].usefulness == "Build the cockpit bundle."
    assert activity.pointer == str(pronis_root / "machine/scripts/activity.py")


def test_a_script_nobody_can_describe_is_listed_as_undocumented_and_the_scan_goes_on(pronis_root):
    by_name = {c.name: c for c in code_seed.discover_repo_scripts(pronis_root)}

    for name in (
        "machine/scripts/bare.py", "machine/scripts/broken.py", "machine/scripts/latin.py"
    ):
        assert "no description" in by_name[name].usefulness, name
    assert by_name["machine/scripts/broken.py"].usefulness != '"""Never parsed."""'
    assert "background/coder.py" in by_name, "one bad script does not stop the next"


def test_a_missing_checkout_has_no_scripts(tmp_path):
    assert code_seed.discover_repo_scripts(tmp_path / "absent") == []


def test_a_very_long_docstring_is_cut_to_stay_under_the_page_cap(pronis_root):
    (pronis_root / "background" / "long.py").write_text('"""' + "word " * 5000 + '"""\n')
    by_name = {c.name: c for c in code_seed.discover_repo_scripts(pronis_root)}

    assert len(by_name["background/long.py"].usefulness) <= code_seed.SCRIPT_DOC_LIMIT + 5


def test_the_claude_scripts_table_keeps_winning_over_the_docstring(tmp_path):
    root = tmp_path / "scripts"
    root.mkdir()
    (root / "lyria-music.sh").write_text("#!/bin/sh\n# A comment that must lose.\n")
    (root / "own.py").write_text('"""What its own docstring says."""\n')
    (root / "none.sh").write_text("#!/bin/sh\necho hi\n")
    by_name = {c.name: c for c in code_seed.discover_claude_scripts(root)}

    assert "Lyria" in by_name["lyria-music.sh"].usefulness
    assert "must lose" not in by_name["lyria-music.sh"].usefulness
    assert by_name["own.py"].usefulness.startswith("What its own docstring says.")
    assert "no description" in by_name["none.sh"].usefulness


def test_seed_writes_a_page_per_repo_script_and_never_runs_one(
    field, github_dir, pronis_root, tmp_path
):
    marker = tmp_path / "ran"
    (pronis_root / "machine" / "scripts" / "boom.py").write_text(
        f'"""Would write a marker."""\nopen({str(marker)!r}, "w").write("x")\n'
    )
    # github_dir and pronis_root are siblings: seed finds the checkout by its name.
    result = code_seed.seed(field, github_dir=pronis_root.parent, tool_dirs=(),
                            claude_scripts_dir=tmp_path / "none", shelf_dir=tmp_path / "none")

    assert not marker.exists()
    hits = code_seed.query(field, "look up one line of the Activity panel", top_k=20)
    kinds = {h["name"]: h["kind"] for h in hits}
    assert kinds["machine/scripts/activity.py"] == "local-script"
    assert all(p.frontmatter["generated_by"] == "code_library_seed" for p in result.written)
    again = code_seed.seed(field, github_dir=pronis_root.parent, tool_dirs=(),
                           claude_scripts_dir=tmp_path / "none", shelf_dir=tmp_path / "none")
    assert again.removed_stale == []
    assert len(field.page_ids()) == len(result.written), "a second seed never doubles"


def test_a_sidecar_linked_under_a_second_name_gets_one_page_per_script(tmp_path):
    scripts = tmp_path / "Engine" / "scripts"
    scripts.mkdir(parents=True)
    (scripts / "tool.py").write_text('"""What it does."""\n')
    (tmp_path / "alias").symlink_to(tmp_path / "Engine")

    assert [c.name for c in code_seed.discover_repo_scripts(tmp_path)] == ["Engine/scripts/tool.py"]


def test_a_script_is_named_by_its_real_folder_when_an_old_name_links_to_it(tmp_path):
    """A rename leaves the old name as a link (`old-surface` -> `surface`) that sorts first and
    goes away later: the page takes the real folder's name."""
    scripts = tmp_path / "surface" / "scripts"
    scripts.mkdir(parents=True)
    (scripts / "tool.py").write_text('"""What it does."""\n')
    (tmp_path / "old-surface").symlink_to(tmp_path / "surface")

    names = [c.name for c in code_seed.discover_repo_scripts(tmp_path)]
    assert names == ["surface/scripts/tool.py"]


def _write(field, capability):
    entry = code_seed._entry(capability)
    metadata = {**entry["metadata"], "generated_by": code_seed.GENERATED_BY}
    return field.write(**{**entry, "metadata": metadata})


def _seed(field, composition, tmp_path):
    none = tmp_path / "none"
    return code_seed.seed(field, github_dir=none, tool_dirs=(), claude_scripts_dir=none,
                          shelf_dir=none, composition=composition)


def _as_host(monkeypatch, name):
    monkeypatch.setattr(memoryfield.os, "uname", lambda: type("U", (), {"nodename": name})())


def test_one_box_never_deletes_the_other_boxs_pages(field, pronis_root, tmp_path, monkeypatch):
    """One owner's boxes share the pages folder over Syncthing: a seed on the second box
    deleted every page the first had generated, and the first's marker still said seeded."""
    scripts = pronis_root / "machine" / "scripts"
    _as_host(monkeypatch, "box-a")
    (scripts / "only_a.py").write_text('"""Only box A has this."""\n')
    (scripts / "both.py").write_text('"""On both boxes."""\n')
    first = _seed(field, pronis_root, tmp_path)
    both = next(p for p in first.written if p.frontmatter["capability_name"].endswith("both.py"))
    before = both.path.read_bytes()

    _as_host(monkeypatch, "box-b")
    (scripts / "only_a.py").unlink()
    assert _seed(field, pronis_root, tmp_path).removed_stale == []
    assert both.path.read_bytes() == before, "the same page is not written twice: no sync conflict"

    _as_host(monkeypatch, "box-a")
    [gone] = _seed(field, pronis_root, tmp_path).removed_stale
    assert "only-a" in gone


def test_a_box_with_its_checkout_elsewhere_leaves_the_other_boxs_page_alone(field, monkeypatch):
    """Two boxes with the composition at different paths: the same words with another source
    and pointer is the same page, or each seed rewrote the other's and Syncthing carried it back."""
    def entry(root):
        return {"content": "Same words.", "source": f"{root}/tool.py",
                "metadata": {"title": "code: tool.py", "pointer": f"{root}/tool.py"}}

    _as_host(monkeypatch, "box-a")
    [page], _ = field.replace_generated("m", [entry("/home/a/pronis")])
    before = page.path.read_bytes()

    _as_host(monkeypatch, "box-b")
    field.replace_generated("m", [entry("/srv/b/pronis")])
    assert page.path.read_bytes() == before

    _as_host(monkeypatch, "box-a")
    [moved], _ = field.replace_generated("m", [entry("/home/a/moved")])
    assert moved.frontmatter["pointer"] == "/home/a/moved/tool.py", "its own page moves"


def test_an_embedder_that_dies_during_a_seed_leaves_the_old_pages(field, pronis_root, tmp_path):
    script = pronis_root / "machine" / "scripts" / "tool.py"
    script.write_text('"""The old words."""\n')
    _seed(field, pronis_root, tmp_path)
    before = set(field.page_ids())
    script.write_text('"""The new words."""\n')

    def dead(_texts):
        raise RuntimeError("embedder gone")

    field.index._embed = dead
    with pytest.raises(RuntimeError):
        _seed(field, pronis_root, tmp_path)

    assert before <= set(field.page_ids())


def test_a_generated_page_that_changes_category_is_moved_not_copied(field):
    entry = {"content": "Same words.", "metadata": {"title": "code: x", "category": "code/a"}}
    [old], _ = field.replace_generated("m", [entry])
    entry["metadata"] = {**entry["metadata"], "category": "code/b"}
    [new], removed = field.replace_generated("m", [entry])

    assert new.path.exists() and not old.path.exists()
    assert removed == [] and field.page_ids() == [new.page_id]


def test_two_entries_that_are_one_page_do_not_rewrite_it_on_every_seed(field):
    """One skill installed in two folders: same words, two sources, one page id."""
    entries = [{"content": "Same words.", "source": source, "metadata": {"title": "skill: x"}}
               for source in ("/a", "/b")]
    [page], _ = field.replace_generated("m", entries)
    before = page.path.stat().st_mtime_ns

    field.replace_generated("m", entries)

    assert page.path.stat().st_mtime_ns == before
