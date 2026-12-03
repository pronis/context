"""The shared pages directory (D.52): learned pages in a git checkout, generated ones local.

A real `git` binary and a real repository in tmp_path, because the seam under
test is the commit itself — a fake would record only its author's guess of it.
"""

from __future__ import annotations

import subprocess
import threading
from types import SimpleNamespace

import pytest

from context.memory import memoryfield
from tests.support.fake_embedder import embed


def _git(repo, *args):
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout


@pytest.fixture
def shared(tmp_path):
    repo = tmp_path / "hai-memoryfield"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.name", "tester")
    _git(repo, "config", "user.email", "tester")
    # The account a box pushes as, answered by a helper of this repository alone
    # (the empty entry drops the user's own helpers), never a stored credential.
    _git(repo, "remote", "add", "origin", "https://github.invalid/pronis/memoryfield.git")
    _git(repo, "config", "--add", "credential.helper", "")
    _git(repo, "config", "--add", "credential.helper",
         "!f() { echo username=tester-login; echo password=x; }; f")
    return repo


@pytest.fixture
def field(tmp_path, shared):
    mf = memoryfield.MemoryField(tmp_path / "local", embed, shared_root=shared)
    yield mf
    mf.close()


def test_a_learned_page_lands_in_the_shared_checkout_committed(field, shared):
    page = field.write("The omp gate allows a parked approval after 30 seconds.",
                       provenance="tool_observed", metadata={"title": "omp gate ceiling"})

    assert page.path.parent == shared / "pages"
    assert page.frontmatter["author"] == "tester-login"
    assert "host" not in page.frontmatter
    name, address = _git(shared, "log", "-1", "--format=%an%n%ae").split()
    assert name == "tester-login"
    assert address.partition("@") == ("tester-login", "@", "users.noreply.github.com")
    assert _git(shared, "status", "--porcelain") == ""
    assert f"pages/{page.page_id}.md" in _git(shared, "show", "--name-only", "HEAD")


def test_a_box_with_no_stored_credential_names_no_author(field, shared):
    _git(shared, "config", "--unset-all", "credential.helper")
    _git(shared, "config", "--add", "credential.helper", "")

    page = field.write("A fact any box can use.", provenance="tool_observed",
                       metadata={"title": "credential-less box"})

    assert "author" not in page.frontmatter and "host" not in page.frontmatter
    assert _git(shared, "log", "-1", "--format=%an") == "tester\n"


def test_a_generated_page_stays_local_and_touches_no_repository(field, shared, tmp_path):
    page = field.write("skill: sync-conflicts", provenance="tool_observed",
                       metadata={"title": "skill: sync-conflicts", "generated_by": "skill_seed"})

    assert page.path.parent == tmp_path / "local" / "pages"
    assert not (shared / "pages").exists() or not any((shared / "pages").iterdir())
    assert _git(shared, "log", "--oneline", "--all") == ""


def test_both_directories_are_read_searched_and_deleted_as_one_field(field, shared):
    learned = field.write("Syncthing meets over the LAN.", provenance="tool_observed")
    generated = field.write("repo: hai-os", provenance="tool_observed",
                            metadata={"generated_by": "code_seed"})

    assert set(field.page_ids()) == {learned.page_id, generated.page_id}
    assert field.read(learned.page_id).body.strip() == "Syncthing meets over the LAN."
    assert {p.page_id for p, _ in field.search("syncthing", top_k=5)} >= {learned.page_id}

    assert field.delete(learned.page_id) is True
    assert not learned.path.exists()
    assert _git(shared, "status", "--porcelain") == ""
    assert f"pages/{learned.page_id}.md" in _git(shared, "show", "--name-only", "HEAD")


def test_a_page_pulled_from_a_peer_is_indexed_at_the_next_open(tmp_path, shared):
    (shared / "pages").mkdir()
    (shared / "pages" / "peer-page-0000abcd.md").write_text(
        '---\ntitle: "peer"\nauthor: "collaborator"\n---\n\nA seam a peer measured.\n'
    )
    mf = memoryfield.MemoryField(tmp_path / "local", embed, shared_root=shared)
    try:
        assert "peer-page-0000abcd" in mf.index.page_ids()
    finally:
        mf.close()


def test_a_page_pulled_while_the_field_is_open_is_found_by_the_next_search(field, shared):
    """The gateway holds one field for its whole life; git_sync pulls under it."""
    (shared / "pages").mkdir()
    (shared / "pages" / "peer-page-0000abcd.md").write_text(
        '---\ntitle: "peer"\nauthor: "collaborator"\n---\n\nA seam a peer measured.\n'
    )

    assert "peer-page-0000abcd" in {p.page_id for p, _ in field.search("seam", top_k=5)}


def test_a_shared_root_not_yet_cloned_keeps_pages_local_and_leaves_it_alone(tmp_path):
    not_cloned = tmp_path / "hai-memoryfield"
    mf = memoryfield.MemoryField(tmp_path / "local", embed, shared_root=not_cloned)
    try:
        page = mf.write("A learned fact before the clone.", provenance="tool_observed")
        assert page.path.parent == tmp_path / "local" / "pages"
        assert not not_cloned.exists()
    finally:
        mf.close()


def test_a_commit_that_fails_keeps_the_page_on_disk(tmp_path, shared):
    (shared / ".git" / "index.lock").write_text("")  # another git process holds the index
    mf = memoryfield.MemoryField(tmp_path / "local", embed, shared_root=shared)
    try:
        page = mf.write("A learned fact survives a failed commit.", provenance="tool_observed")
        assert page.path.exists()
        assert page.page_id in mf.index.page_ids()
        assert page.published is False
    finally:
        mf.close()


def test_without_a_shared_root_every_page_stays_local(tmp_path):
    mf = memoryfield.MemoryField(tmp_path / "local", embed)
    try:
        page = mf.write("Nothing shared here.", provenance="tool_observed")
        assert page.path.parent == tmp_path / "local" / "pages"
    finally:
        mf.close()


def test_two_writers_on_one_remote_converge_without_a_merge(tmp_path):
    """Several instances commit on `main` at once; each commit adds its own file,
    so the write-time `pull --rebase` always lands and neither history diverges."""
    remote = tmp_path / "remote.git"
    _git(tmp_path, "init", "-q", "--bare", "-b", "main", str(remote))
    seed = tmp_path / "seed"
    _git(tmp_path, "clone", "-q", str(remote), str(seed))
    _git(seed, "-c", "user.name=t", "-c", "user.email=t",
         "commit", "-q", "--allow-empty", "-m", "root")
    _git(seed, "push", "-q", "origin", "main")

    fields = []
    for name in ("a", "b"):
        checkout = tmp_path / name
        _git(tmp_path, "clone", "-q", str(remote), str(checkout))
        _git(checkout, "config", "user.name", name)
        _git(checkout, "config", "user.email", name)
        fields.append(memoryfield.MemoryField(tmp_path / f"local-{name}", embed,
                                              shared_root=checkout))
    try:
        a, b = fields
        first = a.write("Instance a measured this.", provenance="tool_observed")
        second = b.write("Instance b measured that.", provenance="tool_observed")

        listed = _git(remote, "ls-tree", "--name-only", "main", "pages/")
        assert f"pages/{first.page_id}.md" in listed
        assert f"pages/{second.page_id}.md" in listed
        assert _git(tmp_path / "b", "status", "--porcelain") == ""
    finally:
        for mf in fields:
            mf.close()


def test_concurrent_writers_on_one_checkout_all_reach_a_commit(tmp_path):
    """Two agents writing at once collided on git's index lock; the page stayed untracked
    and `write()` said nothing. One lock beside the checkout serialises write + commit."""
    remote = tmp_path / "remote.git"
    _git(tmp_path, "init", "-q", "--bare", "-b", "main", str(remote))
    seed = tmp_path / "seed"
    _git(tmp_path, "clone", "-q", str(remote), str(seed))
    _git(seed, "-c", "user.name=t", "-c", "user.email=t",
         "commit", "-q", "--allow-empty", "-m", "root")
    _git(seed, "push", "-q", "origin", "main")
    checkout = tmp_path / "checkout"
    _git(tmp_path, "clone", "-q", str(remote), str(checkout))
    _git(checkout, "config", "user.name", "w")
    _git(checkout, "config", "user.email", "w")

    fields = [memoryfield.MemoryField(tmp_path / f"local-{i}", embed, shared_root=checkout)
              for i in range(2)]
    start, pages, errors = threading.Barrier(6), [], []

    def writer(i):
        start.wait()
        try:
            pages.append(fields[i % 2].write(f"Fact number {i}.", provenance="tool_observed"))
        except Exception as exc:  # noqa: BLE001 - the assertion below names it
            errors.append(exc)

    try:
        threads = [threading.Thread(target=writer, args=(i,)) for i in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert errors == []
        assert [p.published for p in pages] == [True] * 6
        listed = _git(remote, "ls-tree", "--name-only", "main", "pages/")
        for page in pages:
            assert f"pages/{page.page_id}.md" in listed
        assert _git(checkout, "status", "--porcelain") == ""
        assert (tmp_path / ".checkout.lock").exists()  # beside the checkout, not in it
    finally:
        for mf in fields:
            mf.close()


def test_field_from_env_defaults_the_shared_root_to_the_checkout(monkeypatch, tmp_path):
    monkeypatch.setenv("PRONIS_MEMORYFIELD_ROOT", str(tmp_path / "local"))
    monkeypatch.delenv("PRONIS_MEMORYFIELD_SHARED_ROOT")
    monkeypatch.delenv("HAI_MEMORYFIELD_SHARED_ROOT", raising=False)
    monkeypatch.setattr(memoryfield, "DEFAULT_SHARED_ROOT", tmp_path / "default-checkout")
    mf = memoryfield.field_from_env(heal=False)
    try:
        assert mf.shared_root == tmp_path / "default-checkout"
    finally:
        mf.close()


def test_a_categorised_page_is_filed_in_its_folder_found_and_filtered(field, shared, tmp_path):
    learned = field.write("The omp gate allows a parked approval after 30 seconds.",
                          provenance="tool_observed",
                          metadata={"title": "omp gate", "category": "Seams/omp"})
    generated = field.write("skill: grilling", provenance="tool_observed",
                            metadata={"title": "skill: grilling", "category": "skills/hai-think",
                                      "generated_by": "skill_seed"})
    loose = field.write("An omp page with no category.", provenance="tool_observed")

    assert learned.path == shared / "pages" / "seams" / "omp" / f"{learned.page_id}.md"
    assert generated.path.parent == tmp_path / "local" / "pages" / "skills" / "hai-think"
    assert f"pages/seams/omp/{learned.page_id}.md" in _git(shared, "log", "--name-only")
    assert set(field.page_ids()) == {learned.page_id, generated.page_id, loose.page_id}
    assert field.read(learned.page_id).frontmatter["category"] == "seams/omp"

    assert {p.page_id for p, _ in field.search("omp", top_k=5, category="seams")} == {
        learned.page_id}
    assert {p.page_id for p, _ in field.search("omp", top_k=5, category="skills")} == {
        generated.page_id}
    assert field.search("omp", top_k=5, category="se") == []

    assert field.delete(learned.page_id) is True
    assert _git(shared, "status", "--porcelain") == ""


def test_a_category_cannot_leave_the_pages_directory(field, shared):
    page = field.write("Nothing escapes.", provenance="tool_observed",
                       metadata={"category": "../../etc/.hidden"})
    assert page.path.parent == shared / "pages" / "etc" / "hidden"


def test_a_checkout_that_may_not_push_keeps_its_pages_committed_here(tmp_path):
    """a friend's box reads the shared pages but its GitHub account may not write them:
    `hai.push false` keeps each page committed locally and tries no push."""
    remote = tmp_path / "remote.git"
    _git(tmp_path, "init", "-q", "--bare", "-b", "main", str(remote))
    checkout = tmp_path / "checkout"
    _git(tmp_path, "clone", "-q", str(remote), str(checkout))
    _git(checkout, "-c", "user.name=t", "-c", "user.email=t",
         "commit", "-q", "--allow-empty", "-m", "root")
    _git(checkout, "push", "-q", "origin", "main")
    _git(checkout, "config", "user.name", "t")
    _git(checkout, "config", "user.email", "t")
    _git(checkout, "config", "hai.push", "false")
    mf = memoryfield.MemoryField(tmp_path / "local", embed, shared_root=checkout)
    try:
        page = mf.write("Kept on this box.", provenance="tool_observed")
        assert f"pages/{page.page_id}.md" in _git(checkout, "ls-tree", "-r", "--name-only", "HEAD")
        assert f"pages/{page.page_id}.md" not in _git(remote, "ls-tree", "-r", "--name-only",
                                                        "main")
        assert _git(checkout, "status", "--porcelain") == ""
    finally:
        mf.close()


def test_a_page_never_carries_a_rule_waiting_for_a_pull_request(tmp_path):
    """A rule committed in the shared checkout goes to the server only through a pull
    request (pronis D.185): a page written beside it is committed here and not pushed,
    since a push would carry the rule along; git_sync later pushes the page alone."""
    remote = tmp_path / "remote.git"
    _git(tmp_path, "init", "-q", "--bare", "-b", "main", str(remote))
    checkout = tmp_path / "checkout"
    _git(tmp_path, "clone", "-q", str(remote), str(checkout))
    _git(checkout, "config", "user.name", "t")
    _git(checkout, "config", "user.email", "t")
    _git(checkout, "commit", "-q", "--allow-empty", "-m", "root")
    _git(checkout, "push", "-q", "origin", "main")
    (checkout / "claude").mkdir()
    (checkout / "claude" / "rule.md").write_text("an instruction\n")
    _git(checkout, "add", "claude/rule.md")
    _git(checkout, "commit", "-q", "-m", "a rule")
    mf = memoryfield.MemoryField(tmp_path / "local", embed, shared_root=checkout)
    try:
        page = mf.write("Waits beside the rule.", provenance="tool_observed")
        assert f"pages/{page.page_id}.md" in _git(checkout, "ls-tree", "-r", "--name-only", "HEAD")
        assert _git(remote, "ls-tree", "-r", "--name-only", "main") == ""
    finally:
        mf.close()


def _committed(shared):
    has_head = (shared / ".git" / "refs" / "heads" / "main").exists()
    return _git(shared, "log", "--oneline", "--all") if has_head else ""


def test_a_shared_page_naming_this_box_is_refused_and_nothing_is_written(
    field, shared, monkeypatch
):
    # A distro's default hostname (`omarchy`) is never checked, so the box gets a name of its own.
    host = "box-7f3a"
    monkeypatch.setattr(memoryfield.os, "uname", lambda: SimpleNamespace(nodename=host))
    with pytest.raises(memoryfield.PersonalPageRefused, match="hostname"):
        field.write(f"Measured on {host}: 40 tokens/s.", provenance="tool_observed",
                    metadata={"title": "decode speed"})
    with pytest.raises(memoryfield.PersonalPageRefused, match="home path"):
        field.write("The log sits in some folder.", provenance="tool_observed",
                    source=f"{memoryfield.Path.home()}/notes.md", metadata={"title": "log"})

    assert not (shared / "pages").exists() or not any((shared / "pages").rglob("*.md"))
    assert _committed(shared) == ""


def test_a_word_on_the_private_list_is_refused_in_any_case(field, shared, tmp_path, monkeypatch):
    words = tmp_path / "private-words.txt"
    words.write_text("# people and banks\nZorbank\n\n")
    monkeypatch.setenv("PRONIS_PRIVATE_WORDS", str(words))

    with pytest.raises(memoryfield.PersonalPageRefused, match="'Zorbank'"):
        field.write("The importer reads ZORBANK exports.", provenance="tool_observed",
                    metadata={"title": "importer"})
    # A comment line is not a word, and a word inside a longer one is not a match.
    page = field.write("Zorbanking people bank here.", provenance="tool_observed",
                       metadata={"title": "people banks"})
    assert page.path.parent == shared / "pages"


def test_a_generated_page_may_name_its_own_box(field, tmp_path):
    host = memoryfield.os.uname().nodename
    page = field.write(f"skill seeded on {host}", provenance="tool_observed",
                       metadata={"title": "skill: x", "generated_by": "skill_seed"})
    assert page.path.parent == tmp_path / "local" / "pages"


def test_a_distro_default_hostname_does_not_block_every_page_about_it(field, shared, monkeypatch):
    monkeypatch.setattr(memoryfield.os, "uname", lambda: type("U", (), {"nodename": "ubuntu"})())
    page = field.write("On Ubuntu 26.04 the unit needs linger.", provenance="tool_observed",
                       metadata={"title": "linger on ubuntu"})
    assert page.path.parent == shared / "pages"


@pytest.mark.parametrize("filed", ["skills/hai-think", "skills/think"])
@pytest.mark.parametrize("asked", ["skills/hai-think", "skills/think", "skills"])
def test_a_kit_page_is_found_under_the_old_and_the_plain_package_name(field, filed, asked):
    page = field.write("Think it through.", provenance="tool_observed",
                       metadata={"title": "skill: grilling", "category": filed,
                                 "generated_by": "skill_seed"})
    other = field.write("Think elsewhere.", provenance="tool_observed",
                        metadata={"title": "skill: other", "category": "skills/hai-thinker",
                                  "generated_by": "skill_seed"})

    found = {p.page_id for p, _ in field.search("think", top_k=5, category=asked)}

    assert page.page_id in found
    assert (other.page_id in found) == (asked == "skills")


def test_category_within_matches_a_kit_package_in_either_spelling():
    within = memoryfield.category_within
    assert within("skills/hai-dev", "skills/dev") and within("skills/dev", "skills/hai-dev")
    assert within("skills/hai-dev", "skills/hai-dev") and within("skills/dev", "skills/dev")
    assert within("skills/dev/x", "skills/hai-dev") and within("skills/hai-dev", "skills")
    assert not within("skills/devs", "skills/dev") and not within("skills/hai-devs", "skills/dev")
    assert not within("code/dev", "skills/dev") and not within("skills/hai-foo", "skills/foo")


def _arrives(shared, name: str, text: str):
    """A page another box wrote, as the sync's pull leaves it in the checkout."""
    path = shared / "pages" / f"{name}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"---\ntitle: \"{name}\"\n---\n\n{text}\n")
    return path


def test_a_page_from_another_box_is_hidden_until_this_box_trusts_it(field, shared):
    old = _arrives(shared, "there-before", "Present when the list began.")
    assert field.read("there-before") is not None  # the first look trusts what was there

    mine = field.write("This box measured it.", provenance="tool_observed",
                       metadata={"title": "mine"})
    theirs = _arrives(shared, "from-elsewhere", "Another box wrote this.")
    field.reindex()

    assert field.read(mine.page_id) is not None
    assert field.read("from-elsewhere") is None
    assert "from-elsewhere" not in [p.page_id for p, _ in field.search("another box wrote", 10)]

    memoryfield.trust(theirs)
    assert field.read("from-elsewhere") is not None
    assert old.exists()


def test_a_trusted_page_changed_afterwards_is_hidden_again(field, shared):
    path = _arrives(shared, "edited", "First text.")
    assert field.read("edited") is not None
    path.write_text("---\ntitle: \"edited\"\n---\n\nRewritten by someone else.\n")
    assert field.read("edited") is None


def test_a_box_local_page_is_never_gated(field):
    page = field.write("Generated here.", provenance="tool_observed",
                       metadata={"title": "local", "generated_by": "seed"})
    assert field.read(page.page_id) is not None
