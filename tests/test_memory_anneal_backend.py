"""anneal-memory as a MemoryRegistry backend (Blueprint slot 4).

Most tests here drive the fake anneal MCP server in tests/support/fake_mcp.py
over a real stdio JSON-RPC subprocess. The last one drives the real
`anneal-memory` binary against a store in `tmp_path`, and it is the reason the
rest can be trusted: the fake was written from a guessed contract and every
test passed while the backend called a tool anneal does not have. The owner's
own store is still never opened — a second process on it unlinks the WAL of
whatever `serve` is holding it.
"""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest

from context.memory import anneal_backend
from tests.support.fake_mcp import FakeAnnealClient, episodes_seen_by
from tests.support.fake_openjarvis import install as install_fake_openjarvis


@pytest.fixture
def memory_registry(monkeypatch):
    return install_fake_openjarvis(monkeypatch)


@pytest.fixture
def client():
    c = FakeAnnealClient()
    c.initialize()
    yield c
    c.close()


def test_tag_source_applies_convention_when_missing():
    assert anneal_backend.tag_source("", operator="sdk") == "openjarvis:sdk"
    tagged = anneal_backend.tag_source("morning-digest", operator="sdk")
    assert tagged == "openjarvis:morning-digest"


def test_tag_source_leaves_an_existing_namespace_alone():
    assert anneal_backend.tag_source("texting:whatsapp", operator="sdk") == "texting:whatsapp"


def test_store_tags_source_and_returns_the_episode_id(memory_registry, client):
    backend_cls = anneal_backend.build_backend_class()
    backend = backend_cls(client, operator="dream")

    doc_id = backend.store("the user prefers terse replies")

    assert doc_id == "00000001"
    [line] = episodes_seen_by(client, "terse")
    assert "[openjarvis:dream]" in line
    assert line.endswith("the user prefers terse replies")


def test_store_leaves_an_explicit_namespaced_source_untouched(memory_registry, client):
    backend_cls = anneal_backend.build_backend_class()
    backend = backend_cls(client, operator="sdk")

    backend.store("synced fact", source="texting:whatsapp")

    [line] = episodes_seen_by(client, "synced")
    assert "[texting:whatsapp]" in line


def test_retrieve_maps_episodes_to_retrieval_results(memory_registry, client):
    backend_cls = anneal_backend.build_backend_class()
    backend = backend_cls(client, operator="sdk")
    backend.store("alexandre lives in brussels")
    backend.store("unrelated episode")

    results = backend.retrieve("brussels")

    assert len(results) == 1
    assert results[0].content == "alexandre lives in brussels"
    assert results[0].source == "openjarvis:sdk"
    assert results[0].metadata["episode_type"] == "observation"


def test_retrieve_raises_on_a_tool_error(memory_registry, client):
    backend_cls = anneal_backend.build_backend_class()
    backend = backend_cls(client, operator="sdk", retrieve_tool="boom")

    with pytest.raises(RuntimeError, match="anneal MCP tool 'boom' failed"):
        backend.retrieve("anything")


def test_delete_is_not_supported(memory_registry, client):
    backend_cls = anneal_backend.build_backend_class()
    backend = backend_cls(client)

    with pytest.raises(NotImplementedError):
        backend.delete("episode-1")


def test_clear_is_not_supported(memory_registry, client):
    backend_cls = anneal_backend.build_backend_class()
    backend = backend_cls(client)

    with pytest.raises(NotImplementedError):
        backend.clear()


def test_register_adds_only_the_anneal_key(memory_registry, client):
    anneal_backend.register(client, operator="sdk")

    assert memory_registry.contains("anneal")
    assert memory_registry.keys() == ("anneal",)


def test_register_is_idempotent(memory_registry, client):
    anneal_backend.register(client, operator="sdk")
    anneal_backend.register(client, operator="sdk")  # must not raise

    assert memory_registry.keys() == ("anneal",)


def test_registered_factory_builds_a_working_backend(memory_registry, client):
    anneal_backend.register(client, operator="sdk")

    backend = memory_registry.create("anneal")
    doc_id = backend.store("built through the registry")

    assert doc_id == "00000001"


def test_an_unknown_episode_type_is_refused_before_it_reaches_anneal(memory_registry, client):
    backend = anneal_backend.build_backend_class()(client)

    with pytest.raises(ValueError, match="episode_type"):
        backend.store("typed wrong", metadata={"episode_type": "musing"})


def test_metadata_chooses_the_episode_type_and_does_not_travel_as_metadata(
    memory_registry, client
):
    backend = anneal_backend.build_backend_class()(client)

    backend.store("a committed choice", metadata={"episode_type": "decision", "task": "D.9"})

    [line] = episodes_seen_by(client, "committed")
    assert "[decision]" in line


def _anneal_major() -> int:
    out = subprocess.run(["anneal-memory", "--version"], capture_output=True, text=True).stdout
    return int(re.search(r"(\d+)\.\d+", out).group(1))


@pytest.mark.skipif(shutil.which("anneal-memory") is None, reason="anneal-memory not installed")
def test_the_real_anneal_binary_accepts_what_this_backend_sends(memory_registry, tmp_path):
    """The contract test. A fake can only ever confirm its author's guess."""
    db = tmp_path / "memory.db"
    subprocess.run(["anneal-memory", "--db", str(db), "init"], check=True, capture_output=True)
    live = FakeAnnealClient(["anneal-memory", "--db", str(db), "serve"])
    live.initialize()

    backend = anneal_backend.build_backend_class()(live, operator="test")
    doc_id = backend.store("the box wrote this through the MemoryBackend contract")
    [result] = backend.retrieve("MemoryBackend")

    live.close()

    assert doc_id and result.content == "the box wrote this through the MemoryBackend contract"
    assert result.source == "openjarvis:test"
    assert result.metadata["episode_id"] == doc_id


CONTINUITY = (
    "# Agent — Memory (v1)\n\n## State\nx\n\n## Patterns\nx\n\n"
    "## Decisions\nx\n\n## Context\nx\n"
)


def test_recall_lines_parse_with_and_without_the_4x_note():
    new = ("- (1f4c02f2) [observation] 2026-12-07T10:28:01.153178Z [openjarvis:test] "
           "(keyword 1x, in its opening): wrote this (really): yes")
    old = "- (8cd6c6a9) [decision] 2026-01-01T00:00:00Z [texting:whatsapp]: plain (old) line"
    got = anneal_backend.EPISODE_LINE.match(new)
    assert got.groupdict() == {
        "id": "1f4c02f2", "type": "observation", "at": "2026-12-07T10:28:01.153178Z",
        "source": "openjarvis:test", "content": "wrote this (really): yes",
    }
    got = anneal_backend.EPISODE_LINE.match(old)
    assert got["source"] == "texting:whatsapp" and got["content"] == "plain (old) line"


def test_steps_after_reads_the_wrap_header():
    package = ("Ready: 3 episode(s).\nWrap token: " + "a" * 32 + "\n"
               "Step: 2026-12-06 (1 episode(s)); 2 more step(s) after this one.\n\n"
               "=== SYSTEM ===\nx\n=== USER ===\ny")
    steps = anneal_backend.WRAP_STEPS_AFTER.search(package)
    assert int(steps.group(1)) == 2
    assert anneal_backend.WRAP_PROMPT.search(package).group(0).startswith("=== SYSTEM ===\nx")


def test_an_empty_store_has_nothing_to_wrap(memory_registry, client):
    backend = anneal_backend.build_backend_class()(client)
    assert backend.prepare_wrap() == {
        "ready": False,
        "package": "No episodes since last wrap. Nothing to compress.",
        "wrap_token": None,
        "prompt": "No episodes since last wrap. Nothing to compress.",
        "steps_after": 0,
    }


def test_a_wrap_opens_with_a_token_and_a_refused_save_raises(memory_registry, client):
    backend = anneal_backend.build_backend_class()(client)
    backend.store("something worth wrapping")
    wrap = backend.prepare_wrap()
    assert wrap["ready"] and len(wrap["wrap_token"]) == 32
    assert wrap["prompt"].startswith("=== SYSTEM ===") and wrap["steps_after"] == 0
    with pytest.raises(RuntimeError, match="text is empty"):
        backend.save_continuity("", wrap["wrap_token"])
    backend.save_continuity(CONTINUITY, wrap["wrap_token"])
    assert backend.prepare_wrap()["ready"] is False


def _anneal_major() -> int:
    out = subprocess.run(["anneal-memory", "--version"], capture_output=True, text=True).stdout
    return int(re.search(r"(\d+)\.\d+", out).group(1))


@pytest.mark.skipif(shutil.which("anneal-memory") is None, reason="anneal-memory not installed")
def test_the_real_anneal_binary_wraps_the_way_this_backend_expects(memory_registry, tmp_path):
    """prepare → token, a malformed save refused, cancel releases, a real save lands."""
    db = tmp_path / "memory.db"
    # Created open, as pronis-gateway.service creates the composition's store (machine/boot),
    # with its fallback: an anneal before 1.0 has no baton and refuses `--no-baton`.
    init = ["anneal-memory", "--db", str(db), "init"]
    if subprocess.run([*init, "--no-baton"], capture_output=True).returncode:
        subprocess.run(init, check=True, capture_output=True)
    live = FakeAnnealClient(["anneal-memory", "--db", str(db), "serve"])
    live.initialize()
    backend = anneal_backend.build_backend_class()(live, operator="test")
    try:
        empty = backend.prepare_wrap()
        backend.store("an episode for the wrap contract test")
        opened = backend.prepare_wrap()
        if _anneal_major() < 4:
            with pytest.raises(RuntimeError, match="must contain all sections"):
                backend.save_continuity("no sections at all", opened["wrap_token"])
        else:
            assert opened["prompt"].startswith("=== SYSTEM ===") and opened["steps_after"] == 0
        cancelled = backend.wrap_cancel(opened["wrap_token"])
        reopened = backend.prepare_wrap()
        backend.save_continuity(CONTINUITY, reopened["wrap_token"])
        after = backend.prepare_wrap()
    finally:
        live.close()

    assert empty["ready"] is False and empty["wrap_token"] is None
    assert opened["ready"] and opened["wrap_token"]
    assert "cancelled" in cancelled.lower()
    assert reopened["ready"] and reopened["wrap_token"]
    assert after["ready"] is False
