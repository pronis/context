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

import shutil
import subprocess

import pytest

from hai_context.memory import anneal_backend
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


@pytest.mark.skipif(shutil.which("anneal-memory") is None, reason="anneal-memory not installed")
def test_the_real_anneal_binary_accepts_what_this_backend_sends(memory_registry, tmp_path):
    """The contract test. A fake can only ever confirm its author's guess."""
    db = tmp_path / "memory.db"
    subprocess.run(["anneal-memory", "--db", str(db), "init"], check=True, capture_output=True)
    live = FakeAnnealClient(["anneal-memory", "--db", str(db), "serve"])
    live.initialize()

    backend = anneal_backend.build_backend_class()(live, operator="test")
    doc_id = backend.store("hai wrote this through the MemoryBackend contract")
    [result] = backend.retrieve("MemoryBackend")

    live.close()

    assert doc_id and result.content == "hai wrote this through the MemoryBackend contract"
    assert result.source == "openjarvis:test"
    assert result.metadata["episode_id"] == doc_id
