"""anneal-memory as a MemoryRegistry backend (Blueprint slot 4).

Every test here drives the fake anneal MCP server in tests/support/fake_mcp.py
over a real stdio JSON-RPC subprocess — never the real anneal store/db/serve.
"""

from __future__ import annotations

import json

import pytest

from hai_context.memory import anneal_backend
from tests.support.fake_mcp import FakeAnnealClient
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

    assert doc_id == "episode-1"
    [episode] = client.call_tool("retrieve_relevant", {"query": "terse", "top_k": 5})["content"]
    stored = json.loads(episode["text"])
    assert stored[0]["source"] == "openjarvis:dream"
    assert stored[0]["content"] == "the user prefers terse replies"


def test_store_leaves_an_explicit_namespaced_source_untouched(memory_registry, client):
    backend_cls = anneal_backend.build_backend_class()
    backend = backend_cls(client, operator="sdk")

    backend.store("synced fact", source="texting:whatsapp")

    result = client.call_tool("retrieve_relevant", {"query": "synced", "top_k": 5})
    stored = json.loads(result["content"][0]["text"])
    assert stored[0]["source"] == "texting:whatsapp"


def test_retrieve_maps_episodes_to_retrieval_results(memory_registry, client):
    backend_cls = anneal_backend.build_backend_class()
    backend = backend_cls(client, operator="sdk")
    backend.store("alexandre lives in brussels")
    backend.store("unrelated episode")

    results = backend.retrieve("brussels")

    assert len(results) == 1
    assert results[0].content == "alexandre lives in brussels"
    assert results[0].source == "openjarvis:sdk"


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

    assert doc_id == "episode-1"
