"""Shared memory is the composition's `memory` addon: switched off, this box's learned pages
stay on it, the shared ones are not read, and nothing already written is lost."""

from __future__ import annotations

from pathlib import Path

import pytest

from context import pronis
from context.memory import mcp_server, memoryfield
from tests.support.fake_embedder import embed
from tests.test_memoryfield_shared import _git, shared  # noqa: F401 - the fixture

REAL_ADDON_OFF = pronis.addon_off  # conftest answers "on" for every other test


@pytest.fixture
def box(tmp_path, monkeypatch):
    """A home with the two files `machine/addons/addons.py` writes."""
    monkeypatch.setattr(pronis, "addon_off", REAL_ADDON_OFF)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    config = tmp_path / "home/.config/pronis"
    state = tmp_path / "home/.local/state/pronis"
    config.mkdir(parents=True)
    state.mkdir(parents=True)

    def write(on: str | None, seen: str | None) -> None:
        for path, text in ((config / "addons", on), (state / "addons-seen", seen)):
            path.unlink(missing_ok=True) if text is None else path.write_text(text)

    return write


@pytest.mark.parametrize("on, seen, off", [
    (None, None, False),  # a fresh box: the catalogue's default is on
    ("voice", None, False),  # a box from before addons-seen
    ("voice", "voice money", False),  # not told of the addon yet: adoption has not run
    ("memory voice", "memory voice", False),
    ("voice", "memory voice", True),  # told, and absent: the owner switched it off
    ("", "memory", True),
    (None, "memory", False),  # no stored choice: the default
    ("memory-x", "memory", True),  # whole ids, never a prefix
])
def test_off_is_only_what_the_owner_chose(box, on, seen, off):
    box(on, seen)
    assert pronis.addon_off("memory") is off


@pytest.mark.parametrize("stored, on", [
    (None, False), ("memory voice", False), ("dreaming memory", True), ("dreaming-x", False)])
def test_an_addon_off_by_default_is_on_only_by_a_stored_choice(box, stored, on):
    box(stored, "dreaming memory")
    assert pronis.addon_on("dreaming") is on


@pytest.fixture
def switch():
    return {"off": False}


@pytest.fixture
def field(tmp_path, shared, switch):  # noqa: F811
    mf = memoryfield.MemoryField(
        tmp_path / "local", embed, shared_root=shared, shared_off=lambda: switch["off"]
    )
    yield mf
    mf.close()


def _learn(field, text, title):
    return field.write(text, provenance="tool_observed", metadata={"title": title})


def test_a_page_learned_while_off_stays_on_this_box(field, shared, switch):  # noqa: F811
    switch["off"] = True  # flipped under an open field: a running session obeys at once
    page = _learn(field, "The gate parks an approval for 30 seconds.", "gate ceiling")

    assert field.pages_dir in page.path.parents
    assert _git(shared, "log", "--oneline", "--all") == ""
    assert field.read(page.page_id) is not None


def test_shared_pages_are_not_read_while_off_and_come_back_without_embedding(
    field, switch, monkeypatch
):
    before = _learn(field, "Syncthing meets over the LAN.", "syncthing lan")
    switch["off"] = True
    local = _learn(field, "Syncthing splits a database.", "syncthing database")

    assert [p.page_id for p, _ in field.search("syncthing", top_k=1)] == [local.page_id]
    assert field.read(before.page_id) is None
    assert field.page_ids() == [local.page_id]
    assert field.delete(before.page_id) is False

    switch["off"] = False
    added = []
    monkeypatch.setattr(field.index, "add", lambda *a: added.append(a))
    found = {p.page_id for p, _ in field.search("syncthing", top_k=5)}
    assert found == {before.page_id, local.page_id}
    assert added == []


def test_a_page_that_names_its_owner_is_refused_while_off_too(field, switch):
    """It can still be lent to a guest or sync to the owner's other boxes."""
    switch["off"] = True
    with pytest.raises(memoryfield.PersonalPageRefused):
        _learn(field, f"Kept in {Path.home()}/notes.", "where notes are")


def test_a_shared_page_of_the_same_id_is_left_alone_while_off(field, shared, switch):  # noqa: F811
    page = _learn(field, "One fact.", "one fact")
    switch["off"] = True
    again = _learn(field, "One fact.", "one fact")
    assert again.page_id == page.page_id and again.path != page.path

    assert field.delete(page.page_id) is True
    assert page.path.exists()
    assert _git(shared, "status", "--porcelain") == ""


def test_the_tool_says_where_the_page_went(field, switch, capsys):
    args = {"title": "gate ceiling", "content": "30 seconds.", "why": "a later run waits",
            "provenance": "tool_observed"}
    on = mcp_server.call_tool(field, "memory_write", args)
    assert on["isError"] is False
    assert "Shared memory is off" not in on["content"][0]["text"]

    switch["off"] = True
    off = mcp_server.call_tool(field, "memory_write", {**args, "content": "31 seconds."})
    assert off["isError"] is False
    note = "Shared memory is off: this page was not sent to other people's boxes"
    assert note in off["content"][0]["text"]

    shared_id = on["content"][0]["text"].split()[1]
    read = mcp_server.call_tool(field, "memory_read", {"page_id": shared_id})
    assert read["isError"] is True
    assert "Shared memory is off, so pages from the shared folder are not read" in (
        read["content"][0]["text"])
    replaced = mcp_server.call_tool(field, "memory_write", {**args, "replaces": shared_id})
    assert replaced["isError"] is True
    assert "Shared memory is off" in replaced["content"][0]["text"]
    assert mcp_server.run_read(field, shared_id) == 1
    assert "Shared memory is off" in capsys.readouterr().out
    some = mcp_server.call_tool(field, "memory_search", {"query": "31 seconds"})
    assert "31 seconds" in some["content"][0]["text"]
    assert "the shared folder was not searched" in some["content"][0]["text"]
    found = mcp_server.call_tool(field, "memory_search", {"query": "gate", "category": "none"})
    assert "Shared memory is off" in found["content"][0]["text"]
    # The review card of a page shared earlier: nothing is deleted, and the refusal says why.
    assert mcp_server.run_delete(field, shared_id) == 1
    assert "Shared memory is off" in capsys.readouterr().out


def test_the_field_from_the_environment_follows_the_box(tmp_path, shared, box, monkeypatch):  # noqa: F811
    monkeypatch.setenv("PRONIS_MEMORYFIELD_ROOT", str(tmp_path / "local"))
    monkeypatch.setenv("PRONIS_MEMORYFIELD_INDEX_ROOT", str(tmp_path / "index"))
    monkeypatch.setenv("PRONIS_MEMORYFIELD_SHARED_ROOT", str(shared))
    box("memory", "memory")
    mf = memoryfield.field_from_env()
    try:
        assert mf.shared_dir == shared / "pages"
        box("", "memory")
        assert mf.shared_dir is None
        assert mf.shared_root == shared, "the coding agents' kit still lives there"
    finally:
        mf.close()


def test_a_sandboxed_tab_is_told_by_its_launcher(monkeypatch, tmp_path):
    """The tab sees no file under `~/.config/pronis`, where the tokens are."""
    monkeypatch.setattr(pronis, "addon_off", REAL_ADDON_OFF)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("PRONIS_ADDONS_OFF", raising=False)
    assert pronis.addon_off("memory") is False
    monkeypatch.setenv("PRONIS_ADDONS_OFF", "memory")
    assert pronis.addon_off("memory") is True and pronis.addon_off("voice") is False
