"""memory_write goes through the owner's evening review (D.83); `pronis-memory write -` does not."""

from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path

import pytest

from context.memory import mcp_server, memoryfield, proposals
from tests.support.fake_embedder import embed

PROPOSALS_PY = Path(__file__).resolve().parents[2] / "machine" / "proposals.py"


@pytest.fixture
def field(tmp_path):
    mf = memoryfield.MemoryField(tmp_path / "memoryfield", embed)
    yield mf
    mf.close()


def _records(folder):
    return [json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))]


def test_an_ordinary_page_is_written_and_recorded_as_applied(field, proposals_elsewhere):
    out = mcp_server.call_tool(
        field, "memory_write", {"why": "w", "content": "a fact", "title": "t"})

    [record] = _records(proposals_elsewhere)
    page_id = out["content"][0]["text"].split()[1]
    assert field.read(page_id) is not None
    assert (record["kind"], record["state"]) == ("page", "applied")
    assert record["change"]["page_id"] == page_id
    assert record["change"]["page"]["title"] == "t"
    assert record["id"] in out["content"][0]["text"]


def test_a_replacing_write_shows_only_what_changed(field, proposals_elsewhere):
    body = "line one\nline two\nline three"
    first = mcp_server.call_tool(field, "memory_write", {"why": "w", "content": body, "title": "t"})
    old_id = first["content"][0]["text"].split()[1]

    mcp_server.call_tool(field, "memory_write", {
        "why": "w", "content": body.replace("two", "2"), "title": "t", "replaces": old_id})

    records = _records(proposals_elsewhere)
    [diff] = [r["diff"] for r in records if r["change"]["page"].get("replaces")]
    assert "-line two" in diff and "+line 2" in diff
    assert "+line one" not in diff and "/dev/null" not in diff


def test_a_write_carries_its_reason_into_the_review(field, proposals_elsewhere):
    refused = mcp_server.call_tool(field, "memory_write", {"content": "a fact", "title": "t"})
    assert refused["isError"] is True and "needs `why`" in refused["content"][0]["text"]
    assert field.page_ids() == [] and _records(proposals_elsewhere) == []

    mcp_server.call_tool(field, "memory_write", {
        "content": "a fact", "title": "t", "why": "no page held the open time"})

    [record] = _records(proposals_elsewhere)
    assert record["why"] == "no page held the open time"


def test_a_code_page_waits_for_approval_and_is_not_written(field, proposals_elsewhere):
    args = {"content": "repo X passed", "title": "x", "category": "code/github-repo", "why": "w"}
    out = mcp_server.call_tool(field, "memory_write", args)

    [record] = _records(proposals_elsewhere)
    assert out["isError"] is False
    assert "approval" in out["content"][0]["text"] and record["id"] in out["content"][0]["text"]
    assert field.page_ids() == []
    assert (record["state"], record["change"]) == ("pending", {"type": "page", "page": args})
    assert "repo X passed" in record["diff"]


@pytest.mark.parametrize("category", ["Code/x", "CODE/x", "./code/x", " code/x", "code//x"])
def test_a_code_category_is_gated_however_it_is_spelled(field, proposals_elsewhere, category):
    out = mcp_server.call_tool(field, "memory_write", {
        "why": "w", "content": "repo X passed", "title": "x", "category": category})

    [record] = _records(proposals_elsewhere)
    assert record["state"] == "pending"
    assert "waits for the owner's approval" in out["content"][0]["text"]
    assert field.page_ids() == []


def test_an_untrusted_code_page_is_staged_not_proposed(field, proposals_elsewhere):
    out = mcp_server.call_tool(field, "memory_write", {
        "why": "w", "content": "x", "title": "x", "category": "code/a",
        "provenance": "external_untrusted"})

    assert out["isError"] is True
    assert _records(proposals_elsewhere) == []


def test_the_cli_write_is_direct_and_leaves_no_proposal(
    field, proposals_elsewhere, monkeypatch, capsys
):
    monkeypatch.setattr(mcp_server, "field_from_env", lambda heal=True: field)
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(
        {"content": "approved", "title": "t", "category": "code/github-repo"})))

    assert mcp_server.main(["write", "-"]) == 0

    page_id = json.loads(capsys.readouterr().out)["page_id"]
    assert field.read(page_id) is not None
    assert _records(proposals_elsewhere) == []


def test_the_cli_write_refusal_prints_an_error_and_fails(field, monkeypatch, capsys):
    monkeypatch.setattr(mcp_server, "field_from_env", lambda heal=True: field)
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps({"title": "no content"})))

    assert mcp_server.main(["write", "-"]) == 1
    assert "error" in json.loads(capsys.readouterr().out)


def test_the_cli_delete_removes_a_page_and_rejects_an_unknown_one(field, monkeypatch, capsys):
    monkeypatch.setattr(mcp_server, "field_from_env", lambda heal=True: field)
    page = field.write("gone soon", provenance="model_inferred", source="", metadata={"title": "t"})

    assert mcp_server.run_delete(field, "no-such-page-0000") == 1
    assert "error" in json.loads(capsys.readouterr().out)
    # main() closes the field it opens, so it goes last.
    assert mcp_server.main(["delete", page.page_id]) == 0
    assert json.loads(capsys.readouterr().out) == {"deleted": page.page_id}


@pytest.mark.skipif(not PROPOSALS_PY.exists(), reason="no composition checkout above context")
def test_a_record_written_here_loads_in_the_composition(proposals_elsewhere):
    spec = importlib.util.spec_from_file_location("composition_proposals", PROPOSALS_PY)
    contract = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(contract)

    ours = proposals.record({"content": "c", "title": "t"}, "applied", page_id="t-1234abcd")

    [theirs] = contract.listing()
    assert theirs == ours == contract.load(ours["id"])
    assert set(theirs) == {"id", "at", "host", "kind", "state", "title", "why", "source",
                           "change", "diff", "evidence", "history"}


@pytest.mark.parametrize(
    ("made", "picked"),
    [
        ((".hai-shared",), ".hai-shared"),
        ((".pronis-shared",), ".pronis-shared"),
        ((".hai-shared", ".pronis-shared"), ".pronis-shared"),
        ((), ".pronis-shared"),
    ],
    ids=["only old", "only new", "both", "neither"],
)
def test_the_shared_folder_is_picked_at_each_use(tmp_path, monkeypatch, made, picked):
    root = tmp_path / "root"
    (root / "memoryfield").mkdir(parents=True)
    for name in made:
        (root / name).mkdir()
    monkeypatch.delenv("PRONIS_PROPOSALS_DIR")
    monkeypatch.setenv("PRONIS_MEMORYFIELD_SHARED_ROOT", str(root / "memoryfield"))
    assert proposals.proposals_dir() == root / picked / "proposals"


def test_a_link_at_the_new_name_counts_and_a_move_mid_run_is_followed(tmp_path, monkeypatch):
    root = tmp_path / "root"
    (root / "memoryfield").mkdir(parents=True)
    (root / ".hai-shared").mkdir()
    monkeypatch.delenv("PRONIS_PROPOSALS_DIR")
    monkeypatch.setenv("PRONIS_MEMORYFIELD_SHARED_ROOT", str(root / "memoryfield"))
    assert proposals.proposals_dir().parent.name == ".hai-shared"
    (root / ".pronis-shared").symlink_to("nowhere")  # dangling still exists for lexists
    assert proposals.proposals_dir().parent.name == ".pronis-shared"
