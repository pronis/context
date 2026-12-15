"""Which model may take which kind of work (D.150): the table and the owner's override in
modeltier.py, `any-local` passing over a model not cleared, the 422, and the answering model
named on every completion."""

from __future__ import annotations

import json
import logging

import pytest

from context import boxes, own
from context.modeltier import KIND_MIN_PARAMS_B, clearance, cleared, params_b
from tests.test_box_lane import OWNER, box_on, llama, owner, tiiny  # noqa: F401  (fixtures)
from tests.test_guest_door import CHAT, chat, talk, within

NANO = "nemotron-3-nano-4b"
NANO_FILE = "NVIDIA-Nemotron-3-Nano-4B-UD-Q4_K_XL.gguf"  # what the card's /props reports
BIG_FILE = "Qwen3-27B-Q4_K_M.gguf"
TIINY_BIG = "Qwen/Qwen3.6-35B-A3B"
CODE = {**OWNER, "x-pronis-kind": "code"}


def nano_only_box(box) -> None:
    box.running = [{"model_id": NANO, "type": "main", "port": 9001}]


def chats_to_box(box) -> list:
    return [r for r in box.seen if r.url.path == CHAT]


# -- the table and the override ------------------------------------------------------


@pytest.mark.parametrize(
    ("model", "kind", "ok"),
    [
        (NANO, "human", True), (NANO, "memory", True), (NANO, "code", False),
        (NANO, "research", False), (NANO, "reasoning", False),
        ("nemotron-3-nano-4b-omni", "code", False),
        ("qwen3-0.6b-instruct", "human", False),
        ("qwen3-27b", "code", True),
        (TIINY_BIG, "code", True),
        (f"box/tiiny/{TIINY_BIG}", "reasoning", True),
        (f"box/tiiny/{NANO}", "code", False),  # a route prefix resolves to the same row
        (NANO_FILE[:-5], "code", False),  # so does the GGUF stem the card reports
        ("hai-local", "code", False),  # the card's alias while it sleeps
        ("own-local", "code", False),  # and its plain name
        ("a-model-nobody-listed", "code", False),  # names no size, so it does not code
        ("Ornith-1.5-35B", "code", True),  # names a size past the floor
        ("Qwen3.8-27B-heretic-Q4_K_M", "code", True),
        ("llama-3.2-3b-instruct", "code", False),  # names one under it
        ("a-model-nobody-listed", "reasoning", True),  # otherwise unknown never guesses small
        (None, "code", False),
        (None, "human", True),
    ],
)
def test_the_table_says_what_each_model_is_cleared_for(model, kind, ok):
    assert cleared(model, kind) is ok


def test_the_owners_file_adds_and_removes_a_kind(capabilities_file):
    capabilities_file.write_text(json.dumps({"models": {NANO: ["code"], "qwen3-27b": ["human"]}}))
    assert cleared(NANO, "code") and not cleared(NANO, "human")
    assert cleared("qwen3-27b", "human") and not cleared("qwen3-27b", "code")
    assert cleared(TIINY_BIG, "code")  # a model the file does not name keeps its row


@pytest.mark.parametrize("model, source, codes", [
    ("box/tiiny/" + NANO, "table", False),
    ("Qwen/Qwen3.6-35B-A3B", "table", True),
    ("box/tiiny/Ornith-1.0-35B", "size", True),
    ("llama-3.2-3b", "size", False),
    ("mystery-model", "default", False),
    (None, "default", False),
])
def test_clearance_names_the_rule_that_decided(capabilities_file, model, source, codes):
    """The panel shows why a model may code; `cleared` reads the same answer."""
    kinds, why = clearance(model)
    assert (why, "code" in kinds) == (source, codes) and "human" in kinds
    assert cleared(model, "code") is codes


def test_the_owners_entry_is_named_his(capabilities_file):
    capabilities_file.write_text(json.dumps({"models": {"Ornith-1.0-35B": ["human"]}}))
    assert clearance("box/tiiny/Ornith-1.0-35B") == (frozenset({"human"}), "yours")


@pytest.mark.parametrize("written", [NANO_FILE[:-5], "hai-local", "own-local", NANO])
def test_the_owners_entry_reaches_the_card_by_any_of_its_names(capabilities_file, written):
    """The panel writes the GGUF stem it lists; requests name the card `hai-local`. Each
    spelling of the one model finds the owner's entry, never only the one he typed."""
    capabilities_file.write_text(json.dumps({"models": {written: ["code", "human"]}}))
    for asked in ("hai-local", "own-local", NANO_FILE[:-5], NANO):
        assert clearance(asked) == (frozenset({"code", "human"}), "yours"), asked


def test_the_override_is_read_on_every_call(capabilities_file):
    assert not cleared(NANO, "code")
    capabilities_file.write_text(json.dumps({"models": {NANO: ["code"]}}))
    assert cleared(NANO, "code")


@pytest.mark.parametrize("raw", ["{not json", "[]", '{"models": []}', '{"models": 3}'])
def test_a_corrupt_file_keeps_the_defaults_and_says_so(capabilities_file, raw, caplog):
    capabilities_file.write_text(raw)
    with caplog.at_level(logging.WARNING):
        assert not cleared(NANO, "code") and cleared(NANO, "human")
    assert "capabilities" in caplog.text


def test_an_entry_with_a_bad_value_keeps_its_own_default(capabilities_file):
    capabilities_file.write_text(json.dumps(
        {"models": {NANO: ["code", "poetry"], "qwen3-0.6b-instruct": "human", "qwen3-27b": []}}))
    assert not cleared(NANO, "code") and cleared(NANO, "human")
    assert not cleared("qwen3-0.6b-instruct", "human")
    assert not cleared("qwen3-27b", "code")  # a valid empty list clears nothing


# -- the size rule: one floor for each kind -----------------------------------------


def test_each_kind_is_cleared_at_its_floor_and_not_just_under_it():
    floors = {**KIND_MIN_PARAMS_B, "code": 24.0}
    assert floors and set(floors) == {"reasoning", "research", "human", "memory", "code"}
    for kind, floor in floors.items():
        assert cleared(f"mystery-{floor}b", kind), kind
        assert not cleared(f"mystery-{floor - 0.1:.1f}b", kind), kind
        assert clearance(f"mystery-{floor}b")[1] == "size"


def test_lucy_is_a_research_model_by_the_table():
    assert clearance("lucy-q8_0") == (frozenset({"research"}), "table")
    assert clearance("box/tiiny/Menlo/Lucy") == (frozenset({"research"}), "table")


@pytest.mark.parametrize("name", ["qwen3-embedding-0.6b-q8_0", "nomic-embed-text-v1.5.q8_0"])
def test_an_embedding_model_is_cleared_for_nothing(name):
    assert clearance(name) == (frozenset(), "table")


def test_a_sub_billion_stem_is_cleared_for_nothing():
    assert clearance("qwen3-0.6b-q8_0") == (frozenset(), "size")


def test_a_sizeless_id_keeps_the_default_of_every_kind_but_code():
    kinds, why = clearance("mystery-model")
    assert why == "default" and "code" not in kinds and len(kinds) == 4


def test_the_code_floor_env_override_still_moves_only_code(monkeypatch):
    monkeypatch.setenv("PRONIS_CODE_MIN_PARAMS_B", "40")
    assert not cleared("mystery-35b", "code") and cleared("mystery-35b", "reasoning")
    monkeypatch.setenv("PRONIS_CODE_MIN_PARAMS_B", "8")
    assert cleared("mystery-8b", "code") and not cleared("mystery-8b", "reasoning")


def test_the_owners_file_still_beats_the_size_rule(capabilities_file):
    capabilities_file.write_text(json.dumps({"models": {"mystery-0.6b": ["code"]}}))
    assert clearance("mystery-0.6b") == (frozenset({"code"}), "yours")


@pytest.mark.parametrize(("model", "size"), [
    (NANO, 4.0), ("box/tiiny/" + TIINY_BIG, 35.0), ("lucy-q8_0", 1.7),
    ("Ornith-1.5-35B", 35.0), ("mystery-model", None), (None, None),
])
def test_params_b_is_the_rows_size_else_the_one_the_id_names(model, size):
    assert params_b(model) == size


# -- any_local passes over a model not cleared ----------------------------------------


class Lane:
    def __init__(self, running=None, idle=None) -> None:
        self._running, self._idle = running, idle

    async def running(self):
        return self._running

    async def idle(self):
        return self._idle

    async def restore_all(self) -> None:
        pass


async def test_any_local_takes_the_next_candidate_in_order_for_a_kind(monkeypatch):
    monkeypatch.setattr(own, "read_boxes", lambda: {"tiiny": object()})
    here = Lane(running=("tiiny", NANO), idle=("tiiny", TIINY_BIG))
    there = Lane(running=("hai", f"box/tiiny/{NANO}"), idle=("hai", f"box/tiiny/{TIINY_BIG}"))
    assert await own.any_local(here, there) == ("box", "tiiny", NANO)
    assert await own.any_local(here, there, kind="human") == ("box", "tiiny", NANO)
    # Each candidate Nemotron passed over, the next in today's order: running here, running
    # there, idle here, idle there.
    assert await own.any_local(here, there, kind="code") == ("box", "tiiny", TIINY_BIG)
    assert await own.any_local(Lane(running=("tiiny", NANO)), there, kind="code") \
        == ("own", "hai", f"box/tiiny/{TIINY_BIG}")  # fmt: skip
    assert await own.any_local(Lane(running=("tiiny", NANO)), Lane(running=("hai", NANO)),
                               kind="code") is None  # fmt: skip


# -- the proxy ------------------------------------------------------------------------


async def test_a_code_request_skips_the_nemotron_box_for_the_cleared_card(
    owner, tiiny, llama, box_on  # noqa: F811
):
    nano_only_box(tiiny)
    llama.file = BIG_FILE
    async with talk(owner) as c:
        response = await within(c.post(
            CHAT, json=chat(model=boxes.ANY_LOCAL, stream=False), headers=CODE))
    assert response.status_code == 200, response.text
    assert len(llama.chats) == 1 and chats_to_box(tiiny) == []


async def test_a_code_request_with_only_nemotron_is_refused_with_the_reason(
    owner, tiiny, llama, box_on  # noqa: F811
):
    nano_only_box(tiiny)
    llama.file = NANO_FILE
    async with talk(owner) as c:
        response = await within(c.post(
            CHAT, json=chat(model=boxes.ANY_LOCAL, stream=False), headers=CODE))
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "model_not_cleared"
    assert NANO_FILE[:-5] in error["message"] and "code" in error["message"]
    assert "no local model here is cleared" in error["message"]
    assert "cloud tier or a bigger box" in error["message"]
    assert llama.chats == [] and chats_to_box(tiiny) == []


async def test_a_sleeping_card_is_judged_by_its_alias(owner, llama, boxes_file):  # noqa: F811
    llama.file = None  # /props answers nothing: the card names no file
    async with talk(owner) as c:
        response = await within(c.post(
            CHAT, json=chat(model=boxes.ANY_LOCAL, stream=False), headers=CODE))
    assert response.status_code == 422 and llama.chats == []


async def test_a_request_with_no_kind_still_reaches_nemotron(owner, tiiny, llama, box_on):  # noqa: F811
    nano_only_box(tiiny)
    async with talk(owner) as c:
        response = await within(c.post(
            CHAT, json=chat(model=boxes.ANY_LOCAL, stream=False), headers=OWNER))
    assert response.status_code == 200
    assert json.loads(chats_to_box(tiiny)[0].content)["model"] == NANO


async def test_a_kind_outside_the_list_is_no_kind(owner, tiiny, llama, box_on):  # noqa: F811
    nano_only_box(tiiny)
    async with talk(owner) as c:
        response = await within(c.post(CHAT, json=chat(model=boxes.ANY_LOCAL, stream=False),
                                       headers={**OWNER, "x-pronis-kind": "poetry"}))  # fmt: skip
    assert response.status_code == 200 and len(chats_to_box(tiiny)) == 1


@pytest.mark.parametrize("named", [f"box/tiiny/{NANO}", "hai-local", "own-local"])
async def test_a_model_named_outright_and_not_cleared_is_refused(
    owner, tiiny, llama, box_on, named  # noqa: F811
):
    nano_only_box(tiiny)
    async with talk(owner) as c:
        response = await within(c.post(CHAT, json=chat(model=named, stream=False), headers=CODE))
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "model_not_cleared"
    assert llama.chats == [] and chats_to_box(tiiny) == []


async def test_a_model_under_the_size_floor_may_not_code_until_the_owner_says_so(
    owner, tiiny, llama, box_on, capabilities_file, monkeypatch  # noqa: F811
):
    """2026-11-22, the owner: a model the table does not know codes by default only when its
    id names a size past the floor; under it, `code` waits for his file, every other kind not."""
    monkeypatch.setenv("PRONIS_CODE_MIN_PARAMS_B", "40")
    unknown = "box/tiiny/Ornith-1.0-35B"
    async with talk(owner) as c:
        refused = await within(c.post(CHAT, json=chat(model=unknown, stream=False), headers=CODE))
        other = await within(c.post(CHAT, json=chat(model=unknown, stream=False),
                                    headers={**CODE, "x-pronis-kind": "reasoning"}))
        capabilities_file.write_text(json.dumps({"models": {"Ornith-1.0-35B": ["code"]}}))
        cleared = await within(c.post(CHAT, json=chat(model=unknown, stream=False), headers=CODE))
        monkeypatch.delenv("PRONIS_CODE_MIN_PARAMS_B")
        monkeypatch.delenv("PRONIS_CODE_MIN_PARAMS_B", raising=False)
        capabilities_file.unlink()
        by_size = await within(c.post(CHAT, json=chat(model=unknown, stream=False), headers=CODE))
    assert refused.status_code == 422 and refused.json()["error"]["code"] == "model_not_cleared"
    assert other.status_code == 200 and cleared.status_code == 200 and by_size.status_code == 200


async def test_the_owners_file_clears_nemotron_for_code(
    owner, tiiny, llama, box_on, capabilities_file  # noqa: F811
):
    nano_only_box(tiiny)
    capabilities_file.write_text(json.dumps({"models": {NANO: ["code"]}}))
    async with talk(owner) as c:
        response = await within(c.post(
            CHAT, json=chat(model=boxes.ANY_LOCAL, stream=False), headers=CODE))
    assert response.status_code == 200 and len(chats_to_box(tiiny)) == 1


# -- who answered ---------------------------------------------------------------------


async def test_a_whole_answer_names_the_model_that_served_it(owner, tiiny, llama, box_on):  # noqa: F811
    async with talk(owner) as c:
        response = await within(c.post(
            CHAT, json=chat(model=boxes.ANY_LOCAL, stream=False), headers=OWNER))
    assert response.headers["x-pronis-answered-by"] == "Ornith-1.0-35B"


async def test_a_streamed_answer_names_the_model_that_served_it(
    owner, tiiny, llama, box_on, boxes_file  # noqa: F811
):
    boxes_file.unlink()  # no box: the card answers, and names its file, not its alias
    async with talk(owner) as c:
        response = await within(c.post(CHAT, json=chat(model="hai-local"),
                                       headers={**OWNER, "x-pronis-kind": "human"}))  # fmt: skip
    assert response.status_code == 200 and b"hi" in response.content
    assert response.headers["x-pronis-answered-by"] == "model-a"
