""""Best" (pronis D.200): the sort checked by code, the pick among cleared reachable models,
the owner's ranking, and the cloud only under his policy and never for a turn kept local."""

from __future__ import annotations

import json

import httpx
import pytest

from context.app import create_app
from context.route import FALLBACK, Candidate, choose, sorted_as
from tests.conftest import TOKEN

TIINY_35B = Candidate("box/tiiny/Qwen/Qwen3.6-35B-A3B", loaded=True, where="tiiny")
TIINY_27B = Candidate("box/tiiny/qwen3-27b", loaded=False, where="tiiny")
LUCY = Candidate("box/tiiny/lucy-128k", loaded=True, where="tiiny")
CARD = Candidate("own-local", loaded=True, where="this computer", size=4.0)
FLEET = [TIINY_35B, TIINY_27B, LUCY, CARD]
CLOUD = "deepseek/deepseek-v4.1-flash"


@pytest.mark.parametrize("kind, weight", [("poetry", "light"), ("human", "huge"), (None, None),
                                          ("Human", "light"), (["code"], "heavy")])
def test_a_sort_outside_the_fixed_words_falls_back_to_the_safe_side(kind, weight):
    assert sorted_as(kind, weight) == FALLBACK == ("human", "heavy")


def test_light_takes_the_largest_cleared_model_already_loaded():
    # The owner, 2026-12-12: quality before speed until too slow to use; a load is the wait.
    picked = choose("human", "light", FLEET)
    assert picked.model == TIINY_35B.model and "largest cleared, loaded" in picked.reason


def test_light_prefers_a_loaded_model_over_a_larger_one_that_must_load():
    assert choose("human", "light", [TIINY_27B, CARD]).model == CARD.model


def test_heavy_takes_the_largest_cleared_model():
    picked = choose("human", "heavy", FLEET)
    assert picked.model == TIINY_35B.model and picked.reason.startswith("human · heavy: ")


def test_only_cleared_models_are_picked():
    # Lucy is research only and the 4B card is human and memory only (modeltier's table).
    assert choose("research", "light", [LUCY, CARD]).model == LUCY.model
    assert choose("code", "light", [LUCY, CARD], cloud_model=None).model is None


def test_the_owners_ranking_wins_and_a_name_alone_finds_its_model():
    picked = choose("human", "light", FLEET, prefer=["gone-model", "qwen3-27b"])
    assert picked.model == TIINY_27B.model and "your ranking" in picked.reason


def test_a_battery_arm_name_finds_the_card_while_that_file_is_loaded():
    """The battery's proposed order names a laptop model as `gguf/<stem>`; the card's candidate
    is `own-local`, so only the stem it has loaded can match it (review, 2026-12-13)."""
    card = Candidate("own-local", loaded=True, where="this computer", size=4.0,
                     stem="Qwen3.5-4B-Q4_K_M")
    picked = choose("human", "light", [TIINY_35B, card], prefer=["gguf/qwen3.5-4b-q4_k_m"])
    assert picked.model == "own-local" and "your ranking" in picked.reason
    other = Candidate("own-local", loaded=True, where="this computer", size=4.0, stem="Lucy-Q8_0")
    assert "your ranking" not in choose("human", "light", [TIINY_35B, other],
                                        prefer=["gguf/Qwen3.5-4B-Q4_K_M"]).reason


def test_the_card_is_cleared_as_the_file_it_has_loaded(capabilities_file):
    """Clearance follows the GGUF the card runs, as its size does: under `own-local` the card read
    as the 4B table row, so a loaded 9B was never cleared for research (review, 2026-12-13)."""
    card = Candidate("own-local", loaded=True, where="this computer", size=9.0,
                     stem="Qwen3.5-9B-Q4_K_M")
    picked = choose("research", "light", [card], prefer=["gguf/Qwen3.5-9B-Q4_K_M"])
    assert picked.model == "own-local" and "your ranking" in picked.reason


def test_a_ranked_model_not_cleared_for_the_kind_is_passed_over():
    assert choose("code", "heavy", FLEET, prefer=["lucy-128k"]).model == TIINY_35B.model


def test_fallback_reaches_the_cloud_only_when_no_local_model_is_cleared():
    assert not choose("human", "heavy", FLEET, cloud_model=CLOUD).cloud
    picked = choose("code", "heavy", [LUCY, CARD], cloud_model=CLOUD)
    assert (picked.model, picked.cloud) == (CLOUD, True)


def test_a_turn_kept_local_never_reaches_the_cloud():
    for why in ("privacy mode", "this talk read your notes"):
        picked = choose("code", "heavy", [LUCY, CARD], local_only=why, cloud_model=CLOUD,
                        policy="ranked", prefer=["cloud/x/y"])
        assert picked.model is None and not picked.cloud and why in picked.reason


def test_never_keeps_the_cloud_out_and_ranked_takes_a_cloud_entry_in_its_turn():
    assert choose("code", "heavy", [CARD], policy="never", cloud_model=CLOUD).model is None
    ranked = choose("human", "light", FLEET, policy="ranked", prefer=["cloud/x/y", "own-local"],
                    cloud_slugs=("x/y",))
    assert (ranked.model, ranked.cloud) == ("x/y", True)
    fallback = choose("human", "light", FLEET, policy="fallback", prefer=["cloud/x/y"])
    assert fallback.model == TIINY_35B.model


def test_a_talk_keeps_its_last_model_while_the_kind_holds_and_the_weight_does_not_rise():
    last = (TIINY_35B.model, "human", "heavy")
    kept = choose("human", "light", FLEET, last=last)
    assert kept.model == TIINY_35B.model and "kept from the last turn" in kept.reason
    assert choose("human", "heavy", FLEET, last=last).model == TIINY_35B.model


@pytest.mark.parametrize("kind, weight, last", [
    ("research", "light", (TIINY_35B.model, "human", "light")),  # the kind changed
    ("human", "heavy", (CARD.model, "human", "light")),  # the weight rose
    ("human", "light", ("box/tiiny/gone", "human", "light")),  # no longer reachable
    ("code", "light", (LUCY.model, "code", "light")),  # not cleared for the kind
    ("human", "light", ("box/tiiny/x", "human")),  # not a (model, kind, weight)
])
def test_the_last_model_is_dropped_when_the_turn_needs_another(kind, weight, last):
    assert "kept from the last turn" not in choose(kind, weight, FLEET, last=last).reason


def test_the_owners_ranking_does_not_unseat_a_kept_model_but_the_cloud_never_sticks():
    last = (TIINY_35B.model, "human", "light")
    assert choose("human", "light", FLEET, prefer=["own-local"], last=last).model == TIINY_35B.model
    assert choose("human", "light", [CARD], last=(CLOUD, "human", "light")).model == "own-local"


# ---- the endpoint, in process: no box, this card only --------------------------------------


@pytest.fixture
async def route(config, upstream):
    app = create_app(config, httpx.AsyncClient(transport=upstream))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url="http://ctx") as client:
        async def ask(body, token=TOKEN):
            return await client.post("/v1/route", json=body,
                                     headers={"authorization": f"Bearer {token}"})
        yield ask


async def test_the_endpoint_needs_a_token(route):
    assert (await route({"kind": "human", "weight": "light"}, token="wrong")).status_code == 401


async def test_the_endpoint_names_the_card_for_a_kind_it_is_cleared_for(route):
    answer = (await route({"kind": "human", "weight": "light"})).json()
    assert answer["model"] == "own-local" and answer["kind"] == "human" and not answer["cloud"]
    assert answer["reason"].startswith("human · light: own-local on this computer")


async def test_the_endpoint_falls_back_on_a_garbage_sort_and_reads_the_owners_ranking(
        route, capabilities_file):  # fmt: skip
    capabilities_file.write_text(json.dumps({"prefer": {"human/heavy": ["own-local"]}}))
    answer = (await route({"kind": "vibes", "weight": 3})).json()
    assert (answer["kind"], answer["weight"]) == ("human", "heavy")
    assert "your ranking" in answer["reason"]


async def test_the_endpoint_keeps_a_turn_the_caller_marks_local(route):
    answer = (await route({"kind": "code", "weight": "heavy", "local_only": "notes read"})).json()
    assert answer["model"] is None and "kept local (notes read)" in answer["reason"]


async def test_the_endpoint_sorts_the_text_when_the_caller_names_no_kind(route):
    answer = (await route({"text": "how do I squash two git commits?"})).json()
    assert (answer["kind"], answer["weight"], answer["sorted_by"]) == ("code", "light", "rules")
    named = (await route({"kind": "human", "weight": "light", "text": "fix my git"})).json()
    assert (named["kind"], named["sorted_by"]) == ("human", "caller")


async def test_the_endpoint_keeps_the_last_model_the_caller_names(route):
    last = {"model": "own-local", "kind": "human", "weight": "heavy"}
    answer = (await route({"kind": "human", "weight": "light", "last": last})).json()
    assert answer["model"] == "own-local" and "kept from the last turn" in answer["reason"]
    garbage = (await route({"kind": "human", "weight": "light", "last": "own-local"})).json()
    assert "kept" not in garbage["reason"]


async def test_the_endpoint_refuses_a_body_that_is_not_an_object(route):
    assert (await route([1, 2])).status_code == 400


def test_a_ranked_cloud_entry_needs_a_configured_pass_through_slug():
    ranked = dict(policy="ranked", prefer=["cloud/x/y", "cloud/" + CLOUD])
    # Not served by the pass-through lane (or no cloud lane at all): skipped, local answers.
    for slugs in ((), ("other/model",)):
        assert choose("human", "light", FLEET, cloud_slugs=slugs, **ranked).model == TIINY_35B.model
    picked = choose("human", "light", FLEET, cloud_slugs=(CLOUD,), **ranked)
    assert (picked.model, picked.cloud) == (CLOUD, True)


def test_an_unknown_policy_keeps_the_cloud_out():
    assert choose("code", "heavy", [CARD], policy="yolo", cloud_model=CLOUD).model is None
    assert choose("code", "heavy", [CARD], policy="", cloud_model=CLOUD).cloud  # unset: default


async def test_the_endpoint_reads_an_unknown_cloud_policy_as_never(route, capabilities_file):
    capabilities_file.write_text(json.dumps({"routing": {"cloud": "yolo"}}))
    answer = (await route({"kind": "code", "weight": "heavy"})).json()
    assert answer["model"] is None and not answer["cloud"]


async def test_the_endpoint_skips_a_ranked_cloud_slug_the_lane_does_not_serve(
        route, capabilities_file):  # fmt: skip
    capabilities_file.write_text(json.dumps({"routing": {"cloud": "ranked"},
                                             "prefer": {"human/light": ["cloud/not/served"]}}))
    answer = (await route({"kind": "human", "weight": "light"})).json()
    assert answer["model"] == "own-local" and not answer["cloud"]
