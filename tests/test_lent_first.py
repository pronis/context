"""`shared/any`'s order (remotes.lent_first): an own box free now, a friend free now, an own
box, a friend; a box's load read over all its rows (owner, 2026-11-26)."""

from __future__ import annotations

from context.remotes import lent_first

AHEAD = "2999-01-01T00:00:00Z"


def own(ident: str, waiting: int = 0, until: str = "", available: bool = True) -> dict:
    load = {"loaded": True, "waiting": waiting, **({"busy_until": until} if until else {})}
    return {"id": f"shared/hai/{ident}", "owned_by": "hai", "pronis_load": load,
            "pronis_shared": {"remote": "hai", "own": True, "available": available}}


def friend(name: str, model: str, waiting: int = 0, until: str = "") -> dict:
    load = {"loaded": True, "waiting": waiting, **({"busy_until": until} if until else {})}
    return {"id": f"shared/{name}/{model}", "owned_by": name, "pronis_load": load,
            "pronis_shared": {"remote": name, "available": True}}


def picked(*listed: dict) -> str | None:
    found = lent_first(list(listed))
    return found and found["id"]


def test_the_owners_free_box_comes_first_by_its_local():
    assert picked(friend("friend", "m"), own("box/tiiny/Q"), own("local")) == "shared/hai/local"


def test_a_busy_box_of_the_owners_gives_way_to_a_free_friend():
    # The card is idle but its Tiiny runs a declared job: one box, so the box is busy.
    assert picked(own("local"), own("box/tiiny/Q", waiting=1, until=AHEAD),
                  friend("friend", "m")) == "shared/friend/m"  # fmt: skip
    assert picked(own("local", waiting=2), friend("friend", "m")) == "shared/friend/m"


def test_a_free_friend_is_taken_before_a_busy_one():
    assert picked(friend("friend", "m", waiting=1), friend("eve", "n")) == "shared/eve/n"


def test_when_everyone_is_busy_the_owners_box_is_the_last_resort():
    got = picked(friend("friend", "m", until=AHEAD), own("local", waiting=1))
    assert got == "shared/hai/local"
    both_busy = picked(friend("friend", "m", waiting=1), friend("eve", "n", waiting=1))
    assert both_busy == "shared/friend/m"


def test_nothing_lent_is_none_and_an_own_box_without_its_local_is_not_picked():
    assert picked() is None
    lent = friend("friend", "m", waiting=1)
    assert picked(own("local", available=False), lent) == "shared/friend/m"
    assert picked(own("box/tiiny/Q")) is None  # an older door with no `local` row
