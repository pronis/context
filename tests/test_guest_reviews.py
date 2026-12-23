"""Anonymous guest reviews at the door: stored without the login, deleted after a day, flooded
at 600 an hour, answered only to the app's origins."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from context.guests import REVIEWS_PER_HOUR, Gate, create_guest_app
from context.own import OwnerDoor, Tailnet
from context.reviews import Reviews, valid
from tests.conftest import TOKEN

FRIEND = "friend@example"
LOGIN = {"tailscale-user-login": FRIEND}
APP = {"origin": "https://tauri.localhost"}
GOOD = {"question": "why is the sky blue", "answer": "Rayleigh scattering", "model": "m",
        "app_version": "1.0.11"}  # fmt: skip
SHARING = {"on": True, "models": ["model-a"], "guests": {FRIEND: {"daily_tokens": 100}}}


@pytest.fixture
def door(config, sharing_file, tmp_path):
    sharing_file.write_text(json.dumps(SHARING))
    model = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: pytest.fail("model hit")))
    cfg = replace(config, guest_reviews=str(tmp_path / "reviews.sqlite3"))
    owner = OwnerDoor(cfg, Gate(), model, None, Tailnet())
    return create_guest_app(cfg, Gate(), model, owner=owner)


def talk(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://ctx")


async def post(app, body=GOOD, headers=LOGIN | APP):
    async with talk(app) as c:
        return await c.post("/reviews", content=json.dumps(body), headers=headers)


def rows(tmp_path):
    path = tmp_path / "reviews.sqlite3"
    if not path.exists():  # opened by the first valid review
        return []
    with sqlite3.connect(path) as db:
        return db.execute("SELECT * FROM reviews").fetchall()


async def test_a_listed_guest_is_stored_and_the_login_is_nowhere_in_the_file(door, tmp_path):
    answer = await post(door)

    assert answer.status_code == 204
    assert answer.headers["access-control-allow-origin"] == APP["origin"]
    assert answer.headers["vary"] == "Origin"
    stored = rows(tmp_path)
    assert len(stored) == 1
    assert stored[0][:4] == tuple(GOOD.values())
    assert stored[0][4].endswith(":00:00+00:00")
    for part in tmp_path.glob("reviews.sqlite3*"):
        assert FRIEND.encode() not in part.read_bytes()
        assert b"example" not in part.read_bytes()


async def test_an_unlisted_login_is_refused_and_sharing_off_answers_503(door, sharing_file):
    other = {"tailscale-user-login": "stranger@example"}
    assert (await post(door, headers=other | APP)).status_code == 403
    assert (await post(door, headers=APP)).status_code == 401
    sharing_file.write_text(json.dumps(SHARING | {"on": False}))
    assert (await post(door)).status_code == 503


async def test_the_refusal_comes_before_the_body_is_read(door):
    async def body():
        pytest.fail("body read")
        yield b""

    async with talk(door) as c:
        answer = await c.post("/reviews", content=body(),
                              headers={"tailscale-user-login": "x@example"} | APP)  # fmt: skip
    assert answer.status_code == 403


async def test_a_foreign_origin_is_refused_and_no_origin_is_allowed(door):
    foreign = await post(door, headers=LOGIN | {"origin": "https://evil.example"})
    assert foreign.status_code == 403
    assert "access-control-allow-origin" not in foreign.headers
    plain = await post(door, headers=LOGIN)
    assert plain.status_code == 204
    assert "access-control-allow-origin" not in plain.headers


async def test_the_preflight_opens_only_to_the_app(door):
    async with talk(door) as c:
        for path in ("/reviews", "/reviews/owner"):
            ok = await c.options(path, headers=APP | {"access-control-request-method": "POST"})
            assert ok.status_code == 204
            assert ok.headers["access-control-allow-origin"] == APP["origin"]
            assert "content-type" in ok.headers["access-control-allow-headers"]
            bad = await c.options(path, headers={"origin": "https://evil.example"})
            assert bad.status_code == 403


@pytest.mark.parametrize("body", [
    "not json", "[]", {}, GOOD | {"extra": "x"}, GOOD | {"question": 3},
    GOOD | {"question": "q" * 32001}, GOOD | {"answer": "a" * 32001},
    GOOD | {"model": "m" * 201}, GOOD | {"app_version": "v" * 201},
    {k: v for k, v in GOOD.items() if k != "model"},
])
async def test_a_bad_body_is_400_and_nothing_is_stored(door, tmp_path, body):
    async with talk(door) as c:
        raw = body if isinstance(body, str) else json.dumps(body)
        answer = await c.post("/reviews", content=raw, headers=LOGIN | APP)
    assert answer.status_code == 400
    assert rows(tmp_path) == []


async def test_the_limits_themselves_are_accepted(door):
    top = {"question": "q" * 32000, "answer": "a" * 32000, "model": "m" * 200,
           "app_version": "v" * 200}  # fmt: skip
    assert (await post(door, top)).status_code == 204


def test_a_row_past_72_hours_is_gone_after_a_write_and_after_a_read(tmp_path):
    """A report is kept 72 hours (owner, 2026-12-23): long enough to read after a weekend."""
    store = Reviews(tmp_path / "r.sqlite3")
    now = datetime(2026, 11, 10, 18, 30, tzinfo=UTC)
    store.add(GOOD | {"question": "old"}, now - timedelta(hours=72, minutes=29))
    store.add(GOOD | {"question": "day old"}, now - timedelta(hours=30))
    # A write at `now` drops the one whose hour is 72 hours old, and keeps one a day old.
    store.add(GOOD | {"question": "new"}, now)
    assert sorted(r["question"] for r in store.read(now)) == ["day old", "new"]
    # A read alone drops what 72 hours have passed over since.
    assert [r["question"] for r in store.read(now + timedelta(hours=60))] == ["new"]
    assert store.read(now + timedelta(hours=72)) == []


def test_a_row_past_72_hours_is_gone_when_the_store_opens(tmp_path):
    path = tmp_path / "r.sqlite3"
    Reviews(path).add(GOOD, datetime.now(UTC) - timedelta(hours=74))
    Reviews(path)
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM reviews").fetchone() == (0,)


async def test_the_post_past_the_hourly_limit_is_429(door, tmp_path, monkeypatch):
    started = datetime.now(UTC)

    class Clock(datetime):  # the limit counts per clock hour, and a run can cross one
        @classmethod
        def now(cls, tz=None):
            return started

    monkeypatch.setattr("context.guests.datetime", Clock)
    assert REVIEWS_PER_HOUR == 600  # room for a guest's whole earlier history at once
    for _ in range(REVIEWS_PER_HOUR):
        assert (await post(door)).status_code == 204
    assert (await post(door)).status_code == 429
    assert len(rows(tmp_path)) == REVIEWS_PER_HOUR


def test_the_owner_read_orders_by_hour_then_shuffles_and_names_no_one(tmp_path):
    store = Reviews(tmp_path / "r.sqlite3")
    now = datetime.now(UTC)
    for i in range(30):
        store.add(GOOD | {"question": f"q{i:02}"}, now - timedelta(hours=2))
    store.add(GOOD | {"question": "late"}, now)
    seen = [store.read() for _ in range(5)]

    for read in seen:
        assert [r["question"] for r in read][-1] == "late"
        assert set(read[0]) == {
            "question", "answer", "model", "app_version", "conversation", "hour", "note",
            "flagged"}
        hours = [r["hour"] for r in read]
        assert hours == sorted(hours)
    # Thirty rows in one hour come back in insertion order every time only by a fluke.
    assert len({tuple(r["question"] for r in read) for read in seen}) > 1


async def test_the_owner_route_needs_the_surface_token(config, tmp_path):
    from context.app import create_app
    from context.auth import SURFACE

    cfg = replace(config, guest_reviews=str(tmp_path / "reviews.sqlite3"),
                  tokens={**config.tokens, SURFACE: "surface-secret"})  # fmt: skip
    Reviews(tmp_path / "reviews.sqlite3").add(GOOD)
    async with talk(create_app(cfg, httpx.AsyncClient())) as c:
        none = await c.get("/v1/guests/reviews")
        gateway = await c.get("/v1/guests/reviews", headers={"authorization": f"Bearer {TOKEN}"})
        cockpit = await c.get("/v1/guests/reviews",
                              headers={"authorization": "Bearer surface-secret"})  # fmt: skip
    assert (none.status_code, gateway.status_code, cockpit.status_code) == (401, 403, 200)
    got = cockpit.json()["reviews"]
    assert len(got) == 1
    assert (got[0]["note"], got[0]["flagged"]) == ("", None)
    assert "login" not in json.dumps(got).lower()


async def test_the_owner_route_names_the_first_word_of_the_display_name(
    door, tailnet_status
):
    tailnet_status.update({"Self": {"UserID": 1},
                           "User": {"1": {"LoginName": "o@example", "DisplayName": "Ann Lee"}}})
    async with talk(door) as c:
        asked = await c.get("/reviews/owner", headers=LOGIN | APP)
        stranger = await c.get("/reviews/owner",
                               headers={"tailscale-user-login": "s@example"} | APP)  # fmt: skip
    assert asked.json() == {"owner": "Ann"}
    assert asked.headers["access-control-allow-origin"] == APP["origin"]
    assert stranger.status_code == 403
    tailnet_status.clear()
    async with talk(door) as c:
        assert (await c.get("/reviews/owner", headers=LOGIN)).json() == {"owner": ""}


async def test_the_owner_himself_may_post_without_a_guest_listing(door, tailnet_status, tmp_path):
    tailnet_status.update({"Self": {"UserID": 1}, "User": {"1": {"LoginName": "o@example"}}})
    answer = await post(door, headers={"tailscale-user-login": "o@example"} | APP)
    assert answer.status_code == 204
    assert len(rows(tmp_path)) == 1


async def test_a_review_logs_nothing(door, caplog):
    caplog.set_level("DEBUG")
    await post(door)
    assert FRIEND not in caplog.text
    assert GOOD["question"] not in caplog.text


def test_an_expired_text_is_gone_from_the_file_bytes(tmp_path):
    path = tmp_path / "r.sqlite3"
    now = datetime(2026, 11, 10, 18, 30, tzinfo=UTC)
    store = Reviews(path)
    store.add(GOOD | {"question": "a-secret-question-" * 40}, now - timedelta(hours=74))
    store.add(GOOD, now)
    assert b"a-secret-question-" not in path.read_bytes()


CHAT = {"conversation": [{"role": "user", "content": "find me a train"},
                         {"role": "assistant", "content": "The 9:12 to Ghent"},
                         {"role": "user", "content": "that one was cancelled"},
                         {"role": "assistant", "content": "Then the 9:42"}],
        "model": "m", "app_version": "1.0.18"}  # fmt: skip


async def test_a_whole_chat_is_one_review_kept_in_order(door, tmp_path):
    assert (await post(door, CHAT)).status_code == 204

    stored = Reviews(tmp_path / "reviews.sqlite3").read()
    assert len(stored) == 1
    assert stored[0]["conversation"] == CHAT["conversation"]
    assert (stored[0]["question"], stored[0]["answer"]) == ("", "")
    assert (stored[0]["model"], stored[0]["app_version"]) == ("m", "1.0.18")
    assert FRIEND.encode() not in (tmp_path / "reviews.sqlite3").read_bytes()


async def test_a_question_and_answer_still_reads_with_an_empty_conversation(door, tmp_path):
    assert (await post(door)).status_code == 204
    assert Reviews(tmp_path / "reviews.sqlite3").read()[0]["conversation"] == []


@pytest.mark.parametrize("body", [
    CHAT | {"conversation": []},
    CHAT | {"conversation": "text"},
    CHAT | {"conversation": [{"role": "system", "content": "x"}]},
    CHAT | {"conversation": [{"role": "user", "content": 3}]},
    CHAT | {"conversation": [{"role": "user", "content": "x", "extra": 1}]},
    CHAT | {"conversation": [{"role": "user", "content": "x" * 32001}]},
    CHAT | {"conversation": [{"role": "user", "content": "x"}] * 401},
    CHAT | {"question": "q"},
    {k: v for k, v in CHAT.items() if k != "app_version"},
])
async def test_a_bad_chat_is_400_and_nothing_is_stored(door, tmp_path, body):
    assert (await post(door, body)).status_code == 400
    assert rows(tmp_path) == []


def test_a_store_made_before_chats_gains_the_column_and_keeps_its_rows(tmp_path):
    path = tmp_path / "r.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE reviews (question TEXT NOT NULL, answer TEXT NOT NULL,"
                   " model TEXT NOT NULL, app_version TEXT NOT NULL, hour TEXT NOT NULL)")
        hour = datetime.now(UTC).replace(minute=0, second=0, microsecond=0).isoformat()
        db.execute("INSERT INTO reviews VALUES ('q', 'a', 'm', 'v', ?)", (hour,))
    store = Reviews(path)
    assert store.read()[0]["question"] == "q"
    store.add(valid(CHAT))
    assert [r["conversation"] for r in store.read()].count(CHAT["conversation"]) == 1


CHAT_BODY = {"conversation": [{"role": "user", "content": "q"},
                              {"role": "assistant", "content": "a"}],
             "model": "m", "app_version": "1.0.19"}  # fmt: skip


def test_an_old_1_0_18_chat_body_is_still_valid_and_has_no_note():
    old = {k: v for k, v in CHAT_BODY.items() if k != "app_version"} | {"app_version": "1.0.18"}
    row = valid(old)
    assert row is not None and row["note"] == "" and row["flagged"] is None
    assert valid(GOOD) is not None  # the question and answer form too


@pytest.mark.parametrize(
    "extra",
    [{"note": "x" * 2001}, {"note": 5}, {"flagged": 0}, {"flagged": 2}, {"flagged": -1},
     {"flagged": True}, {"flagged": "1"}, {"flagged": None}],
)  # fmt: skip
def test_a_note_or_flag_that_breaks_the_contract_is_refused(extra):
    # flagged 0 is the user turn, 2 is past the end
    assert valid(CHAT_BODY | extra) is None


def test_a_note_and_a_flag_on_an_answer_are_valid_and_the_question_form_takes_neither():
    assert valid(CHAT_BODY | {"note": "x" * 2000, "flagged": 1}) is not None
    assert valid(CHAT_BODY | {"note": ""}) is not None
    assert valid(GOOD | {"note": "n"}) is None


def test_the_note_and_the_flag_are_stored_and_read_and_old_rows_read_empty(tmp_path):
    path = tmp_path / "reviews.sqlite3"
    with sqlite3.connect(path) as db:  # a file made by 1.0.18: no note, no flagged
        db.execute("CREATE TABLE reviews (question TEXT NOT NULL, answer TEXT NOT NULL,"
                   " model TEXT NOT NULL, app_version TEXT NOT NULL, hour TEXT NOT NULL,"
                   " conversation TEXT NOT NULL DEFAULT '')")  # fmt: skip
        db.execute("INSERT INTO reviews VALUES ('q', 'a', 'm', 'v', ?, '')",
                   (datetime.now(UTC).replace(minute=0, second=0, microsecond=0).isoformat(),))
    store = Reviews(path)
    store.add(valid(CHAT_BODY | {"note": "wrong", "flagged": 1}))
    by_note = {r["note"]: r["flagged"] for r in store.read()}
    assert by_note == {"": None, "wrong": 1}


async def test_the_door_stores_a_noted_chat_and_the_owner_route_returns_it(door, tmp_path):
    answer = await post(door, CHAT_BODY | {"note": "it lied", "flagged": 1})
    assert answer.status_code == 204
    (stored,) = Reviews(tmp_path / "reviews.sqlite3").read()
    assert (stored["note"], stored["flagged"]) == ("it lied", 1)
    assert (await post(door, CHAT_BODY | {"flagged": 0})).status_code == 400
