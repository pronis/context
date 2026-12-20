"""The guest door's web search: the host's SearXNG lent to the guest list, under a daily cap,
with nothing of the query kept."""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import replace
from urllib.parse import parse_qs

import httpx
import pytest

from context import guest_research
from context.guests import (
    DEFAULT_DAILY_SEARCHES,
    LOGIN_HEADER,
    MAX_QUERY_CHARS,
    Gate,
    create_guest_app,
    read_sharing,
    search_params,
)

SEARCH = "/v1/search"
LOGIN = {"tailscale-user-login": "friend@github"}
PROBE = "probe-query-nobody-may-keep-7f3a"
SHARING = {
    "on": True,
    "models": ["model-a"],
    "guests": {"friend@github": {"daily_tokens": 100}},
}
ANSWER = {
    "query": "x",
    "number_of_results": 2,
    "results": [
        {"title": "A page", "url": "https://example.org/a", "content": "summary a",
         "engine": "duckduckgo", "parsed_url": ["https", "example.org"]},
        {"title": "No address", "url": "javascript:alert(1)", "content": "dropped"},
    ],
    "infoboxes": [{"infobox": "kept on the host"}],
    "unresponsive_engines": [],
}  # fmt: skip


class SearXNG(httpx.AsyncBaseTransport):
    """A SearXNG that records the form bodies it was sent."""

    def __init__(self, status: int = 200, answer: dict | None = None) -> None:
        self.status = status
        self.answer = ANSWER if answer is None else answer
        self.forms: list[dict[str, list[str]]] = []
        self.urls: list[str] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        request.read()
        self.urls.append(str(request.url))
        self.forms.append(parse_qs(request.content.decode()))
        return httpx.Response(self.status, json=self.answer)


@pytest.fixture
def searx() -> SearXNG:
    return SearXNG()


@pytest.fixture
def sharing(sharing_file):
    def write(**changes) -> None:
        sharing_file.write_text(json.dumps({**SHARING, **changes}))

    write()
    return write


@pytest.fixture
def door(config, searx):
    configured = replace(config, searxng="http://searx.invalid:18711")
    # The model's client is never reached by a search: a transport that fails proves it.
    model = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: pytest.fail("model hit")))
    return create_guest_app(configured, Gate(), model, httpx.AsyncClient(transport=searx))


def talk(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://ctx")


async def test_a_guest_gets_cited_results_and_nothing_else(door, sharing, searx):
    async with talk(door) as guest:
        answer = await guest.get(SEARCH, headers=LOGIN, params={"q": "grant deadlines"})

    assert answer.status_code == 200
    assert answer.json() == {
        "query": "grant deadlines",
        "results": [{"title": "A page", "url": "https://example.org/a", "content": "summary a"}],
    }
    assert searx.urls == ["http://searx.invalid:18711/search"]
    assert searx.forms == [{"q": ["grant deadlines"], "format": ["json"]}]


async def test_only_query_language_and_page_reach_searxng(door, sharing, searx):
    asked = {"q": "x", "language": "fr-BE", "pageno": "2", "format": "html", "engines": "google",
             "categories": "files", "time_range": "day", "image_proxy": "true"}  # fmt: skip
    async with talk(door) as guest:
        answer = await guest.get(SEARCH, headers=LOGIN, params=asked)

    assert answer.status_code == 200
    assert searx.forms == [
        {"q": ["x"], "format": ["json"], "language": ["fr-BE"], "pageno": ["2"]}
    ]


@pytest.mark.parametrize(
    ("language", "page"),
    [("fr;rm -rf", "two"), ("x" * 30, "0"), ("en", "11"), ("en", "-1"), ("en", "2.5")],
)
def test_a_malformed_language_or_page_is_dropped_not_passed(language, page):
    params = search_params({"q": "x", "language": language, "pageno": page})

    assert params is not None
    assert params.get("language") in (None, "en")
    assert "pageno" not in params


@pytest.mark.parametrize(
    ("typed", "sent"),
    [("!g cats", "cats"), ("cats !yt", "cats"), ("!!g cats", "cats"), ("a !w b !!ddg c", "a b c"),
     ("!g\t!images  cats", "cats"), ("wow! cats", "wow! cats"), ("it's 5!x", "it's 5!x"),
     ("cats and dogs", "cats and dogs"), ("python != operator", "python != operator"),
     ("a !== b", "a !== b"), ("!!!g cats", "cats")],
)
def test_a_searxng_bang_is_dropped_from_a_guests_query(typed, sent):

    assert search_params({"q": typed})["q"] == sent


@pytest.mark.parametrize("q", ["!g", "!!w !yt", "  !w  "])
async def test_a_query_of_nothing_but_bangs_is_refused(door, sharing, searx, q):
    async with talk(door) as guest:
        answer = await guest.get(SEARCH, headers=LOGIN, params={"q": q})

    assert answer.status_code == 400
    assert searx.forms == []


@pytest.mark.parametrize("q", ["", "   ", "x" * (MAX_QUERY_CHARS + 1)])
async def test_an_empty_or_oversized_query_is_refused(door, sharing, searx, q):
    async with talk(door) as guest:
        answer = await guest.get(SEARCH, headers=LOGIN, params={"q": q})

    assert answer.status_code == 400
    assert searx.forms == []


async def test_a_non_guest_and_no_identity_are_refused(door, sharing, searx):
    async with talk(door) as stranger:
        no_login = await stranger.get(SEARCH, params={"q": "x"})
        other = await stranger.get(SEARCH, headers={"tailscale-user-login": "x@y"},
                                   params={"q": "x"})  # fmt: skip

    assert (no_login.status_code, other.status_code) == (401, 403)
    assert searx.forms == []


async def test_sharing_off_means_no_search(door, sharing, searx):
    sharing(on=False)
    async with talk(door) as guest:
        answer = await guest.get(SEARCH, headers=LOGIN, params={"q": "x"})

    assert answer.status_code == 503
    assert searx.forms == []


async def test_a_spent_daily_cap_is_429_and_reaches_nothing(door, sharing, searx):
    sharing(daily_searches=2)
    async with talk(door) as guest:
        codes = [(await guest.get(SEARCH, headers=LOGIN, params={"q": f"q{n}"})).status_code
                 for n in range(3)]  # fmt: skip

    assert codes == [200, 200, 429]
    assert len(searx.forms) == 2
    assert door.state.usage.report()["friend@github"]["today"]["searches"] == 2


# A stand-in for `research search`: records its argv and SearXNG variable, then answers.
FAKE_SEARCH = """
import json, os, sys
record, hits = sys.argv[1], json.loads(sys.argv[2])
with open(record, "a") as out:
    out.write(json.dumps({"argv": sys.argv[3:],
                          "searxng": os.environ.get("PRONIS_RESEARCH_SEARXNG_URL")}) + "\\n")
print(json.dumps({"results": hits}))
"""
FALLBACK_HITS = [
    {"title": "RTBF Info", "url": "https://www.rtbf.be/info", "snippet": "actualité"},
    {"title": "Not a page", "url": "file:///etc/passwd", "snippet": "dropped"},
]


@pytest.fixture
def fallback(tmp_path, monkeypatch):
    """The door's ddgs fallback, run as the fake `research search`; `.calls()` its runs."""
    monkeypatch.setenv("PRONIS_RESEARCH_SEARXNG_URL", "http://searx.invalid:18711")
    script, record = tmp_path / "fake_search.py", tmp_path / "searches.jsonl"
    script.write_text(FAKE_SEARCH)

    def researcher(hits: list[dict] = FALLBACK_HITS) -> guest_research.Researcher:
        base = [sys.executable, str(script), str(record), json.dumps(hits)]
        return guest_research.Researcher("http://127.0.0.1:18710", LOGIN_HEADER, base)

    def calls() -> list[dict]:
        return [json.loads(x) for x in record.read_text().splitlines()] if record.exists() else []

    researcher.calls = calls
    return researcher


def door_with(config, searx: SearXNG, researcher) -> object:
    return create_guest_app(replace(config, searxng="http://searx.invalid:18711"), Gate(),
                            httpx.AsyncClient(), httpx.AsyncClient(transport=searx),
                            researcher=researcher)  # fmt: skip


@pytest.mark.parametrize("searx", [SearXNG(status=502), SearXNG(answer={"results": []})],
                         ids=["searxng-down", "searxng-empty"])  # fmt: skip
async def test_searxng_down_or_empty_falls_back_to_the_researchs_search(
    config, sharing, searx, fallback
):
    async with talk(door_with(config, searx, fallback())) as guest:
        answer = await guest.get(SEARCH, headers=LOGIN, params={"q": "-actualités"})

    assert answer.status_code == 200
    assert answer.json() == {
        "query": "-actualités",
        "results": [
            {"title": "RTBF Info", "url": "https://www.rtbf.be/info", "content": "actualité"}
        ],
    }
    # SearXNG was just tried, so the fallback must not try it again before ddgs.
    assert fallback.calls() == [
        {"argv": ["search", "--max-results", "10", "--", "-actualités"], "searxng": None}
    ]


async def test_an_empty_later_page_is_the_end_of_the_results_not_a_fallback(
    config, sharing, fallback
):
    searx = SearXNG(answer={"results": []})
    async with talk(door_with(config, searx, fallback())) as guest:
        answer = await guest.get(SEARCH, headers=LOGIN, params={"q": "x", "pageno": "2"})

    assert (answer.status_code, answer.json()["results"]) == (200, [])
    assert fallback.calls() == []


async def test_a_failing_service_still_counts_against_the_cap(config, sharing, fallback):
    broken = SearXNG(status=500)
    app = door_with(config, broken, fallback(hits=[]))
    sharing(daily_searches=1)
    async with talk(app) as guest:
        first = await guest.get(SEARCH, headers=LOGIN, params={"q": "x"})
        second = await guest.get(SEARCH, headers=LOGIN, params={"q": "x"})

    assert (first.status_code, second.status_code) == (502, 429)


async def test_no_searxng_configured_offers_no_search(config, sharing):
    app = create_guest_app(replace(config, searxng=""), Gate(), httpx.AsyncClient())
    async with talk(app) as guest:
        answer = await guest.get(SEARCH, headers=LOGIN, params={"q": "x"})

    assert answer.status_code == 503
    assert answer.json()["error"]["type"] == "search_off"


async def test_post_to_search_is_not_a_route(door, sharing, searx):
    async with talk(door) as guest:
        answer = await guest.post(SEARCH, headers=LOGIN, data={"q": "x"})

    assert answer.status_code == 404
    assert searx.forms == []


async def test_the_query_is_in_no_log_and_not_on_disk(door, sharing, searx, config, caplog):
    caplog.set_level(logging.DEBUG)
    async with talk(door) as guest:
        answer = await guest.get(SEARCH, headers=LOGIN, params={"q": PROBE})

    assert answer.status_code == 200
    assert searx.forms and searx.forms[0]["q"] == [PROBE]  # it did travel, so absence means kept
    assert caplog.records, "the capture saw nothing at all, so its silence proves nothing"
    # The test's own client logs the URL it asked for; nothing on the door's side may.
    door_side = [r for r in caplog.records if not r.getMessage().startswith("HTTP Request: GET http://ctx/")]
    assert door_side, "the door's own search request was not seen in the capture"
    assert not [r for r in door_side if PROBE in r.getMessage()]
    assert PROBE not in searx.urls[0]
    on_disk = b"".join(p.read_bytes() for p in config.db_path.parent.glob("transcripts.sqlite3*"))
    assert on_disk
    assert PROBE.encode() not in on_disk


def test_the_daily_search_cap_defaults_and_ignores_nonsense(sharing_file):
    sharing_file.write_text(json.dumps({**SHARING, "daily_searches": "lots"}))
    assert read_sharing().daily_searches == DEFAULT_DAILY_SEARCHES
    sharing_file.write_text(json.dumps({**SHARING, "daily_searches": 5}))
    assert read_sharing().daily_searches == 5
