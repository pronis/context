"""The guest door's `POST /mcp`: the owner's pages lent read-only, only the categories he lists,
skill pages answered with their whole SKILL.md, and nothing of the page's frontmatter."""

from __future__ import annotations

import json

import httpx
import pytest

from context import guest_pages
from context.guest_pages import DEFAULT_PAGES, categories_of
from context.guests import Gate, create_guest_app, read_sharing
from context.memory import memoryfield
from tests.support.fake_embedder import embed

MCP = "/mcp"
LOGIN = {"tailscale-user-login": "friend@github"}
SHARING = {
    "on": True,
    "models": ["model-a"],
    "guests": {"friend@github": {"daily_tokens": 100}},
}
SKILL_MD = "---\nname: meeting-notes\n---\n\n# Meeting notes\n\nThe whole method, step by step.\n"


@pytest.fixture
def sharing(sharing_file):
    def write(**changes) -> None:
        sharing_file.write_text(json.dumps({**SHARING, **changes}))

    write()
    return write


@pytest.fixture
def field(tmp_path):
    shared = tmp_path / "shared"
    (shared / ".git").mkdir(parents=True)
    skill = shared / "plugins" / "hai-write" / "skills" / "meeting-notes"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(SKILL_MD)
    mf = memoryfield.MemoryField(tmp_path / "pages", embed, shared_root=shared)
    mf._commit = lambda *_: True  # no git in a test
    mf.write(
        "Turn a transcript into minutes with decisions and actions.",
        metadata={
            "title": "skill: meeting-notes",
            "category": "skills/hai-write",
            "skill_name": "meeting-notes",
            "generated_by": "skill_library_seed",
        },
    )
    mf.write(
        "The owner's private machine notes: never for a guest.",
        metadata={"title": "minutes of the machine", "category": "seams/engine",
                  "generated_by": "test"},
    )  # fmt: skip
    yield mf
    mf.close()


@pytest.fixture
def door(config, field):
    model = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: pytest.fail("model hit")))
    return create_guest_app(config, Gate(), model, pages_field=lambda: field)


def talk(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://ctx")


def rpc(request_id, method, **params) -> dict:
    return {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}


def call(request_id, name, **arguments) -> dict:
    return rpc(request_id, "tools/call", name=name, arguments=arguments)


def page_id(field, category) -> str:
    [found] = [
        p for p in map(field.read, field.page_ids()) if p.frontmatter["category"] == category
    ]
    return found.page_id


async def test_a_guest_lists_two_read_only_tools_and_searches_only_the_lent_pages(
    door, sharing, field
):
    async with talk(door) as guest:
        init = await guest.post(MCP, headers=LOGIN, json=rpc(1, "initialize"))
        note = await guest.post(
            MCP, headers=LOGIN, json={"jsonrpc": "2.0", "method": "notifications/initialized"}
        )
        tools = await guest.post(MCP, headers=LOGIN, json=rpc(2, "tools/list"))
        found = await guest.post(MCP, headers=LOGIN, json=call(3, "pages_search", query="minutes"))

    assert init.json()["result"]["serverInfo"]["name"] == "owner-pages"
    assert note.status_code == 202
    # The pages' two read-only tools, then the lent research (`test_guest_research.py`).
    assert [t["name"] for t in tools.json()["result"]["tools"]] == [
        "pages_search", "pages_read", "research"
    ]  # fmt: skip
    text = found.json()["result"]["content"][0]["text"]
    assert page_id(field, "skills/hai-write") in text
    # Both pages say "minutes"; the one outside the lent categories never comes back.
    assert page_id(field, "seams/engine") not in text and "machine" not in text


async def test_reading_a_skill_page_gives_the_whole_skill_and_no_frontmatter(door, sharing, field):
    async with talk(door) as guest:
        answer = await guest.post(
            MCP,
            headers=LOGIN,
            json=call(1, "pages_read", page_id=page_id(field, "skills/hai-write")),
        )
    result = answer.json()["result"]
    assert result["isError"] is False and result["content"][0]["text"] == SKILL_MD


async def test_a_page_outside_the_lent_categories_reads_as_absent(door, sharing, field):
    hidden = page_id(field, "seams/engine")
    async with talk(door) as guest:
        answer = await guest.post(MCP, headers=LOGIN, json=call(1, "pages_read", page_id=hidden))
        climb = await guest.post(
            MCP, headers=LOGIN, json=call(2, "pages_read", page_id="../../etc/passwd")
        )
        write = await guest.post(
            MCP, headers=LOGIN, json=call(3, "memory_write", content="x", title="y")
        )
    for reply in (answer, climb, write):
        result = reply.json()["result"]
        assert result["isError"] is True
        assert "private" not in result["content"][0]["text"]
    assert field.page_ids() and len(field.page_ids()) == 2  # nothing was written


async def test_the_door_checks_come_first(door, sharing, field):
    async with talk(door) as guest:
        stranger = await guest.post(
            MCP, headers={"tailscale-user-login": "nobody@github"}, json=rpc(1, "tools/list")
        )
        anonymous = await guest.post(MCP, json=rpc(1, "tools/list"))
        listing = await guest.get(MCP, headers=LOGIN)
        sharing(pages=[], research=False)
        off = await guest.post(MCP, headers=LOGIN, json=rpc(1, "tools/list"))
        sharing(on=False)
        closed = await guest.post(MCP, headers=LOGIN, json=rpc(1, "tools/list"))
    assert (stranger.status_code, anonymous.status_code) == (403, 401)
    assert listing.status_code == 404
    # Nothing lent still lists the reader, for the app's guides.
    assert [t["name"] for t in off.json()["result"]["tools"]] == ["pages_read"]
    assert closed.status_code == 503


async def test_no_memoryfield_lends_nothing(config, sharing):
    model = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: pytest.fail("model hit")))
    app = create_guest_app(config, Gate(), model, pages_field=lambda: None)
    async with talk(app) as guest:
        answer = await guest.post(MCP, headers=LOGIN, json=call(1, "pages_search", query="x"))
    result = answer.json()["result"]
    assert result["isError"] is True and "no pages" in result["content"][0]["text"]


def test_the_lent_categories_default_to_the_skills_and_fail_closed(sharing_file):
    assert categories_of(None) == DEFAULT_PAGES == (
        "skills/write", "skills/think", "skills/research")
    assert categories_of("skills") == ()
    assert categories_of(["skills/hai-write", 3, "", "../seams"]) == ("skills/hai-write", "seams")
    sharing_file.write_text(json.dumps({**SHARING, "pages": ["skills/hai-think"]}))
    assert read_sharing().pages == ("skills/hai-think",)


async def test_a_guest_reads_the_app_guides_in_english_text_even_with_no_pages_lent(
    door, sharing, field
):
    sharing(pages=[])
    async with talk(door) as guest:

        async def read(page: str) -> httpx.Response:
            return await guest.post(MCP, headers=LOGIN, json=call(1, "pages_read", page_id=page))

        tools = await guest.post(MCP, headers=LOGIN, json=rpc(1, "tools/list"))
        guide = await read("guide-guest-app")
        borrowed = await read("guide-borrowed-ai")
        skill = await read(page_id(field, "skills/hai-write"))
    listed = {t["name"]: t for t in tools.json()["result"]["tools"]}
    # With no pages lent, reading still serves the guides, and its description names them.
    assert "pages_search" not in listed
    assert "guide-guest-app" in listed["pages_read"]["description"]
    text = guide.json()["result"]["content"][0]["text"]
    assert guide.json()["result"]["isError"] is False
    assert "When something goes wrong" in text and "Quand ça ne marche pas" not in text
    assert "<span" not in text and "<div" not in text and "function(" not in text
    assert len(borrowed.json()["result"]["content"][0]["text"]) > 1000
    assert skill.json()["result"]["isError"] is True  # the lent pages stay off


@pytest.mark.parametrize("filed", ["skills/hai-write", "skills/write"])
@pytest.mark.parametrize("lent_as", ["skills/hai-write", "skills/write"])
def test_a_lent_kit_page_matches_whichever_spelling_the_page_and_the_owner_use(
    tmp_path, filed, lent_as
):
    mf = memoryfield.MemoryField(tmp_path / "pages", embed)
    try:
        page = mf.write("Turn a transcript into minutes.", metadata={
            "title": "skill: meeting-notes", "category": filed, "generated_by": "test"})
        assert guest_pages.lent(page, (lent_as,))
        assert page.page_id in guest_pages.search(mf, (lent_as,), {"query": "minutes"})
        assert not guest_pages.lent(page, ("skills/hai-think",))
    finally:
        mf.close()
