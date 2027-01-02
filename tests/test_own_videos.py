"""Videos for the owner's own engine on a laptop whose Tiiny hangs off another of his nodes:
this proxy's `POST /v1/videos/generations` asks that node's door, which makes them for him."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

import tests.test_own_boxes as own
from tests.test_box_images import IMAGES
from tests.test_box_videos import MP4, VIDEOS, WAN, FilmingTiiny, made
from tests.test_guest_door import talk, within
from tests.test_own_boxes import OWNER, tiiny_not_here

mine, net, tailnet, their_door, their_model, theirs = (
    own.mine, own.net, own.tailnet, own.their_door, own.their_model, own.theirs)


@pytest.fixture
def config(config):
    return replace(config, video_timeout_s=4.0, video_poll_s=0.01, video_media_cache_s=0.0)


@pytest.fixture
def tiiny(boxes_file, tmp_path) -> FilmingTiiny:
    boxes_file.write_text(json.dumps({"boxes": {"tiiny": {"url": "http://172.16.7.177"}}}))
    (tmp_path / "credentials").mkdir(exist_ok=True)
    (tmp_path / "credentials" / "box-tiiny").write_text("box-key-for-the-fake-tiiny\n")
    return FilmingTiiny()


async def test_a_video_is_made_by_the_tiiny_on_the_owners_other_box(mine, net, tiiny):
    tiiny_not_here(net)
    tiiny.run(WAN)
    async with talk(mine) as c:
        response = await within(c.post(VIDEOS, headers=OWNER, json={"prompt": "a boat"}))
    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == "video/mp4"
    assert response.content == MP4
    assert json.loads(made(tiiny)[0].content)["prompt"] == "a boat"


async def test_no_box_that_films_anywhere_says_so(mine, net, tiiny, tailnet):
    tiiny_not_here(net)
    tailnet["Peer"]["a"]["Online"] = False
    async with talk(mine) as c:
        response = await within(c.post(VIDEOS, headers=OWNER, json={"prompt": "a boat"}))
    # The box here is in boxes.json: its own answer says why nothing films, not "not plugged in".
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "box_unreachable"
    assert not made(tiiny)


async def test_an_oversized_video_request_never_leaves_this_box(mine, net, tiiny):
    tiiny_not_here(net)
    async with talk(mine) as c:
        response = await within(c.post(VIDEOS, headers=OWNER,
                                       content=b'{"prompt": "' + b"x" * 20000 + b'"}'))  # fmt: skip
    assert response.status_code == 413
    assert not made(tiiny)


async def test_pictures_pass_through_to_the_other_nodes_door_unchanged(mine, net, tiiny):
    from tests.test_pictures import png, uri

    tiiny_not_here(net)
    tiiny.run(WAN)
    first = uri(png(64, 64))
    async with talk(mine) as c:
        response = await within(c.post(VIDEOS, headers=OWNER, json={
            "prompt": "a boat", "image": first, "size": "832x480"}))
    assert response.status_code == 200, response.text
    assert json.loads(made(tiiny)[0].content)["image"] == first


async def test_an_oversized_picture_never_leaves_this_box(mine, net, tiiny):
    tiiny_not_here(net)
    async with talk(mine) as c:
        response = await within(c.post(VIDEOS, headers=OWNER,
                                       content=b"x" * (60 * 1024 * 1024)))
    assert response.status_code == 413
    assert not made(tiiny)


@pytest.mark.parametrize("route", [VIDEOS, IMAGES])
async def test_the_other_nodes_route_reads_a_chunked_body_only_up_to_its_cap(mine, net, tiiny,
                                                                              route):
    from tests.test_box_videos import chunked

    tiiny_not_here(net)
    sent: list = []
    async with talk(mine) as c:
        response = await within(c.post(route, headers=OWNER, content=chunked(40, 1 << 20, sent)))
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "too_large"
    assert len(sent) < 40  # the server stopped reading at the cap


@pytest.mark.parametrize("route", [VIDEOS, IMAGES])
async def test_the_other_nodes_route_refuses_a_length_that_is_no_number(mine, net, tiiny, route):
    tiiny_not_here(net)
    async with talk(mine) as c:
        response = await within(c.post(route, headers={**OWNER, "content-length": "lots"},
                                       content=b"{}"))
    assert response.status_code == 400


@pytest.mark.parametrize("route", [VIDEOS, IMAGES])
async def test_a_listed_model_with_no_sharing_note_is_not_a_crash(mine, net, tiiny, route,
                                                                  monkeypatch):
    import context.own

    async def bare(self):
        return [{"id": "shared/hai/box/tiiny/some-model", "owned_by": "hai"}]

    monkeypatch.setattr(context.own.OwnLane, "models", bare)
    tiiny_not_here(net)
    async with talk(mine) as c:
        response = await within(c.post(route, headers=OWNER, json={"prompt": "a boat"}))
    # nobody holds a box: a picture says so, a video says what the box here said
    assert (response.status_code, response.json()["error"]["code"]) in (
        (404, "no_image_box"), (503, "box_unreachable"))


async def test_the_other_node_says_whether_the_video_has_music(mine, net, tiiny, monkeypatch):
    import context.boxes as boxes

    async def scored(self, film, *args, **kwargs):
        film.headers[boxes.MUSIC_HEADER] = "added"
        return film

    monkeypatch.setattr(boxes, "_holds", lambda rows, model: True)
    monkeypatch.setattr(boxes, "FFMPEG", "true")  # any program: nothing is mixed here
    monkeypatch.setattr(boxes.BoxLane, "_scored", scored)
    tiiny_not_here(net)
    tiiny.run(WAN)
    async with talk(mine) as c:
        response = await within(c.post(VIDEOS, headers=OWNER, json={"prompt": "a boat"}))
    assert response.status_code == 200 and response.headers[boxes.MUSIC_HEADER] == "added"
