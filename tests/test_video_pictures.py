"""A video that starts from a picture: `image` and `last_frame` on `POST /v1/videos/generations`."""

# ruff: noqa: F811  (the imported fixtures are named in the signatures)
from __future__ import annotations

import json
from dataclasses import replace

import pytest

import context.boxes
import tests.test_box_lane as lane
from tests.test_box_images import OWNER_LOGIN
from tests.test_box_videos import (  # noqa: F401  (fixtures)
    LOGIN,
    MP4,
    NO_INPUTS,
    VIDEOS,
    WAN,
    FilmingTiiny,
    filmed,
    made,
    own_door,
    released,
    sharing,
    talk,
    tiiny,
    within,
)  # fmt: skip
from tests.test_pictures import jpeg, png, uri, webp_lossy

box_on, door, llama, owner = lane.box_on, lane.door, lane.llama, lane.owner
CANVASES = [{"width": w, "height": h} for w, h in
            [(1280, 704), (704, 1280), (832, 480), (480, 832), (640, 640), (512, 512)]]
LIMIT = 20_000
ONE_PICTURE = "This video model starts from one picture; it cannot take an end picture."


@pytest.fixture
def config(config):
    return replace(config, video_timeout_s=4.0, video_poll_s=0.01, video_image_max_bytes=LIMIT,
                   video_media_cache_s=0.0)


async def film(own_door, tiiny: FilmingTiiny, **body):
    tiiny.run(WAN)
    async with talk(own_door) as c:
        return await within(c.post(VIDEOS, headers=OWNER_LOGIN, json={"prompt": "a boat", **body}))


async def test_a_picture_is_forwarded_to_the_box_as_given(owner, own_door, tiiny, box_on):
    first, last = uri(png(832, 480)), uri(jpeg(832, 480), "jpeg")
    tiiny.info_more = {"inputs": {"media_combinations": [["image"], ["image", "last_frame"]]}}
    response = await film(own_door, tiiny, image=first, last_frame=last, size="832x480")
    assert response.status_code == 200 and response.content == MP4
    sent = json.loads(made(tiiny)[0].content)
    assert (sent["image"], sent["last_frame"], sent["size"]) == (first, last, "832x480")
    released(owner)


async def test_no_picture_sends_no_picture_fields(owner, own_door, tiiny, box_on):
    await film(own_door, tiiny)
    sent = json.loads(made(tiiny)[0].content)
    assert "image" not in sent and "last_frame" not in sent


@pytest.mark.parametrize(
    ("image", "status", "sentence"),
    [
        ("https://example.com/a.png", 400,
         "`image` must be a data:image/png, jpeg or webp;base64, URI"),
        ("data:image/gif;base64,AAAA", 400,
         "`image` must be a data:image/png, jpeg or webp;base64, URI"),
        ("data:image/png;base64,%%%%", 400, "`image` is not valid base64"),
        (uri(png(8, 8), "webp"), 400, "`image` is not a webp picture, whatever its type says"),
        (uri(png(3000, 3000)), 413, f"`image` is over {LIMIT} bytes"),
    ],
)  # fmt: skip
async def test_a_bad_picture_is_refused_before_a_job_starts(owner, own_door, tiiny, box_on,
                                                            image, status, sentence):
    response = await film(own_door, tiiny, image=image)
    assert response.status_code == status
    assert response.json()["error"]["message"] == sentence
    assert response.json()["error"]["code"] == ("too_large" if status == 413 else "invalid_request")
    assert not made(tiiny)
    released(owner)


async def test_a_picture_with_a_huge_side_is_refused_before_a_job_starts(owner, own_door, tiiny,
                                                                         box_on):
    from tests.test_pictures import png_header

    response = await film(own_door, tiiny, image=uri(png_header(60000, 60000)))
    assert response.status_code == 400
    assert "8192" in response.json()["error"]["message"]
    assert not made(tiiny)
    released(owner)


async def test_a_request_over_the_body_cap_is_too_large(owner, own_door, tiiny, box_on):
    tiiny.run(WAN)
    async with talk(own_door) as c:
        response = await within(c.post(VIDEOS, headers=OWNER_LOGIN, content=b"x" * 200_000))
    assert response.status_code == 413 and not made(tiiny)


async def test_two_pictures_at_the_limit_fit_the_body_cap(owner, own_door, tiiny, box_on):
    tiiny.canvases = CANVASES
    tiiny.info_more = {"conditioning": {"max_keyframes": 2}}
    pad = png(40, 40)
    pad = pad[:-12] + b"\x00" * (LIMIT - 10 - len(pad)) + pad[-12:]  # a PNG at about the limit
    assert LIMIT - 100 < len(pad) <= LIMIT
    response = await film(own_door, tiiny, image=uri(pad), last_frame=uri(pad), size="640x640")
    assert response.status_code == 200, response.text


async def test_a_non_string_picture_is_refused(owner, own_door, tiiny, box_on):
    response = await film(own_door, tiiny, image=["data:image/png;base64,AA"])
    assert response.status_code == 400 and not made(tiiny)


@pytest.mark.parametrize(
    "info",
    [
        {},  # no sign of a second picture
        {"inputs": {"media_combinations": [["image"]]}},
        {"inputs": {"media_combinations": ["image", "text"]}},
        {"conditioning": {"max_keyframes": 1}},
        {"inputs": {"media_combinations": [[], ["image"]]}, "max_keyframes": 1},  # Wan2.2
        {"inputs": {"media_combinations": "image"}, "conditioning": {"max_keyframes": "two"}},
    ],
)  # fmt: skip
async def test_an_end_picture_is_refused_unless_the_box_model_allows_it(
        owner, own_door, tiiny, box_on, info):
    tiiny.info_more = info
    response = await film(own_door, tiiny, image=uri(png(64, 64)), last_frame=uri(png(64, 64)))
    assert response.status_code == 400
    assert response.json()["error"]["message"] == ONE_PICTURE
    assert response.json()["error"]["code"] == "invalid_request"
    assert not made(tiiny)
    released(owner)


async def test_an_end_picture_is_refused_when_the_info_cannot_be_read(owner, own_door, tiiny,
                                                                      box_on):
    tiiny.info_down = True
    response = await film(own_door, tiiny, image=uri(png(64, 64)), last_frame=uri(png(64, 64)))
    assert response.status_code == 400 and response.json()["error"]["message"] == ONE_PICTURE


@pytest.mark.parametrize(
    "info",
    [
        {"inputs": {"media_combinations": [["image", "last_frame"]]}},
        {"inputs": {"media_combinations": ["text", "image+last_frame"]}},
        {"inputs": {"media_combinations": [["first_frame", "last_frame"]]}},
        {"conditioning": {"max_keyframes": 2}},
        {"inputs": {"media_combinations": [[], ["image"]]}, "max_keyframes": 2},
    ],
)  # fmt: skip
async def test_an_end_picture_goes_through_when_the_box_model_allows_it(
        owner, own_door, tiiny, box_on, info):
    tiiny.info_more = info
    tiiny.canvases = CANVASES
    response = await film(own_door, tiiny, image=uri(png(64, 64)), last_frame=uri(png(64, 64)),
                          size="640x640")
    assert response.status_code == 200, response.text
    assert "last_frame" in json.loads(made(tiiny)[0].content)


@pytest.mark.parametrize(
    ("picture", "canvas"),
    [
        ((600, 900), "480x832"),  # portrait
        ((1920, 1080), "1280x704"),  # landscape
        ((1000, 1000), "640x640"),  # square: the larger of 640 and 512
        ((900, 600), "832x480"),  # 3:2 sits nearer 1.73 than 1.82
    ],
)  # fmt: skip
async def test_a_picture_with_no_size_picks_the_canvas_of_its_aspect(
        owner, own_door, tiiny, box_on, picture, canvas):
    tiiny.canvases = CANVASES
    response = await film(own_door, tiiny, image=uri(png(*picture)))
    assert response.status_code == 200, response.text
    assert json.loads(made(tiiny)[0].content)["size"] == canvas


async def test_a_tie_in_aspect_takes_the_larger_area(owner, own_door, tiiny, box_on):
    tiiny.canvases = [{"width": 512, "height": 512}, {"width": 640, "height": 640}]
    response = await film(own_door, tiiny, image=uri(webp_lossy(100, 100), "webp"))
    assert response.status_code == 200, response.text
    assert json.loads(made(tiiny)[0].content)["size"] == "640x640"


async def test_a_canvas_over_the_area_cap_is_not_picked(owner, own_door, tiiny, box_on):
    tiiny.canvases = [{"width": 1920, "height": 1088}, {"width": 832, "height": 480}]
    await film(own_door, tiiny, image=uri(png(1920, 1080)))
    assert json.loads(made(tiiny)[0].content)["size"] == "832x480"


async def test_a_given_size_is_kept_whatever_the_picture(owner, own_door, tiiny, box_on):
    tiiny.canvases = CANVASES
    await film(own_door, tiiny, image=uri(png(600, 900)), size="832x480")
    assert json.loads(made(tiiny)[0].content)["size"] == "832x480"


async def test_with_no_readable_canvases_the_default_size_stands(owner, own_door, tiiny, box_on):
    tiiny.canvases = "none"
    await film(own_door, tiiny, image=uri(png(600, 900)))
    assert json.loads(made(tiiny)[0].content)["size"] == "1280x704"


async def test_a_guest_may_start_from_a_picture(door, filmed, tiiny):
    async with talk(door) as g:
        response = await within(g.post(VIDEOS, headers=LOGIN, json={
            "prompt": "x", "image": uri(png(64, 64))}))
    assert response.status_code == 200, response.text
    assert json.loads(made(tiiny)[0].content)["image"].startswith("data:image/png")


async def test_the_listing_says_which_pictures_the_model_takes(owner, own_door, tiiny, box_on):
    async def inputs():
        async with talk(own_door) as c:
            body = (await within(c.get("/v1/models", headers=OWNER_LOGIN))).json()
        return body["media"]["video"]["inputs"]

    tiiny.run(WAN)
    assert await inputs() == {"first_frame": True, "last_frame": False}  # no restriction listed
    tiiny.info_more = {"inputs": {"media_combinations": [["text"]]}}
    assert await inputs() == NO_INPUTS
    tiiny.info_more = {"inputs": {"media_combinations": [["image"], ["image", "last_frame"]]}}
    assert await inputs() == {"first_frame": True, "last_frame": True}
    tiiny.info_more = {"conditioning": {"max_keyframes": 2}}
    assert await inputs() == {"first_frame": True, "last_frame": True}
    tiiny.info_down = True
    assert await inputs() == NO_INPUTS


async def test_a_picture_on_a_cold_box_starts_the_model_then_reads_its_canvases(
        owner, own_door, tiiny, box_on, monkeypatch):
    """Info is readable only while the model runs: start it, read the info, then pick the canvas."""
    tiiny.canvases = [{"width": 704, "height": 1280}, {"width": 1280, "height": 704}]
    tiiny.info_more = {"inputs": {"media_combinations": [["image"], ["image", "last_frame"]]}}
    monkeypatch.setattr(context.boxes, "LOAD_POLL_S", 0.01)  # the start is part of the budget
    assert WAN not in [r["model_id"] for r in tiiny.running]  # cold
    async with talk(own_door) as c:
        response = await within(c.post(VIDEOS, headers=OWNER_LOGIN, json={
            "prompt": "a boat", "image": uri(png(480, 832)), "last_frame": uri(png(480, 832))}))
    assert response.status_code == 200, response.text
    assert json.loads(made(tiiny)[0].content)["size"] == "704x1280"  # portrait, not the default
    paths = [r.url.path for r in tiiny.seen]
    start = next(i for i, p in enumerate(paths) if p.endswith("/launch"))
    reads = [i for i, p in enumerate(paths) if p == "/v1/video/info"]
    assert reads[0] < start < reads[-1] < paths.index("/v1/videos")
    released(owner)


@pytest.mark.parametrize(
    ("canvases", "picture", "canvas"),
    [
        ([(1344, 768)], None, "1344x768"),  # SANA-Video 2.5 makes this one alone
        ([(1344, 768)], (600, 900), "1344x768"),
        ([(768, 1344), (1344, 768)], None, "1344x768"),
        ([(832, 480), (1280, 704)], None, "1280x704"),  # the default, when it is made
    ],
)  # fmt: skip
async def test_a_request_with_no_size_takes_one_the_model_makes(
        owner, own_door, tiiny, box_on, canvases, picture, canvas):
    tiiny.canvases = [{"width": w, "height": h} for w, h in canvases]
    response = await film(own_door, tiiny, **({"image": uri(png(*picture))} if picture else {}))
    assert response.status_code == 200, response.text
    assert json.loads(made(tiiny)[0].content)["size"] == canvas


async def test_a_size_over_the_largest_canvas_is_refused(owner, own_door, tiiny, box_on):
    response = await film(own_door, tiiny, size="1360x768")
    assert response.status_code == 400 and made(tiiny) == []
