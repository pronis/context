"""Pictures for the owner's own engine on a laptop whose Tiiny hangs off another of his nodes:
this proxy's `POST /v1/images/generations` asks that node's door, which draws for him first."""

from __future__ import annotations

import base64
import json

import pytest

import tests.test_own_boxes as own
from tests.test_box_images import GENERATE, IMAGES, PNG, ZIMAGE, DrawingTiiny
from tests.test_guest_door import talk, within
from tests.test_own_boxes import OWNER, tiiny_not_here

mine, net, tailnet, their_door, their_model, theirs = (
    own.mine, own.net, own.tailnet, own.their_door, own.their_model, own.theirs)


@pytest.fixture
def tiiny(boxes_file, tmp_path) -> DrawingTiiny:
    """The drawing Tiiny on `hai`'s USB link (boxes.json is one file for both machines)."""
    boxes_file.write_text(json.dumps({"boxes": {"tiiny": {"url": "http://172.16.7.177"}}}))
    (tmp_path / "credentials").mkdir(exist_ok=True)
    (tmp_path / "credentials" / "box-tiiny").write_text("box-key-for-the-fake-tiiny\n")
    return DrawingTiiny()


def drawn(tiiny: DrawingTiiny) -> list:
    return [r for r in tiiny.seen if r.url.path == GENERATE]


async def test_a_picture_is_drawn_by_the_tiiny_on_the_owners_other_box(mine, net, tiiny):
    tiiny_not_here(net)
    tiiny.run(ZIMAGE)
    async with talk(mine) as c:
        response = await within(c.post(IMAGES, headers=OWNER, json={"prompt": "a cat"}))
    assert response.status_code == 200, response.text
    assert base64.b64decode(response.json()["data"][0]["b64_json"]) == PNG
    (sent,) = drawn(tiiny)
    assert (json.loads(sent.content)["model"], json.loads(sent.content)["prompt"]) == (
        ZIMAGE, "a cat")


async def test_no_box_that_draws_anywhere_says_so(mine, net, tiiny, tailnet):
    tiiny_not_here(net)
    tailnet["Peer"]["a"]["Online"] = False  # `hai`, the node holding the Tiiny
    async with talk(mine) as c:
        response = await within(c.post(IMAGES, headers=OWNER, json={"prompt": "a cat"}))
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "no_image_box"
    assert "no AI box that draws pictures is reachable" in response.json()["error"]["message"]
    assert not drawn(tiiny)


async def test_an_oversized_request_never_leaves_this_box(mine, net, tiiny):
    tiiny_not_here(net)
    async with talk(mine) as c:
        response = await within(c.post(IMAGES, headers=OWNER,
                                       content=b'{"prompt": "' + b"x" * 20000 + b'"}'))  # fmt: skip
    assert response.status_code == 413
    assert not drawn(tiiny)
