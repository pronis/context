"""`DELETE /v1/boxes/{name}/models/{id}`: the cockpit removes an installed model from a Tiiny,
and every refusal the box itself would not make (it answers 200 for an id it never had)."""

from __future__ import annotations

import time

import httpx
import pytest

from tests.test_box_lane import (  # noqa: F401  (fixtures)
    COCKPIT,
    KEY,
    OWNER,
    QWEN,
    Tiiny,
    box_on,
    llama,
    owner,
)
from tests.test_guest_door import talk, within

SIZE = 21_000_000_000
URL = "/v1/boxes/tiiny/models/"


class RemovingTiiny(Tiiny):
    """The Tiiny's catalogue as probed (`status`, `total_size`) and its `DELETE`."""

    def __init__(self) -> None:
        super().__init__()
        self.deleted: list[httpx.Request] = []
        self.delete_status = 200
        self.installed = [
            {"id": QWEN, "type": "main", "status": "downloaded", "total_size": SIZE},
            {"id": "Ornith-1.0-35B", "type": "main", "status": "running", "total_size": 1},
        ]

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE":
            request.read()
            self.seen.append(request)
            self.deleted.append(request)
            return httpx.Response(self.delete_status, json={"message": "deleted"})
        return await super().handle_async_request(request)


@pytest.fixture
def tiiny() -> RemovingTiiny:
    return RemovingTiiny()


async def remove(owner, model=QWEN, headers=COCKPIT, name="tiiny"):  # noqa: F811
    async with talk(owner) as c:
        return await within(c.delete(f"/v1/boxes/{name}/models/{model}", headers=headers))


async def test_the_cockpit_removes_a_model_by_its_quoted_id(owner, tiiny, box_on):  # noqa: F811
    response = await remove(owner)
    assert response.status_code == 200, response.text
    assert response.json() == {"removed": QWEN, "box": "tiiny", "freed_bytes": SIZE}
    assert [r.url.raw_path for r in tiiny.deleted] == [b"/api/v1/models/Qwen%2FQwen3-8B"]
    assert tiiny.deleted[0].headers["authorization"] == f"Bearer {KEY}"


@pytest.mark.parametrize(("headers", "status"), [({}, 401), ({"authorization": "Bearer x"}, 401),
                                                 (OWNER, 403)])
async def test_only_the_cockpit_may_remove(owner, tiiny, box_on, headers, status):  # noqa: F811
    assert (await remove(owner, headers=headers)).status_code == status
    assert tiiny.deleted == []


async def test_an_unknown_box_is_404(owner, tiiny, box_on):  # noqa: F811
    response = await remove(owner, name="nowhere")
    assert response.status_code == 404 and response.json()["error"]["code"] == "box_not_found"


async def test_a_model_the_box_does_not_list_is_404_and_never_deleted(owner, tiiny, box_on):  # noqa: F811
    response = await remove(owner, model="Never-Had-1B")
    assert response.status_code == 404 and response.json()["error"]["code"] == "model_not_found"
    assert tiiny.deleted == []


async def test_a_running_model_is_409(owner, tiiny, box_on):  # noqa: F811
    response = await remove(owner, model="Ornith-1.0-35B")
    assert response.status_code == 409 and response.json()["error"]["code"] == "model_running"
    assert "load another model" in response.json()["error"]["message"]
    assert tiiny.deleted == []


async def test_a_queued_request_makes_the_box_busy(owner, tiiny, box_on):  # noqa: F811
    gate = owner.state.boxes.gate("tiiny")
    tickets = [gate.enqueue_guest("someone"), gate.enqueue_guest("someone")]
    try:
        response = await remove(owner)
    finally:
        for t in tickets:
            gate.leave(t)
    error = response.json()["error"]
    assert response.status_code == 409 and error["code"] == "box_busy"
    assert "someone" not in error["message"] and "1 running, 1 waiting" in error["message"]
    assert tiiny.deleted == []


async def test_a_declared_busy_until_makes_the_box_busy(owner, tiiny, box_on):  # noqa: F811
    owner.state.boxes.gate("tiiny").declare_busy(time.time() + 600, "bench")
    response = await remove(owner)
    assert response.status_code == 409 and response.json()["error"]["code"] == "box_busy"
    assert tiiny.deleted == []


async def test_a_box_refusal_is_502_with_its_status(owner, tiiny, box_on):  # noqa: F811
    tiiny.delete_status = 500
    response = await remove(owner)
    assert response.status_code == 502 and response.json()["error"]["code"] == "box_refused"
    assert "500" in response.json()["error"]["message"]
