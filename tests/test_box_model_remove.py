"""`DELETE /v1/boxes/{name}/models/{id}`: the cockpit removes an installed model from a Tiiny,
and every refusal the box itself would not make (it answers 200 for an id it never had)."""

from __future__ import annotations

import asyncio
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


async def test_requests_at_the_box_leave_an_idle_model_removable(owner, tiiny, box_on):  # noqa: F811
    gate = owner.state.boxes.gate("tiiny")
    tickets = [gate.enqueue_guest("someone"), gate.enqueue_guest("someone")]
    try:
        response = await remove(owner)
    finally:
        for t in tickets:
            gate.leave(t)
    assert response.status_code == 200, response.text
    assert len(tiiny.deleted) == 1


async def test_the_remove_waits_for_the_request_on_the_box(owner, tiiny, box_on):  # noqa: F811
    pace = owner.state.boxes.gate("tiiny").pace
    held = await pace.take()  # a chat or a load is on the box
    async with talk(owner) as c:
        pending = asyncio.ensure_future(c.delete(f"{URL}{QWEN}", headers=COCKPIT))
        await asyncio.sleep(0.2)
        assert not pending.done() and tiiny.deleted == []
        held()
        response = await within(pending)
    assert response.status_code == 200 and len(tiiny.deleted) == 1


async def test_a_declared_job_naming_no_models_blocks_every_remove(owner, tiiny, box_on):  # noqa: F811
    owner.state.boxes.gate("tiiny").declare_busy(time.time() + 600, "bench")
    response = await remove(owner)
    error = response.json()["error"]
    assert response.status_code == 409 and error["code"] == "box_busy"
    assert error["message"] == (f"a job declared tiiny busy and may need {QWEN}; "
                                "remove it once the job ends")
    assert tiiny.deleted == []


async def test_a_declared_job_blocks_only_the_models_it_named(owner, tiiny, box_on):  # noqa: F811
    gate = owner.state.boxes.gate("tiiny")
    gate.declare_busy(time.time() + 600, "bench", [QWEN])
    response = await remove(owner)
    assert response.status_code == 409 and response.json()["error"]["code"] == "box_busy"
    gate.declare_busy(time.time() + 600, "bench", ["Ornith-1.0-35B"])
    response = await remove(owner)
    assert response.status_code == 200, response.text
    assert len(tiiny.deleted) == 1


async def test_an_expired_declaration_blocks_nothing(owner, tiiny, box_on):  # noqa: F811
    gate = owner.state.boxes.gate("tiiny")
    gate.declare_busy(time.time() + 600, "bench")
    gate._busy_until = time.time() - 1  # its end has passed
    assert (await remove(owner)).status_code == 200


async def test_a_box_refusal_is_502_with_its_status(owner, tiiny, box_on):  # noqa: F811
    tiiny.delete_status = 500
    response = await remove(owner)
    assert response.status_code == 502 and response.json()["error"]["code"] == "box_refused"
    assert "500" in response.json()["error"]["message"]
