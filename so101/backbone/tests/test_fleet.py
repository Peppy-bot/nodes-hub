"""The start of the servers that move or stop the robot at the first fleet
listing, ordered by the event loop alone: the harness tests see when a
server answers, and this sees that none runs before the listing. And the
feedbacks of the follow of the fleet that the backbone hands on."""

import asyncio

from conftest import HALTER, fleet_change
from control_core_py.halt import Change, HaltGate, HaltReading, Listing, Lost

from so101_backbone import fleet

# Enough turns of the event loop for every ready task to run up to its next
# wait.
SETTLE_YIELDS = 10


async def settle() -> None:
    for _ in range(SETTLE_YIELDS):
        await asyncio.sleep(0)


class Token:
    """A cancellation token that the test cancels, as the node's stop
    cancels the node's."""

    def __init__(self) -> None:
        self._cancelled = asyncio.Event()

    def is_cancelled(self) -> bool:
        return self._cancelled.is_set()

    async def cancelled(self) -> None:
        await self._cancelled.wait()

    def cancel(self) -> None:
        self._cancelled.set()


async def test_the_servers_run_from_the_first_fleet_listing_until_the_node_stops():
    gate = HaltGate()
    token = Token()
    running = []
    ended = []

    async def server(name: str) -> None:
        running.append(name)
        try:
            await asyncio.Event().wait()
        finally:
            ended.append(name)

    serving = asyncio.create_task(
        fleet.serve_once_listed(token, gate, lambda: [server("moves"), server("stop")])
    )
    # A loss of the feed before the first listing starts nothing.
    gate.follow(Lost())
    await settle()
    assert running == []

    # The first listing starts every server, a listing of a halted stack
    # too: the servers refuse the goals themselves.
    gate.follow(Listing(HaltReading(1, "peppy-cli")))
    await settle()
    assert running == ["moves", "stop"]

    token.cancel()
    await settle()
    assert serving.done() and sorted(ended) == ["moves", "stop"]


async def test_a_node_that_stops_before_its_first_listing_starts_no_server():
    token = Token()
    started = []

    def servers():
        started.append("servers")
        return []

    serving = asyncio.create_task(fleet.serve_once_listed(token, HaltGate(), servers))
    await settle()
    token.cancel()
    await settle()
    assert serving.done() and started == []


def test_a_change_robot_leases_does_not_name_is_logged_and_changes_nothing(capsys):
    followed = []
    fleet.hand_on(fleet_change("teleport", 2, HALTER), followed.append)
    assert followed == []
    logged = capsys.readouterr().out
    assert "the follow of the fleet: fleet change 'teleport' is none of robot_leases'" in logged

    # The change after it is handed on.
    fleet.hand_on(fleet_change("halt_start", 3, HALTER), followed.append)
    assert followed == [Change(HaltReading(3, HALTER))]
