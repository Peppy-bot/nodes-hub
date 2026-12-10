"""Fleet against fakes of the generated clients of robot_leases: the lease
goal, the changes goal, the documents, take, release, check_move and the
watches of a task's lease."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from task_director.fleet import Fleet, FleetLost, Refused, Unanswered

ME = ("task_director_inst", "cn-local")


def listing(*, halted=False, halted_by="", leases=(), documents=()) -> SimpleNamespace:
    """A listing as the generated clients give it: robot alpha with two instances."""
    instance = lambda name: SimpleNamespace(name=name, instance=f"alpha_{name}", core_node="cn-local")  # noqa: E731
    pin = lambda name, sha, *names: SimpleNamespace(name=name, tag="v1", sha256=sha, instances=list(names))  # noqa: E731
    robot = SimpleNamespace(
        name="alpha",
        software="running",
        instances=[instance("backbone_inst"), instance("chest")],
        contracts=[pin("limb_motion", "sha-limb", "backbone_inst"), pin("rgbd_camera", "sha-rgbd", "chest")],
    )
    return SimpleNamespace(
        halted=halted,
        halted_by=halted_by,
        robots=[robot],
        leases=[SimpleNamespace(robot=robot, holder=holder, holder_core_node=core, name=name, open=False) for robot, holder, core, name in leases],
        documents=[SimpleNamespace(sha256=sha, document=text) for sha, text in documents],
    )


class Failure(Exception):
    def __init__(self, kind: str, message: str):
        super().__init__(f"{kind}: {message}")
        self.kind = SimpleNamespace(value=kind)
        self.message = message


class Feed:
    """A goal of the daemon: its admission, and the feedback the test pushes."""

    def __init__(self, accepted=True, refusal=None):
        self.accepted = accepted
        self.refusal = refusal
        self.queue: asyncio.Queue = asyncio.Queue()
        self.cancelled = False

    async def on_next_feedback_message(self):
        item = await self.queue.get()
        if isinstance(item, Exception):
            raise item
        return item

    async def cancel_goal(self, timeout):
        self.cancelled = True
        self.queue.put_nowait(RuntimeError("the goal ended"))


class Daemon:
    """The generated modules of the fleet link, served by one fake daemon."""

    def __init__(self):
        self.listing = listing()
        self.calls: list[tuple] = []
        self.answers: dict[str, object] = {}
        self.lease_goals: list[Feed] = []
        self.changes_goals: list[Feed] = []
        self.lease_admission = Feed()

        def service(name: str, has_request: bool = True):
            async def poll(runner, daemon, *args):
                request, timeout = (args[0], args[1]) if has_request else (None, args[0])
                self.calls.append((name, request))
                answer = self.answers.get(name)
                if isinstance(answer, Exception):
                    raise answer
                if name == "list":
                    return SimpleNamespace(data=self.listing)
                return answer

            return SimpleNamespace(poll=poll, Request=SimpleNamespace, Failure=Failure, bound_producer=lambda runner: "daemon")

        def action(goals: list[Feed], first: Feed | None = None):
            async def fire_goal(runner, daemon, timeout):
                feed = first if (first is not None and not goals) else Feed()
                goals.append(feed)
                return feed

            return SimpleNamespace(ActionHandle=SimpleNamespace(fire_goal=fire_goal))

        self.modules = SimpleNamespace(
            list=service("list", has_request=False),
            contract=service("contract"),
            take=service("take"),
            release=service("release"),
            check_move=service("check_move"),
            changes=action(self.changes_goals),
            lease=action(self.lease_goals, self.lease_admission),
        )


def runner() -> SimpleNamespace:
    return SimpleNamespace(bound_instance_id=lambda: ME[0], bound_core_node=lambda: ME[1])


async def started(daemon: Daemon) -> tuple[Fleet, list[asyncio.Task]]:
    fleet = Fleet(runner(), daemon.modules, retry_s=0.0)
    return fleet, await fleet.start()


async def stop(fleet: Fleet, tasks: list[asyncio.Task]) -> None:
    await fleet.close()
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


async def settle() -> None:
    for _ in range(20):
        await asyncio.sleep(0)


async def test_start_fires_the_lease_goal_and_reads_the_listing() -> None:
    daemon = Daemon()
    fleet, tasks = await started(daemon)
    assert len(daemon.lease_goals) == 1 and fleet.listing.robot("alpha").name == "alpha"
    robot = fleet.listing.robot("alpha")
    assert [(instance.instance, sha) for instance, sha in robot.implementers("rgbd_camera", "v1")] == [("alpha_chest", "sha-rgbd")]
    assert robot.implementers("rgbd_camera", "v2") == []
    await stop(fleet, tasks)
    assert daemon.lease_goals[0].cancelled


async def test_a_refused_lease_goal_stops_the_start() -> None:
    daemon = Daemon()
    daemon.lease_admission = Feed(accepted=False, refusal="precondition_failed: another lease goal runs")
    daemon.modules.lease.ActionHandle.fire_goal = lambda *args: asyncio.sleep(0, daemon.lease_admission)
    with pytest.raises(FleetLost, match="refused the lease goal"):
        await Fleet(runner(), daemon.modules).start()


async def test_the_changes_goal_keeps_the_latest_listing_and_tells_a_halt() -> None:
    daemon = Daemon()
    fleet, tasks = await started(daemon)
    lost: list[str] = []
    fleet.watch("alpha", "task 1", lost.append)
    await settle()
    daemon.changes_goals[0].queue.put_nowait(SimpleNamespace(listing=listing(halted=True, halted_by="cli")))
    await settle()
    assert fleet.listing.halted and lost == ["the stack is halted (by cli)"]
    # A watch of a halted stack fires at once.
    later: list[str] = []
    fleet.watch("alpha", "task 2", later.append)
    assert later == ["the stack is halted (by cli)"]
    await stop(fleet, tasks)


async def test_a_changes_goal_that_ends_is_fired_again() -> None:
    daemon = Daemon()
    fleet, tasks = await started(daemon)
    await settle()
    daemon.changes_goals[0].queue.put_nowait(RuntimeError("stream ended"))
    await settle()
    assert len(daemon.changes_goals) == 2
    await stop(fleet, tasks)


async def test_take_release_and_their_refusals() -> None:
    daemon = Daemon()
    fleet = Fleet(runner(), daemon.modules)
    await fleet.take("alpha", "task 1")
    assert daemon.calls[-1] == ("take", SimpleNamespace(robot="alpha", name="task 1"))
    daemon.answers["take"] = Failure("leased", "robot alpha is leased by workflow_director_inst (run 3)")
    with pytest.raises(Refused) as refused:
        await fleet.take("alpha", "task 2")
    assert (refused.value.kind, refused.value.message) == ("leased", "robot alpha is leased by workflow_director_inst (run 3)")
    daemon.answers["take"] = TimeoutError()
    with pytest.raises(Refused) as refused:
        await fleet.take("alpha", "task 3")
    assert refused.value.kind == "unanswered"
    assert await fleet.release("alpha") == (True, "")
    daemon.answers["release"] = Failure("not_leased", "the node holds no lease of robot alpha")
    assert await fleet.release("alpha") == (False, "not_leased: the node holds no lease of robot alpha")


async def test_an_unanswered_release_is_sent_once_more() -> None:
    daemon = Daemon()
    fleet = Fleet(runner(), daemon.modules)
    answers = [TimeoutError(), None]
    poll = daemon.modules.release.poll

    async def once_unanswered(*args):
        daemon.answers["release"] = answers.pop(0)
        return await poll(*args)

    daemon.modules.release.poll = once_unanswered
    assert await fleet.release("alpha") == (True, "")
    assert [name for name, _ in daemon.calls] == ["release", "release"]
    daemon.answers["release"] = TimeoutError()
    daemon.modules.release.poll = poll
    released, why = await fleet.release("alpha")
    assert not released and why.startswith("the daemon did not answer the release")
    assert [name for name, _ in daemon.calls] == ["release"] * 4


async def test_check_move_gives_the_refusal_of_the_daemon() -> None:
    daemon = Daemon()
    fleet = Fleet(runner(), daemon.modules)
    daemon.answers["check_move"] = SimpleNamespace(data=SimpleNamespace(refusal=None, revision="7"))
    assert await fleet.check_move("alpha_backbone_inst") is None
    assert daemon.calls[-1] == ("check_move", SimpleNamespace(instance="alpha_backbone_inst", robot=None))
    daemon.answers["check_move"] = SimpleNamespace(data=SimpleNamespace(refusal=SimpleNamespace(failure_kind="halted", message="the stack is halted"), revision="8"))
    assert await fleet.check_move("alpha_backbone_inst") == ("halted", "the stack is halted")
    daemon.answers["check_move"] = ConnectionError("gone")
    with pytest.raises(Unanswered):
        await fleet.check_move("alpha_backbone_inst")


async def test_documents_come_from_the_listing_or_the_daemon_once() -> None:
    daemon = Daemon()
    daemon.listing = listing(documents=[("sha-limb", "limb document")])
    fleet = Fleet(runner(), daemon.modules)
    await fleet.refresh()
    assert await fleet.document("limb_motion", "v1", "sha-limb") == "limb document"
    daemon.answers["contract"] = SimpleNamespace(data=SimpleNamespace(document="camera document"))
    assert await fleet.document("rgbd_camera", "v1", "sha-rgbd") == "camera document"
    assert await fleet.document("rgbd_camera", "v1", "sha-rgbd") == "camera document"
    assert [call for call in daemon.calls if call[0] == "contract"] == [("contract", SimpleNamespace(name="rgbd_camera", tag="v1", sha256="sha-rgbd"))]


async def test_a_lease_end_fires_the_watch_of_its_robot() -> None:
    daemon = Daemon()
    fleet, tasks = await started(daemon)
    lost: list[str] = []
    unwatch = fleet.watch("alpha", "task 1", lost.append)
    other: list[str] = []
    fleet.watch("beta", "task 2", other.append)
    daemon.lease_goals[0].queue.put_nowait(SimpleNamespace(event="lease_end", robot="alpha", cause="released by the stack"))
    await settle()
    assert lost == ["the lease of robot alpha ended: released by the stack"] and other == []
    unwatch()
    await stop(fleet, tasks)


async def test_a_late_lease_end_of_an_earlier_lease_does_not_fire() -> None:
    daemon = Daemon()
    fleet, tasks = await started(daemon)
    lost: list[str] = []
    fleet.watch("alpha", "task 2", lost.append)
    daemon.listing = listing(leases=[("alpha", *ME, "task 2")])
    daemon.lease_goals[0].queue.put_nowait(SimpleNamespace(event="lease_end", robot="alpha", cause="released"))
    await settle()
    assert lost == []
    await stop(fleet, tasks)


async def test_the_end_of_the_lease_goal_ends_every_lease_and_the_node() -> None:
    daemon = Daemon()
    fleet, tasks = await started(daemon)
    lost: list[str] = []
    fleet.watch("alpha", "task 1", lost.append)
    daemon.lease_goals[0].queue.put_nowait(ConnectionError("the daemon is gone"))
    with pytest.raises(FleetLost, match="the node exits"):
        await tasks[0]
    assert lost == ["the lease goal of the director ended"]
    await stop(fleet, tasks[1:])


async def test_the_lease_goal_ends_quietly_at_the_shutdown() -> None:
    daemon = Daemon()
    fleet, tasks = await started(daemon)
    await fleet.close()
    assert await asyncio.wait_for(tasks[0], 5) is None
    await stop(fleet, tasks[1:])
