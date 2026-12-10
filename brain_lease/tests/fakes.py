"""A fake daemon for the tests: the lease rules of the book of the fleet that
the node relies on (take, open, release, the listing), with no messaging."""

from __future__ import annotations

from brain_lease.keeper import Refused, Unanswered

ME = "brain_lease_inst"
OTHER = "workflow_director_inst"
CORE_NODE = "cn-test"


class FakeDaemon:
    def __init__(self, robots=("alpha",)) -> None:
        self.robots = set(robots)
        # robot -> (holder, name, open)
        self.leases: dict[str, list] = {}
        self.halted_by: str | None = None
        self.silent = False
        self.refuse_open: str | None = None
        self.calls: list[tuple] = []
        # The `lease_end` events of the `lease` goal that the daemon sent and
        # the test has not handed to the keeper yet: (robot, cause).
        self.lease_ends: list[tuple[str, str]] = []

    def port(self, holder: str = ME) -> "FakePort":
        return FakePort(self, holder)

    def take(self, holder: str, robot: str, name: str) -> None:
        if self.halted_by:
            raise Refused("halted", f"the stack is halted (by {self.halted_by})")
        if robot not in self.robots:
            raise Refused("rejected", f"no robot `{robot}` is on the stack")
        lease = self.leases.get(robot)
        if lease is not None and lease[0] != holder:
            raise Refused("leased", f"robot `{robot}` is leased by `{lease[0]}` on `cn-test` under the name `{lease[1]}`")
        if lease is None:
            self.leases[robot] = [holder, name, False]

    def open(self, holder: str, robot: str) -> None:
        if self.refuse_open:
            raise Refused(self.refuse_open, "the open is refused")
        lease = self.leases.get(robot)
        if lease is None or lease[0] != holder:
            raise Refused("not_leased", f"`{holder}` holds no lease of robot `{robot}`")
        lease[2] = True

    def release(self, holder: str, robot: str) -> None:
        lease = self.leases.get(robot)
        if lease is None or lease[0] != holder:
            raise Refused("not_leased", f"`{holder}` holds no lease of robot `{robot}`")
        del self.leases[robot]
        # The daemon tells the holder about its own release too, on the
        # feedback of its goal, apart from the reply.
        self.lease_ends.append((robot, f"`{holder}` on `{CORE_NODE}` released it"))

    def halt(self, by: str) -> None:
        self.halted_by = by
        self.leases.clear()


class FakePort:
    def __init__(self, daemon: FakeDaemon, holder: str) -> None:
        self.daemon = daemon
        self.holder = holder

    def _check(self, *call) -> None:
        self.daemon.calls.append(call)
        if self.daemon.silent:
            raise Unanswered("timeout")

    async def take(self, robot: str, name: str) -> None:
        self._check("take", robot, name)
        self.daemon.take(self.holder, robot, name)

    async def open(self, robot: str) -> None:
        self._check("open", robot)
        self.daemon.open(self.holder, robot)

    async def release(self, robot: str) -> None:
        self._check("release", robot)
        self.daemon.release(self.holder, robot)

    async def listing(self) -> dict:
        self._check("list")
        return {
            "halted": self.daemon.halted_by is not None,
            "halted_by": self.daemon.halted_by or "",
            "robots": sorted(self.daemon.robots),
            "leases": [
                {"robot": robot, "holder": holder, "holder_core_node": CORE_NODE, "name": name, "open": is_open}
                for robot, (holder, name, is_open) in sorted(self.daemon.leases.items())
            ],
        }
