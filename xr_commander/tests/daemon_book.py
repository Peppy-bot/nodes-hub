"""The daemon's book as the stream traces keep it, by
`book.rs`'s rules: who halted the stack, each robot's lease, who has a robot
of an open lease taken over, and the book's revision, which each change that
the listing shows moves on; how the daemon serves the lease calls of the
headset; the listing of the book, and what a listing tells of a lease and of
a confirm's settle."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType

from tests.helpers import DIRECTOR, DIRECTOR_LEASE, FIRST_REVISION, HEADSET, fleet_view
from xr_commander.fleet import LEASE_NAME, FleetView, Holder, Lease

# The headset's lease of a robot, once the daemon served its take.
HEADSET_LEASE = Lease(HEADSET, LEASE_NAME, open=False)
# The director's lease of a robot, before and once it opens it for a take-over.
DIRECTOR_CLOSED = Lease(DIRECTOR, DIRECTOR_LEASE, open=False)
DIRECTOR_OPEN = Lease(DIRECTOR, DIRECTOR_LEASE, open=True)
# The other commander of the stack, which drives the same robots.
OTHER_COMMANDER = Holder("waldo_commander_inst", HEADSET.core_node)


def leased_by(view: FleetView | None, robot: str, holder: Holder) -> bool:
    """Whether the listing `view` names `holder` as the holder of `robot`'s
    lease."""
    lease = None if view is None else view.leases.get(robot)
    return lease is not None and lease.holder == holder


@dataclass(frozen=True)
class Settle:
    """The earliest revision that a confirm of the hold of `epoch` answered:
    the first listing that recent settles it."""

    epoch: int
    revision: int

    @classmethod
    def answered(cls, pending: Settle | None, epoch: int, revision: int) -> Settle:
        """The settle once a confirm of the hold of `epoch` answered at
        `revision`, beside the `pending` one: the earliest revision answered
        for that hold."""
        if pending is None or pending.epoch != epoch:
            return cls(epoch, revision)
        return cls(epoch, min(pending.revision, revision))

    def listed(
        self, view: FleetView | None, robot: str
    ) -> tuple[Settle | None, int | None]:
        """The settle once `view` is listed, and the hold epoch it dooms, None
        for none: a listing as recent settles it, and dooms its hold unless it
        names the headset as `robot`'s lease holder; any other listing keeps
        it."""
        if view is None or view.revision < self.revision:
            return self, None
        return None, (None if leased_by(view, robot, HEADSET) else self.epoch)


def without(kept: Mapping[str, object], robot: str) -> dict[str, object]:
    """`kept` with no entry of `robot`."""
    return {name: value for name, value in kept.items() if name != robot}


@dataclass(frozen=True)
class TakeOver:
    """The take-over `number` of `client` under another client's open
    lease."""

    client: Holder
    number: int


@dataclass(frozen=True)
class Daemon:
    """The daemon's book: who halted the stack, the lease of each robot, its
    revision, the take-over of each robot whose lease is open, and the newest
    take-over of each robot that the headset ended."""

    halted_by: str | None
    leases: Mapping[str, Lease]
    revision: int
    take_overs: Mapping[str, TakeOver]
    ended: Mapping[str, int]

    @classmethod
    def start(cls) -> Daemon:
        """The book of the first listing: no halt and no lease."""
        nothing = MappingProxyType({})
        return cls(None, nothing, FIRST_REVISION, nothing, nothing)

    def with_lease(self, robot: str, lease: Lease | None) -> Daemon:
        """The book with `lease` as `robot`'s, none for None; a change ends
        the take-over under the lease before, and moves the revision on."""
        if self.leases.get(robot) == lease:
            return self
        others = without(self.leases, robot)
        leases = others if lease is None else {**others, robot: lease}
        return replace(
            self,
            leases=MappingProxyType(leases),
            revision=self.revision + 1,
            take_overs=MappingProxyType(without(self.take_overs, robot)),
        )

    def without_lease_of(self, robot: str, holder: Holder) -> Daemon:
        """The book with `holder`'s lease of `robot` ended."""
        lease = self.leases.get(robot)
        if lease is None or lease.holder != holder:
            return self
        return self.with_lease(robot, None)

    def lease_goal_of_the_headset_ends(self) -> Daemon:
        """The book with every lease and take-over of the headset ended."""
        book = self
        for robot in sorted(self.leases):
            book = book.without_lease_of(robot, HEADSET)
        kept = {
            robot: take_over
            for robot, take_over in book.take_overs.items()
            if take_over.client != HEADSET
        }
        return replace(
            book, take_overs=MappingProxyType(kept), ended=MappingProxyType({})
        )

    def director_opens(self, robot: str) -> tuple[Daemon, ...]:
        """The book after each change as the director opens its lease of
        `robot`: the take of a free robot, then the open."""
        assert self.openable(robot), (
            "the director takes the lease of a free robot of a stack that is not"
            " halted, and opens a lease of its own"
        )
        taken = self.with_lease(robot, DIRECTOR_CLOSED)
        opened = taken.with_lease(robot, DIRECTOR_OPEN)
        return (opened,) if taken is self else (taken, opened)

    def openable(self, robot: str) -> bool:
        """Whether the director can open a lease of `robot`: no client holds
        it, or the director holds it closed, and the stack is not halted."""
        free = self.leases.get(robot, DIRECTOR_CLOSED) == DIRECTOR_CLOSED
        return free and self.halted_by is None

    def halt(self, by: str) -> tuple[Daemon, ...]:
        """The book after each change of a halt by `by`: its start, with
        every lease kept and every take-over ended, then an end of each lease,
        each with the book empty."""
        assert self.halted_by is None, "a halt starts while the stack runs"
        nothing = MappingProxyType({})
        start = replace(
            self, halted_by=by, revision=self.revision + 1, take_overs=nothing
        )
        ends = tuple(
            replace(start, leases=nothing, revision=start.revision + count)
            for count in range(1, len(self.leases) + 1)
        )
        return start, *ends

    def cleared(self) -> Daemon:
        """The book once the halt is cleared."""
        assert self.halted_by is not None, "a clear ends a halt"
        return replace(self, halted_by=None, revision=self.revision + 1)

    def take(self, robot: str, *, goals_down: bool) -> Daemon | None:
        """The book once the daemon serves a take of `robot` by the headset,
        None for a take it refuses: while the headset's goals are down, the
        stack is halted, or another client holds the lease."""
        lease = self.leases.get(robot)
        others = lease is not None and lease.holder != HEADSET
        if goals_down or self.halted_by is not None or others:
            return None
        return self.with_lease(robot, HEADSET_LEASE)

    def release(self, robot: str) -> Daemon | None:
        """The book once the daemon serves a release of `robot` by the
        headset, None for a release of a lease the headset does not hold."""
        lease = self.leases.get(robot)
        if lease is None or lease.holder != HEADSET:
            return None
        return self.with_lease(robot, None)

    def is_open(self, robot: str) -> bool:
        """Whether the director holds the lease of `robot` open."""
        return self.leases.get(robot) == DIRECTOR_OPEN

    def open_to_take_over(self, robot: str) -> bool:
        """Whether the lease of `robot` is open and nobody has the robot taken
        over."""
        return self.is_open(robot) and robot not in self.take_overs

    def with_take_over(self, robot: str, take_over: TakeOver | None) -> Daemon:
        """The book with `take_over` as `robot`'s, none for None, which the
        listing does not show."""
        others = without(self.take_overs, robot)
        kept = others if take_over is None else {**others, robot: take_over}
        return replace(self, take_overs=MappingProxyType(kept))

    def take_over(self, robot: str, number: int, *, goals_down: bool) -> Daemon | None:
        """The book once the daemon serves take-over `number` of `robot` by
        the headset, which keeps the newest number, None for one it refuses:
        while the headset's goals are down, the lease of the robot is not
        open, the other commander has the robot taken over, or the headset
        ended that take-over."""
        free = self.open_to_take_over(robot) or self.headset_has(robot)
        if goals_down or not free or number <= self.ended.get(robot, 0):
            return None
        if self.headset_has(robot):
            number = max(number, self.take_overs[robot].number)
        return self.with_take_over(robot, TakeOver(HEADSET, number))

    def end_take_over(self, robot: str, number: int) -> Daemon:
        """The book once the daemon serves the end of the headset's take-over
        `number` of `robot` and of each one before it."""
        ended = MappingProxyType({**self.ended, robot: number})
        book = replace(self, ended=ended)
        if not self.headset_has(robot) or self.take_overs[robot].number > number:
            return book
        return book.with_take_over(robot, None)

    def headset_has(self, robot: str) -> bool:
        """Whether the headset has `robot` taken over."""
        take_over = self.take_overs.get(robot)
        return take_over is not None and take_over.client == HEADSET

    def view(self, robots: Iterable[str]) -> FleetView:
        """The listing of the book, with `robots` listed."""
        return fleet_view(
            robots,
            leases=self.leases,
            halted_by=self.halted_by,
            revision=self.revision,
        )
