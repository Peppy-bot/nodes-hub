"""The node's side of the fleet: the robot_leases interface of the daemon.

`Fleet` keeps, for the node's life:

- one `lease` goal: while it runs, the node holds leases. Its feedback gives
  the end of each lease of the node. When the goal ends, every lease of the
  node has ended: `follow_lease` raises `FleetLost`, the node exits with an
  error, and its restart policy starts a new process with a new goal;
- one `changes` goal: its feedback keeps the latest fleet listing, and tells
  a halt of the stack. A goal that ends or is refused is fired again.

A task takes the closed, exclusive lease of its robot with `take` before its
first motion and gives it back with `release`. `watch` calls back once the
lease of a task ends under it (its end in the lease feedback, which a fresh
listing confirms, or a halt). `check_move` asks the daemon whether the node
may call a member with the mark moves_robot. `document` gives the pinned
document of a contract, cached by its sha256.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Callable

log = logging.getLogger(__name__)

# How long one call to the daemon may take (s).
CALL_TIMEOUT_S = 10.0
# How long the node waits before it fires a `changes` goal again (s).
RETRY_S = 1.0


class FleetLost(Exception):
    """The lease goal of the node ended: the node holds no lease any more."""


class Refused(Exception):
    """The daemon refused a call: `kind` is its failure kind (`leased`,
    `halted`, `not_leased`, `precondition_failed`, ...), or `unanswered` for
    a take the daemon did not answer."""

    def __init__(self, kind: str, message: str):
        super().__init__(f"{kind}: {message}")
        self.kind = kind
        self.message = message


class Unanswered(Exception):
    """The daemon gave no answer to a call."""


# --- The fleet listing -------------------------------------------------------


@dataclass(frozen=True)
class Instance:
    """An instance of a robot: its name in the copy, its runtime id and its
    core node."""

    name: str
    instance: str
    core_node: str


@dataclass(frozen=True)
class Pin:
    """A contract a robot implements, at the sha256 of its pinned document,
    and the instances (names in the copy) that implement it."""

    name: str
    tag: str
    sha256: str
    instances: tuple[str, ...]


@dataclass(frozen=True)
class Robot:
    name: str
    software: str
    instances: tuple[Instance, ...]
    contracts: tuple[Pin, ...]

    def implementers(self, name: str, tag: str) -> list[tuple[Instance, str]]:
        """Each instance that implements the contract `name:tag`, with the
        sha256 of the document it serves, in the order of the listing."""
        by_name = {instance.name: instance for instance in self.instances}
        found = []
        for pin in self.contracts:
            if pin.name != name or pin.tag != tag:
                continue
            found.extend((by_name[copy_name], pin.sha256) for copy_name in pin.instances if copy_name in by_name)
        return found


@dataclass(frozen=True)
class Lease:
    robot: str
    holder: str
    holder_core_node: str
    name: str
    open: bool


@dataclass(frozen=True)
class Listing:
    halted: bool
    halted_by: str
    robots: tuple[Robot, ...]
    leases: tuple[Lease, ...]
    # The pinned documents the listing carries, by sha256.
    documents: dict[str, str] = field(default_factory=dict)

    @classmethod
    def of(cls, data: Any) -> "Listing":
        """The listing of a `list` response or of a `changes` feedback."""
        return cls(
            halted=bool(data.halted),
            halted_by=data.halted_by,
            robots=tuple(
                Robot(
                    name=robot.name,
                    software=robot.software,
                    instances=tuple(Instance(item.name, item.instance, item.core_node) for item in robot.instances),
                    contracts=tuple(Pin(pin.name, pin.tag, pin.sha256, tuple(pin.instances)) for pin in robot.contracts),
                )
                for robot in data.robots
            ),
            leases=tuple(Lease(item.robot, item.holder, item.holder_core_node, item.name, bool(item.open)) for item in data.leases),
            documents={item.sha256: item.document for item in data.documents},
        )

    def robot(self, name: str) -> Robot | None:
        return next((robot for robot in self.robots if robot.name == name), None)

    def lease(self, robot: str) -> Lease | None:
        return next((lease for lease in self.leases if lease.robot == robot), None)

    def halt_text(self) -> str:
        return f"the stack is halted (by {self.halted_by or 'an unknown client'})"


def generated_modules() -> SimpleNamespace:
    """The generated clients of the daemon target `fleet`."""
    from peppygen.consumed_actions.fleet import changes, lease
    from peppygen.consumed_services.fleet import check_move, contract, release, take
    from peppygen.consumed_services.fleet import list as fleet_list

    return SimpleNamespace(list=fleet_list, contract=contract, take=take, release=release, check_move=check_move, changes=changes, lease=lease)


@dataclass
class _Watch:
    robot: str
    lease_name: str
    on_lost: Callable[[str], None]
    fired: bool = False

    def fire(self, reason: str) -> None:
        if self.fired:
            return
        self.fired = True
        self.on_lost(reason)


class Fleet:
    """The fleet listing, the documents and the leases of the node."""

    def __init__(
        self,
        node_runner: Any,
        modules: SimpleNamespace | None = None,
        *,
        call_timeout_s: float = CALL_TIMEOUT_S,
        retry_s: float = RETRY_S,
    ):
        self._runner = node_runner
        self._modules = modules or generated_modules()
        self._daemon = self._modules.list.bound_producer(node_runner)
        self._timeout_s = call_timeout_s
        self._retry_s = retry_s
        self._me = (node_runner.bound_instance_id(), node_runner.bound_core_node())
        self._documents: dict[str, str] = {}
        self._watches: list[_Watch] = []
        self._lease_goal: Any = None
        self._changes_goal: Any = None
        self._closing = False
        self.listing: Listing | None = None

    # --- start and the two goals -------------------------------------------

    async def start(self) -> list[asyncio.Task]:
        """Fire the lease goal and read the listing; returns the tasks that
        follow the two goals. A refused lease goal raises FleetLost."""
        handle = await self._modules.lease.ActionHandle.fire_goal(self._runner, self._daemon, self._timeout_s)
        if not handle.accepted:
            raise FleetLost(f"the daemon refused the lease goal of the node ({handle.refusal})")
        self._lease_goal = handle
        await self.refresh()
        return [asyncio.create_task(self.follow_lease(), name="fleet lease"), asyncio.create_task(self.follow_changes(), name="fleet changes")]

    async def follow_lease(self) -> None:
        """Hand each lease end of the lease goal to the watches; raises
        FleetLost when the goal ends."""
        while True:
            try:
                event = await self._lease_goal.on_next_feedback_message()
            except asyncio.CancelledError:
                raise
            except Exception as error:
                self._lost_all("the lease goal of the director ended")
                if self._closing:
                    return
                raise FleetLost(f"the lease goal of the node ended ({error!r}): the node exits so that a new process holds leases") from None
            if event.event == "lease_end":
                await self._lease_ended(event.robot, event.cause)

    async def follow_changes(self) -> None:
        """Keep the latest listing from a `changes` goal for the node's life."""
        while True:
            try:
                handle = await self._modules.changes.ActionHandle.fire_goal(self._runner, self._daemon, self._timeout_s)
            except asyncio.CancelledError:
                raise
            except Exception as error:
                log.warning("the changes goal got no answer: %r", error)
                await asyncio.sleep(self._retry_s)
                continue
            if not handle.accepted:
                log.warning("the daemon refused the changes goal: %s", handle.refusal)
                await asyncio.sleep(self._retry_s)
                continue
            self._changes_goal = handle
            while True:
                try:
                    feedback = await handle.on_next_feedback_message()
                except asyncio.CancelledError:
                    raise
                except Exception as error:
                    if self._closing:
                        return
                    log.warning("the changes goal ended: %r", error)
                    break
                self._take_listing(Listing.of(feedback.listing))
            self._changes_goal = None
            await asyncio.sleep(self._retry_s)

    async def close(self) -> None:
        """Cancel the two goals of the node (at its shutdown)."""
        self._closing = True
        for handle in (self._changes_goal, self._lease_goal):
            if handle is None:
                continue
            try:
                await handle.cancel_goal(self._timeout_s)
            except Exception as error:
                log.warning("a goal of the fleet did not cancel: %r", error)

    # --- the listing and the documents ------------------------------------

    async def refresh(self) -> Listing:
        """A fresh listing from the daemon."""
        response = await self._poll(self._modules.list)
        listing = Listing.of(response.data)
        self._take_listing(listing)
        return listing

    def _take_listing(self, listing: Listing) -> None:
        self.listing = listing
        if listing.halted:
            for watch in list(self._watches):
                watch.fire(listing.halt_text())

    async def document(self, name: str, tag: str, sha256: str) -> str:
        """The pinned document of the contract `name:tag` at `sha256`."""
        cached = self._documents.get(sha256)
        if cached is not None:
            return cached
        document = self.listing.documents.get(sha256) if self.listing else None
        if document is None:
            module = self._modules.contract
            response = await self._poll(module, module.Request(name=name, tag=tag, sha256=sha256))
            document = response.data.document
        self._documents[sha256] = document
        return document

    # --- leases ------------------------------------------------------------

    async def take(self, robot: str, name: str) -> None:
        """Take the closed lease of `robot` under `name`; raises Refused."""
        module = self._modules.take
        try:
            await self._poll(module, module.Request(robot=robot, name=name))
        except Unanswered as error:
            raise Refused("unanswered", f"the daemon did not answer the take of robot {robot}: {error}") from None

    async def release(self, robot: str) -> tuple[bool, str]:
        """Release the lease of `robot`: (released, why not). A refusal
        gives `kind: message`; a release the daemon does not answer is sent
        once more."""
        module = self._modules.release
        request = module.Request(robot=robot)
        try:
            try:
                await self._poll(module, request)
            except Unanswered as error:
                log.warning("the daemon did not answer the release of robot %s (%s); sending it again", robot, error)
                await self._poll(module, request)
        except Refused as refusal:
            return False, f"{refusal.kind}: {refusal.message}"
        except Unanswered as error:
            return False, f"the daemon did not answer the release: {error}"
        return True, ""

    async def check_move(self, instance: str) -> tuple[str, str] | None:
        """None when the node may call a moves_robot member of `instance`,
        else the refusal (failure kind, message); raises Unanswered."""
        module = self._modules.check_move
        try:
            response = await self._poll(module, module.Request(instance=instance, robot=None))
        except Refused as refusal:
            raise Unanswered(f"check_move failed: {refusal}") from None
        refusal = response.data.refusal
        return None if refusal is None else (refusal.failure_kind, refusal.message)

    def watch(self, robot: str, lease_name: str, on_lost: Callable[[str], None]) -> Callable[[], None]:
        """Call `on_lost(reason)` once when the lease `lease_name` of `robot`
        ends under the node or the stack halts. Returns the end of the watch."""
        watch = _Watch(robot, lease_name, on_lost)
        self._watches.append(watch)
        if self.listing is not None and self.listing.halted:
            watch.fire(self.listing.halt_text())

        def unwatch() -> None:
            if watch in self._watches:
                self._watches.remove(watch)

        return unwatch

    async def _lease_ended(self, robot: str, cause: str) -> None:
        watches = [watch for watch in self._watches if watch.robot == robot and not watch.fired]
        if not watches:
            return
        try:
            listing = await self.refresh()
        except Exception as error:
            listing = None
            log.warning("no listing after the end of the lease of robot %s: %r", robot, error)
        lease = None if listing is None else listing.lease(robot)
        for watch in watches:
            # A late end of a lease the node released before it took the lease
            # of this watch: the listing still gives the lease of the watch.
            if lease is not None and (lease.holder, lease.holder_core_node) == self._me and lease.name == watch.lease_name:
                continue
            watch.fire(f"the lease of robot {robot} ended: {cause}")

    def _lost_all(self, reason: str) -> None:
        for watch in list(self._watches):
            watch.fire(reason)

    async def _poll(self, module: Any, *request: Any) -> Any:
        """One call of a service of the daemon. An error reply raises
        Refused with its kind, anything else Unanswered."""
        try:
            return await module.poll(self._runner, self._daemon, *request, self._timeout_s)
        except asyncio.CancelledError:
            raise
        except module.Failure as failure:
            raise Refused(failure.kind.value, failure.message) from None
        except Exception as error:
            raise Unanswered(repr(error)) from None
