"""The leases that the node holds for its local clients, and the rules of a
hold and of a release.

`LeaseKeeper` keeps, for each robot, the lease that the node holds and the
name of the client task that holds it, and how the last lease of each robot
ended. It talks to the daemon through a `FleetPort`, so a test drives it with
a fake port and no messaging.

A hold takes the lease of a robot under the name of a task and opens it: the
moves of the robots' MCP endpoint on that robot then pass the move check of
the daemon, and every client that takes a lease of its own is refused with
`leased`. A hold may give a time to live: the client then renews the lease
before that time passes, and the node releases a lease whose client stopped
renewing it, so that a client that dies without its release does not keep the
robot. A hold under the name of the lease that the node holds already
answers that lease again, and its time to live starts again; with no `ttl_s`
it keeps the time to live of the lease. A hold under another name is refused: one task at a
time holds a robot through this node. A release names the robot, and may name
the lease: a release that names another lease than the one held is refused, so
that a task that ended late cannot end the lease of the next task.
"""

from __future__ import annotations

import asyncio
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

# A robot name as the stack gives it: the name of a copy.
ROBOT_NAME = re.compile(r"^[A-Za-z0-9_-]{1,63}$")
MAX_LEASE_NAME = 200
MAX_TTL_S = 3600.0


class Refused(Exception):
    """The daemon refused a call: a failure kind of `robot_leases:v1`
    (`leased`, `halted`, `rejected`, `precondition_failed`, ...) and its
    message."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(f"{kind}: {message}")
        self.kind = kind
        self.message = message


class Unanswered(Exception):
    """The daemon did not answer a call in its bound."""


class FleetPort(Protocol):
    """The calls of a lease holder to its daemon. Each raises `Refused` for
    an error reply of the daemon and `Unanswered` when the daemon is
    silent."""

    async def take(self, robot: str, name: str) -> None: ...
    async def open(self, robot: str) -> None: ...
    async def release(self, robot: str) -> None: ...
    async def listing(self) -> dict: ...


class HoldError(Exception):
    """Why a hold or a release did not happen: an HTTP status, a short code
    and a message for a person. `kind` is the failure kind of the daemon when
    the daemon refused."""

    def __init__(self, status: int, code: str, message: str, kind: str | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.kind = kind

    def to_dict(self) -> dict:
        body = {"error": self.code, "message": self.message}
        if self.kind is not None:
            body["kind"] = self.kind
        return body


@dataclass
class HeldLease:
    robot: str
    name: str
    open: bool
    since_unix: float
    # The time to live of the lease without a renewal, None for a lease that
    # lasts until its release.
    ttl_s: float | None = None
    expires_unix: float | None = None
    # The end of the time to live on the monotonic clock of the keeper, which
    # a step of the wall clock does not move.
    deadline: float | None = None

    def to_dict(self) -> dict:
        return {
            "robot": self.robot,
            "name": self.name,
            "open": self.open,
            "since_unix": round(self.since_unix, 3),
            "ttl_s": self.ttl_s,
            "expires_unix": None if self.expires_unix is None else round(self.expires_unix, 3),
        }


@dataclass
class Ending:
    """How a lease of the node ended."""

    name: str
    cause: str
    at_unix: float

    def to_dict(self) -> dict:
        return {"name": self.name, "cause": self.cause, "at_unix": round(self.at_unix, 3)}


# The states of the `lease` goal of the node.
GOAL_STARTING = "starting"
GOAL_HOLDING = "holding"
GOAL_REFUSED = "refused"
GOAL_DAEMON_LOST = "daemon_lost"


@dataclass
class LeaseKeeper:
    port: FleetPort
    # The instance and the machine of this node: the holder that the fleet
    # listing names for each lease of the node.
    instance: str
    core_node: str
    # The wall clock of the times that the node reports, and the monotonic
    # clock of the times to live.
    clock: Callable[[], float] = time.time
    monotonic: Callable[[], float] = time.monotonic
    held: dict[str, HeldLease] = field(default_factory=dict)
    endings: dict[str, Ending] = field(default_factory=dict)
    goal: str = GOAL_STARTING
    goal_detail: str = ""
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    # --- the `lease` goal ----------------------------------------------------

    def goal_started(self) -> None:
        self.goal = GOAL_HOLDING
        self.goal_detail = ""

    def goal_not_started(self, state: str, detail: str) -> None:
        self.goal = state
        self.goal_detail = detail

    def goal_ended(self, cause: str) -> None:
        """The `lease` goal ended: the daemon ended every lease of the node."""
        self.goal = GOAL_STARTING
        self.goal_detail = cause
        for robot in list(self.held):
            self._ended(robot, f"the lease goal of the node ended: {cause}")

    async def lease_ended(self, robot: str, cause: str) -> None:
        """The daemon ended a lease of `robot` (a halt, a new launch, a
        release of the node). The event comes on the feedback of the goal,
        apart from the replies, so the end of a lease that the node released
        can come after a new hold of the robot: the node ends the lease that
        it holds only when the fleet listing no longer gives it, or when the
        daemon gives no listing."""
        async with self._lock:
            if robot not in self.held:
                return
            try:
                listing = await self.port.listing()
            except (Refused, Unanswered):
                listing = None
            if listing is not None and self._listed(listing, robot):
                return
            self._ended(robot, cause)

    def _listed(self, listing: dict, robot: str) -> bool:
        """Whether the fleet listing gives a lease of `robot` held by this
        node."""
        return any(
            lease.get("robot") == robot
            and lease.get("holder") == self.instance
            and lease.get("holder_core_node") == self.core_node
            for lease in listing.get("leases", [])
        )

    def _ended(self, robot: str, cause: str) -> None:
        lease = self.held.pop(robot)
        self.endings[robot] = Ending(lease.name, cause, self.clock())

    # --- hold and release ----------------------------------------------------

    async def hold(self, robot: str, name: str, ttl_s: object = None) -> HeldLease:
        """Take the lease of `robot` under `name` and open it; with `ttl_s`,
        the lease ends unless a renewal comes within `ttl_s`. A hold of the
        lease held, with no `ttl_s`, keeps its time to live."""
        robot, name, ttl_s = parse_robot(robot), parse_lease_name(name), parse_ttl(ttl_s)
        async with self._lock:
            if self.goal != GOAL_HOLDING:
                raise HoldError(503, "not_ready", self._goal_text())
            current = self.held.get(robot)
            if current is not None and current.name != name:
                raise HoldError(
                    409,
                    "held_by_another_task",
                    f"this node holds the lease of robot `{robot}` for `{current.name}`; "
                    "that task releases it first",
                )
            if current is None:
                await self._call(self.port.take(robot, name), f"the take of robot `{robot}`")
                current = HeldLease(robot, name, open=False, since_unix=self.clock())
                self.held[robot] = current
                self.endings.pop(robot, None)
            if not current.open:
                try:
                    await self._call(self.port.open(robot), f"the open of the lease of robot `{robot}`")
                except HoldError:
                    await self._release_quietly(robot, "its open was refused")
                    raise
                current.open = True
            self._extend(current, ttl_s if ttl_s is not None else current.ttl_s)
            return current

    async def renew(self, robot: str, name: str, ttl_s: object = None) -> HeldLease:
        """Renew the lease of `robot` held under `name`: its time to live
        starts again. A lease that ended is not taken again: 410 with how it
        ended."""
        robot, name, ttl_s = parse_robot(robot), parse_lease_name(name), parse_ttl(ttl_s)
        async with self._lock:
            current = self.held.get(robot)
            if current is None:
                ending = self.endings.get(robot)
                reason = ending.cause if ending else "this node holds no lease of the robot"
                raise HoldError(410, "not_held", f"the lease of robot `{robot}` is not held: {reason}")
            if current.name != name:
                raise HoldError(
                    409,
                    "held_by_another_task",
                    f"this node holds the lease of robot `{robot}` for `{current.name}`, not for `{name}`",
                )
            self._extend(current, ttl_s if ttl_s is not None else current.ttl_s)
            return current

    async def expire_due(self) -> list[str]:
        """Release each lease whose time to live passed with no renewal: the
        robots released."""
        async with self._lock:
            now = self.monotonic()
            due = [lease for lease in self.held.values() if lease.deadline is not None and lease.deadline <= now]
            for lease in due:
                await self._release_quietly(
                    lease.robot, f"{lease.name} did not renew it within {lease.ttl_s:g} s, so the node released it"
                )
            return [lease.robot for lease in due]

    def _extend(self, lease: HeldLease, ttl_s: float | None) -> None:
        lease.ttl_s = ttl_s
        lease.expires_unix = None if ttl_s is None else self.clock() + ttl_s
        lease.deadline = None if ttl_s is None else self.monotonic() + ttl_s

    async def release(self, robot: str, name: str | None) -> dict:
        """Release the lease of `robot`; with `name`, only the lease of that
        name."""
        robot = parse_robot(robot)
        if name is not None:
            name = parse_lease_name(name)
        async with self._lock:
            current = self.held.get(robot)
            if current is None:
                ending = self.endings.get(robot)
                reason = ending.cause if ending else "this node holds no lease of the robot"
                return {"robot": robot, "released": False, "reason": reason}
            if name is not None and current.name != name:
                raise HoldError(
                    409,
                    "held_by_another_task",
                    f"this node holds the lease of robot `{robot}` for `{current.name}`, not for `{name}`",
                )
            try:
                await self._call(self.port.release(robot), f"the release of robot `{robot}`")
            except HoldError as error:
                if error.kind != "not_leased":
                    raise
                # The daemon holds no lease of the node on the robot: it
                # ended already, so the node lets go of it too.
            if robot in self.held:
                self._ended(robot, f"released by {current.name}")
            return {"robot": robot, "released": True, "name": current.name}

    async def release_all(self) -> None:
        """Release every lease of the node, each refusal ignored: the node
        stops."""
        async with self._lock:
            for robot in list(self.held):
                await self._release_quietly(robot, "the node stopped")

    async def _release_quietly(self, robot: str, cause: str) -> None:
        try:
            await self.port.release(robot)
        except (Refused, Unanswered):
            pass
        if robot in self.held:
            self._ended(robot, cause)

    async def _call(self, call, what: str) -> None:
        try:
            await call
        except Refused as refused:
            status = 409 if refused.kind in ("leased", "halted") else 422
            raise HoldError(status, "refused", f"{what} was refused: {refused.message}", kind=refused.kind) from None
        except Unanswered as silent:
            raise HoldError(503, "daemon_silent", f"{what} got no answer from the daemon: {silent}") from None

    def _goal_text(self) -> str:
        match self.goal:
            case "starting":
                detail = f" ({self.goal_detail})" if self.goal_detail else ""
                return f"the node is starting its lease goal{detail}; ask again shortly"
            case "refused":
                return f"the daemon refused the lease goal of the node: {self.goal_detail}"
            case "daemon_lost":
                return f"the daemon does not answer: {self.goal_detail}"
        return "the node holds its lease goal"

    # --- status --------------------------------------------------------------

    async def status(self) -> dict:
        body = {
            "holder": {"instance": self.instance, "core_node": self.core_node},
            "goal": self.goal,
            "goal_detail": self.goal_detail,
            "held": {robot: lease.to_dict() for robot, lease in sorted(self.held.items())},
            "endings": {robot: ending.to_dict() for robot, ending in sorted(self.endings.items())},
        }
        try:
            body["fleet"] = await self.port.listing()
        except (Refused, Unanswered) as error:
            body["fleet_error"] = str(error)
        return body


def parse_robot(robot: object) -> str:
    if not isinstance(robot, str) or not ROBOT_NAME.match(robot):
        raise HoldError(400, "bad_request", "robot must be a robot name: 1 to 63 letters, digits, '_' or '-'")
    return robot


def parse_ttl(ttl_s: object) -> float | None:
    if ttl_s is None:
        return None
    if isinstance(ttl_s, bool) or not isinstance(ttl_s, (int, float)) or not 0 < ttl_s <= MAX_TTL_S:
        raise HoldError(400, "bad_request", f"ttl_s must be a number of seconds in (0, {MAX_TTL_S:g}]")
    return float(ttl_s)


def parse_lease_name(name: object) -> str:
    if not isinstance(name, str) or not name.strip() or len(name) > MAX_LEASE_NAME:
        raise HoldError(400, "bad_request", f"name must be a non-empty string of at most {MAX_LEASE_NAME} characters")
    return name.strip()
