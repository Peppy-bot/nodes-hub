"""The robots linked to the headset, and the one it drives.

One headset serves a stack: the arms, the grippers and the base of every
robot the headset leads are linked to its slots as the robot joins, each with
the copy its robot runs in. A robot is linked while one of them is. The hands
drive one robot at a time, the one chosen on the headset's page, and are
silent toward every other one. With no choice, or the chosen robot not
linked, the hands stay on the robot they drive while it is linked, and
otherwise go to the robot that was linked first.
"""

from __future__ import annotations

import threading
from collections.abc import Hashable, Mapping
from dataclasses import dataclass
from types import ModuleType

from xr_commander.devices import Hand

# How the operator joins a robot the headset leads, as a copy the fleet
# listing names: an arm robot with robot_commander=none, whose arms are
# linked, or a botshare base with navigator=none.
JOIN_COMMAND = (
    "join an OpenArm or an SO-101 with robot_commander=none, or a botshare"
    " base with navigator=none, such as with peppy stack join openarm_sim:bravo"
    " --with robot_commander=none"
)
JOIN_HINT = f"To link one, {JOIN_COMMAND}."


def robot_of(member) -> str:
    """The robot of a slot's member: the copy its node runs in, or the node's
    instance id for one launched outside any copy."""
    return member.copy.name if member.copy is not None else member.producer.instance_id


@dataclass(frozen=True)
class SlotDevices:
    """One read of a slot: each linked arm, gripper or base with its robot,
    in delivered order."""

    by_robot: tuple[tuple[str, Hashable], ...]

    @property
    def devices(self) -> frozenset[Hashable]:
        return frozenset(device for _robot, device in self.by_robot)

    def of(self, robot: str | None) -> Hashable | None:
        """`robot`'s first device in delivered order, None while it has none
        here."""
        return next((device for name, device in self.by_robot if name == robot), None)


class LinkedRobots:
    """The live view of the slots, by robot, and the choice among them.

    Read per tick on the node's loop and per request on the page's server
    thread, under one lock. The slots follow the stack's joins and removals,
    so a device that arrives or goes is seen on the next read. The robots are
    listed in name order; a robot that joins takes nothing from the one
    driven, the hands fall back to the one linked first, and the chosen robot
    returning takes the hands back.
    """

    def __init__(
        self,
        node_runner,
        arms: Mapping[Hand, ModuleType],
        grippers: Mapping[Hand, ModuleType],
        base: ModuleType,
    ) -> None:
        """A module of each slot: the arms and the grippers by the hand that
        drives them, and the bases."""
        self._node_runner = node_runner
        self._arms = dict(arms)
        self._grippers = dict(grippers)
        self._base = base
        self._lock = threading.Lock()
        self._choice: str | None = None
        # The robot the hands drove at the last read.
        self._driven: str | None = None
        # Every robot ever linked, in the order it was first linked.
        self._first_linked: list[str] = []

    def names(self) -> list[str]:
        """Every linked robot once, in name order."""
        with self._lock:
            return self._names_locked()

    def _names_locked(self) -> list[str]:
        slots = (*self._arms.values(), *self._grippers.values(), self._base)
        names = sorted(
            {name for slot in slots for name, _ in self._read(slot).by_robot}
        )
        self._first_linked.extend(
            name for name in names if name not in self._first_linked
        )
        return names

    def standing(self) -> tuple[list[str], str | None]:
        """The linked robots and the one the hands drive, read together: the
        robot chosen while it is linked, else the one they drove while it is
        linked, else the one linked first; None with nothing linked."""
        with self._lock:
            names = self._names_locked()
            standing = (self._choice, self._driven, *self._first_linked)
            self._driven = next((name for name in standing if name in names), None)
            return names, self._driven

    def chosen(self) -> str | None:
        """The robot the hands drive, as `standing` reads it."""
        return self.standing()[1]

    def _read(self, slot: ModuleType) -> SlotDevices:
        members = slot.bound_members(self._node_runner)
        return SlotDevices(tuple((robot_of(m), m.producer) for m in members))

    def arms(self, hand: Hand) -> SlotDevices:
        """One read of the arms that `hand` drives."""
        return self._read(self._arms[hand])

    def grippers(self, hand: Hand) -> SlotDevices:
        """One read of the grippers that `hand` drives."""
        return self._read(self._grippers[hand])

    def bases(self) -> SlotDevices:
        """One read of the bases."""
        return self._read(self._base)

    def arm_sides(self, robot: str) -> frozenset[Hand]:
        """The hands that drive an arm of `robot`."""
        return frozenset(
            hand for hand in self._arms if self.arms(hand).of(robot) is not None
        )

    def producer_for(self, module: ModuleType):
        """The producer on `module`'s contract slot that serves the chosen
        robot, or None while none does."""
        return self.producer_of(module, self.chosen())

    def producer_of(self, module: ModuleType, robot: str | None):
        """The producer on `module`'s contract slot that serves `robot`: the
        robot's own, or None while it has none."""
        return self._read(module).of(robot)

    def choose(self, name: str) -> bool:
        """Drive `name` from the next tick on; refused, changing nothing,
        while it is not linked."""
        with self._lock:
            if name not in self._names_locked():
                return False
            self._choice = name
            return True
