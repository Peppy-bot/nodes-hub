"""Fakes that the runner and service tests share: the fleet, the model
provider, a scripted model and a robot gateway that serves the recorded
scene_a frames."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from brainlib.errors import RobotError
from task_director.fleet import Refused
from task_director.model import ModelTurn, ToolCall, Usage

sys.path.insert(0, str(Path(__file__).parent))
from fixtures.load import load_frame, load_meta  # noqa: E402


class FakeFleet:
    """The leases of the daemon, as `Fleet` gives them to a task."""

    def __init__(self):
        self.calls: list[tuple] = []
        self.held: dict[str, str] = {}
        # robot -> (kind, message) of the refusal of a take.
        self.refusals: dict[str, tuple[str, str]] = {}
        self.watches: list[tuple[str, str, object]] = []

    async def take(self, robot: str, name: str) -> None:
        self.calls.append(("take", robot, name))
        if robot in self.refusals:
            raise Refused(*self.refusals[robot])
        self.held[robot] = name

    async def release(self, robot: str) -> tuple[bool, str]:
        self.calls.append(("release", robot))
        if self.held.pop(robot, None) is None:
            return False, f"not_leased: the node holds no lease of robot {robot}"
        return True, ""

    def watch(self, robot, lease_name, on_lost):
        entry = (robot, lease_name, on_lost)
        self.watches.append(entry)

        def unwatch():
            if entry in self.watches:
                self.watches.remove(entry)

        return unwatch

    def end(self, robot: str, reason: str) -> None:
        """The lease of `robot` ends under the node."""
        self.held.pop(robot, None)
        for watched, _, on_lost in list(self.watches):
            if watched == robot:
                on_lost(reason)


class Scripted:
    """A model that answers with the tool calls of each round in turn;
    "wait" waits for a cancellation."""

    model = "scripted"

    def __init__(self, rounds):
        self.rounds = list(rounds)
        self.seen = []

    async def complete(self, *, system, messages, tools, max_tokens):
        self.seen.append((system, messages[-1], [tool["name"] for tool in tools]))
        calls = self.rounds.pop(0)
        if calls == "wait":
            await asyncio.Event().wait()
        content = [{"type": "tool_use", "id": f"t{len(self.seen)}_{n}", "name": name, "input": args} for n, (name, args) in enumerate(calls)]
        return ModelTurn(content, "", [ToolCall(f"t{len(self.seen)}_{n}", name, args) for n, (name, args) in enumerate(calls)], "tool_use", Usage(calls=1, input_tokens=100, output_tokens=10), "scripted")


class FakeProvider:
    """A provider whose every model is `model`; `made` records (model, effort)."""

    name = "fake"

    def __init__(self, model=None, *, error: Exception | None = None):
        self.model = model
        self.error = error
        self.made: list[tuple[str, str]] = []

    def make(self, model: str, effort: str):
        self.made.append((model, effort))
        if self.error is not None:
            raise self.error
        return self.model


class FakeGateway:
    """The operations the first observation and the scripted cells use."""

    def __init__(self, *, brain_contracts: bool = True):
        self.calls: list[str] = []
        self.cancelled = False
        self.stopped = False
        self.closed = False
        self.brain_contracts = brain_contracts
        self.brain_backend_withheld: str | None = None
        # Set: robot.move_to_ready waits until a cancel.
        self.hold_motion = False
        self._cancel = asyncio.Event()
        meta = load_meta("a")
        limb = meta["limb_state"]
        self.state_value = {
            "timestamp": limb["timestamp"],
            "arms": {
                name: {"joints": [], "position": limb["grasp_points"][index]["position"], "orientation": limb["grasp_points"][index]["orientation"]}
                for index, name in enumerate(limb["arm_names"])
            },
            "grippers": {"left_gripper": 1.0, "right_gripper": 1.0},
            "collision": {},
        }

    async def execute(self, op, args):
        if self.cancelled:
            raise RobotError(op, "blocked", "stopping", "the task is stopping")
        self.calls.append(op)
        if op == "robot.info":
            return {
                "robot": "alpha",
                "model": "openarm_v2",
                "robot_frame": "base_link",
                "arms": [{"name": "left_arm", "gripper": "left_gripper"}, {"name": "right_arm", "gripper": "right_gripper"}],
                "cameras": [{"name": "chest", "kind": "rgbd", "carried_by": ""}],
            }
        if op == "robot.state":
            return self.state_value
        if op == "robot.capture":
            return load_frame("a", args.get("camera", "chest")).to_wire()
        if op == "robot.move_to_ready":
            if self.hold_motion:
                await self._cancel.wait()
                raise RobotError(op, "cancelled", "cancelled", "the move was cancelled")
            return {}
        raise RobotError(op, "refused", "rejected", f"the fake robot has no {op}")

    def brain_backend_absent(self):
        return None if self.brain_contracts else "robot alpha implements neither item_perception nor item_manipulation"

    def metrics(self):
        return {"robot_actions": self.calls.count("robot.move_to_ready"), "robot_actions_left": 100}

    def cancel(self, reason="stop"):
        self.cancelled = True
        self._cancel.set()

    async def stop_robot(self, reason=""):
        self.stopped = True
        return {}

    async def reconcile(self):
        return self.state_value

    async def close(self):
        self.closed = True


def opener(gateway):
    """An `open_gateway` that gives `gateway`."""

    async def open_gateway(run):
        return gateway

    return open_gateway
