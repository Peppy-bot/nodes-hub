"""TaskRun end to end offline: the real Apptainer worker, a scripted model and
a fake robot that serves the recorded scene_a frames."""

import asyncio
import json
import sys
from pathlib import Path

import pytest

from brainlib.errors import RobotError
from task_director import direct_tools
from task_director.model import ModelTurn, ToolCall, Usage
from task_director.runner import TaskOptions, TaskRun, TaskSpec
from task_director.sandbox.image import find_apptainer

sys.path.insert(0, str(Path(__file__).parent))
from fixtures.load import load_frame, load_meta  # noqa: E402

def _have_apptainer() -> bool:
    try:
        return bool(find_apptainer())
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _have_apptainer(), reason="no apptainer")


class FakeGateway:
    """The operations the first observation and the scripted cells use."""

    def __init__(self, *, block_motion: asyncio.Event | None = None):
        self.calls: list[str] = []
        self.cancelled = False
        self.stopped = False
        self.block_motion = block_motion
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
            if self.block_motion is not None:
                await asyncio.sleep(30)
            return {}
        raise RobotError(op, "refused", "rejected", f"the fake robot has no {op}")

    def metrics(self):
        return {"robot_actions": self.calls.count("robot.move_to_ready"), "robot_actions_left": 100}

    def cancel(self, reason="stop"):
        self.cancelled = True

    async def stop_robot(self, reason=""):
        self.stopped = True
        return {}

    async def reconcile(self):
        return self.state_value


class Scripted:
    model = "scripted"

    def __init__(self, rounds):
        self.rounds = list(rounds)
        self.seen = []

    async def complete(self, *, system, messages, tools, max_tokens):
        self.seen.append((system, messages[-1], [tool["name"] for tool in tools]))
        calls = self.rounds.pop(0)
        if calls == "wait":
            await asyncio.sleep(60)
        content = [{"type": "tool_use", "id": f"t{len(self.seen)}_{n}", "name": name, "input": args} for n, (name, args) in enumerate(calls)]
        return ModelTurn(content, "", [ToolCall(f"t{len(self.seen)}_{n}", name, args) for n, (name, args) in enumerate(calls)], "tool_use", Usage(calls=1, input_tokens=100, output_tokens=10), "scripted")


def make_run(tmp_path, rounds, *, mode="cap", gateway=None, **options):
    model = Scripted(rounds)
    gateway = gateway or FakeGateway()
    run = TaskRun(
        TaskSpec(task="count the objects", options=TaskOptions(mode=mode, final_capture=False, **options)),
        runs_root=tmp_path,
        model_factory=lambda provider, name, effort: model,
        gateway_factory=lambda run: gateway,
    )
    return run, model, gateway


async def test_a_task_runs_observation_cells_and_finish(tmp_path):
    run, model, gateway = make_run(
        tmp_path,
        [
            [("python", {"code": "n = len(obs.scene.instances)\nprint('objects', n)\nn"})],
            [("finish", {"outcome": "success", "summary": "four objects", "evidence": "chest capture"})],
        ],
    )
    result = await run.run()
    assert result["outcome"] == "success"
    assert result["rounds"] == 2
    system, first, tools = model.seen[0]
    assert "skills.pick" in system and tools == ["python", "finish"]
    text = first["content"][0]["text"]
    assert "count the objects" in text and "4 object(s) on it" in text
    assert any(block["type"] == "image" for block in first["content"])
    cell_result = model.seen[1][1]["content"][0]["content"][0]["text"]
    assert "objects 4" in cell_result
    record = json.loads((run.run_dir / "result.json").read_text())
    assert record["model"]["calls"] == 2 and record["cells"] == 2
    kinds = [json.loads(line)["kind"] for line in (run.run_dir / "events.jsonl").read_text().splitlines()]
    assert kinds[0] == "task_start" and kinds[-1] == "task_end" and "image" in kinds
    assert "robot.move_to_ready" in gateway.calls
    session = json.loads((run.run_dir / "session.json").read_text())
    assert session["status"] == "finished" and session["outcome"]["outcome"] == "success"
    assert len(session["latest_observation"]["objects"]) == 4
    assert session["grippers"] == {"left_gripper": 1.0, "right_gripper": 1.0}
    assert "session: gripper openings now" in cell_result
    candidate = (run.run_dir / "candidate_policy.py").read_text()
    assert "unvalidated" in candidate and "len(obs.scene.instances)" in candidate
    index = (tmp_path / "candidates" / "index.jsonl").read_text().splitlines()
    assert json.loads(index[0])["task_id"] == run.task_id


async def test_a_cell_error_reaches_the_model_with_its_traceback(tmp_path):
    run, model, _ = make_run(
        tmp_path,
        [
            [("python", {"code": "robot.move_arm('left_arm', [0.3, 0.0, 0.5])"})],
            [("finish", {"outcome": "failed", "summary": "refused", "evidence": "error"})],
        ],
    )
    result = await run.run()
    assert result["outcome"] == "failed"
    shown = model.seen[1][1]["content"][0]
    assert shown["is_error"] is True
    assert "RobotError" in shown["content"][0]["text"] and "rejected" in shown["content"][0]["text"]


async def test_direct_tools_mode_offers_only_the_fixed_tools(tmp_path):
    run, model, _ = make_run(
        tmp_path,
        [[("pick", {"instance": 99, "arm": "auto"})], [("finish", {"outcome": "infeasible", "summary": "no such object", "evidence": "-"})]],
        mode="direct_tools",
    )
    result = await run.run()
    assert result["outcome"] == "infeasible"
    _, _, tools = model.seen[0]
    assert "python" not in tools and "pick" in tools and "finish" in tools
    shown = model.seen[1][1]["content"][0]["content"][0]["text"]
    assert "has no object 99" in shown


def test_direct_tools_refuse_bad_numbers():
    with pytest.raises(ValueError):
        direct_tools.translate("place_at", {"x": "0.2; import os", "y": 0, "arm": "auto"})
    with pytest.raises(ValueError):
        direct_tools.translate("pick", {"instance": True, "arm": "auto"})
    with pytest.raises(ValueError):
        direct_tools.translate("pick", {"instance": 1, "arm": "both"})
    assert "skills.place_at(0.2, -0.1" in direct_tools.translate("place_at", {"x": 0.2, "y": -0.1, "arm": "auto"})


async def test_stop_during_a_cell_ends_the_task_cancelled_and_stops_the_robot(tmp_path):
    blocker = asyncio.Event()
    gateway = FakeGateway()
    run, model, _ = make_run(tmp_path, [[("python", {"code": "robot.move_to_ready()"})]], gateway=gateway)
    gateway.block_motion = blocker
    gateway_first = gateway.execute

    async def slow_after_start(op, args):
        if op == "robot.move_to_ready" and len(run.cells) >= 1:
            await asyncio.sleep(30)
        return await gateway_first(op, args)

    gateway.execute = slow_after_start
    gateway.block_motion = None
    task = asyncio.create_task(run.run())
    for _ in range(200):
        await asyncio.sleep(0.1)
        if len(run.cells) >= 1 and run.events.recent("cell_start")[-1:] and run.events.recent("cell_start")[-1]["label"] == "director":
            break
    await asyncio.sleep(0.5)
    await run.stop("test stop")
    result = await asyncio.wait_for(task, 20)
    assert result["outcome"] == "cancelled"
    assert gateway.stopped and gateway.cancelled
    kinds = [event["kind"] for event in run.events.recent()]
    assert "stop_requested" in kinds and "stopped" in kinds


async def test_budget_of_model_calls_ends_the_task(tmp_path):
    run, _, _ = make_run(tmp_path, [[("python", {"code": "1"})]] * 3, max_model_calls=2)
    result = await run.run()
    assert result["outcome"] == "failed"
    assert result["reason"] == "budget: model calls"


def test_options_reject_unknown_keys_and_modes():
    with pytest.raises(ValueError):
        TaskOptions.from_dict({"nonsense": 1})
    with pytest.raises(ValueError):
        TaskOptions.from_dict({"mode": "free"})
    assert TaskOptions.from_dict({"max_wall_s": 30}).max_wall_s == 30.0
