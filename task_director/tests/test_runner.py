"""TaskRun end to end offline: the real confined worker, a scripted model,
and a fake robot that serves the recorded scene_a frames."""

import asyncio
import json

import pytest

from fakes import FakeGateway, FakeProvider, Scripted, opener
from task_director import direct_tools
from task_director.runner import TaskOptions, TaskRun, TaskSpec


def make_run(tmp_path, rounds, *, mode="cap", gateway=None, **options):
    model = Scripted(rounds)
    gateway = gateway or FakeGateway()
    run = TaskRun(
        TaskSpec(task="count the objects", robot="alpha", options=TaskOptions(mode=mode, final_capture=False, **options)),
        runs_root=tmp_path,
        provider=FakeProvider(model),
        open_gateway=opener(gateway),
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


class PlannerGateway(FakeGateway):
    """A fake robot with hand links and a planner's scene that holds `objects`
    (attached ones and those allowed to touch links) of earlier tasks."""

    def __init__(self, scene):
        super().__init__()
        self.scene = scene

    async def execute(self, op, args):
        if op == "robot.info":
            info = await super().execute(op, args)
            for arm in info["arms"]:
                side = arm["name"].split("_")[0]
                arm["grasp_link"] = f"openarm_{side}_tcp"
                arm["gripper_links"] = [f"openarm_{side}_ee_link1", f"openarm_{side}_ee_link2"]
            return info
        if op == "planner.get_planning_scene":
            self.calls.append(op)
            return self.scene
        if op in ("planner.apply_attached_collision_object", "planner.apply_collision_objects"):
            self.calls.append(op)
            self.scene = {"objects": [], "attached_objects": [], "allowed_pairs": []}
            return {}
        return await super().execute(op, args)


STOPPED_PICK = "brainlib/0a1b2c3d-1"


@pytest.mark.parametrize(
    "scene, left_at",
    [
        # A pick stopped after its grasp: the object attached to the right hand.
        ({"objects": [], "attached_objects": [{"id": STOPPED_PICK, "frame": "openarm_right_tcp"}], "allowed_pairs": []}, "right_arm"),
        # A pick stopped while the left jaws closed: the object allowed to touch them.
        ({"objects": [{"id": STOPPED_PICK}], "attached_objects": [], "allowed_pairs": [{"name_a": STOPPED_PICK, "name_b": "openarm_left_ee_link1"}]}, "left_arm"),
        # The same, on a robot whose gripper link sorts before the object.
        ({"objects": [{"id": STOPPED_PICK}], "attached_objects": [], "allowed_pairs": [{"name_a": "openarm_left_ee_link1", "name_b": STOPPED_PICK}]}, "left_arm"),
        # An item that the robot's brain grabbed and holds (a workflow step, or a cell).
        ({"objects": [], "attached_objects": [{"id": "brain/red_apple_1", "frame": "openarm_left_tcp"}], "allowed_pairs": []}, "left_arm"),
        # An obstacle box of an earlier task, at no hand, and another client's object at a hand.
        ({"objects": [{"id": STOPPED_PICK}], "attached_objects": [{"id": "other/box", "frame": "openarm_left_tcp"}], "allowed_pairs": [{"name_a": STOPPED_PICK, "name_b": "occupancy_map"}]}, None),
    ],
)
async def test_a_hand_that_a_stopped_pick_left_at_an_object_keeps_the_arms_still(tmp_path, scene, left_at):
    gateway = PlannerGateway(scene)
    run, model, _ = make_run(tmp_path, [[("finish", {"outcome": "success", "summary": "looked", "evidence": "chest capture"})]], gateway=gateway)
    result = await run.run()
    assert result["outcome"] == "success"
    text = model.seen[0][1]["content"][0]["text"]
    if left_at:
        assert "robot.move_to_ready" not in gateway.calls
        assert f"An earlier task left the hand of {left_at} at an object" in text
        assert "if the task allows no motion, move nothing" in text
    else:
        assert "robot.move_to_ready" in gateway.calls
        assert "An earlier task left" not in text and "The arms were not moved" not in text
    assert "4 object(s) on it" in text


async def test_after_a_stopped_task_the_first_observation_keeps_the_arms_still(tmp_path):
    gateway = FakeGateway()
    model = Scripted([[("finish", {"outcome": "success", "summary": "looked", "evidence": "chest capture"})]])
    run = TaskRun(
        TaskSpec(task="say what is on the table", robot="alpha", options=TaskOptions(final_capture=False)),
        runs_root=tmp_path,
        provider=FakeProvider(model),
        open_gateway=opener(gateway),
        after_stop=True,
    )
    assert (await run.run())["outcome"] == "success"
    text = model.seen[0][1]["content"][0]["text"]
    assert "robot.move_to_ready" not in gateway.calls
    assert "The previous task on this robot was stopped before it ended, or ran before the director started" in text and "4 object(s) on it" in text


async def test_a_task_closes_its_model_clients_when_it_ends(tmp_path):
    # The Director's model, then the VLM that a cell asks (the same fake model).
    run, model, _ = make_run(
        tmp_path,
        [
            [("python", {"code": "print(vlm.ask('what is on the table?', []))"})],
            [],
            [("finish", {"outcome": "success", "summary": "asked", "evidence": "the answer"})],
        ],
    )
    assert (await run.run())["outcome"] == "success"
    assert model.closed == 2 and run._model is None and run._vlm is None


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
    gateway = FakeGateway()
    run, _, _ = make_run(tmp_path, [[("python", {"code": "robot.move_to_ready()"})]], gateway=gateway)
    started = asyncio.Event()
    execute = gateway.execute

    async def held_in_the_director_cell(op, args):
        if op == "robot.move_to_ready" and run.cells:
            gateway.hold_motion = True
            started.set()
        return await execute(op, args)

    gateway.execute = held_in_the_director_cell
    task = asyncio.create_task(run.run())
    await asyncio.wait_for(started.wait(), 60)
    await run.stop("test stop")
    result = await asyncio.wait_for(task, 60)
    assert result["outcome"] == "cancelled" and result["stopped_by_caller"] is True
    assert gateway.stopped and gateway.cancelled and gateway.closed
    kinds = [json.loads(line)["kind"] for line in (run.run_dir / "events.jsonl").read_text().splitlines()]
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


@pytest.mark.parametrize(
    "options",
    [
        {"final_capture": "false"},
        {"final_capture": 0},
        {"max_wall_s": True},
        {"max_wall_s": "30"},
        {"max_wall_s": float("nan")},
        {"max_wall_s": float("inf")},
        {"max_wall_s": 0},
        {"max_robot_actions": -1},
        {"max_robot_actions": 2.5},
        {"max_rounds": 10**400},
        {"memory_limit_mb": 1e300},
        {"memory_limit_mb": 1},
        {"max_wall_s": 86400},
        {"model": 5},
        {"brain_backend": "maybe"},
    ],
)
def test_options_reject_values_of_the_wrong_kind(options):
    with pytest.raises(ValueError):
        TaskOptions.from_dict(options)


def test_options_take_the_node_defaults_under_the_task_options():
    defaults = {"model": "node-model", "vlm_model": "node-vlm"}
    options = TaskOptions.from_dict({"vlm_model": "task-vlm", "max_rounds": 4.0, "final_capture": False}, defaults)
    assert (options.model, options.vlm_model, options.max_rounds, options.final_capture) == ("node-model", "task-vlm", 4, False)
    assert isinstance(options.max_rounds, int)


async def test_the_result_records_the_provider_and_the_sandbox(tmp_path):
    run, _, _ = make_run(tmp_path, [[("finish", {"outcome": "success", "summary": "done", "evidence": "-"})]])
    result = await run.run()
    assert result["model"]["provider"] == "fake"
    assert result["sandbox"]["process"] == "child" and result["sandbox"]["seccomp"] is True
    session = json.loads((run.run_dir / "session.json").read_text())
    assert session["sandbox"] == result["sandbox"]
    assert run.provider.made == [("claude-opus-5-5", "high")]


async def test_without_a_provider_the_task_is_refused_before_the_robot(tmp_path):
    gateway = FakeGateway()
    run = TaskRun(TaskSpec(task="count the objects", robot="alpha"), runs_root=tmp_path, provider=None, open_gateway=opener(gateway))
    result = await run.run()
    assert result["outcome"] == "refused" and "no model provider" in result["reason"]
    assert gateway.calls == [] and result["model"]["provider"] is None
