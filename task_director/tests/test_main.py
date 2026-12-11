"""The node's own setup in the generated harness, over the wire: without a
model provider it serves get_state with no provider, and refuses a run
task_refused after the feedback task_starts and task_ends."""

from __future__ import annotations

import asyncio
import json
from importlib.resources import files

from types import SimpleNamespace

import capnp
import peppylib
from peppygen.fixtures import harness
from peppygen.parameters import Parameters

from task_director import __main__ as main
from task_director.model import NO_PROVIDER

CONTRACT = peppylib.SenderTarget.contract("task_director", "v1")
CALLER_CORE_NODE = "fixture-core"
CALLER = "workflow_director_inst"


def schema(name: str):
    return capnp.load(str(files("peppygen") / "capnp" / f"{name}.capnp"))


async def test_the_node_serves_its_members_without_a_provider(tmp_path, monkeypatch) -> None:
    for variable in ("ANTHROPIC_API_KEY", "OPENAI_COMPATIBLE_API_BASE", "OPENAI_COMPATIBLE_API_KEY"):
        monkeypatch.delenv(variable, raising=False)
    # The pytest process stays dumpable: other tests read /proc of their workers.
    monkeypatch.setattr(main, "make_non_dumpable", lambda: None)
    parameters = Parameters(model="m", require_landlock=True, runs_root=str(tmp_path), vlm_model="v")
    async with harness.start(main.setup, parameters=parameters) as fixture:
        node = fixture.node_producer_ref()
        await peppylib.testing.wait_service_reachable(fixture.session, CALLER_CORE_NODE, CALLER, CONTRACT, "get_state", node)
        reply = await peppylib.ServiceMessenger.poll(fixture.session, CALLER_CORE_NODE, CALLER, CONTRACT, "get_state", node, b"", 5.0)
        with schema("task_director_v1_get_state_response_message").TaskDirectorV1GetStateResponseMessage.from_bytes(reply.payload) as state:
            assert (state.currentTask, state.instruction, state.modelProvider) == ("", "", "")

        goal = schema("task_director_v1_run_goal_request_message").TaskDirectorV1RunGoalRequestMessage.new_message()
        goal.task = "Put the red apple on the plate."
        goal.startedBy = "test"
        await peppylib.testing.wait_action_reachable(fixture.session, CALLER_CORE_NODE, CALLER, CONTRACT, "run", node)
        handle = await peppylib.ActionMessenger.send_goal(fixture.session, CALLER_CORE_NODE, CALLER, CONTRACT, "run", node, goal.to_bytes(), None, 5.0)
        assert handle.accepted
        feedback = schema("task_director_v1_run_feedback_message").TaskDirectorV1RunFeedbackMessage
        events = []
        while True:
            try:
                message = await asyncio.wait_for(handle.on_next_feedback(), 30.0)
            except RuntimeError:
                break
            with feedback.from_bytes(message.payload) as item:
                events.append((item.event, item.details))
        assert [event for event, _ in events] == ["task_starts", "task_ends"]
        assert json.loads(events[-1][1])["outcome"] == "refused"
        result = await peppylib.ActionMessenger.request_result(fixture.session, handle, 30.0)
        assert (result.failure_kind, result.failure_message) == ("task_refused", NO_PROVIDER)


def test_the_robot_is_named_by_the_copy_else_by_the_instance_id() -> None:
    # NodeRunner.copy() gives the name of the copy as text, or None.
    assert main.robot_name(SimpleNamespace(copy=lambda: "alpha", bound_instance_id=lambda: "alpha_task_director")) == "alpha"
    assert main.robot_name(SimpleNamespace(copy=lambda: None, bound_instance_id=lambda: "task_director")) == "task_director"
