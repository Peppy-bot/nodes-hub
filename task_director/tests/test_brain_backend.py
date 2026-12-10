"""The existing Peppy brain backend withheld (`brain_backend` "off", or a
robot that implements none of its contracts): the option, the gateway's
refusal, the policy's refusal, the Director's manual, the run record, and
both Director modes."""

from __future__ import annotations

import json
import re

import pytest

from brainlib import api, policies
from brainlib.errors import REFUSED, RobotError
from fakes import FakeFleet, FakeGateway, FakeProvider, Scripted, opener
from task_director import direct_tools, prompts
from task_director.events import EventLog
from task_director.gateway import OPERATIONS, RobotGateway
from task_director.runner import DEFAULT_BRAIN_BACKEND_REASON, TaskOptions, TaskRun, TaskSpec
from test_gateway import fake_robot, make_gateway, sent

REASON = "the Gemini key of vlm_router_brain is out of quota (429 RESOURCE_EXHAUSTED)"
BRAIN_OPS = sorted(op for op in OPERATIONS if op.startswith("brain."))
# What the Director's manual says about the backend: its operations, the
# policy, the `brain` name.
BRAIN_MENTION = re.compile(r"brain\.|peppy_brain|Peppy brain|\bbrain\b")


def brain_lines(text: str) -> list[str]:
    return [line for line in text.splitlines() if BRAIN_MENTION.search(line)]


# --- The option ----------------------------------------------------------------------


def test_brain_backend_option_defaults_on_and_validates() -> None:
    assert TaskOptions().brain_backend == "on" and TaskOptions().brain_backend_withheld() is None
    assert TaskOptions.from_dict({"brain_backend": " OFF "}).brain_backend == "off"
    assert TaskOptions.from_dict({"brain_backend": "off"}).brain_backend_withheld() == DEFAULT_BRAIN_BACKEND_REASON
    assert TaskOptions.from_dict({"brain_backend": "off", "brain_backend_reason": REASON}).brain_backend_withheld() == REASON
    assert TaskOptions.from_dict({"brain_backend": "on", "brain_backend_reason": REASON}).brain_backend_withheld() is None
    with pytest.raises(ValueError, match="brain_backend"):
        TaskOptions.from_dict({"brain_backend": "maybe"})


# --- The gateway -------------------------------------------------------------------------


@pytest.mark.parametrize("op", BRAIN_OPS)
async def test_gateway_refuses_every_brain_operation_before_sending(tmp_path, op: str) -> None:
    port, _ = fake_robot()
    gateway, events = make_gateway(tmp_path, port)
    gateway.brain_backend_withheld = REASON
    with pytest.raises(RobotError) as raised:
        await gateway.execute(op, {"item_id": "i1"} if op == "brain.grab_item" else {})
    assert (raised.value.outcome, raised.value.failure_kind, raised.value.operation) == (REFUSED, "unavailable", op)
    assert "withheld in this deployment" in raised.value.message and REASON in raised.value.message
    assert port.calls == []  # not even the member's format
    assert events.recent("op")[-1]["outcome"] == "refused" and gateway.metrics()["robot_actions"] == 0


async def test_gateway_brain_method_and_constructor(tmp_path) -> None:
    port, _ = fake_robot()
    gateway = RobotGateway(port, EventLog(tmp_path / "events.jsonl", task_id="t"), brain_backend_withheld=REASON)
    with pytest.raises(RobotError) as raised:
        await gateway.brain("scan_items")
    assert raised.value.failure_kind == "unavailable"
    # The rest of the robot works.
    assert (await gateway.move_gripper("left_gripper", 1.0))["final_opening"] == 1.0
    assert sent(port, "item_perception", "scan_items") == []
    gateway.brain_backend_withheld = None
    assert (await gateway.execute("brain.scan_items", {}))["labels"] == ["apple"]


# --- The policy ----------------------------------------------------------------------


class Host:
    """A transport that answers session.capabilities and records the rest."""

    def __init__(self, capabilities):
        self.capabilities = capabilities
        self.calls: list[str] = []

    def call(self, op, args):
        self.calls.append(op)
        if op == "session.capabilities":
            if isinstance(self.capabilities, Exception):
                raise self.capabilities
            return self.capabilities
        if op == "brain.identify_item":
            raise RobotError(op, "failed", "not_found", "nothing matches")
        return None


@pytest.fixture
def host_off():
    host = Host({"brain_backend": "off", "brain_backend_reason": REASON})
    api.set_transport(host)
    yield host
    api.set_transport(None)


def test_policy_run_raises_the_refusal_before_any_motion(host_off) -> None:
    for call in (lambda: policies.run("peppy_brain.pick_place", item="the apple", target="the plate"), lambda: policies.peppy_brain_pick_place("the apple", "the plate")):
        with pytest.raises(RobotError) as raised:
            call()
        assert (raised.value.outcome, raised.value.failure_kind, raised.value.operation) == (REFUSED, "unavailable", "peppy_brain.pick_place")
        assert REASON in raised.value.message
    assert set(host_off.calls) == {"session.capabilities"}
    assert policies.names() == ["skills.pick_place"]


@pytest.mark.parametrize("capabilities", [{"brain_backend": "on", "brain_backend_reason": ""}, None, RobotError("session.capabilities", "blocked", "not_allowed", "x")])
def test_policy_runs_when_the_host_offers_the_backend_or_does_not_say(capabilities) -> None:
    host = Host(capabilities)
    api.set_transport(host)
    try:
        result = policies.run("peppy_brain.pick_place", item="the apple", target="the plate")
        assert result.outcome == "infeasible"  # the backend was asked
        assert "brain.identify_item" in host.calls
        assert policies.names() == ["peppy_brain.pick_place", "skills.pick_place"]
    finally:
        api.set_transport(None)


# --- The Director's manual -----------------------------------------------------------------


def test_manual_leaves_the_backend_out_in_one_line() -> None:
    offered = prompts.system_text()
    assert "brain.scan_items" in offered and "policies.peppy_brain_pick_place" in offered and "robot, brain, vlm" in offered
    withheld = prompts.system_text(brain_backend_withheld=REASON)
    lines = brain_lines(withheld)
    assert lines == [prompts.brain_backend_unavailable_line(REASON)]
    assert REASON in lines[0] and "unavailable" in lines[0]
    assert "Names a cell starts with: robot, vlm, show" in withheld
    assert "policies.skills_pick_place" in withheld and "robot.move_arm_planned" in withheld and "vlm.ask" in withheld


def test_direct_tools_never_offer_the_backend() -> None:
    assert brain_lines(direct_tools.SYSTEM) == []
    assert not any(BRAIN_MENTION.search(json.dumps(tool)) for tool in direct_tools.TOOLS)
    cells = [
        direct_tools.translate(name, args)
        for name, args in [
            ("observe", {}),
            ("pick", {"instance": 1, "arm": "auto"}),
            ("place_on", {"instance": 2, "arm": "left_arm"}),
            ("place_at", {"x": 0.3, "y": 0.1, "arm": "auto"}),
            ("look_from_above", {"x": 0.3, "y": 0.1, "arm": "auto"}),
            ("release", {"arm": "auto"}),
            ("arms_to_ready", {}),
        ]
    ]
    assert not any("brain." in cell or "policies" in cell for cell in cells)


# --- A task end to end (the real worker) ------------------------------------------------------


class BrainGateway(FakeGateway):
    """The fake robot, with `brain.*` served by a real RobotGateway over the
    fake port, so that the runner's setting reaches a real gateway."""

    def __init__(self, tmp_path, *, brain_contracts=True):
        self.port, _ = fake_robot()
        if not brain_contracts:
            del self.port.instances["item_perception"], self.port.instances["item_manipulation"]
        self.real, _ = make_gateway(tmp_path, self.port)
        super().__init__()

    def brain_backend_absent(self):
        return self.real.brain_backend_absent()

    @property
    def brain_backend_withheld(self):
        return self.real.brain_backend_withheld

    @brain_backend_withheld.setter
    def brain_backend_withheld(self, value):
        self.real.brain_backend_withheld = value

    async def execute(self, op, args):
        if op.startswith("brain."):
            self.calls.append(op)
            return await self.real.execute(op, args)
        return await super().execute(op, args)


def make_task(tmp_path, rounds, *, mode="cap", brain_contracts=True, **options):
    model = Scripted(rounds)
    gateway = BrainGateway(tmp_path, brain_contracts=brain_contracts)
    run = TaskRun(
        TaskSpec(task="count the objects", robot="alpha", options=TaskOptions(mode=mode, final_capture=False, **options)),
        runs_root=tmp_path,
        fleet=FakeFleet(),
        provider=FakeProvider(model),
        open_gateway=opener(gateway),
    )
    return run, model, gateway


CELL = """\
try:
    brain.scan_items()
except RobotError as error:
    print("scan:", error.outcome, error.failure_kind, error.message)
try:
    policies.run("peppy_brain.pick_place", item="the apple", target="the plate")
except RobotError as error:
    print("policy:", error.operation, error.outcome, error.failure_kind)
print("policies:", policies.names())
"""


async def test_a_task_with_the_backend_off(tmp_path) -> None:
    run, model, gateway = make_task(
        tmp_path,
        [[("python", {"code": CELL})], [("finish", {"outcome": "failed", "summary": "no backend", "evidence": "refused"})]],
        brain_backend="off",
        brain_backend_reason=REASON,
    )
    result = await run.run()
    system, _, tools = model.seen[0]
    assert tools == ["python", "finish"]
    assert brain_lines(system) == [prompts.brain_backend_unavailable_line(REASON)]
    shown = model.seen[1][1]["content"][0]["content"][0]["text"]
    assert "scan: refused unavailable the existing Peppy brain backend" in shown and REASON in shown
    assert "policy: peppy_brain.pick_place refused unavailable" in shown
    assert "policies: ['skills.pick_place']" in shown
    assert gateway.port.calls == []  # the gateway refused before the robot
    motions_after_observation = [op for op in gateway.calls[gateway.calls.index("brain.scan_items") :] if op.startswith("robot.move")]
    assert motions_after_observation == []
    record = json.loads((run.run_dir / "result.json").read_text())
    assert record["brain_backend"] == {"setting": "off", "withheld_reason": REASON}
    assert record["options"]["brain_backend"] == "off" and record["options"]["brain_backend_reason"] == REASON
    events = [json.loads(line) for line in (run.run_dir / "events.jsonl").read_text().splitlines()]
    assert events[0]["options"]["brain_backend"] == "off"
    assert any(event["kind"] == "brain_backend_withheld" and event["reason"] == REASON for event in events)
    assert result["outcome"] == "failed"


async def test_a_task_with_the_backend_on_offers_it(tmp_path) -> None:
    run, model, gateway = make_task(
        tmp_path,
        [[("python", {"code": "print(brain.scan_items()['labels'], policies.names())"})], [("finish", {"outcome": "success", "summary": "ok", "evidence": "-"})]],
    )
    await run.run()
    system = model.seen[0][0]
    assert "brain.scan_items" in system and "policies.peppy_brain_pick_place" in system
    shown = model.seen[1][1]["content"][0]["content"][0]["text"]
    assert "['apple'] ['peppy_brain.pick_place', 'skills.pick_place']" in shown
    assert sent(gateway.port, "item_perception", "scan_items")
    record = json.loads((run.run_dir / "result.json").read_text())
    assert record["brain_backend"] == {"setting": "on", "withheld_reason": None}


async def test_direct_tools_task_with_the_backend_off(tmp_path) -> None:
    run, model, gateway = make_task(
        tmp_path,
        [[("observe", {})], [("finish", {"outcome": "success", "summary": "looked", "evidence": "-"})]],
        mode="direct_tools",
        brain_backend="off",
        brain_backend_reason=REASON,
    )
    result = await run.run()
    system, _, tools = model.seen[0]
    assert system == direct_tools.SYSTEM and brain_lines(system) == []
    assert set(tools) == {tool["name"] for tool in direct_tools.TOOLS} | {"finish"}
    assert not any(op.startswith("brain.") for op in gateway.calls)
    assert result["outcome"] == "success" and result["brain_backend"] == {"setting": "off", "withheld_reason": REASON}


async def test_a_task_on_a_robot_without_the_brain_contracts_withholds_the_backend(tmp_path) -> None:
    run, model, gateway = make_task(
        tmp_path,
        [[("python", {"code": CELL})], [("finish", {"outcome": "failed", "summary": "no backend", "evidence": "refused"})]],
        brain_contracts=False,
    )
    result = await run.run()
    reason = "robot alpha implements neither item_perception nor item_manipulation"
    assert brain_lines(model.seen[0][0]) == [prompts.brain_backend_unavailable_line(reason)]
    shown = model.seen[1][1]["content"][0]["content"][0]["text"]
    assert "scan: refused unavailable" in shown and reason in shown
    assert "policies: ['skills.pick_place']" in shown
    assert gateway.port.calls == []
    assert result["brain_backend"] == {"setting": "on", "withheld_reason": reason}
