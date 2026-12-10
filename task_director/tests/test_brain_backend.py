"""The existing Peppy brain backend withheld (`brain_backend` "off"): the
option and its environment, the gateway's refusal, the policy's refusal, the
Director's manual, the run record, and both Director modes."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from brainlib import api, policies
from brainlib.errors import REFUSED, RobotError
from task_director import cli, direct_tools, prompts, runner
from task_director.gateway import OPERATIONS, RobotGateway
from task_director.runner import (
    DEFAULT_BRAIN_BACKEND_REASON,
    TaskOptions,
    TaskRun,
    TaskSpec,
    options_from_env,
)
from task_director.service import BrainService, service_default_options

sys.path.insert(0, str(Path(__file__).parent))
from test_gateway import fake_robot, make_gateway, mutating_calls
from test_runner import FakeGateway, Scripted, _have_apptainer

REASON = "the Gemini key of vlm_router_brain is out of quota (429 RESOURCE_EXHAUSTED)"
BRAIN_OPS = sorted(op for op in OPERATIONS if op.startswith("brain."))
# What the Director's manual says about the backend: its operations, the
# policy, the `brain` name.
BRAIN_MENTION = re.compile(r"brain\.|peppy_brain|Peppy brain|\bbrain\b")


def brain_lines(text: str) -> list[str]:
    return [line for line in text.splitlines() if BRAIN_MENTION.search(line)]


# --- The option and its environment ---------------------------------------------------


def test_brain_backend_option_defaults_on_and_validates() -> None:
    assert TaskOptions().brain_backend == "on" and TaskOptions().brain_backend_withheld() is None
    assert TaskOptions.from_dict({"brain_backend": " OFF "}).brain_backend == "off"
    assert TaskOptions.from_dict({"brain_backend": "off"}).brain_backend_withheld() == DEFAULT_BRAIN_BACKEND_REASON
    assert TaskOptions.from_dict({"brain_backend": "off", "brain_backend_reason": REASON}).brain_backend_withheld() == REASON
    assert TaskOptions.from_dict({"brain_backend": "on", "brain_backend_reason": REASON}).brain_backend_withheld() is None
    with pytest.raises(ValueError, match="brain_backend"):
        TaskOptions.from_dict({"brain_backend": "maybe"})


def test_options_from_env() -> None:
    assert options_from_env({}) == {}
    assert options_from_env({"INTELLIGENCE_BRAIN_BACKEND": "", "INTELLIGENCE_BRAIN_BACKEND_REASON": " "}) == {}
    assert options_from_env({"INTELLIGENCE_BRAIN_BACKEND": " Off", "INTELLIGENCE_BRAIN_BACKEND_REASON": REASON}) == {
        "brain_backend": "off",
        "brain_backend_reason": REASON,
    }


def test_service_defaults_take_the_environment_then_the_command_line() -> None:
    environ = {"INTELLIGENCE_BRAIN_BACKEND": "off", "INTELLIGENCE_BRAIN_BACKEND_REASON": REASON}
    assert service_default_options({"model": "m"}, environ) == {"brain_backend": "off", "brain_backend_reason": REASON, "model": "m"}
    assert service_default_options({"brain_backend": "on"}, environ)["brain_backend"] == "on"
    assert service_default_options(None, {}) == {}
    with pytest.raises(ValueError, match="brain_backend"):
        service_default_options(None, {"INTELLIGENCE_BRAIN_BACKEND": "disabled"})


async def test_service_tasks_and_health_carry_the_setting(tmp_path) -> None:
    service = BrainService(runs_root=tmp_path, default_options=service_default_options(None, {"INTELLIGENCE_BRAIN_BACKEND": "off", "INTELLIGENCE_BRAIN_BACKEND_REASON": REASON}))
    health = json.loads((await service.health(None)).text)
    assert health["brain_backend"] == "off" and health["brain_backend_reason"] == REASON
    on = BrainService(runs_root=tmp_path)
    assert json.loads((await on.health(None)).text)["brain_backend"] == "on"
    # A task's options start from the service's defaults (see start_task).
    assert TaskOptions.from_dict({**service.default_options, "model": "m"}).brain_backend_withheld() == REASON


async def test_cli_run_takes_the_environment_and_options_override_it(tmp_path, monkeypatch) -> None:
    built: list[TaskSpec] = []

    class StubRun:
        def __init__(self, spec, **_kwargs):
            built.append(spec)
            self.task_id = "t"
            self.run_dir = tmp_path
            self.events = SimpleNamespace(subscribe=lambda _callback: None)

        async def run(self):
            return {"outcome": "success", "reason": "", "summary": "", "evidence": "", "wall_s": 0.0, "rounds": 0, "model": {}}

        async def stop(self, _reason):
            return None

    monkeypatch.setattr(runner, "TaskRun", StubRun)
    monkeypatch.setenv("INTELLIGENCE_BRAIN_BACKEND", "off")
    monkeypatch.setenv("INTELLIGENCE_BRAIN_BACKEND_REASON", REASON)
    args = SimpleNamespace(task="look", robot="alpha", context=None, option=[], runs=tmp_path, endpoint="http://127.0.0.1:1/mcp", no_lease=True, lease_url=None)
    assert await cli.run_one(args) == 0
    assert built[-1].options.brain_backend == "off" and built[-1].options.brain_backend_withheld() == REASON
    args.option = ["brain_backend=on"]
    await cli.run_one(args)
    assert built[-1].options.brain_backend == "on"
    monkeypatch.delenv("INTELLIGENCE_BRAIN_BACKEND")
    monkeypatch.delenv("INTELLIGENCE_BRAIN_BACKEND_REASON")
    args.option = []
    await cli.run_one(args)
    assert built[-1].options.brain_backend == "on"


# --- The gateway -------------------------------------------------------------------------


@pytest.mark.parametrize("op", BRAIN_OPS)
async def test_gateway_refuses_every_brain_operation_before_sending(tmp_path, op: str) -> None:
    fake, _ = fake_robot()
    gateway, events = make_gateway(tmp_path, fake)
    gateway.brain_backend_withheld = REASON
    with pytest.raises(RobotError) as raised:
        await gateway.execute(op, {"item_id": "i1"} if op == "brain.grab_item" else {})
    assert (raised.value.outcome, raised.value.failure_kind, raised.value.operation) == (REFUSED, "unavailable", op)
    assert "withheld in this deployment" in raised.value.message and REASON in raised.value.message
    assert fake.requests == []  # not even the tool's schema
    assert events.recent("op")[-1]["outcome"] == "refused" and gateway.metrics()["robot_actions"] == 0


async def test_gateway_brain_method_and_constructor(tmp_path) -> None:
    from test_mcp import ENDPOINT

    from task_director.events import EventLog
    from task_director.mcp import McpClient

    fake, _ = fake_robot()
    client = McpClient(ENDPOINT, transport=fake.transport())
    gateway = RobotGateway(client, "alpha", EventLog(tmp_path / "events.jsonl", task_id="t"), brain_backend_withheld=REASON)
    with pytest.raises(RobotError) as raised:
        await gateway.brain("scan_items")
    assert raised.value.failure_kind == "unavailable"
    # The rest of the robot works.
    assert (await gateway.move_gripper("left_gripper", 1.0))["final_opening"] == 1.0
    assert mutating_calls(fake, "brain.scan_items") == []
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


# --- A task end to end (the Apptainer worker) --------------------------------------------------


class BrainGateway(FakeGateway):
    """The fake robot, with `brain.*` served by a real RobotGateway over the
    fake endpoint, so that the runner's setting reaches a real gateway."""

    def __init__(self, tmp_path):
        super().__init__()
        self.endpoint, _ = fake_robot()
        self.real, _ = make_gateway(tmp_path, self.endpoint)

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


def make_task(tmp_path, rounds, *, mode="cap", **options):
    model = Scripted(rounds)
    gateway = BrainGateway(tmp_path)
    run = TaskRun(
        TaskSpec(task="count the objects", options=TaskOptions(mode=mode, final_capture=False, **options)),
        runs_root=tmp_path,
        model_factory=lambda provider, name, effort: model,
        gateway_factory=lambda run: gateway,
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


@pytest.mark.skipif(not _have_apptainer(), reason="no apptainer")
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
    assert gateway.endpoint.requests == []  # the gateway refused before the endpoint
    motions_after_observation = [op for op in gateway.calls[gateway.calls.index("brain.scan_items") :] if op.startswith("robot.move")]
    assert motions_after_observation == []
    record = json.loads((run.run_dir / "result.json").read_text())
    assert record["brain_backend"] == {"setting": "off", "withheld_reason": REASON}
    assert record["options"]["brain_backend"] == "off" and record["options"]["brain_backend_reason"] == REASON
    events = [json.loads(line) for line in (run.run_dir / "events.jsonl").read_text().splitlines()]
    assert events[0]["options"]["brain_backend"] == "off"
    assert any(event["kind"] == "brain_backend_withheld" and event["reason"] == REASON for event in events)
    assert result["outcome"] == "failed"


@pytest.mark.skipif(not _have_apptainer(), reason="no apptainer")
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
    assert mutating_calls(gateway.endpoint, "brain.scan_items")
    record = json.loads((run.run_dir / "result.json").read_text())
    assert record["brain_backend"] == {"setting": "on", "withheld_reason": None}


@pytest.mark.skipif(not _have_apptainer(), reason="no apptainer")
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
