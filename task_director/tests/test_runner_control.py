"""TaskRun's control paths without a worker: a stop whose
reconciliation raises, and a cell that ends with the gateway's motion locked."""

import asyncio

from brainlib.errors import FAILED, RobotError
from fakes import FakeFleet, opener
from task_director.runner import TaskRun, TaskSpec
from task_director.sandbox.host import CELL_TIMEOUT, CellResult

LOCK_REASON = "robot.move_arm was abandoned while it ran"


class ControlGateway:
    """The control surface of the gateway that TaskRun uses."""

    def __init__(self, *, motion_locked: bool = False, reconcile_error: Exception | None = None):
        self.calls: list[str] = []
        self.stopping = False
        self.motion_locked = motion_locked
        self.motion_lock_reason = LOCK_REASON if motion_locked else ""
        self.reconcile_error = reconcile_error

    def cancel(self, reason: str = "stop") -> None:
        self.calls.append("cancel")
        self.stopping = True

    async def stop_robot(self, reason: str = "") -> dict:
        self.calls.append("robot.stop")
        return {}

    async def reconcile(self) -> dict:
        self.calls.append("reconcile")
        if self.reconcile_error is not None:
            raise self.reconcile_error
        self.motion_locked = False
        self.motion_lock_reason = ""
        return {"timestamp": "t"}

    async def execute(self, op: str, args: dict) -> dict:
        self.calls.append(op)
        return {"grippers": {"left_gripper": 1.0}}

    def metrics(self) -> dict:
        return {"robot_actions": 1, "robot_actions_left": 10}


class OneCellWorker:
    def __init__(self, result: CellResult):
        self.result = result

    async def run_cell(self, code: str) -> CellResult:
        return self.result

    async def interrupt(self, reason: str = "") -> None:
        return None


def timed_out_cell() -> CellResult:
    return CellResult(
        cell_id=3,
        ok=False,
        stdout="",
        stderr="",
        error={"type": CELL_TIMEOUT, "message": "the cell ran longer than its deadline", "traceback": ""},
        value=None,
        duration_s=1.0,
        worker_duration_s=None,
        worker_lost=True,
    )


def make_run(tmp_path, gateway, worker=None) -> TaskRun:
    run = TaskRun(TaskSpec(task="move the cup", robot="alpha"), runs_root=tmp_path, fleet=FakeFleet(), provider=None, open_gateway=opener(gateway))
    run._gateway = gateway
    run._worker = worker
    run._lease_held = True
    return run


def kinds(run: TaskRun) -> list[str]:
    return [event["kind"] for event in run.events.recent()]


async def test_a_stop_whose_reconcile_raises_still_ends_and_records_the_error(tmp_path):
    gateway = ControlGateway(reconcile_error=ValueError("an unexpected bug"))
    run = make_run(tmp_path, gateway)
    await run.stop("test stop")
    assert run._stopped.is_set()
    assert gateway.calls == ["cancel", "robot.stop", "reconcile"]
    (error,) = run.events.recent("stop_error")
    assert error["message"] == "ValueError: an unexpected bug"
    # A second stop and the end of run() wait for the first stop, which is done.
    await asyncio.wait_for(run.stop("again"), 5)


async def test_a_stop_sends_robot_stop_before_it_ends_the_worker(tmp_path):
    gateway = ControlGateway()

    class RecordingWorker(OneCellWorker):
        async def interrupt(self, reason: str = "") -> None:
            gateway.calls.append("interrupt")

    run = make_run(tmp_path, gateway, RecordingWorker(timed_out_cell()))
    await run.stop("the director shuts down", by_caller=False)
    assert gateway.calls == ["cancel", "robot.stop", "interrupt", "reconcile"]


async def test_a_cell_that_leaves_motion_locked_stops_the_robot_and_reconciles(tmp_path):
    gateway = ControlGateway(motion_locked=True)
    run = make_run(tmp_path, gateway, OneCellWorker(timed_out_cell()))
    view = await run.run_cell("robot.move_arm('right_arm', [0.4, 0.0, 0.9])")
    assert gateway.calls[:2] == ["robot.stop", "reconcile"]
    assert not gateway.motion_locked
    assert "motion is unlocked" in view.text
    (event,) = run.events.recent("cell_left_motion_locked")
    assert event["cell_id"] == 3 and event["reason"] == LOCK_REASON


async def test_motion_stays_locked_when_the_arms_do_not_settle(tmp_path):
    gateway = ControlGateway(motion_locked=True, reconcile_error=RobotError("reconcile", FAILED, "not_still", "the arms kept moving"))
    run = make_run(tmp_path, gateway, OneCellWorker(timed_out_cell()))
    view = await run.run_cell("robot.move_arm('right_arm', [0.4, 0.0, 0.9])")
    assert gateway.calls[:2] == ["robot.stop", "reconcile"]
    assert gateway.motion_locked
    assert "did not settle: the arms kept moving" in view.text


async def test_a_cell_ended_by_a_stop_leaves_the_robot_to_the_stop(tmp_path):
    gateway = ControlGateway(motion_locked=True)
    run = make_run(tmp_path, gateway, OneCellWorker(timed_out_cell()))
    run.cancel_event.set()
    await run.run_cell("robot.move_arm('right_arm', [0.4, 0.0, 0.9])")
    assert "robot.stop" not in gateway.calls and "reconcile" not in gateway.calls
    assert "cell_left_motion_locked" not in kinds(run)


async def test_a_cell_without_a_motion_lock_sends_no_stop(tmp_path):
    gateway = ControlGateway()
    run = make_run(tmp_path, gateway, OneCellWorker(timed_out_cell()))
    await run.run_cell("1 + 1")
    assert "robot.stop" not in gateway.calls and "reconcile" not in gateway.calls
