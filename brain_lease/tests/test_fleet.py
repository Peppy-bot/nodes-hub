"""The `lease` goal of the node against a scripted daemon: each start, each
refusal, each `lease_end` and the end of the goal reach the keeper."""

import asyncio
from enum import Enum
from types import SimpleNamespace

from brain_lease.fleet import Timing, hold_lease_goal
from brain_lease.keeper import GOAL_DAEMON_LOST, GOAL_HOLDING, GOAL_REFUSED, LeaseKeeper

from fakes import ME, FakeDaemon


class FailureKind(str, Enum):
    PRECONDITION_FAILED = "precondition_failed"
    REJECTED = "rejected"


class Token:
    def __init__(self) -> None:
        self.cancelled = False

    def is_cancelled(self) -> bool:
        return self.cancelled


class Goal:
    """An accepted goal whose feedback the test writes."""

    def __init__(self) -> None:
        self.accepted = True
        self.refusal = None
        self.feedback: asyncio.Queue = asyncio.Queue()
        self.cancelled = False

    async def on_next_feedback_message(self):
        item = await self.feedback.get()
        if isinstance(item, Exception):
            raise item
        return item

    async def cancel_goal(self, timeout):
        self.cancelled = True


def refused(kind: FailureKind, message: str):
    return SimpleNamespace(accepted=False, refusal=SimpleNamespace(kind=kind, message=message))


class LeaseModule:
    """The generated `lease` module, with a script of what each start of
    the goal meets; at the end of the script the node shuts down."""

    FailureKind = FailureKind

    def __init__(self, script, token: Token, on_start) -> None:
        self.script = list(script)
        self.token = token
        self.on_start = on_start
        module = self

        class ActionHandle:
            @staticmethod
            async def fire_goal(node_runner, daemon, timeout):
                if not module.script:
                    module.token.cancelled = True
                    return refused(FailureKind.PRECONDITION_FAILED, "shutdown")
                step = module.script.pop(0)
                module.on_start(step)
                if isinstance(step, Exception):
                    raise step
                return step

        self.ActionHandle = ActionHandle

    @staticmethod
    def bound_producer(node_runner):
        return "daemon"


async def test_the_goal_holds_reports_lease_ends_and_starts_again_after_its_end():
    daemon = FakeDaemon()
    keeper = LeaseKeeper(daemon.port(), instance=ME, core_node="cn-test", clock=lambda: 1.0)
    token = Token()
    first, second = Goal(), Goal()
    seen = []

    async def drive_first_goal(goal: Goal) -> None:
        # Runs once the node reads the feedback of the first goal.
        await asyncio.sleep(0)
        assert keeper.goal == GOAL_HOLDING
        await keeper.hold("alpha", "t1")
        daemon.halt("the operator")
        await goal.feedback.put(SimpleNamespace(event="lease_end", robot="alpha", cause="the stack is halted (by the operator)"))
        await goal.feedback.put(ConnectionError("the daemon is gone"))

    def on_start(step):
        seen.append(step)
        if step is first:
            asyncio.get_running_loop().create_task(drive_first_goal(first))
        if step is second:
            second.feedback.put_nowait(ConnectionError("shutdown"))

    module = LeaseModule([first, refused(FailureKind.PRECONDITION_FAILED, "the last goal ends"), second], token, on_start)
    await hold_lease_goal(None, keeper, lease_module=module, timing=Timing(call_timeout_s=1.0, retry_s=0.0), token=token)

    assert len(seen) == 3 and seen[0] is first and seen[2] is second
    assert keeper.held == {}
    assert keeper.endings["alpha"].cause == "the stack is halted (by the operator)"
    assert first.cancelled and second.cancelled


async def test_a_refusal_of_the_goal_is_kept_in_the_status():
    keeper = LeaseKeeper(FakeDaemon().port(), instance=ME, core_node="cn-test")
    token = Token()
    states = []
    module = LeaseModule(
        [refused(FailureKind.REJECTED, "no daemon target of robot_leases:v1 whose scope gives `lease`")],
        token,
        on_start=lambda step: None,
    )
    original = keeper.goal_not_started

    def record(state, detail):
        states.append((state, detail))
        original(state, detail)

    keeper.goal_not_started = record
    await hold_lease_goal(None, keeper, lease_module=module, timing=Timing(retry_s=0.0), token=token)
    assert states[0] == (GOAL_REFUSED, "no daemon target of robot_leases:v1 whose scope gives `lease`")


async def test_a_goal_that_gets_no_answer_marks_the_daemon_lost():
    keeper = LeaseKeeper(FakeDaemon().port(), instance=ME, core_node="cn-test")
    token = Token()
    states = []
    module = LeaseModule([TimeoutError("no answer")], token, on_start=lambda step: None)
    original = keeper.goal_not_started

    def record(state, detail):
        states.append(state)
        original(state, detail)

    keeper.goal_not_started = record
    await hold_lease_goal(None, keeper, lease_module=module, timing=Timing(retry_s=0.0), token=token)
    assert states[0] == GOAL_DAEMON_LOST
