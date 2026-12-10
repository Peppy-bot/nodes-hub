import pytest

from brain_lease.keeper import GOAL_HOLDING, GOAL_REFUSED, HoldError, LeaseKeeper

from fakes import ME, OTHER, FakeDaemon


def keeper_of(daemon: FakeDaemon, *, holding: bool = True) -> LeaseKeeper:
    keeper = LeaseKeeper(daemon.port(), instance=ME, core_node="cn-test", clock=lambda: 100.0)
    if holding:
        keeper.goal_started()
    return keeper


async def test_hold_takes_and_opens_the_lease():
    daemon = FakeDaemon()
    keeper = keeper_of(daemon)
    lease = await keeper.hold("alpha", "brain task t1")
    assert (lease.robot, lease.name, lease.open) == ("alpha", "brain task t1", True)
    assert daemon.leases["alpha"] == [ME, "brain task t1", True]
    assert daemon.calls == [("take", "alpha", "brain task t1"), ("open", "alpha")]


async def test_a_second_hold_under_the_same_name_answers_the_same_lease():
    daemon = FakeDaemon()
    keeper = keeper_of(daemon)
    await keeper.hold("alpha", "t1")
    again = await keeper.hold("alpha", "t1")
    assert again.name == "t1" and again.open
    assert daemon.calls == [("take", "alpha", "t1"), ("open", "alpha")]


async def test_a_hold_under_another_name_is_refused_while_a_task_holds_the_robot():
    daemon = FakeDaemon()
    keeper = keeper_of(daemon)
    await keeper.hold("alpha", "t1")
    with pytest.raises(HoldError) as refused:
        await keeper.hold("alpha", "t2")
    assert refused.value.status == 409 and refused.value.code == "held_by_another_task"
    assert "t1" in refused.value.message
    assert daemon.leases["alpha"][1] == "t1"


async def test_a_lease_of_another_client_refuses_the_hold_with_leased_and_names_the_holder():
    daemon = FakeDaemon()
    daemon.leases["alpha"] = [OTHER, "run 42", False]
    keeper = keeper_of(daemon)
    with pytest.raises(HoldError) as refused:
        await keeper.hold("alpha", "t1")
    assert refused.value.status == 409 and refused.value.kind == "leased"
    assert OTHER in refused.value.message and "run 42" in refused.value.message
    assert keeper.held == {}


async def test_an_open_lease_of_another_client_still_refuses_the_hold():
    daemon = FakeDaemon()
    daemon.leases["alpha"] = [OTHER, "run 42", True]
    keeper = keeper_of(daemon)
    with pytest.raises(HoldError) as refused:
        await keeper.hold("alpha", "t1")
    assert refused.value.kind == "leased"


async def test_a_halt_refuses_the_hold_with_halted():
    daemon = FakeDaemon()
    daemon.halt("the operator")
    keeper = keeper_of(daemon)
    with pytest.raises(HoldError) as refused:
        await keeper.hold("alpha", "t1")
    assert refused.value.status == 409 and refused.value.kind == "halted"


async def test_a_refused_open_releases_the_lease_it_took():
    daemon = FakeDaemon()
    daemon.refuse_open = "halted"
    keeper = keeper_of(daemon)
    with pytest.raises(HoldError) as refused:
        await keeper.hold("alpha", "t1")
    assert refused.value.kind == "halted"
    assert daemon.leases == {}
    assert keeper.held == {}


async def test_no_hold_before_the_lease_goal_runs():
    daemon = FakeDaemon()
    keeper = keeper_of(daemon, holding=False)
    with pytest.raises(HoldError) as refused:
        await keeper.hold("alpha", "t1")
    assert refused.value.status == 503 and refused.value.code == "not_ready"
    keeper.goal_not_started(GOAL_REFUSED, "no scope gives `lease`")
    with pytest.raises(HoldError) as refused:
        await keeper.hold("alpha", "t1")
    assert "no scope gives `lease`" in refused.value.message
    assert daemon.calls == []


async def test_a_silent_daemon_gives_503():
    daemon = FakeDaemon()
    daemon.silent = True
    keeper = keeper_of(daemon)
    with pytest.raises(HoldError) as refused:
        await keeper.hold("alpha", "t1")
    assert refused.value.status == 503 and refused.value.code == "daemon_silent"


@pytest.mark.parametrize("robot", ["", "a b", "x" * 64, None, 3])
async def test_a_bad_robot_name_is_a_bad_request(robot):
    keeper = keeper_of(FakeDaemon())
    with pytest.raises(HoldError) as refused:
        await keeper.hold(robot, "t1")
    assert refused.value.status == 400


async def test_release_ends_the_lease_and_records_how():
    daemon = FakeDaemon()
    keeper = keeper_of(daemon)
    await keeper.hold("alpha", "t1")
    released = await keeper.release("alpha", "t1")
    assert released == {"robot": "alpha", "released": True, "name": "t1"}
    assert daemon.leases == {}
    assert keeper.held == {}
    assert keeper.endings["alpha"].cause == "released by t1"


async def test_release_under_another_name_is_refused_and_keeps_the_lease():
    daemon = FakeDaemon()
    keeper = keeper_of(daemon)
    await keeper.hold("alpha", "t2")
    with pytest.raises(HoldError) as refused:
        await keeper.release("alpha", "t1")
    assert refused.value.status == 409
    assert daemon.leases["alpha"][1] == "t2"


async def test_release_of_a_robot_not_held_says_why():
    keeper = keeper_of(FakeDaemon())
    released = await keeper.release("alpha", None)
    assert released["released"] is False
    assert released["reason"] == "this node holds no lease of the robot"


async def test_a_halt_ends_the_lease_and_a_release_reports_the_cause():
    daemon = FakeDaemon()
    keeper = keeper_of(daemon)
    await keeper.hold("alpha", "t1")
    daemon.halt("the operator")
    await keeper.lease_ended("alpha", "the stack is halted (by the operator)")
    assert keeper.held == {}
    released = await keeper.release("alpha", "t1")
    assert released == {"robot": "alpha", "released": False, "reason": "the stack is halted (by the operator)"}


async def test_a_release_that_the_daemon_answers_with_not_leased_lets_go():
    daemon = FakeDaemon()
    keeper = keeper_of(daemon)
    await keeper.hold("alpha", "t1")
    daemon.leases.clear()  # the daemon ended it; its lease_end is not read yet
    released = await keeper.release("alpha", "t1")
    assert released["released"] is True
    assert keeper.held == {}


async def test_the_end_of_the_lease_goal_ends_every_lease_of_the_node():
    daemon = FakeDaemon(robots=("alpha", "bravo"))
    keeper = keeper_of(daemon)
    await keeper.hold("alpha", "t1")
    await keeper.hold("bravo", "t2")
    keeper.goal_ended("the daemon restarted")
    assert keeper.held == {}
    assert keeper.goal != GOAL_HOLDING
    assert "the daemon restarted" in keeper.endings["alpha"].cause
    assert "the daemon restarted" in keeper.endings["bravo"].cause


async def test_a_new_hold_clears_the_last_ending():
    daemon = FakeDaemon()
    keeper = keeper_of(daemon)
    await keeper.hold("alpha", "t1")
    await keeper.release("alpha", "t1")
    await keeper.hold("alpha", "t2")
    assert "alpha" not in keeper.endings


async def test_release_all_releases_every_lease():
    daemon = FakeDaemon(robots=("alpha", "bravo"))
    keeper = keeper_of(daemon)
    await keeper.hold("alpha", "t1")
    await keeper.hold("bravo", "t2")
    await keeper.release_all()
    assert daemon.leases == {}
    assert keeper.held == {}


async def test_status_reports_the_holder_the_leases_and_the_fleet():
    daemon = FakeDaemon()
    keeper = keeper_of(daemon)
    await keeper.hold("alpha", "t1")
    status = await keeper.status()
    assert status["holder"] == {"instance": ME, "core_node": "cn-test"}
    assert status["goal"] == GOAL_HOLDING
    assert status["held"]["alpha"]["name"] == "t1" and status["held"]["alpha"]["open"] is True
    assert status["fleet"]["leases"] == [
        {"robot": "alpha", "holder": ME, "holder_core_node": "cn-test", "name": "t1", "open": True}
    ]
    daemon.silent = True
    status = await keeper.status()
    assert "fleet" not in status and "timeout" in status["fleet_error"]


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def keeper_with_clock(daemon: FakeDaemon) -> tuple[LeaseKeeper, Clock]:
    clock = Clock()
    keeper = LeaseKeeper(daemon.port(), instance=ME, core_node="cn-test", clock=clock, monotonic=clock)
    keeper.goal_started()
    return keeper, clock


async def test_a_lease_with_a_time_to_live_ends_when_no_renewal_comes():
    daemon = FakeDaemon()
    keeper, clock = keeper_with_clock(daemon)
    lease = await keeper.hold("alpha", "t1", ttl_s=10)
    assert lease.expires_unix == 1010.0
    clock.now = 1009.9
    assert await keeper.expire_due() == []
    clock.now = 1010.0
    assert await keeper.expire_due() == ["alpha"]
    assert daemon.leases == {}
    assert keeper.endings["alpha"].cause == "t1 did not renew it within 10 s, so the node released it"


async def test_a_renewal_starts_the_time_to_live_again():
    daemon = FakeDaemon()
    keeper, clock = keeper_with_clock(daemon)
    await keeper.hold("alpha", "t1", ttl_s=10)
    clock.now = 1008.0
    renewed = await keeper.renew("alpha", "t1")
    assert renewed.expires_unix == 1018.0 and renewed.ttl_s == 10.0
    clock.now = 1015.0
    assert await keeper.expire_due() == []
    assert daemon.leases["alpha"][0] == ME


async def test_a_lease_without_a_time_to_live_never_expires():
    daemon = FakeDaemon()
    keeper, clock = keeper_with_clock(daemon)
    await keeper.hold("alpha", "t1")
    clock.now = 1e9
    assert await keeper.expire_due() == []


async def test_a_renewal_of_a_lease_that_ended_says_how_and_takes_nothing():
    daemon = FakeDaemon()
    keeper, _ = keeper_with_clock(daemon)
    await keeper.hold("alpha", "t1", ttl_s=10)
    daemon.halt("the operator")
    await keeper.lease_ended("alpha", "the stack is halted (by the operator)")
    daemon.halted_by = None
    calls = len(daemon.calls)
    with pytest.raises(HoldError) as refused:
        await keeper.renew("alpha", "t1")
    assert refused.value.status == 410 and "halted" in refused.value.message
    assert len(daemon.calls) == calls


async def test_a_renewal_under_another_name_is_refused():
    daemon = FakeDaemon()
    keeper, _ = keeper_with_clock(daemon)
    await keeper.hold("alpha", "t1", ttl_s=10)
    with pytest.raises(HoldError) as refused:
        await keeper.renew("alpha", "t2")
    assert refused.value.status == 409


@pytest.mark.parametrize("ttl_s", [0, -1, 3601, "10", True])
async def test_a_bad_time_to_live_is_a_bad_request(ttl_s):
    keeper, _ = keeper_with_clock(FakeDaemon())
    with pytest.raises(HoldError) as refused:
        await keeper.hold("alpha", "t1", ttl_s=ttl_s)
    assert refused.value.status == 400


async def first_lease_released_by_a_release(daemon: FakeDaemon, keeper: LeaseKeeper, clock: Clock) -> None:
    await keeper.hold("alpha", "t1", ttl_s=10)
    await keeper.release("alpha", "t1")


async def first_lease_released_by_its_expiry(daemon: FakeDaemon, keeper: LeaseKeeper, clock: Clock) -> None:
    await keeper.hold("alpha", "t1", ttl_s=10)
    clock.now += 10
    assert await keeper.expire_due() == ["alpha"]


async def first_lease_released_after_a_refused_open(daemon: FakeDaemon, keeper: LeaseKeeper, clock: Clock) -> None:
    daemon.refuse_open = "rejected"
    with pytest.raises(HoldError):
        await keeper.hold("alpha", "t1", ttl_s=10)
    daemon.refuse_open = None


@pytest.mark.parametrize(
    "release_first_lease",
    [first_lease_released_by_a_release, first_lease_released_by_its_expiry, first_lease_released_after_a_refused_open],
)
async def test_the_late_lease_end_of_a_release_of_the_node_keeps_the_next_hold(release_first_lease):
    daemon = FakeDaemon()
    keeper, clock = keeper_with_clock(daemon)
    await release_first_lease(daemon, keeper, clock)
    assert keeper.held == {} and len(daemon.lease_ends) == 1
    # A new task holds the robot before the end of the first lease arrives.
    await keeper.hold("alpha", "t2", ttl_s=10)
    late = daemon.lease_ends.pop()
    await keeper.lease_ended(*late)
    assert keeper.held["alpha"].name == "t2"
    renewed = await keeper.renew("alpha", "t2")
    assert renewed.name == "t2" and daemon.leases["alpha"] == [ME, "t2", True]
    # A real end of the new lease still ends it.
    daemon.halt("the operator")
    await keeper.lease_ended("alpha", "the stack is halted (by the operator)")
    assert keeper.held == {}
    assert keeper.endings["alpha"].cause == "the stack is halted (by the operator)"


async def test_a_lease_end_ends_the_lease_when_the_daemon_gives_no_listing():
    daemon = FakeDaemon()
    keeper = keeper_of(daemon)
    await keeper.hold("alpha", "t1")
    daemon.silent = True
    await keeper.lease_ended("alpha", "the stack is halted (by the operator)")
    assert keeper.held == {}
    assert keeper.endings["alpha"].cause == "the stack is halted (by the operator)"


async def test_a_lease_end_of_a_robot_not_held_asks_nothing():
    daemon = FakeDaemon()
    keeper = keeper_of(daemon)
    await keeper.lease_ended("alpha", "`brain_lease_inst` on `cn-test` released it")
    assert daemon.calls == [] and keeper.held == {}


async def test_the_time_to_live_follows_the_monotonic_clock_not_the_wall_clock():
    daemon = FakeDaemon()
    wall, monotonic = Clock(), Clock()
    keeper = LeaseKeeper(daemon.port(), instance=ME, core_node="cn-test", clock=wall, monotonic=monotonic)
    keeper.goal_started()
    lease = await keeper.hold("alpha", "t1", ttl_s=10)
    assert lease.expires_unix == 1010.0
    wall.now += 86400.0  # the wall clock steps forward
    assert await keeper.expire_due() == []
    wall.now -= 2 * 86400.0  # and back
    monotonic.now += 9.9
    assert await keeper.expire_due() == []
    monotonic.now += 0.1
    assert await keeper.expire_due() == ["alpha"]


async def test_a_hold_of_the_lease_held_with_no_time_to_live_keeps_its_time_to_live():
    daemon = FakeDaemon()
    keeper, clock = keeper_with_clock(daemon)
    await keeper.hold("alpha", "t1", ttl_s=10)
    clock.now += 5
    again = await keeper.hold("alpha", "t1")
    assert again.ttl_s == 10.0 and again.expires_unix == clock.now + 10
    clock.now += 9.9
    assert await keeper.expire_due() == []
    clock.now += 0.1
    assert await keeper.expire_due() == ["alpha"]
    assert daemon.leases == {}
