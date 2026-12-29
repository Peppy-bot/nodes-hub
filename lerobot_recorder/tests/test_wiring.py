"""How messages get from the linked devices into the cache: which parser each
stream's drain uses, and which limb a message lands in. The wiring resolves
the real generated modules; the setup test hands `setup` a scripted membership
through its injection points instead of touching those modules."""

import asyncio
import json
from types import SimpleNamespace

import pytest
from peppygen.clock import PeppyClock
from peppygen.exposed_services.recording import resume_session
from peppylib import ProducerRef

import lerobot_recorder.__main__ as main_mod
from lerobot_recorder import recording
from lerobot_recorder.__main__ import (
    _check_same_limbs,
    _link_routes,
    _recorded_limbs,
    _resolve_existing_session,
    _write_session_json,
)
from lerobot_recorder.plan import BoundSources, Limb, LinkKind
from lerobot_recorder.recording import GripperSample, JointSample, LimbSamples
from tests.support import (
    ARM0,
    GRIP0,
    NOW_NS,
    STALENESS_S,
    arm,
    device,
    empty_cache,
    gripper,
    make_params,
    make_plan,
)

LEFT_ARM = Limb(device("simulation_inst/arms/left_arm"), LinkKind.JOINT, "left_arm")
RIGHT_ARM = Limb(device("simulation_inst/arms/right_arm"), LinkKind.JOINT, "right_arm")


def joint_message(position: float):
    return SimpleNamespace(
        timestamp=NOW_NS / 1e9, positions=[position], velocities=[], efforts=[]
    )


def routes_of(cache) -> dict:
    """The routes the wiring built over `cache`, by their label."""
    return {label: route for _topic_module, route, label in _link_routes(cache, STALENESS_S)}


@pytest.mark.parametrize(
    "limbs", [(LEFT_ARM, RIGHT_ARM), (RIGHT_ARM, LEFT_ARM)], ids=["left first", "right first"]
)
def test_two_endpoints_of_one_simulation_cache_separately(limbs):
    """A simulation answers for both arms from one instance, so routing on the
    instance alone would record whichever arm arrived last for both."""
    cache = empty_cache(make_plan(*limbs))
    routes = routes_of(cache)

    routes["joints states"](LEFT_ARM.device, joint_message(0.25))
    routes["joints states"](RIGHT_ARM.device, joint_message(-0.75))
    routes["joints setpoints"](RIGHT_ARM.device, joint_message(-0.5))
    routes["joints setpoints"](LEFT_ARM.device, joint_message(0.5))

    left, right = cache.limbs[LEFT_ARM.device], cache.limbs[RIGHT_ARM.device]
    assert (left.measured.positions, left.commanded.positions) == ((0.25,), (0.5,))
    assert (right.measured.positions, right.commanded.positions) == ((-0.75,), (-0.5,))


@pytest.mark.parametrize(
    "joined",
    [
        ProducerRef("cn", "arm0_copy", "arm"),
        # Each differs from the recorded arm in one part of the address alone.
        ProducerRef("other_cn", "arm0_inst", "arm"),
        ProducerRef("cn", "arm0_inst", "other_arm"),
    ],
    ids=["another instance", "another core node", "another endpoint"],
)
def test_a_device_linked_after_the_start_is_not_recorded(joined, capsys):
    """The plan holds the names and the columns of the devices linked at the
    start. One that the daemon adds later has neither, so its messages are
    dropped, and the log says so once, not once per message or per stream."""
    cache = empty_cache(make_plan())
    routes = routes_of(cache)

    for _ in range(3):
        routes["joints states"](joined, joint_message(1.0))
        routes["joints setpoints"](joined, joint_message(1.0))

    assert cache.limbs == {ARM0: LimbSamples()}
    address = f"{joined.core_node}/{joined.link_target()}"
    assert capsys.readouterr().out.count(f"{address} was linked after the start") == 1


def test_an_unusable_message_leaves_the_previous_sample():
    cache = empty_cache(make_plan())
    route = routes_of(cache)["joints setpoints"]
    route(ARM0, joint_message(0.5))

    route(ARM0, SimpleNamespace(timestamp=0.0, positions=[9.0], velocities=[], efforts=[]))

    assert cache.limbs[ARM0].commanded.positions == (0.5,)


def test_each_stream_drains_through_the_parser_for_its_role():
    """A measured stream parsed as a setpoint (or the reverse) would read
    fields the other message does not carry, so every frame would be lost to a
    per-message route error with the drains still looking healthy."""
    cache = empty_cache(make_plan(arm(), gripper()))
    wired = [
        (label, topic_module.__name__.removeprefix("peppygen.consumed_topics."))
        for topic_module, _route, label in _link_routes(cache, STALENESS_S)
    ]
    assert wired == [
        ("joints states", "joints.joint_states"),
        ("joints setpoints", "joints.joint_setpoints"),
        ("grippers states", "grippers.gripper_states"),
        ("grippers setpoints", "grippers.gripper_setpoints"),
    ]

    # A gripper's measured stream carries an effort and its setpoint stream
    # does not, so the parser each stream was wired with is visible in what the
    # sample records.
    routes = routes_of(cache)
    message = SimpleNamespace(timestamp=NOW_NS / 1e9, opening=0.4, effort=0.9)
    routes["grippers states"](GRIP0, message)
    routes["grippers setpoints"](GRIP0, message)
    assert cache.limbs[GRIP0] == LimbSamples(
        measured=GripperSample(opening=0.4, effort=0.9, timestamp_ns=NOW_NS),
        commanded=GripperSample(opening=0.4, effort=0.0, timestamp_ns=NOW_NS),
    )


class NeverCancelledToken:
    node_runner = None

    def is_cancelled(self) -> bool:
        return False

    async def cancelled(self) -> None:
        await asyncio.Event().wait()


def test_a_closed_subscription_ends_the_drain():
    """next() returning None means the node is shutting down; anything but
    returning would spin on a subscription that will never produce again."""
    cache = empty_cache(make_plan())
    replies = [(ARM0, joint_message(0.5)), None]

    class Topic:
        @staticmethod
        async def subscribe(_node_runner):
            return SimpleNamespace(next=lambda: _pop(replies))

    async def _pop(remaining):
        return remaining.pop(0)

    route = routes_of(cache)["joints states"]

    async def run():
        await asyncio.wait_for(
            main_mod._drain(Topic, route, NeverCancelledToken(), "joints states"), timeout=5.0
        )

    asyncio.run(run())
    assert cache.limbs[ARM0].measured.positions == (0.5,)


def test_a_service_handler_error_does_not_end_the_loop():
    """One raising handler must not leave the service unanswered for the
    node's whole life."""
    calls = {"n": 0}

    class Svc:
        @staticmethod
        async def handle_requests(_node_runner, _handler):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("handler blew up")

    node_runner = SimpleNamespace(
        cancellation_token=lambda: SimpleNamespace(is_cancelled=lambda: calls["n"] >= 3)
    )
    asyncio.run(main_mod._serve(node_runner, Svc, handler=None, label="svc", retry_s=0))
    assert calls["n"] == 3


def test_a_service_that_stops_is_logged_and_waited_out_before_its_loop_listens_again(monkeypatch, capsys):
    """A request stream that ends and a service that cannot listen are
    each logged and waited out for `retry_s`, so the loop cannot hot-spin."""
    stops = [None, RuntimeError("the session is closed")]
    pauses = []

    class Svc:
        @staticmethod
        async def handle_requests(_node_runner, _handler):
            stop = stops.pop(0)
            if stop is not None:
                raise stop

    async def pause(seconds):
        pauses.append(seconds)

    monkeypatch.setattr(main_mod.asyncio, "sleep", pause)
    node_runner = SimpleNamespace(cancellation_token=lambda: SimpleNamespace(is_cancelled=lambda: not stops))
    asyncio.run(main_mod._serve(node_runner, Svc, handler=None, label="svc", retry_s=0.5))
    assert pauses == [0.5, 0.5]
    out = capsys.readouterr().out
    assert "svc service: its request stream ended" in out
    assert "svc service error: RuntimeError('the session is closed')" in out


def test_joint_setpoints_and_states_share_the_wire_shape():
    """Both streams of a joint link carry the same vectors, so one parser
    reading the other's message must still produce the same sample."""
    message = joint_message(0.125)
    assert recording.state_sample(LinkKind.JOINT, message) == JointSample(
        positions=(0.125,), velocities=(), efforts=(), timestamp_ns=NOW_NS
    )
    assert recording.command_sample(LinkKind.JOINT, message) == recording.state_sample(
        LinkKind.JOINT, message
    )


def session_with(tmp_path, provenance: dict):
    session_dir = tmp_path / "2026-08-06_10-00-00"
    session_dir.mkdir()
    (session_dir / "session.json").write_text(json.dumps({"robot_type": "bot", **provenance}))
    return session_dir


def two_arm_plan(left: str, right: str):
    """A launch that names the device `left` left_arm and `right` right_arm."""
    return make_plan(
        Limb(device(left), LinkKind.JOINT, "left_arm"),
        Limb(device(right), LinkKind.JOINT, "right_arm"),
    )


def test_resuming_with_two_arms_swapped_is_refused(tmp_path):
    """A swap keeps the names, the devices and every dataset feature, and only
    changes which device feeds which columns, so the check must compare the
    mapping."""
    recorded = two_arm_plan("arms_inst/a", "arms_inst/b")
    session_dir = session_with(tmp_path, {"limbs": _recorded_limbs(recorded)})

    with pytest.raises(resume_session.Failure, match="would cross the limbs") as raised:
        _check_same_limbs(session_dir, two_arm_plan("arms_inst/b", "arms_inst/a"))
    assert raised.value.kind is resume_session.FailureKind.PRECONDITION_FAILED


def test_the_session_records_the_full_address_of_each_limb():
    """Devices that differ in their core node or in their endpoint alone stay
    distinct, or a swap between them would not show."""
    plan = make_plan(
        LEFT_ARM,
        RIGHT_ARM,
        Limb(ProducerRef("other_cn", "simulation_inst", "arms/left_arm"), LinkKind.JOINT, "third"),
    )
    assert _recorded_limbs(plan) == {
        "left_arm": "cn/simulation_inst/arms/left_arm",
        "right_arm": "cn/simulation_inst/arms/right_arm",
        "third": "other_cn/simulation_inst/arms/left_arm",
    }


def test_resuming_the_session_this_launch_wrote_is_allowed(tmp_path):
    """Round trip through the writer, so a session.json written without its
    limbs cannot silently disable the check for every later resume."""
    plan = two_arm_plan("arms_inst/a", "arms_inst/b")
    session_dir = tmp_path / "2026-08-06_10-00-00"
    session_dir.mkdir()
    _write_session_json(session_dir, make_params(), plan)
    _check_same_limbs(session_dir, plan)


def test_a_session_without_a_session_json_is_refused(tmp_path):
    """Every session this node opens records its limbs, so a directory
    without them is not a session this node wrote."""
    bare = tmp_path / "2026-08-06_10-00-00"
    bare.mkdir()
    with pytest.raises(resume_session.Failure, match="session.json unreadable") as raised:
        _check_same_limbs(bare, make_plan())
    assert raised.value.kind is resume_session.FailureKind.REJECTED


def test_a_session_json_without_limbs_is_refused(tmp_path):
    with pytest.raises(resume_session.Failure, match="records no limbs") as raised:
        _check_same_limbs(session_with(tmp_path, {}), make_plan())
    assert raised.value.kind is resume_session.FailureKind.REJECTED


def one_arm_sources(_runner):
    """The launch membership setup reads: one arm, no gripper, no camera."""
    return BoundSources(
        limbs={LinkKind.JOINT: (ARM0,), LinkKind.GRIPPER: ()},
        color_producers=(),
        rgbd_producers=(),
    )


async def clock_ready(_runner):
    return PeppyClock.wall()


def test_setup_discovers_the_seeded_membership_inline(tmp_path):
    """The boot config seeds the limb slots before the process starts, so
    setup reads the robot's shape directly and the session exists the moment
    setup returns. The scripted membership arrives through setup's injection
    points."""
    runner = SimpleNamespace(
        cancellation_token=lambda: NeverCancelledToken(), on_shutdown=lambda _hook: None
    )
    params = make_params(storage_root=str(tmp_path))

    def session_created():
        return any((child / "session.json").is_file() for child in tmp_path.iterdir())

    async def run():
        tasks = await asyncio.wait_for(
            main_mod.setup(
                params, runner, read_sources=one_arm_sources, clock_init=clock_ready
            ),
            timeout=5.0,
        )
        assert session_created(), "the session opens during setup, from the seeded shape"
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    asyncio.run(run())


@pytest.mark.parametrize(
    ("bad", "refusal"),
    [
        ({"fps": 0}, "must be positive"),
        ({"image_writer_threads": 0}, "must be positive"),
        ({"max_staleness_s": 0.0}, "must be positive"),
        ({"max_staleness_s": float("nan")}, "must be positive"),
        ({"joint_names": "Arm"}, "joint_names is 'Arm'"),
        ({"joint_names": ""}, "joint_names holds 0 name"),
        ({"gripper_names": "gripper"}, "gripper_names holds 1 name"),
    ],
)
def test_setup_refuses_unusable_parameters_before_writing_anything(tmp_path, bad, refusal):
    """A refused launch leaves the storage root as it found it. The sources
    and the clock are ready, so the launch gets as far as opening the session
    unless a parameter is refused first."""
    runner = SimpleNamespace(
        cancellation_token=lambda: NeverCancelledToken(), on_shutdown=lambda _hook: None
    )
    params = make_params(storage_root=str(tmp_path), **bad)
    with pytest.raises(ValueError, match=refusal):
        asyncio.run(
            main_mod.setup(params, runner, read_sources=one_arm_sources, clock_init=clock_ready)
        )
    assert list(tmp_path.iterdir()) == []


def test_resolving_a_session_validates_the_operator_supplied_name(tmp_path):
    """The resume request's name is the node's only untrusted input; resolving
    it without validation would join a traversal shape onto the storage root."""
    from lerobot_recorder.storage import StorageTarget

    target = StorageTarget(root=tmp_path, s3=None)
    with pytest.raises(resume_session.Failure, match="is not a session name") as raised:
        _resolve_existing_session(target, "../evil", make_plan())
    assert raised.value.kind is resume_session.FailureKind.REJECTED
    with pytest.raises(resume_session.Failure, match="no session named") as raised:
        _resolve_existing_session(target, "2026-01-01_00-00-00", make_plan())
    assert raised.value.kind is resume_session.FailureKind.REJECTED

    plan = make_plan()
    session_dir = session_with(tmp_path, {"limbs": _recorded_limbs(plan)})
    assert _resolve_existing_session(target, session_dir.name, plan) == session_dir
