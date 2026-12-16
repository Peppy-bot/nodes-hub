"""How messages get from the observed slots into the cache: which parser each
slot's drain uses, and which cache slot a message lands in. The wiring resolves
the real generated modules; the setup test hands `setup` a scripted membership
through its injection points instead of touching those modules."""

import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
from peppygen.clock import PeppyClock
from peppygen.exposed_services.recording import resume_session

import lerobot_recorder.__main__ as main_mod
from lerobot_recorder import recording
from lerobot_recorder.__main__ import (
    _check_same_links,
    _link_routes,
    _recorded_links,
    _resolve_existing_session,
    _route_link,
    _write_session_json,
)
from lerobot_recorder.plan import LinkKind, PairingEnd, SourceEntry, SourceKey
from lerobot_recorder.recording import Cache, GripperSample, JointSample
from tests.support import (
    NOW_NS,
    action_entry,
    empty_cache,
    joint_entry,
    key,
    make_params,
    make_plan,
)

BACKBONE = key("backbone_inst", "left_arm")
OTHER_ARM = key("backbone_inst", "right_arm")
# The simulation's one `arms` slot answers both arms, each pair named by the
# backbone link that opened it.
SIM_LEFT_ARM = key("simulation_inst", "arms", BACKBONE.source)
SIM_RIGHT_ARM = key("simulation_inst", "arms", OTHER_ARM.source)


def joint_message(position: float):
    return SimpleNamespace(
        timestamp=NOW_NS / 1e9, positions=[position], velocities=[], efforts=[]
    )


def cache_with(*keys) -> Cache:
    return replace(empty_cache(make_plan()), links=dict.fromkeys(keys))


def producer_of(end: PairingEnd):
    return SimpleNamespace(core_node=end.core_node, instance_id=end.instance_id)


def observed(key: SourceKey):
    """The `ObservedSource` a message arrives tagged with, in the runtime's
    field names."""
    peer = key.peer
    return SimpleNamespace(
        producer=producer_of(key.source),
        source_link_id=key.source.link_id,
        peer=None
        if peer is None
        else SimpleNamespace(producer=producer_of(peer), peer_link_id=peer.link_id),
    )


def test_two_sources_on_one_instance_cache_separately():
    """Every openarm pairing is led by the one backbone instance, so routing
    on the instance alone would collapse both arms into one cache slot and
    record whichever setpoint arrived last for both."""
    cache = cache_with(BACKBONE, OTHER_ARM)
    route = _route_link(cache, LinkKind.JOINT, recording.action_sample)

    route(observed(BACKBONE), joint_message(0.25))
    route(observed(OTHER_ARM), joint_message(-0.75))

    assert cache.links[BACKBONE].positions == (0.25,)
    assert cache.links[OTHER_ARM].positions == (-0.75,)


def test_two_pairs_on_one_slot_cache_separately():
    """A simulation answers both arms from one instance on one slot, so
    routing on the source end alone would collapse them; the pair's far end
    is what lands each measured stream in its own cache slot."""
    cache = cache_with(SIM_LEFT_ARM, SIM_RIGHT_ARM)
    route = _route_link(cache, LinkKind.JOINT, recording.state_sample)

    route(observed(SIM_LEFT_ARM), joint_message(0.25))
    route(observed(SIM_RIGHT_ARM), joint_message(-0.75))

    assert cache.links[SIM_LEFT_ARM].positions == (0.25,)
    assert cache.links[SIM_RIGHT_ARM].positions == (-0.75,)


def test_a_member_that_joined_after_discovery_is_dropped():
    """The recorded shape is the plan captured at startup, so a member the
    daemon adds later has no column to write into."""
    cache = cache_with(BACKBONE)
    route = _route_link(cache, LinkKind.JOINT, recording.action_sample)

    route(observed(OTHER_ARM), joint_message(1.0))

    assert cache.links == {BACKBONE: None}


def test_an_unusable_message_leaves_the_previous_sample():
    cache = cache_with(BACKBONE)
    route = _route_link(cache, LinkKind.JOINT, recording.action_sample)
    route(observed(BACKBONE), joint_message(0.5))

    route(observed(BACKBONE), SimpleNamespace(timestamp=0.0, positions=[9.0], velocities=[], efforts=[]))

    assert cache.links[BACKBONE].positions == (0.5,)


def test_each_slot_drains_through_the_parser_for_its_role():
    """A measured stream parsed as a setpoint (or the reverse) would read
    fields the other message does not carry, so every frame would be lost to a
    per-message route error with the drains still looking healthy. The routes
    exercised here are the ones the wiring built, not ones this test paired
    up itself."""
    cache = cache_with(BACKBONE, OTHER_ARM)
    wired = [
        (label, topic_module.TOPIC_NAME, route)
        for topic_module, route, label in _link_routes(cache)
    ]

    assert [(label, topic) for label, topic, _ in wired] == [
        ("observed_joints", "joint_states"),
        ("commanded_joints", "joint_setpoints"),
        ("observed_grippers", "gripper_states"),
        ("commanded_grippers", "gripper_setpoints"),
    ]

    # A gripper's measured stream carries an effort and its setpoint stream
    # does not, so the parser each slot was wired with is visible in what the
    # sample records.
    routes = {label: route for label, _, route in wired}
    message = SimpleNamespace(timestamp=NOW_NS / 1e9, opening=0.4, effort=0.9)

    routes["observed_grippers"](observed(BACKBONE), message)
    assert cache.links[BACKBONE] == GripperSample(opening=0.4, effort=0.9, timestamp_ns=NOW_NS)

    routes["commanded_grippers"](observed(OTHER_ARM), message)
    assert cache.links[OTHER_ARM] == GripperSample(opening=0.4, effort=0.0, timestamp_ns=NOW_NS)


class NeverCancelledToken:
    node_runner = None

    def is_cancelled(self) -> bool:
        return False

    async def cancelled(self) -> None:
        await asyncio.Event().wait()


def test_a_closed_subscription_ends_the_drain():
    """next() returning None means the node is shutting down; anything but
    returning would spin on a subscription that will never produce again."""
    cache = cache_with(BACKBONE)
    replies = [(observed(BACKBONE), joint_message(0.5)), None]

    class Topic:
        LINK_ID = "observed_joints"

        @staticmethod
        async def subscribe(_node_runner):
            return SimpleNamespace(next=lambda: _pop(replies))

    async def _pop(remaining):
        return remaining.pop(0)

    route = _route_link(cache, LinkKind.JOINT, recording.state_sample)

    async def run():
        await asyncio.wait_for(
            main_mod._drain(Topic, route, NeverCancelledToken(), "observed_joints"), timeout=5.0
        )

    asyncio.run(run())
    assert cache.links[BACKBONE].positions == (0.5,)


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


def test_cache_covers_state_and_action_sources_alike():
    """A cache slot per planned source, none pre-filled; the action half
    matters because a state-only cache would drop every setpoint."""
    plan = make_plan(state=(joint_entry(),), action=(action_entry(),))
    cache = empty_cache(plan)
    assert set(cache.links) == {joint_entry().key, action_entry().key}
    assert all(sample is None for sample in cache.links.values())


def test_joint_setpoints_and_states_share_the_wire_shape():
    """Both roles of a joint pairing carry the same vectors, so one parser
    reading the other's message must still produce the same sample."""
    message = joint_message(0.125)
    assert recording.state_sample(LinkKind.JOINT, message) == JointSample(
        positions=(0.125,), velocities=(), efforts=(), timestamp_ns=NOW_NS
    )
    assert recording.action_sample(LinkKind.JOINT, message) == recording.state_sample(
        LinkKind.JOINT, message
    )


def session_with(tmp_path, links: dict):
    session_dir = tmp_path / "2026-08-06_10-00-00"
    session_dir.mkdir()
    (session_dir / "session.json").write_text(json.dumps({"robot_type": "bot", **links}))
    return session_dir


def leader_entry(link_id: str, feature_key: str) -> SourceEntry:
    return SourceEntry(key=key("backbone", link_id), kind=LinkKind.JOINT, feature_key=feature_key)


def two_limb_plan(left_feeds: str, right_feeds: str):
    """Two limbs led from one instance, differing only by link, the backbone
    shape a leader swap permutes."""
    return make_plan(
        state=(joint_entry(0), joint_entry(1)),
        action=(leader_entry("left_link", left_feeds), leader_entry("right_link", right_feeds)),
    )


def test_resuming_with_the_leaders_swapped_is_refused(tmp_path):
    """A swap keeps the recorded key set and every dataset feature identical
    and only permutes which source feeds which action column, so the check
    must compare the mapping, not the sources."""
    session_dir = session_with(tmp_path, _recorded_links(two_limb_plan("arm0", "arm1")))

    with pytest.raises(resume_session.Failure, match="would cross the limbs") as raised:
        _check_same_links(session_dir, two_limb_plan("arm1", "arm0"))
    assert raised.value.kind is resume_session.FailureKind.PRECONDITION_FAILED


def test_sources_differing_only_by_core_node_stay_distinct():
    """Provenance keyed on instance/link alone would collapse these two limbs
    into one entry and hide a swap between them."""
    plan = make_plan(
        state=(joint_entry(0), joint_entry(1)),
        action=tuple(
            SourceEntry(
                key=SourceKey(source=PairingEnd(core, "arm", "link"), peer=None),
                kind=LinkKind.JOINT,
                feature_key=feature,
            )
            for core, feature in (("cnA", "arm0"), ("cnB", "arm1"))
        ),
    )
    assert _recorded_links(plan)["action_links"] == {
        "cnA/arm/link": "arm0",
        "cnB/arm/link": "arm1",
    }


def test_sources_differing_only_by_their_pair_stay_distinct():
    """Both arms of a simulated robot answer from the simulation's one `arms`
    slot, so the provenance names the pair each was observed on: the source
    end, then the far end it publishes to."""
    plan = make_plan(
        state=(
            SourceEntry(key=SIM_LEFT_ARM, kind=LinkKind.JOINT, feature_key="left_arm"),
            SourceEntry(key=SIM_RIGHT_ARM, kind=LinkKind.JOINT, feature_key="right_arm"),
        ),
    )
    assert _recorded_links(plan)["state_links"] == {
        "cn/simulation_inst/arms->cn/backbone_inst/left_arm": "left_arm",
        "cn/simulation_inst/arms->cn/backbone_inst/right_arm": "right_arm",
    }


def test_a_source_is_labelled_by_the_pair_it_is_observed_on():
    """Operator-facing messages name a source without its core node; a source
    observed on a named pair carries that pair's far end, or two arms of one
    simulation would read the same."""
    assert SourceEntry(key=BACKBONE, kind=LinkKind.JOINT, feature_key="left_arm").label == (
        "backbone_inst/left_arm"
    )
    assert SourceEntry(key=SIM_LEFT_ARM, kind=LinkKind.JOINT, feature_key="left_arm").label == (
        "simulation_inst/arms->backbone_inst/left_arm"
    )


def test_resuming_the_session_this_launch_wrote_is_allowed(tmp_path):
    """Round trip through the writer, so a session.json written without its
    links cannot silently disable the check for every later resume."""
    plan = two_limb_plan("arm0", "arm1")
    session_dir = tmp_path / "2026-08-06_10-00-00"
    session_dir.mkdir()
    _write_session_json(session_dir, make_params(), plan)
    _check_same_links(session_dir, plan)


def test_a_session_without_a_session_json_is_refused(tmp_path):
    """Every session this node opens records its links, so a directory
    without them is not a session this node wrote."""
    bare = tmp_path / "2026-08-06_10-00-00"
    bare.mkdir()
    with pytest.raises(resume_session.Failure, match="session.json unreadable") as raised:
        _check_same_links(bare, make_plan())
    assert raised.value.kind is resume_session.FailureKind.REJECTED


def test_a_session_json_without_links_is_refused(tmp_path):
    with pytest.raises(resume_session.Failure, match="records no state_links") as raised:
        _check_same_links(session_with(tmp_path, {}), make_plan())
    assert raised.value.kind is resume_session.FailureKind.REJECTED


def one_arm_sources(_runner):
    """The launch membership setup reads: one arm pairing, no grippers, no
    cameras."""
    from lerobot_recorder.plan import BoundSources

    return BoundSources(
        limbs=(
            (
                LinkKind.JOINT,
                (observed(key("arm_inst")),),
                (observed(key("lead_inst", "arm")),),
            ),
            (LinkKind.GRIPPER, (), ()),
        ),
        color_producers=(),
        rgbd_producers=(),
    )


async def clock_ready(_runner):
    return PeppyClock.wall()


def test_setup_discovers_the_seeded_membership_inline(tmp_path):
    """The boot config seeds the observer slots before the process starts, so
    setup reads the robot's shape directly and the session exists the moment
    setup returns; nothing is deferred behind Running anymore. The scripted
    membership arrives through setup's injection points: one arm pairing,
    no grippers, no cameras."""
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


def test_setup_refuses_unusable_parameters_before_writing_anything(tmp_path):
    """A refused launch leaves the storage root as it found it. The sources
    and the clock are ready, so the launch gets as far as opening the session
    unless a parameter is refused first."""
    runner = SimpleNamespace(
        cancellation_token=lambda: NeverCancelledToken(), on_shutdown=lambda _hook: None
    )
    for bad in (
        make_params(storage_root=str(tmp_path), fps=0),
        make_params(storage_root=str(tmp_path), image_writer_threads=0),
        make_params(storage_root=str(tmp_path), max_staleness_s=0.0),
        make_params(storage_root=str(tmp_path), max_staleness_s=float("nan")),
    ):
        with pytest.raises(ValueError, match="must be positive"):
            asyncio.run(
                main_mod.setup(bad, runner, read_sources=one_arm_sources, clock_init=clock_ready)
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
    session_dir = session_with(tmp_path, _recorded_links(plan))
    assert _resolve_existing_session(target, session_dir.name, plan) == session_dir
