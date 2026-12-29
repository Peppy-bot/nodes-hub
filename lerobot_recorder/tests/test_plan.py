"""Discovery: the launcher's links decide which limbs get recorded, and its
names decide the dataset columns of each one."""

import pytest

from lerobot_recorder.plan import BoundSources, Limb, LinkKind, discover, parse_limb_names
from lerobot_recorder.recording import GripperSample, JointSample, capture_schema
from lerobot_recorder.sink import build_features
from tests.shapes import LAUNCH_SHAPES
from tests.support import NOW_NS, STALENESS_S, device, empty_cache


def plan_of(targets: dict[LinkKind, tuple[str, ...]], names: dict[LinkKind, str]):
    """The plan of a launch with these link targets and these names, and no
    camera."""
    bound = BoundSources(
        limbs={kind: tuple(device(target) for target in targets.get(kind, ())) for kind in LinkKind},
        color_producers=(),
        rgbd_producers=(),
    )
    return discover(bound, parse_limb_names({kind: names.get(kind, "") for kind in LinkKind}))


def test_name_n_is_the_name_of_link_n():
    shape = LAUNCH_SHAPES["openarm"]
    assert plan_of(shape.targets, shape.names).limbs == (
        Limb(device("left_arm_inst/arm"), LinkKind.JOINT, "left_arm"),
        Limb(device("right_arm_inst/arm"), LinkKind.JOINT, "right_arm"),
        Limb(device("left_gripper_inst/gripper"), LinkKind.GRIPPER, "left_gripper"),
        Limb(device("right_gripper_inst/gripper"), LinkKind.GRIPPER, "right_gripper"),
    )


@pytest.mark.parametrize("commanded", [False, True], ids=["no controller", "a controller"])
@pytest.mark.parametrize("shape", LAUNCH_SHAPES.values(), ids=LAUNCH_SHAPES)
def test_each_robot_records_its_own_columns(shape, commanded):
    """The exact columns of every launch, in order. A controller changes none
    of them, whatever optional vectors its setpoints carry."""
    plan = plan_of(shape.targets, shape.names)
    cache = empty_cache(plan)
    zeros = (0.0,) * shape.joints_per_arm
    for limb in plan.limbs:
        samples = cache.limbs[limb.device]
        if limb.kind is LinkKind.JOINT:
            samples.measured = JointSample(
                positions=zeros,
                velocities=zeros if shape.arm_velocities else (),
                efforts=zeros if shape.arm_efforts else (),
                timestamp_ns=NOW_NS,
            )
            command = JointSample(zeros, velocities=zeros, efforts=zeros, timestamp_ns=NOW_NS)
        else:
            samples.measured = GripperSample(opening=0.5, effort=0.0, timestamp_ns=NOW_NS)
            command = GripperSample(opening=0.0, effort=0.0, timestamp_ns=NOW_NS)
        if commanded:
            samples.command(command)

    schema = capture_schema(cache, plan, None, NOW_NS, STALENESS_S)
    features = build_features(schema, plan)
    assert {key: " ".join(feature["names"]) for key, feature in features.items()} == shape.columns


def test_a_robot_the_launcher_linked_differently_records_what_it_has():
    """One arm, no gripper: the manifest fixes nothing about the robot."""
    plan = plan_of({LinkKind.JOINT: ("arm_inst/arm",)}, {LinkKind.JOINT: "arm"})
    assert [limb.name for limb in plan.limbs] == ["arm"]


def test_a_limb_is_labelled_by_its_name_and_its_device():
    """Operator-facing messages name a limb as the launcher does, with the
    device behind it, without its core node."""
    plan = plan_of({LinkKind.JOINT: ("simulation_inst/arms/arm",)}, {LinkKind.JOINT: "arm"})
    assert plan.limbs[0].label == "arm (simulation_inst/arms/arm)"


@pytest.mark.parametrize(
    ("targets", "names", "refusal"),
    [
        (
            {LinkKind.JOINT: ("left_arm_inst/arm", "right_arm_inst/arm")},
            {LinkKind.JOINT: "left_arm"},
            "joint_names holds 1 name(s) (left_arm) for the 2 link(s) of `joints` "
            "(left_arm_inst/arm, right_arm_inst/arm)",
        ),
        (
            {LinkKind.JOINT: ("arm_inst/arm",)},
            {LinkKind.JOINT: "left_arm right_arm"},
            "joint_names holds 2 name(s) (left_arm right_arm) for the 1 link(s) of `joints` "
            "(arm_inst/arm)",
        ),
        (
            {LinkKind.JOINT: ("arm_inst/arm",), LinkKind.GRIPPER: ("gripper_inst/gripper",)},
            {LinkKind.JOINT: "arm"},
            "gripper_names holds 0 name(s) (none) for the 1 link(s) of `grippers` "
            "(gripper_inst/gripper)",
        ),
        (
            {LinkKind.JOINT: ("arm_inst/arm",)},
            {LinkKind.JOINT: "arm", LinkKind.GRIPPER: "gripper"},
            "gripper_names holds 1 name(s) (gripper) for the 0 link(s) of `grippers` (none)",
        ),
    ],
)
def test_another_count_of_names_than_links_is_refused(targets, names, refusal):
    """The recorder guesses no name, and records no limb without one."""
    with pytest.raises(ValueError) as raised:
        plan_of(targets, names)
    assert str(raised.value) == (
        f"{refusal}: write one name for each link, in link order, with one space between two "
        f'names, and "" for a slot with no link'
    )


def test_a_launch_with_no_limbs_is_refused():
    """Cameras alone are not a robot dataset: nothing would fill
    observation.state or action."""
    with pytest.raises(ValueError, match="no limb is linked"):
        plan_of({}, {})
