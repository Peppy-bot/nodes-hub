from types import SimpleNamespace

from peppygen.consumed_topics.right_arm import pose_states

from tests.helpers import Device, NoWireSlot, boot, robots_of
from xr_commander.devices import Hand
from xr_commander.robots import LinkedRobots, robot_of

LEFT, RIGHT = Hand.LEFT, Hand.RIGHT


def member(instance_id, copy=None):
    """A slot's member as the generated module gives it."""
    return SimpleNamespace(
        copy=None if copy is None else SimpleNamespace(name=copy),
        producer=SimpleNamespace(instance_id=instance_id),
    )


def slot(*members):
    """A generated module of one slot that `members` are linked to."""
    return live_slot(list(members))


def live_slot(members):
    """A slot whose members follow the list it is given."""
    return SimpleNamespace(bound_members=lambda _runner: list(members))


def linked(*, arms=None, grippers=None, base=None):
    """The robots of these slots, each other slot empty."""
    return LinkedRobots(
        None,
        arms={LEFT: slot(), RIGHT: slot(), **(arms or {})},
        grippers={LEFT: slot(), RIGHT: slot(), **(grippers or {})},
        base=base or slot(),
    )


def test_a_device_is_of_its_copy_else_of_its_instance():
    assert robot_of(member("alpha_backbone_inst", "alpha")) == "alpha"
    assert robot_of(member("backbone_inst")) == "backbone_inst"


def test_the_robots_are_listed_once_in_name_order_and_the_first_linked_is_driven():
    left: list = []
    # An SO-101 is linked on the right side alone, and first.
    right = [member("charlie_backbone_inst", "charlie")]
    robots = linked(arms={LEFT: live_slot(left), RIGHT: live_slot(right)})
    assert robots.names() == ["charlie"]
    # An OpenArm joins on both sides: the list is in name order, and
    # charlie, the first linked, stays driven.
    left.append(member("alpha_backbone_inst", "alpha"))
    right.append(member("alpha_backbone_inst", "alpha"))
    assert robots.names() == ["alpha", "charlie"]
    assert robots.chosen() == "charlie"
    # Charlie leaves: the hands go to alpha. Charlie rejoins, and the hands
    # stay on alpha.
    right.remove(right[0])
    assert robots.chosen() == "alpha"
    right.insert(0, member("charlie_backbone_inst", "charlie"))
    assert robots.names() == ["alpha", "charlie"]
    assert robots.chosen() == "alpha"


def test_the_first_robot_is_driven_until_one_is_chosen_and_while_it_stands():
    members = [
        member("alpha_backbone_inst", "alpha"),
        member("bravo_backbone_inst", "bravo"),
    ]
    robots = linked(arms={RIGHT: live_slot(members)})
    assert robots.chosen() == "alpha"
    assert robots.choose("bravo")
    assert robots.chosen() == "bravo"
    # Bravo leaves: the first standing is driven; bravo back, the choice stands.
    members.pop()
    assert robots.chosen() == "alpha"
    members.append(member("bravo_backbone_inst", "bravo"))
    assert robots.chosen() == "bravo"


def test_a_choice_of_a_robot_not_linked_is_refused_and_changes_nothing():
    members = [member("alpha_backbone_inst", "alpha")]
    robots = linked(arms={RIGHT: live_slot(members)})
    assert not robots.choose("delta")
    assert not robots.choose("")
    assert robots.chosen() == "alpha"
    members.append(member("delta_backbone_inst", "delta"))
    assert robots.chosen() == "alpha"
    assert linked().chosen() is None


def test_a_robot_that_joins_and_is_rolled_back_leaves_the_driven_one_as_it_was():
    """The gripper of bravo is linked and its arm is refused: the join is
    undone, and the gripper's link with it."""
    grippers = [member("alpha_backbone_inst", "alpha")]
    robots = linked(
        arms={RIGHT: slot(member("alpha_backbone_inst", "alpha"))},
        grippers={RIGHT: live_slot(grippers)},
    )
    assert robots.standing() == (["alpha"], "alpha")
    before = robots.arms(RIGHT), robots.grippers(RIGHT)
    grippers.append(member("bravo_backbone_inst", "bravo"))
    assert robots.standing() == (["alpha", "bravo"], "alpha")
    grippers.pop()
    assert robots.standing() == (["alpha"], "alpha")
    assert (robots.arms(RIGHT), robots.grippers(RIGHT)) == before


def test_a_slot_read_gives_every_device_and_each_robots_first_in_delivered_order():
    first, other, second = (
        Device("alpha first"),
        Device("bravo"),
        Device("alpha second"),
    )
    module = NoWireSlot(("alpha", first), ("bravo", other), ("alpha", second))
    robots = linked(arms={LEFT: module})
    read = robots.arms(LEFT)
    assert read.by_robot == (("alpha", first), ("bravo", other), ("alpha", second))
    assert read.devices == frozenset({first, other, second})
    assert read.of("alpha") is first
    assert read.of("bravo") is other
    assert read.of("charlie") is None
    assert read.of(None) is None
    assert robots.arms(RIGHT).devices == frozenset()


def test_each_slot_is_read_on_its_own():
    device = {
        name: Device(name) for name in ("left arm", "right arm", "left gripper", "base")
    }
    robots = linked(
        arms={
            LEFT: NoWireSlot(("alpha", device["left arm"])),
            RIGHT: NoWireSlot(("alpha", device["right arm"])),
        },
        grippers={LEFT: NoWireSlot(("alpha", device["left gripper"]))},
        base=NoWireSlot(("alpha", device["base"])),
    )
    assert robots.arms(LEFT).of("alpha") is device["left arm"]
    assert robots.arms(RIGHT).of("alpha") is device["right arm"]
    assert robots.grippers(LEFT).of("alpha") is device["left gripper"]
    assert robots.grippers(RIGHT).of("alpha") is None
    assert robots.bases().of("alpha") is device["base"]


def test_a_robot_has_its_own_producers_only():
    # The robot outside any copy is linked first, so the hands drive it.
    members = [member("backbone_inst")]
    robots = linked(arms={RIGHT: live_slot(members)})
    assert robots.chosen() == "backbone_inst"
    members.append(member("alpha_backbone_inst", "alpha"))
    recorders = slot(member("recorder_inst"))
    backbone = member("backbone_inst")
    postures = slot(backbone)
    # Its own backbone serves it.
    assert robots.producer_for(postures) is backbone.producer
    robots.choose("alpha")
    # Neither a producer outside any copy nor another robot's backbone
    # serves alpha: a squeeze stops the moves of the robot it takes alone.
    assert robots.producer_for(recorders) is None
    assert robots.producer_for(postures) is None


def test_a_robot_drives_the_hands_whose_arm_slot_it_is_linked_to():
    alpha = member("alpha_backbone_inst", "alpha")
    robots = linked(
        arms={
            LEFT: slot(alpha),
            RIGHT: slot(alpha, member("bravo_backbone_inst", "bravo")),
        },
        # A gripper names no hand an arm: the arm slots alone do.
        grippers={LEFT: slot(member("charlie_backbone_inst", "charlie"))},
    )
    assert robots.arm_sides("alpha") == {LEFT, RIGHT}
    assert robots.arm_sides("bravo") == {RIGHT}
    assert robots.arm_sides("charlie") == frozenset()
    assert robots.arm_sides("delta") == frozenset()


async def test_the_devices_that_the_harness_links_are_grouped_by_robot():
    async with boot(
        right_arm_targets=["alpha_inst/leader_arm", "bravo_inst/leader_arm"],
        right_gripper_targets=["bravo_inst/leader_gripper"],
    ) as h:
        robots = robots_of(h)
        assert robots.names() == ["alpha_inst", "bravo_inst"]
        assert robots.grippers(RIGHT).of(robots.chosen()) is None
        assert robots.choose("bravo_inst")
        arm = robots.arms(RIGHT).of(robots.chosen())
        gripper = robots.grippers(RIGHT).of(robots.chosen())
        assert arm.instance_id == gripper.instance_id == "bravo_inst"
        assert arm != gripper
        # The arm that reports a pose is the arm that a setpoint goes to.
        assert arm in pose_states.bound_producers(h.node_runner)


def test_a_producer_is_found_for_any_robot_by_name():
    robots = linked()
    module = NoWireSlot(("bravo", Device("bravo's")), ("alpha", Device("alpha's")))
    assert robots.producer_of(module, "bravo") == Device("bravo's")
    assert robots.producer_of(module, "alpha") == Device("alpha's")
    assert robots.producer_of(module, "charlie") is None
    assert robots.producer_of(module, None) is None


def test_a_robot_that_left_is_still_no_shared_producer():
    # The backbone of a robot outside any copy stays bound on postures while
    # its arm is not linked; it serves no other robot's posture buttons.
    members = [member("backbone_inst")]
    robots = linked(arms={RIGHT: live_slot(members)})
    assert robots.names() == ["backbone_inst"]
    members.append(member("alpha_backbone_inst", "alpha"))
    assert robots.names() == ["alpha", "backbone_inst"]
    postures = slot(member("backbone_inst"))
    robots.choose("alpha")
    members.pop(0)
    assert robots.producer_for(postures) is None


def test_a_robot_with_a_base_alone_is_listed_and_driven():
    base = member("delta_backbone_inst", "delta")
    robots = linked(base=slot(base))
    assert robots.bases().of("delta") is base.producer
    assert robots.bases().of("alpha") is None
    assert robots.names() == ["delta"]
    assert robots.chosen() == "delta"
    assert robots.arm_sides("delta") == frozenset()
