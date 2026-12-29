"""The launches that the hub records: the limbs each one links to the recorder
and names, the vectors its devices measure, and the dataset columns it
records."""

from dataclasses import dataclass

from lerobot_recorder.plan import LinkKind

OPENARM_NAMES = {LinkKind.JOINT: "left_arm right_arm", LinkKind.GRIPPER: "left_gripper right_gripper"}
OPENARM_JOINTS = (
    "left_arm_j0 left_arm_j1 left_arm_j2 left_arm_j3 left_arm_j4 left_arm_j5 left_arm_j6 "
    "right_arm_j0 right_arm_j1 right_arm_j2 right_arm_j3 right_arm_j4 right_arm_j5 right_arm_j6"
)
OPENARM_POSITIONS = f"{OPENARM_JOINTS} left_gripper_opening right_gripper_opening"

SO101_NAMES = {LinkKind.JOINT: "arm", LinkKind.GRIPPER: "gripper"}
SO101_JOINTS = "arm_j0 arm_j1 arm_j2 arm_j3 arm_j4"
SO101_POSITIONS = f"{SO101_JOINTS} gripper_opening"


@dataclass(frozen=True)
class LaunchShape:
    """One robot as its launcher links it: the targets of each slot in link
    order, the parameter that names them, and what the arms measure."""

    targets: dict[LinkKind, tuple[str, ...]]
    names: dict[LinkKind, str]
    joints_per_arm: int
    arm_velocities: bool
    arm_efforts: bool
    # Per vector feature of the dataset, its columns in order.
    columns: dict[str, str]


LAUNCH_SHAPES = {
    "openarm": LaunchShape(
        targets={
            LinkKind.JOINT: ("left_arm_inst/arm", "right_arm_inst/arm"),
            LinkKind.GRIPPER: ("left_gripper_inst/gripper", "right_gripper_inst/gripper"),
        },
        names=OPENARM_NAMES,
        joints_per_arm=7,
        arm_velocities=True,
        arm_efforts=True,
        columns={
            "observation.state": OPENARM_POSITIONS,
            "action": OPENARM_POSITIONS,
            "observation.velocities": OPENARM_JOINTS,
            "observation.efforts": f"{OPENARM_JOINTS} left_gripper_effort right_gripper_effort",
        },
    ),
    "openarm_simulation": LaunchShape(
        targets={
            LinkKind.JOINT: ("simulation_inst/arms/left_arm", "simulation_inst/arms/right_arm"),
            LinkKind.GRIPPER: (
                "simulation_inst/grippers/left_gripper",
                "simulation_inst/grippers/right_gripper",
            ),
        },
        names=OPENARM_NAMES,
        joints_per_arm=7,
        arm_velocities=True,
        arm_efforts=False,
        columns={
            "observation.state": OPENARM_POSITIONS,
            "action": OPENARM_POSITIONS,
            "observation.velocities": OPENARM_JOINTS,
            "observation.efforts": "left_gripper_effort right_gripper_effort",
        },
    ),
    "so101": LaunchShape(
        targets={
            LinkKind.JOINT: ("follower_inst/arm",),
            LinkKind.GRIPPER: ("follower_inst/gripper",),
        },
        names=SO101_NAMES,
        joints_per_arm=5,
        arm_velocities=False,
        arm_efforts=False,
        columns={
            "observation.state": SO101_POSITIONS,
            "action": SO101_POSITIONS,
            "observation.efforts": "gripper_effort",
        },
    ),
    "so101_simulation": LaunchShape(
        targets={
            LinkKind.JOINT: ("simulation_inst/arms/arm",),
            LinkKind.GRIPPER: ("simulation_inst/grippers/gripper",),
        },
        names=SO101_NAMES,
        joints_per_arm=5,
        arm_velocities=True,
        arm_efforts=False,
        columns={
            "observation.state": SO101_POSITIONS,
            "action": SO101_POSITIONS,
            "observation.velocities": SO101_JOINTS,
            "observation.efforts": "gripper_effort",
        },
    ),
}
