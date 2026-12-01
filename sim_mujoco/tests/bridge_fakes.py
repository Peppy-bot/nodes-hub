"""The transport as MujocoBridgeExtension meets it, for the suites that step
a scene through the bridge: the latest setpoint of each limb, base and lift
of each robot, and everything the bridge records and publishes."""

from __future__ import annotations

from sim_robot_core.setpoints import GripperSetpoint, JointSetpoint


class FakeSetpoints:
    """The setpoints as the bridge reads them: the latest of each limb, base
    and lift of each robot, the robots whose wheels a dropped setpoint
    released, and the engine time of each read of a base."""

    def __init__(self) -> None:
        self.arms: dict[tuple[str, str], JointSetpoint] = {}
        self.grippers: dict[tuple[str, str], GripperSetpoint] = {}
        self.bases: dict[str, JointSetpoint] = {}
        self.lifts: dict[tuple[str, str], JointSetpoint] = {}
        self.released: set[str] = set()
        self.base_reads: list[float] = []

    def arm(self, robot, arm):
        return self.arms.get((robot, arm))

    def gripper(self, robot, gripper):
        return self.grippers.get((robot, gripper))

    def lift(self, robot, lift):
        return self.lifts.get((robot, lift))

    def base(self, robot, now_s):
        self.base_reads.append(now_s)
        return self.bases.get(robot)

    def take_base_release(self, robot):
        released = robot in self.released
        self.released.discard(robot)
        return released


class FakeIO:
    """The transport as the bridge meets it: the setpoints it took, and
    everything the bridge recorded and published. No viewer holds a lidar's
    pair, so a robot's lidar sweeps nothing."""

    def __init__(self) -> None:
        self.setpoints = FakeSetpoints()
        self.engine_times: list[float] = []
        self.clock_ticks = 0
        self.arm_states: list[tuple] = []
        self.gripper_states: list[tuple] = []
        self.base_states: list[tuple] = []
        self.lift_states: list[tuple] = []
        # Each capture of object_state: the robots' records.
        self.object_states: list[list] = []

    def publish_base_states(self, robot, positions, velocities):
        self.base_states.append((robot, positions, velocities))

    def publish_lift_states(self, robot, lift, positions, velocities):
        self.lift_states.append((robot, lift, positions, velocities))

    def publish_object_states(self, robots):
        self.object_states.append(robots)

    def record_engine_time(self, engine_time_s):
        self.engine_times.append(engine_time_s)

    def publish_clock_tick(self):
        self.clock_ticks += 1

    def publish_arm_states(self, robot, arm, positions, velocities):
        self.arm_states.append((robot, arm, positions, velocities))

    def publish_gripper_states(self, robot, gripper, opening):
        self.gripper_states.append((robot, gripper, opening))

    def lidar_viewed(self, _robot, _lidar) -> bool:
        return False

