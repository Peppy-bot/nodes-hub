"""The lift of a robot, its slide run as the lift's drive runs it in position
mode: the one position servo of gear 1 its MJCF puts on the slide
(sim_robot_core.position_servo's rule), whose target moves toward the latest
setpoint's position at no more than the lift's top speed
(sim_robot_core.setpoints.lift_command), its control the target plus the
setpoint's velocity times the servo's kv / kp, the velocity feedforward an
arm's servo is written with (exts.actuator_ctrl).

The slide carries the weight of what it lifts as a joint force on its
degree of freedom (`qfrc_applied`): the mass of the slide's body and every
body below it, less what MuJoCo's gravity compensation of the scene takes off
each of them, against gravity's pull along the slide's axis as it stands in
world. The servo then carries none of it, so the carriage stands on the
servo's target, and the reaction stands on the body the slide hangs from, the
column, which the wheels carry. The slide's control range is its travel
widened by kv/kp × the top speed, so the feedforward reaches both ends:
`setup` sets it on the compiled model, whose every control MuJoCo clips to
it. `setup` refuses a lift whose MJCF does not run its slide so, naming the
joint and what its MJCF needs.
"""

from __future__ import annotations

import logging

import numpy as np
from sim_robot_core.models import Lift
from sim_robot_core.position_servo import position_servo
from sim_robot_core.setpoints import LiftCommand

logger = logging.getLogger(__name__)


class MujocoLiftDrive:
    """Drives the slide of `lift`, one robot's lift, by `joint`, the slide's
    name in the scene."""

    def __init__(self, model, data, joint: str, lift: Lift) -> None:
        self._model = model
        self._data = data
        self._joint = joint
        self._lift = lift
        self._joint_id = -1
        self._qpos = -1
        self._dof = -1
        self._actuator = -1
        # kv / kp of the slide's servo.
        self._kv_over_kp = 0.0
        # The mass whose weight the slide carries (kg).
        self._carried_kg = 0.0

    def setup(self) -> None:
        """Resolves the slide and its servo: a slide joint that one position
        servo of gear 1 drives, capped at the lift's effort. Anything else raises
        RuntimeError naming the joint and what its MJCF needs. The servo's
        control range is the slide's travel widened by kv/kp × the top speed
        from here on, and the slide carries its weight (`carry_weight`)."""
        import mujoco  # pylint: disable=E0401,C0415

        model = self._model
        where = f"the lift's joint '{self._joint}'"
        joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, self._joint)
        if joint < 0:
            raise RuntimeError(f"{where} is not a joint of the scene")
        if int(model.jnt_type[joint]) != int(mujoco.mjtJoint.mjJNT_SLIDE):
            raise RuntimeError(f"{where} is not a slide: a lift moves on one")
        try:
            servo = position_servo(model, self._joint, joint, self._lift.max_effort)
        except ValueError as refusal:
            raise RuntimeError(str(refusal)) from refusal
        if servo is None:
            raise RuntimeError(
                f"{where}: no actuator drives it; drive the lift with one <position> actuator on its "
                "slide, its kp and kv the servo's gains"
            )
        self._joint_id = joint
        self._qpos = int(model.jnt_qposadr[joint])
        self._dof = int(model.jnt_dofadr[joint])
        self._actuator = servo.actuator
        self._kv_over_kp = servo.kv / servo.kp
        reach = self._kv_over_kp * self._lift.max_velocity
        model.actuator_ctrlrange[servo.actuator] = (self._lift.lower - reach, self._lift.upper + reach)
        self._carried_kg = self._carried_mass(int(model.jnt_bodyid[joint]))
        self.carry_weight()
        logger.info(
            "MujocoLiftDrive ready: %s carries %.3f kg on its servo's actuator %d",
            self._joint,
            self._carried_kg,
            self._actuator,
        )

    def _carried_mass(self, slide_body: int) -> float:
        """The mass of `slide_body` and every body below it, each less the
        share of its weight MuJoCo's gravity compensation takes off it."""
        model = self._model
        parents = model.body_parentid

        def carried(body: int) -> bool:
            while body > 0:
                if body == slide_body:
                    return True
                body = int(parents[body])
            return False

        return sum(
            float(model.body_mass[body]) * (1.0 - float(model.body_gravcomp[body]))
            for body in range(int(model.nbody))
            if carried(body)
        )

    def position(self) -> float:
        """The slide's measured position (m)."""
        return float(self._data.qpos[self._qpos])

    def hold(self) -> None:
        """Holds the slide where it stands: its servo's target its measured
        position."""
        self._data.ctrl[self._actuator] = self._data.qpos[self._qpos]

    def controls(self, command: LiftCommand) -> dict[int, float]:
        """The control `command` gives the slide's servo, by its ctrl index:
        the target plus the velocity's feedforward, kv / kp times it."""
        return {self._actuator: command.target + self._kv_over_kp * command.velocity}

    def carry_weight(self) -> None:
        """Holds the carried mass's weight on the slide for the next step: the
        joint force that cancels gravity's pull along the slide's axis, as
        the last forward pass placed the axis in world."""
        gravity = np.asarray(self._model.opt.gravity, dtype=float)
        axis = np.asarray(self._data.xaxis[self._joint_id], dtype=float)
        self._data.qfrc_applied[self._dof] = -self._carried_kg * float(gravity @ axis)
