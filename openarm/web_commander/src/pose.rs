//! The arm models behind the panel: forward kinematics for the pose readouts,
//! inverse kinematics for the Actions-mode pose preview and the gesture bake,
//! the reachable workspace bounds the position sliders are sized to, and the
//! joint jog ramp a streamed setpoint walks toward its slider under. The joint
//! vector stays the single source of truth: a pose is a display and composition
//! lens, never stored state, and a pose move is the backbone's move_arm action.
//!
//! Poses are in the robot frame, the root link of the robot's description, the
//! frame a pose move names to the backbone. An arm's base stands where fixed joints
//! hold it, or on the robot's lift, which moves it along +Z of the robot frame
//! (lift_state); [`PlacedArms`] reads each arm's poses with its base where it stands.
//! Orientation is exposed as intrinsic-XYZ roll/pitch/yaw via nalgebra's
//! `euler_angles` round-trip for display; the arcball composes orientation on
//! quaternions, so no euler component is ever interpolated.

use std::sync::{Arc, Mutex};

use control_core::geometry::pose_arrays;
use control_core::sync::lock_ignoring_poison;
use robot_description::{ArmId, Driven, Lift, PerArm, RobotDescription, states};
use srs_model::nalgebra::{Isometry3, Translation3, UnitQuaternion, Vector3};
use srs_model::{ARM_DOF, Arm, ArmAnglePolicy, BaseFrame, JointVec};

use crate::robot::ARMS;

/// A robot-frame end-effector pose as `[x, y, z, roll, pitch, yaw]` (metres,
/// radians): the form the panel edits and displays.
pub type Pose = [f64; 6];

/// Each arm's model (FK/IK/limits) behind a mutex, what carries its base and where
/// the base stands lowest, plus each arm's URDF joint velocity limits and its ready
/// and home postures, and the robot frame their poses are in.
///
/// Each lock is held only for a single synchronous kinematics call and never
/// across an `.await`. The owner task is the sole caller, so the locks are
/// uncontended; the mutex only provides the interior mutability an `Arm` needs
/// (`at` takes `&mut self`) behind `ArmModels`'s shared `&self` methods.
#[derive(Clone)]
pub struct ArmModels {
    arms: PerArm<Arc<Mutex<Arm>>, ARMS>,
    /// What carries each arm's base.
    mounts: PerArm<ArmMount, ARMS>,
    /// Where each arm's base stands lowest: where fixed joints hold it, or with the lift
    /// at its lower limit.
    lowest: PerArm<BaseFrame, ARMS>,
    velocity_limits: PerArm<JointVec, ARMS>,
    // Robot-frame x/y/z reachable bounds per arm, its base at its lowest, from the FK
    // envelope (computed once at construction); the panel sizes its position sliders to
    // these, raised with the lift.
    lowest_bounds: PerArm<[[f64; 2]; 3], ARMS>,
    ready: PerArm<JointVec, ARMS>,
    home: PerArm<JointVec, ARMS>,
    robot_frame: String,
}

/// What carries an arm's base: fixed joints alone, or the robot's lift alone, whose
/// lower limit (m) is where the base stands lowest.
#[derive(Clone, Copy, Debug, PartialEq)]
enum ArmMount {
    FixedJoints,
    Lift { lower: f64 },
}

/// Where an arm's base stands: its frame, and how far above its lowest the lift raises
/// it (m), 0 for a base that fixed joints carry.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Stand {
    base: BaseFrame,
    raised: f64,
}

impl ArmModels {
    /// Build every arm's model from the description of the robot's model, `driven`, as
    /// the backbone builds its own (`srs_model::Arm::from_description`: the same URDF
    /// chain, its limits and its grasp point), so the panel solves against the identical
    /// chain the backbone governs. Joint velocity limits come from the same URDF: the
    /// budget the gesture bake asserts its trajectories against. The ready and home
    /// postures are the SRDF's. The robot frame is the description's root link.
    pub fn from_driven(driven: &Driven<ARM_DOF, ARMS>) -> Self {
        let description = driven.description();
        let lift = description
            .lift()
            .unwrap_or_else(|e| panic!("the lift of {}: {e}", driven.model().id()));
        let mut arms = PerArm::from_fn(|arm| build_arm(description, arm));
        let mounts = PerArm::from_fn(|arm| mount_of(description, arm, &arms[arm], lift.as_ref()));
        let lowest = PerArm::from_fn(|arm| lowest_base(&arms[arm], mounts[arm]));
        let lowest_bounds = PerArm::from_fn(|arm| workspace_aabb(&mut arms[arm], &lowest[arm]));
        Self {
            velocity_limits: PerArm::from_fn(|arm| velocity_limits(description, arm)),
            arms: arms.map(|_, arm| Arc::new(Mutex::new(arm))),
            mounts,
            lowest,
            lowest_bounds,
            ready: postures(driven, states::READY),
            home: postures(driven, states::HOME),
            robot_frame: description.root_link().to_owned(),
        }
    }

    /// The robot frame, the root link of the robot's description: the frame of
    /// every pose the arm models give and take.
    pub fn robot_frame(&self) -> &str {
        &self.robot_frame
    }

    /// Whether the robot's lift carries an arm's base.
    pub fn arms_ride_the_lift(&self) -> bool {
        self.mounts
            .iter()
            .any(|mount| matches!(mount, ArmMount::Lift { .. }))
    }

    /// The arms placed where their bases stand with the robot's lift at `lift` (m), its
    /// newest measured position, none before the first: a base that fixed joints carry
    /// stands where they hold it whatever `lift`, and one the lift carries where `lift`
    /// puts it, so the arms take no place while the lift carries a base and `lift` is
    /// none.
    pub fn placed(&self, lift: Option<f64>) -> Option<PlacedArms<'_>> {
        let stands = PerArm::from_fn(|arm| match self.mounts[arm] {
            ArmMount::FixedJoints => Some(Stand {
                base: self.lowest[arm],
                raised: 0.0,
            }),
            ArmMount::Lift { lower } => lift.map(|position| Stand {
                base: self.base_on_the_lift(arm, position),
                raised: position - lower,
            }),
        })
        .transpose()?;
        Some(PlacedArms {
            models: self,
            stands,
        })
    }

    /// The arms placed at their lowest: the lift at its lower limit, and each base that
    /// fixed joints carry where they hold it. The gestures are baked so: a gesture plays
    /// in joint space, the same at any position of the lift.
    pub fn lowest(&self) -> PlacedArms<'_> {
        PlacedArms {
            models: self,
            stands: PerArm::from_fn(|arm| Stand {
                base: self.lowest[arm],
                raised: 0.0,
            }),
        }
    }

    /// Where the base of `arm`, which the lift carries, stands with the lift at
    /// `position` (m).
    fn base_on_the_lift(&self, arm: ArmId, position: f64) -> BaseFrame {
        lock_ignoring_poison(self.get(arm))
            .base_frame_at(&[position])
            .expect("a base the lift alone carries stands at the lift's one position")
    }

    fn get(&self, arm: ArmId) -> &Arc<Mutex<Arm>> {
        &self.arms[arm]
    }

    /// Per-joint URDF velocity limits (rad/s) for `arm`: the budget the backbone's
    /// chase enforces, which the gesture bake asserts its trajectories against.
    pub(crate) fn velocity_limits(&self, arm: ArmId) -> &JointVec {
        &self.velocity_limits[arm]
    }

    /// `arm`'s ready posture, the SRDF's: the backbone's move_to_ready lands on it, the
    /// gestures anchor on it, and the panel's Ready Pose button fires it.
    pub fn ready(&self, arm: ArmId) -> JointVec {
        self.ready[arm]
    }

    /// `arm`'s home posture, the SRDF's: the backbone's move_to_home and the panel's
    /// Home Pose button land on it.
    pub fn home(&self, arm: ArmId) -> JointVec {
        self.home[arm]
    }
}

/// The arms of [`ArmModels`] with each base where it stands: every robot-frame read of
/// an arm's model takes its base there.
pub struct PlacedArms<'m> {
    models: &'m ArmModels,
    stands: PerArm<Stand, ARMS>,
}

impl PlacedArms<'_> {
    /// Robot-frame end-effector pose of `joints` for `arm`.
    pub fn ee_pose_root(&self, arm: ArmId, joints: &JointVec) -> Pose {
        decompose(&self.ee_isometry(arm, joints))
    }

    /// Robot-frame end-effector orientation of `joints` as a quaternion `[x, y, z, w]`,
    /// for the panel's arcball (which composes orientation on quaternions, never euler).
    pub fn ee_quat_root(&self, arm: ArmId, joints: &JointVec) -> [f64; 4] {
        pose_arrays(&self.ee_isometry(arm, joints)).1
    }

    /// Robot-frame end-effector orientation of `joints` for `arm`, as the IK solve
    /// takes one.
    pub fn ee_rotation_root(&self, arm: ArmId, joints: &JointVec) -> UnitQuaternion<f64> {
        self.ee_isometry(arm, joints).rotation
    }

    /// The end effector's pose at `joints` for `arm`, in the robot frame.
    fn ee_isometry(&self, arm: ArmId, joints: &JointVec) -> Isometry3<f64> {
        let model = lock_ignoring_poison(self.models.get(arm));
        let base = &self.stands[arm].base;
        base.root_pose(&model.at(base, joints).ee_pose())
    }

    /// Solve inverse kinematics for a robot-frame end-effector pose (position in
    /// metres, orientation as a unit quaternion), seeded from `seed` so the branch
    /// nearest the current configuration is chosen. `None` when the pose is
    /// unreachable or admits no in-limit solution. Used to preview an Actions-mode
    /// pose move as joints and to bake the gestures' Cartesian curves; the
    /// backbone re-solves and plans a pose move itself.
    pub fn solve_ik(
        &self,
        arm: ArmId,
        position: [f64; 3],
        rotation: UnitQuaternion<f64>,
        seed: &JointVec,
    ) -> Option<JointVec> {
        let model = lock_ignoring_poison(self.models.get(arm));
        let target = Isometry3::from_parts(
            Translation3::new(position[0], position[1], position[2]),
            rotation,
        );
        let base_target = self.stands[arm].base.base_pose(&target);
        model
            .solve_ik(&base_target, ArmAnglePolicy::FromSeed, seed)
            .map(|s| s.q)
    }

    /// Robot-frame x/y/z reachable bounds `[[min, max]; 3]` for `arm`, so the panel
    /// sizes its position sliders to the arm's actual reach (correct per model): the
    /// bounds at its lowest, raised along z by as much as the lift raises its base,
    /// since the lift moves every point it carries by its travel along +Z of the robot
    /// frame.
    pub fn pos_bounds(&self, arm: ArmId) -> [[f64; 2]; 3] {
        let [x, y, [z_lo, z_hi]] = self.models.lowest_bounds[arm];
        let raised = self.stands[arm].raised;
        [x, y, [z_lo + raised, z_hi + raised]]
    }
}

/// A joint jog is converged once every joint is within this of the target and nearly
/// stopped; the jog then lands exactly on the target and retires.
const JOINT_JOG_CONVERGED_RAD: f64 = 1e-4;
const JOINT_JOG_STOP_RAD_S: f64 = 1e-3;

/// The rates a joint jog ramps under.
#[derive(Clone, Copy, Debug)]
pub struct JogCaps {
    /// Joint-jog acceleration limit (rad/s^2): the jog ramps up under it and brakes
    /// to rest by the target.
    pub joint_accel_rad_s2: f64,
    /// Joint-jog speed limit (rad/s): the approach speed of every joint is held at or
    /// under it, so a far slider target closes at this speed, not at the speed the
    /// braking distance alone would allow.
    pub joint_velocity_rad_s: f64,
}

/// The operator's active drive for one arm, reconciled toward once per stream tick:
/// the setpoint walks toward the slider `target` one acceleration-limited step per
/// tick (carrying `vel`, the per-joint jog velocity, across ticks), so the arm ramps
/// smoothly. `target` refreshes as the operator drags; `vel` is
/// preserved across those refreshes so a continuous drag keeps its momentum.
#[derive(Clone, Copy, Debug)]
pub struct JointJog {
    pub target: JointVec,
    pub vel: JointVec,
}

/// One joint-jog tick's outcome. Targets are pre-clamped to joint limits by the
/// caller, so a joint jog never blocks.
pub enum JointJogStep {
    /// Every joint arrived and stopped; the setpoint lands exactly on the target and the
    /// jog retires.
    Converged(JointVec),
    /// Advanced one acceleration-limited step: the new joint setpoint to stream and the
    /// carried per-joint velocity for the next tick.
    Stepped { joints: JointVec, vel: JointVec },
}

/// Advance a joint jog one command tick of `dt_s` seconds: walk each joint of `current`
/// toward `target` under an acceleration limit (`caps.joint_accel_rad_s2`) and a speed
/// limit (`caps.joint_velocity_rad_s`), carrying `vel` so the velocity stays continuous. The
/// approach speed is the lower of the speed limit and the speed the acceleration limit
/// can brake to rest from by the target, and the position is clamped there so it never
/// overshoots; the carried velocity then bleeds to rest over the next few ticks under
/// the same cap.
pub fn joint_jog_tick(
    current: &JointVec,
    target: &JointVec,
    vel: &JointVec,
    caps: JogCaps,
    dt_s: f64,
) -> JointJogStep {
    let a_max = caps.joint_accel_rad_s2;
    let dv_max = a_max * dt_s;

    let next: [(f64, f64); ARM_DOF] = std::array::from_fn(|i| {
        let error = target[i] - current[i];
        // Approach speed: what a_max can brake to rest from by the target (no overshoot),
        // held under the speed limit.
        let v_brake = (2.0 * a_max * error.abs()).sqrt();
        let v_desired = error.signum() * v_brake.min(caps.joint_velocity_rad_s);
        // |v_next - vel| <= dv_max, so the acceleration bound holds on every tick,
        // including the last: the velocity is never teleported to zero.
        let v_next = vel[i] + (v_desired - vel[i]).clamp(-dv_max, dv_max);
        let step = v_next * dt_s;
        // Land on the target only when this step is directed at it and would reach or
        // cross it (`step*error >= error^2`), clamping the position there so it never
        // overshoots. A mid-drag reversal (velocity still opposing `error`) fails this
        // test, so the joint decelerates and turns around.
        let joint = if step * error >= error * error {
            target[i]
        } else {
            current[i] + step
        };
        (joint, v_next)
    });
    let joints: JointVec = std::array::from_fn(|i| next[i].0);
    let vel: JointVec = std::array::from_fn(|i| next[i].1);

    let settled = (0..ARM_DOF).all(|i| {
        (target[i] - joints[i]).abs() < JOINT_JOG_CONVERGED_RAD
            && vel[i].abs() < JOINT_JOG_STOP_RAD_S
    });
    if settled {
        JointJogStep::Converged(*target)
    } else {
        JointJogStep::Stepped { joints, vel }
    }
}

/// Build `arm`'s model from the description (`srs_model::Arm::from_description`, as
/// the backbone builds its own, so the panel's poses and the backbone's are the same
/// frame): the chain from the arm's base link with the URDF's limits and its grasp link
/// mounted. A chain srs_model cannot model aborts bringup, matching how the backbone
/// fails.
fn build_arm(description: &RobotDescription, arm: ArmId) -> Arm {
    let described = &description.arms()[arm.place()];
    Arm::from_description(description, described)
        .unwrap_or_else(|e| panic!("build the {} model: {e}", described.name))
}

/// What carries the base of `model`, `arm`'s model: fixed joints alone, or the robot's
/// lift `lift` alone. A base that any other joint moves aborts bringup, naming the
/// joints, matching how the backbone fails.
fn mount_of(
    description: &RobotDescription,
    arm: ArmId,
    model: &Arm,
    lift: Option<&Lift>,
) -> ArmMount {
    let moving: Vec<&str> = model
        .mount()
        .joints()
        .map(|joint| joint.name.as_str())
        .collect();
    match (moving.as_slice(), lift) {
        ([], _) => ArmMount::FixedJoints,
        ([joint], Some(lift)) if *joint == lift.joint => ArmMount::Lift { lower: lift.lower },
        (joints, _) => panic!(
            "place the base of {}: it moves on {}; the panel's arms stand on fixed joints or \
             on the robot's lift",
            description.arms()[arm.place()].name,
            joints.join(" and ")
        ),
    }
}

/// Where the base of `model`, carried by `mount`, stands lowest: where fixed joints
/// hold it, or with the lift at its lower limit.
fn lowest_base(model: &Arm, mount: ArmMount) -> BaseFrame {
    let positions: &[f64] = match &mount {
        ArmMount::FixedJoints => &[],
        ArmMount::Lift { lower } => std::slice::from_ref(lower),
    };
    model
        .base_frame_at(positions)
        .expect("a base takes the lift's one position when the lift carries it, and none otherwise")
}

/// Per-joint velocity limits (rad/s) of `arm`'s joints, in the arm's order, from the
/// URDF: the same numbers the backbone's chase enforces, so the gesture bake and the
/// backbone's follow capability agree by construction.
fn velocity_limits(description: &RobotDescription, arm: ArmId) -> JointVec {
    let joints = &description.arms()[arm.place()].joints;
    std::array::from_fn(|i| {
        let name = &joints[i];
        let joint = description
            .robot()
            .joints
            .iter()
            .find(|j| &j.name == name)
            .expect("the description holds every joint of its arms to the URDF");
        let v = joint.limit.velocity;
        assert!(
            v.is_finite() && v > 0.0,
            "URDF velocity limit for {name} must be positive"
        );
        v
    })
}

/// Each arm's posture in the SRDF's state `state`. Aborts bringup when the SRDF gives an
/// arm none.
fn postures(driven: &Driven<ARM_DOF, ARMS>, state: &str) -> PerArm<JointVec, ARMS> {
    driven.state(state).unwrap_or_else(|arm| {
        panic!(
            "the description of {} gives its arm {arm} no {state} state",
            driven.model().id()
        )
    })
}

fn decompose(pose: &Isometry3<f64>) -> Pose {
    let t = pose.translation.vector;
    let (roll, pitch, yaw) = pose.rotation.euler_angles();
    [t.x, t.y, t.z, roll, pitch, yaw]
}

/// Euclidean distance (m) between two robot-frame points.
pub fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// How far each robot-frame axis can be driven: `[[min, max]; 3]` (x, y, z) over every
/// in-limit configuration, so each bound is the best case for that axis with the
/// other two free. Runs once per arm at construction to size the panel's position
/// sliders to the model's arms.
///
/// A grid coarse enough to afford (`N^7` poses) lands near the extremes but not on
/// them, so each of the six is refined by projected gradient ascent: the Jacobian's
/// linear rows are exactly the gradient of position with respect to the joints, and
/// the search space is a box, so stepping along the gradient and clamping converges
/// on the true extreme. The grid supplies the start, which keeps the ascent out of
/// the local maxima a single arbitrary start would find.
///
/// These bound reach, they do not map it: a target inside the box needs all three
/// axes together, so the backbone's IK can still refuse one. The arm's base stands at
/// `base`.
fn workspace_aabb(arm: &mut Arm, base: &BaseFrame) -> [[f64; 2]; 3] {
    const N: usize = 3;
    let lims = arm.limits();
    let ranges: [(f64, f64); ARM_DOF] = std::array::from_fn(|i| (lims[i].lo, lims[i].hi));
    // Best grid pose per (axis, direction), as the ascent's start.
    let mut best = [[(f64::NEG_INFINITY, [0.0; ARM_DOF]); 2]; 3];
    for idx in 0..N.pow(ARM_DOF as u32) {
        let mut rem = idx;
        let q: JointVec = std::array::from_fn(|j| {
            let step = rem % N;
            rem /= N;
            let t = step as f64 / (N - 1) as f64;
            ranges[j].0 + t * (ranges[j].1 - ranges[j].0)
        });
        let p = base
            .root_pose(&arm.at(base, &q).ee_pose())
            .translation
            .vector;
        for k in 0..3 {
            for (d, sign) in [1.0_f64, -1.0].into_iter().enumerate() {
                if sign * p[k] > best[k][d].0 {
                    best[k][d] = (sign * p[k], q);
                }
            }
        }
    }
    std::array::from_fn(|k| {
        let hi = ascend(arm, base, &lims, best[k][0].1, k, 1.0);
        let lo = ascend(arm, base, &lims, best[k][1].1, k, -1.0);
        [lo, hi]
    })
}

/// Push `q` along the joints that move robot-frame axis `axis` in `sign`'s direction,
/// clamped into `limits`, the arm's base at `base`, and return the extreme reached.
/// Backtracks the step whenever it overshoots, so it converges rather than oscillating
/// at a bound.
fn ascend(
    arm: &mut Arm,
    base: &BaseFrame,
    limits: &[srs_model::Limit; ARM_DOF],
    start: JointVec,
    axis: usize,
    sign: f64,
) -> f64 {
    // A step this small moves the end-effector well under a millimetre, which is
    // finer than the slider it sizes; the floor ends the walk.
    const STEP_FLOOR_RAD: f64 = 1e-4;
    const MAX_ITERS: usize = 200;
    let root_from_base = base.base_from_root().inverse().rotation;
    let mut q = start;
    let mut step = 0.2_f64;
    let value = |arm: &mut Arm, q: &JointVec| {
        sign * base
            .root_pose(&arm.at(base, q).ee_pose())
            .translation
            .vector[axis]
    };
    let mut current = value(arm, &q);
    for _ in 0..MAX_ITERS {
        if step < STEP_FLOOR_RAD {
            break;
        }
        let jacobian = arm.at(base, &q).jacobian();
        let gradient: JointVec = std::array::from_fn(|j| {
            let column = jacobian.column(j);
            let linear = Vector3::new(column[0], column[1], column[2]);
            sign * (root_from_base * linear)[axis]
        });
        let norm = gradient.iter().map(|g| g * g).sum::<f64>().sqrt();
        if norm < f64::EPSILON {
            break;
        }
        let candidate: JointVec = std::array::from_fn(|j| {
            (q[j] + step * gradient[j] / norm).clamp(limits[j].lo, limits[j].hi)
        });
        let next = value(arm, &candidate);
        if next > current {
            (q, current) = (candidate, next);
        } else {
            step *= 0.5;
        }
    }
    sign * current
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::test_support::{LEFT, PLATFORM, caps, driven, models};

    /// A 100 Hz command tick.
    const DT_S: f64 = 0.01;
    /// The platform's lift at its upper limit (m).
    const LIFTED_M: f64 = 0.35;

    /// The `step`-th configuration of a golden-ratio lattice over the joint ranges
    /// `limits`: poses the bounds' grid never saw.
    fn lattice(limits: &[[f64; 2]; ARM_DOF], step: usize) -> JointVec {
        const GOLDEN: JointVec = [
            0.618_033_988_75,
            0.381_966_011_25,
            0.236_067_977_5,
            0.145_898_033_75,
            0.090_169_943_75,
            0.055_728_090_0,
            0.034_441_853_75,
        ];
        std::array::from_fn(|i| {
            let t = (GOLDEN[i] * (step + 1) as f64).fract();
            limits[i][0] + t * (limits[i][1] - limits[i][0])
        })
    }

    /// Asserts that no pose `placed` reaches within the joint limits of `model` falls
    /// outside its bounds.
    fn assert_reach_within_the_bounds(placed: &PlacedArms<'_>, model: &str) {
        let limits = driven(model).joint_limits();
        for arm in PerArm::<(), ARMS>::ids() {
            let bounds = placed.pos_bounds(arm);
            for step in 0..5000 {
                let p = placed.ee_pose_root(arm, &lattice(&limits[arm], step));
                for k in 0..3 {
                    assert!(
                        p[k] >= bounds[k][0] && p[k] <= bounds[k][1],
                        "{model} {arm:?} axis {k}: reachable {} outside {:?}",
                        p[k],
                        bounds[k]
                    );
                }
            }
        }
    }

    #[test]
    fn no_reachable_pose_falls_outside_the_bounds() {
        // The bound the panel must not get wrong is the tight one: a slider that
        // cannot dial a pose the arm can reach strands the operator. Sampling
        // cannot prove the extremes are attained (the ascent attains them by
        // construction, from a real in-limit configuration), but it does prove
        // nothing reachable sits outside them, on a fixed body and on the platform's
        // lift at its top, where the bounds rise with it.
        assert_reach_within_the_bounds(&models().lowest(), "openarm_v2");
        let platform = ArmModels::from_driven(&driven(PLATFORM));
        let lifted = platform.placed(Some(LIFTED_M)).expect("a lift position");
        assert_reach_within_the_bounds(&lifted, PLATFORM);
    }

    #[test]
    fn workspace_bounds_are_sane_and_contain_home() {
        let m = models();
        let placed = m.lowest();
        for arm in PerArm::<(), ARMS>::ids() {
            let b = placed.pos_bounds(arm);
            for [lo, hi] in b {
                assert!(lo < hi, "bound [{lo}, {hi}] must be non-empty");
            }
            // A known-reachable pose, the arm's home posture, sits inside.
            let home = placed.ee_pose_root(arm, &m.home(arm));
            for k in 0..3 {
                assert!(
                    b[k][0] <= home[k] && home[k] <= b[k][1],
                    "home axis {k} = {} outside bounds {:?}",
                    home[k],
                    b[k]
                );
            }
        }
    }

    #[test]
    fn solve_ik_re_solves_the_pose_of_a_configuration_near_its_seed() {
        // The Actions-mode preview and the gesture bake seed the solve from the
        // configuration they stand at, so the pose of that configuration solves
        // back to it, on a fixed body and on the platform's raised lift.
        let openarm = models();
        let platform = ArmModels::from_driven(&driven(PLATFORM));
        let lifted = platform.placed(Some(LIFTED_M)).expect("a lift position");
        let q = [0.3, 0.1, 0.2, 0.8, 0.3, 0.2, 0.15];
        for placed in [openarm.lowest(), lifted] {
            let p = placed.ee_pose_root(LEFT, &q);
            let rotation = UnitQuaternion::from_euler_angles(p[3], p[4], p[5]);
            let solved = placed
                .solve_ik(LEFT, [p[0], p[1], p[2]], rotation, &q)
                .expect("a pose the arm stands at has a solution");
            for i in 0..ARM_DOF {
                assert!(
                    (solved[i] - q[i]).abs() < 1e-3,
                    "joint {i}: solved {} for seed {}",
                    solved[i],
                    q[i]
                );
            }
            assert!(
                placed
                    .solve_ik(LEFT, [p[0] + 2.0, p[1], p[2]], rotation, &q)
                    .is_none(),
                "two metres out of reach has no solution"
            );
        }
    }

    /// The pose of `link` in the robot frame through the description's transforms, as
    /// the robot's publishers send them on transforms: each joint on the path from the
    /// root link at its position in `positions`.
    fn through_the_tree(
        description: &RobotDescription,
        link: &str,
        positions: &HashMap<&str, f64>,
    ) -> Isometry3<f64> {
        let parents: HashMap<&str, (&str, Isometry3<f64>)> = description
            .fixed_transforms()
            .into_iter()
            .chain(description.transforms_at(positions))
            .map(|transform| (transform.child, (transform.parent, transform.pose)))
            .collect();
        let mut pose = Isometry3::identity();
        let mut at = link;
        while let Some((parent, from_parent)) = parents.get(at) {
            pose = from_parent * pose;
            at = parent;
        }
        assert_eq!(
            at,
            description.root_link(),
            "{link} hangs from the root link"
        );
        pose
    }

    // On the platform, each arm's pose with the lift at its top is its grasp link's
    // pose through the robot's tree, the lift's joint among the joints of its path.
    #[test]
    fn on_the_platform_an_arms_pose_with_the_lift_raised_is_its_grasp_links_pose_through_the_lift()
    {
        let driven = driven(PLATFORM);
        let description = driven.description();
        let lift = description.lift().unwrap().expect("the platform's lift");
        let m = ArmModels::from_driven(&driven);
        let placed = m.placed(Some(LIFTED_M)).expect("a lift position");
        for arm in PerArm::<(), ARMS>::ids() {
            let described = &description.arms()[arm.place()];
            let lattice_point = lattice(&driven.joint_limits()[arm], 7);
            for q in [m.ready(arm), m.home(arm), lattice_point] {
                let positions: HashMap<&str, f64> = described
                    .joints
                    .iter()
                    .map(String::as_str)
                    .zip(q)
                    .chain([(lift.joint.as_str(), LIFTED_M)])
                    .collect();
                let expected = through_the_tree(description, &described.grasp_link, &positions);
                let pose = placed.ee_pose_root(arm, &q);
                let at = Vector3::new(pose[0], pose[1], pose[2]);
                assert!(
                    (at - expected.translation.vector).norm() < 1e-9,
                    "{arm:?} at {q:?}: {at:?}, through the tree {:?}",
                    expected.translation.vector
                );
                let turned = placed
                    .ee_rotation_root(arm, &q)
                    .angle_to(&expected.rotation);
                assert!(turned < 1e-9, "{arm:?} at {q:?}: turned {turned} rad");
            }
        }
    }

    // A base that the lift carries takes no place before the lift's first position, and
    // stands raised by the lift's travel above its lowest; a base that fixed joints carry
    // stands where they hold it at once, whatever the lift.
    #[test]
    fn the_lift_places_the_bases_it_carries_and_moves_no_other() {
        let platform = ArmModels::from_driven(&driven(PLATFORM));
        assert!(platform.placed(None).is_none(), "no lift position yet");
        let lifted = platform.placed(Some(LIFTED_M)).expect("a lift position");
        let lowest = platform.lowest();
        for arm in PerArm::<(), ARMS>::ids() {
            let [x, y, [z_lo, z_hi]] = lowest.pos_bounds(arm);
            assert_eq!(
                lifted.pos_bounds(arm),
                [x, y, [z_lo + LIFTED_M, z_hi + LIFTED_M]]
            );
            let q = platform.ready(arm);
            let mut expected = lowest.ee_pose_root(arm, &q);
            expected[2] += LIFTED_M;
            let raised = lifted.ee_pose_root(arm, &q);
            assert!(
                raised
                    .iter()
                    .zip(expected)
                    .all(|(a, b)| (a - b).abs() < 1e-12),
                "{arm:?}: {raised:?}, the lowest pose raised {expected:?}"
            );
        }
        let openarm = models();
        let fixed = openarm.placed(None).expect("fixed joints need no lift");
        let q = openarm.ready(LEFT);
        assert_eq!(
            fixed.ee_pose_root(LEFT, &q),
            openarm.lowest().ee_pose_root(LEFT, &q)
        );
        assert_eq!(
            openarm
                .placed(Some(LIFTED_M))
                .expect("fixed joints need no lift")
                .pos_bounds(LEFT),
            fixed.pos_bounds(LEFT)
        );
    }

    #[test]
    fn joint_jog_tick_holds_a_far_approach_at_the_speed_limit() {
        let caps = caps();
        let mut current = [0.0; ARM_DOF];
        let mut vel = [0.0; ARM_DOF];
        // A target far enough that braking alone would allow sqrt(2 * 10 * 3) = 7.7 rad/s.
        let target = [3.0; ARM_DOF];
        let mut peak = 0.0f64;
        for _ in 0..200 {
            match joint_jog_tick(&current, &target, &vel, caps, DT_S) {
                JointJogStep::Stepped { joints, vel: v } => {
                    current = joints;
                    vel = v;
                }
                JointJogStep::Converged(_) => panic!("3 rad is not closed in 2 s at 1 rad/s"),
            }
            peak = peak.max(vel.iter().cloned().fold(0.0, f64::max));
        }
        assert!(
            peak <= caps.joint_velocity_rad_s + 1e-12,
            "speed held at the limit: {peak}"
        );
        assert!(
            peak > 0.99 * caps.joint_velocity_rad_s,
            "the limit is reached, not hovered under: {peak}"
        );
        // Two seconds at the limit after a 0.1 s ramp: 2 rad minus the ramp's shortfall.
        assert!(
            (1.9..2.0).contains(&current[0]),
            "travel at the limit: {}",
            current[0]
        );
    }

    #[test]
    fn joint_jog_tick_accelerates_from_rest_within_the_cap() {
        let caps = caps();
        let current = [0.0; ARM_DOF];
        // A far target so every joint keeps accelerating.
        let target = [3.0; ARM_DOF];
        // From rest, one tick may add at most a_max*dt to the velocity, so the position
        // step is bounded by that: a small ramp, not a snap.
        let JointJogStep::Stepped { joints, vel } =
            joint_jog_tick(&current, &target, &current, caps, DT_S)
        else {
            panic!("a far target does not converge in one tick");
        };
        for i in 0..ARM_DOF {
            assert!(
                vel[i] <= caps.joint_accel_rad_s2 * DT_S + 1e-12,
                "accel-capped"
            );
            assert!(
                joints[i] > 0.0 && joints[i] < 0.05,
                "a small first step, not a snap"
            );
        }
    }

    #[test]
    fn joint_jog_tick_settles_on_the_target_without_overshoot() {
        let caps = caps();
        let target = [0.4, -0.3, 0.2, 0.9, -0.5, 0.6, -0.2];
        let mut q = [0.0; ARM_DOF];
        let mut v = [0.0; ARM_DOF];
        let mut max_overshoot: f64 = 0.0;
        let mut converged = false;
        for _ in 0..5000 {
            match joint_jog_tick(&q, &target, &v, caps, DT_S) {
                JointJogStep::Stepped { joints, vel } => {
                    for i in 0..ARM_DOF {
                        // Never crosses past the target (monotone approach, no overshoot).
                        let past = (joints[i] - target[i]) * target[i].signum();
                        max_overshoot = max_overshoot.max(past);
                    }
                    q = joints;
                    v = vel;
                }
                JointJogStep::Converged(joints) => {
                    assert_eq!(joints, target, "lands exactly on the target");
                    converged = true;
                    break;
                }
            }
        }
        assert!(
            converged,
            "the jog converges within a bounded number of ticks"
        );
        assert!(
            max_overshoot < 1e-6,
            "the ramp does not overshoot the target"
        );
    }

    #[test]
    fn joint_jog_tick_reversal_stays_within_the_acceleration_cap() {
        let caps = caps();
        let dv_max = caps.joint_accel_rad_s2 * DT_S;
        let up = [3.0; ARM_DOF];
        let mut q = [0.0; ARM_DOF];
        let mut v = [0.0; ARM_DOF];
        // Build up to cruise speed toward a far target.
        for _ in 0..20 {
            let JointJogStep::Stepped { joints, vel } = joint_jog_tick(&q, &up, &v, caps, DT_S)
            else {
                unreachable!("a far target does not converge yet")
            };
            q = joints;
            v = vel;
        }
        assert!(
            v[0] > 0.99 * caps.joint_velocity_rad_s,
            "the joint is at cruise speed before the reversal"
        );
        // Reverse mid-drag: re-target just behind the current position while still moving
        // forward. The joint must decelerate under the cap and turn around.
        let down: JointVec = std::array::from_fn(|i| q[i] - 0.01);
        let mut worst_accel: f64 = 0.0;
        let mut max_overshoot: f64 = 0.0;
        let mut converged = false;
        for _ in 0..5000 {
            match joint_jog_tick(&q, &down, &v, caps, DT_S) {
                JointJogStep::Stepped { joints, vel } => {
                    for i in 0..ARM_DOF {
                        worst_accel = worst_accel.max((vel[i] - v[i]).abs());
                        // Overshoot = dropping below the reversed target.
                        max_overshoot = max_overshoot.max(down[i] - joints[i]);
                    }
                    q = joints;
                    v = vel;
                }
                JointJogStep::Converged(joints) => {
                    assert_eq!(joints, down, "settles on the reversed target");
                    converged = true;
                    break;
                }
            }
        }
        assert!(converged, "the reversed jog converges");
        assert!(
            worst_accel <= dv_max + 1e-12,
            "velocity change per tick stays within the accel cap through the reversal ({worst_accel} > {dv_max})"
        );
        assert!(
            max_overshoot < 1e-6,
            "the reversal does not overshoot the target"
        );
    }

    #[test]
    fn velocity_limits_are_each_arm_joints_own_in_the_arms_order() {
        let m = models();
        let driven = driven("openarm_v2");
        let description = driven.description();
        for arm in PerArm::<(), ARMS>::ids() {
            let joints = &description.arms()[arm.place()].joints;
            for (v, name) in m.velocity_limits(arm).iter().zip(joints) {
                let urdf = description
                    .robot()
                    .joints
                    .iter()
                    .find(|joint| &joint.name == name)
                    .expect("an arm's joint is the URDF's");
                assert_eq!(*v, urdf.limit.velocity, "{name}");
            }
        }
    }
}
