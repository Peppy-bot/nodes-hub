//! Self-collision governor: a closing-velocity barrier over the self-collision
//! model. Each tick it limits only the component of the commanded joint
//! step that closes the nearest gap between the two arms, leaving tangential and
//! separating motion at full speed. The permitted approach speed ramps from a full
//! approach at `d_safe` down to zero at `d_stop` (a Faverjon-Tournassoud velocity
//! damper / exponential control-barrier form), so the surface clearance never
//! crosses `d_stop` in continuous time. URDF-based, so it governs sim and hardware
//! identically. Throttle/stop/clear transitions are logged.
//!
//! The barrier needs the gradient of the min surface distance with respect to the
//! 14 joints; the collision model computes it analytically from the nearest pair's
//! witness points (one distance query, no finite differencing). The residual
//! approximation is the per-tick linearization of the step, bounded by the small
//! control-rate step and absorbed by the exact line-search backstop: each tick the
//! realized clearance is held at or above the step floor, so an approach never
//! crosses `d_stop`. Inside an actual overlap the floor instead decays at a
//! bounded rate, so a recovery whose path sweeps deeper before it separates is
//! throttled rather than refused outright.
//!
//! The barrier above shapes only the commanded stream and is blind to how well the
//! arms track it. A second, independent measured-state monitor (defense in depth)
//! holds closing motion, judged per arm, whenever the real clearance, from the
//! measured joint state, has closed past `MONITOR_TRIP_FRACTION * d_stop`, until
//! it recovers past `d_stop` (hysteresis, so jitter at the wall cannot chatter
//! the hold); an arm whose own motion opens the real gap always stays free. It
//! shares the governor enable, so the operator toggle gates the commanded
//! barrier and this tripwire together.
//!
//! The governor also runs the two speed caps (the per-DOF rate bound and the
//! operator's stream end-effector speed cap) as limiters ahead of the collision
//! stages. They are motion shaping, not collision avoidance: they run in both
//! modes and never touch the collision readout, so the toggle gates collision
//! avoidance and nothing else.
//!
//! An arm on a joint path is governed along it: every stage scales the step
//! of the path's arms as a whole, so the governed setpoints stay on the line
//! from where the arms stand to the next point of their path, and the
//! planners play the path on by the share the governor allowed. A path moves
//! one arm or both ([`PathArms`]). Before such a move starts, a
//! [`PathChecker`] walks its whole path against the floor the step floor
//! holds, the other limbs where they stand ([`GuardAt`]), on a copy of the
//! governor's collision model.

use control_core::positive_finite::PositiveFinite;
use robot_description::{ArmId, PerArm, RobotDescription};
use self_collision_model::{DistanceGradient, SelfCollisionModel};
use srs_model::{ARM_DOF, JointVec};
use tracing::{info, warn};

use crate::robot::{ARMS, DUAL_DOF};
use crate::streams::GovernorConfig;
use crate::types::{DualJointVec, arm_joints, dual_joints};

mod barrier;
mod limiters;
mod model;
mod path_check;
mod sense;

pub use limiters::HandBasis;
use limiters::{DofSpeed, EeSpeed, Limiter, Limits, MeasuredTripwire};
use model::ConfiguredModel;
pub use path_check::{GuardAt, PathBlocked, PathChecker};
use sense::Sensed;

/// Why the governor refused to build.
///
/// A refusal of the band or of the opening rate is the launch's refusal of
/// that parameter. The joint speed cap is the largest of the per-joint caps
/// the node parsed by name, so its refusal fires only if the node's parse and
/// this check disagree; the governor checks it because it holds the cap. The
/// end-effector speed cap arrives parsed, as a [`PositiveFinite`].
#[derive(Debug, thiserror::Error)]
pub enum GovernorError {
    #[error(
        "collision band invalid: require 0 < d_stop_m ({d_stop_m}) < d_safe_m ({d_safe_m}), both finite"
    )]
    Band { d_stop_m: f64, d_safe_m: f64 },

    #[error("{name} must be finite and > 0, got {got}")]
    NotPositiveFinite { name: &'static str, got: f64 },

    #[error(
        "max_gripper_rate_frac_s must be finite and at least {MIN_GRIPPER_RATE_FRAC_S}, got {0}"
    )]
    GripperRate(f64),

    #[error("build the collision model")]
    CollisionModel(#[from] self_collision_model::CollisionError),
}

/// Every governed degree of freedom: every arm's joints, then every arm's
/// gripper, each in place order. One vector so the barrier, the floor scan, the
/// separating hold, and the measured-state monitor treat a gripper exactly like
/// a joint.
const GOV_DOF: usize = DUAL_DOF + ARMS;

/// The governed DOF of `arm`'s gripper.
fn gripper_dof(arm: ArmId) -> usize {
    DUAL_DOF + arm.place()
}

/// One governed configuration: both arms' joints and both grippers. The single
/// state [`Governor::govern_along`] throttles, scans, and monitors, so every
/// guarantee the arms get covers the fingers identically.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GovState {
    pub arms: PerArm<JointVec, ARMS>,
    /// Gripper opening fraction per arm: 0 closed, 1 fully open.
    pub grippers: PerArm<f64, ARMS>,
}

impl GovState {
    pub fn new(arms: PerArm<JointVec, ARMS>, grippers: PerArm<f64, ARMS>) -> Self {
        Self { arms, grippers }
    }
}

/// The arms a joint path moves. Each point of the path carries both arms'
/// joints, the left arm's then the right's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PathArms {
    One(ArmId),
    Both,
}

impl PathArms {
    /// The governed DOF of the joints the path moves.
    fn joints(self) -> impl Iterator<Item = usize> + Clone {
        (0..DUAL_DOF).filter(move |&i| self.moves(dof_arm(i)))
    }

    /// Whether the path moves the arm `arm`.
    fn moves(self, arm: ArmId) -> bool {
        match self {
            Self::One(moved) => moved == arm,
            Self::Both => true,
        }
    }

    /// `held` with the path's arms where `point`, a point of the path, puts
    /// them.
    fn placed(self, held: &GovState, point: &[f64]) -> GovState {
        let point: &DualJointVec = point.try_into().expect("a point of both arms' joints");
        GovState {
            arms: PerArm::from_fn(|arm| {
                if self.moves(arm) {
                    arm_joints(point, arm)
                } else {
                    held.arms[arm]
                }
            }),
            grippers: held.grippers,
        }
    }
}

/// A proposed motion of the whole governed configuration over one tick: where
/// the DOF are now (the last governed setpoint) and where the commanded stream
/// would put them. Flat over [`GOV_DOF`] because every stage of the pipeline
/// treats a gripper exactly like a joint.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Step {
    prev: [f64; GOV_DOF],
    target: [f64; GOV_DOF],
}

impl Step {
    /// Parse a proposed motion. A non-finite endpoint is an upstream fault to
    /// hold on, never a step to shape, so it has no representation in this
    /// type and every later stage may assume finite arithmetic.
    fn new(prev: &GovState, target: &GovState) -> Option<Self> {
        let step = Self {
            prev: concat(prev),
            target: concat(target),
        };
        let finite = |q: &[f64; GOV_DOF]| q.iter().all(|x| x.is_finite());
        (finite(&step.prev) && finite(&step.target)).then_some(step)
    }
}

/// Approach speed (m/s) the barrier permits at the outer edge of the band
/// (`d_safe`); it ramps linearly to zero at `d_stop`, so the clearance decays no
/// faster than this as the arms close. A module constant (not a node parameter) so
/// the node builds without regenerating peppygen; promote it to a parameter when
/// tuning on hardware.
const APPROACH_VELOCITY_AT_SAFE_M_S: f64 = 0.15;

/// Smallest opening rate worth accepting (fraction per second): below this a
/// full stroke takes over a minute, which is a misconfiguration rather than a
/// slow gripper.
const MIN_GRIPPER_RATE_FRAC_S: f64 = 0.01;

/// Probe resolution of the floor scan on an opening DOF (fraction), the opening
/// analog of `MAX_PROBE_ARC_RAD`: one probe per this much opening travel, ~0.7 mm
/// of gripper motion, comparable surface resolution to the joint arc.
const MAX_PROBE_GRIPPER_FRAC: f64 = 0.01;

/// Clearance an already-overlapping configuration may give up per second while
/// recovering. Escaping an interpenetration routinely sweeps deeper before it
/// separates, so a floor that forbids any loss refuses that escape every tick.
/// Another joint may still get the operator out, but the obvious command is
/// silently held with the readout reading `stopped`, and the natural next move
/// is to switch the guard off while the arms are in contact. This bounds how
/// fast an overlap may worsen, enough to cross the pockets seen in sim and slow
/// enough to stay controlled. It applies ONLY at negative clearance; the guarded
/// band above zero keeps the strict floor, so an approach still parks at `d_stop`.
const RECOVERY_LOSS_M_PER_S: f64 = 0.2;

/// A squared gradient norm at or below this (m/rad)² means the clearance is locally
/// insensitive to motion (no closing direction exists), so the step passes
/// unconstrained instead of dividing by a near-zero norm.
const MIN_GRADIENT_NORM_SQ: f64 = 1e-18;

/// Floor-scan resolution: the backstop walks a per-tick segment and probes at least
/// once every `MAX_PROBE_ARC_RAD` of joint motion, so the spatial resolution is
/// bounded regardless of how large the step is. Bimanual surface distance is not
/// monotone along a joint-space segment, so a fixed grid would step over a thin
/// pocket on a large jump; scaling the probe count to the segment length keeps the
/// resolution fixed. Tied to the smallest hull feature the scan must resolve (a few
/// mm of surface motion).
const MAX_PROBE_ARC_RAD: f64 = 0.01;
/// Probe-count floor for near-zero steps, where the `MAX_PROBE_ARC_RAD` count
/// rounds down to almost nothing. The spacing guarantee itself comes from the
/// per-arc count (a full-speed step still gets `excursion / MAX_PROBE_ARC_RAD`
/// probes); this floor only keeps a handful of probes on the smallest steps, so
/// it is sized for per-tick cost at high control rates rather than density.
/// There is no fixed ceiling; the count scales with the step, and the
/// `DofSpeed` limiter clamps every step to its velocity-limited bound, which
/// is what caps the count.
const SEGMENT_SAMPLES_MIN: usize = 4;

/// Disposition of the last governed cycle: the commanded motion passed
/// unrestricted, was scaled down to hold the band, or was denied entirely
/// (stop floor, measured-state monitor hold, or a fault hold). Ordered by
/// severity; transitions are logged once, not at the control rate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Guard {
    Clear,
    Throttling,
    Stopped,
}

/// Outcome of walking a per-tick segment against the floor.
enum Clip {
    /// Every sampled point along the segment stayed at or above the floor.
    Clear,
    /// The segment crossed below the floor; carries the furthest point reached
    /// before the first crossing.
    Clipped([f64; GOV_DOF]),
}

/// The nearest checked pair at a configuration: signed surface distance (m;
/// positive is clearance, negative is penetration) and the two link names. The
/// operator proximity readout.
#[derive(Debug)]
pub struct NearestPair {
    pub distance: f64,
    pub link_a: String,
    pub link_b: String,
}

/// The governor's launch settings, each checked: the band, the largest single-joint
/// speed, the stream EE cap, the opening rate, and whether the governor starts enabled.
#[derive(Clone, Copy, Debug)]
pub struct Settings {
    d_stop: f64,
    d_safe: f64,
    max_joint_velocity_rad_s: f64,
    max_stream_ee_velocity_m_s: PositiveFinite,
    max_gripper_rate_frac_s: f64,
    enabled: bool,
}

impl Settings {
    /// The settings, or the first one the governor cannot run on: a band other than
    /// finite `0 < d_stop < d_safe`, a joint speed that is not positive and finite, or
    /// an opening rate under the governor's floor.
    pub fn parse(
        d_stop: f64,
        d_safe: f64,
        max_joint_velocity_rad_s: f64,
        max_stream_ee_velocity_m_s: PositiveFinite,
        max_gripper_rate_frac_s: f64,
        enabled: bool,
    ) -> Result<Self, GovernorError> {
        if !valid_band(d_stop, d_safe) {
            return Err(GovernorError::Band {
                d_stop_m: d_stop,
                d_safe_m: d_safe,
            });
        }
        if PositiveFinite::parse(max_joint_velocity_rad_s).is_err() {
            return Err(GovernorError::NotPositiveFinite {
                name: "max_joint_velocity_rad_s",
                got: max_joint_velocity_rad_s,
            });
        }
        if !valid_gripper_rate(max_gripper_rate_frac_s) {
            return Err(GovernorError::GripperRate(max_gripper_rate_frac_s));
        }
        Ok(Self {
            d_stop,
            d_safe,
            max_joint_velocity_rad_s,
            max_stream_ee_velocity_m_s,
            max_gripper_rate_frac_s,
            enabled,
        })
    }

    /// The controls the governor runs on until the first governor_control message.
    pub fn launch_config(&self) -> GovernorConfig {
        GovernorConfig {
            enabled: self.enabled,
            d_stop: self.d_stop,
            d_safe: self.d_safe,
            max_stream_ee_velocity_m_s: self.max_stream_ee_velocity_m_s.get(),
            max_gripper_rate_frac_s: self.max_gripper_rate_frac_s,
        }
    }
}

pub struct Governor {
    model: ConfiguredModel,
    /// Closing is fully stopped at or under this signed surface distance (m).
    d_stop: f64,
    /// Outside this signed surface distance (m) the barrier is inactive.
    d_safe: f64,
    /// Largest single-joint speed (rad/s). The `DofSpeed` limiter clamps every
    /// step to it, which is what bounds the floor scan's probe count.
    max_joint_velocity_rad_s: f64,
    /// The operator's cap on a streamed hand's linear speed (m/s), applied by
    /// the EE-speed limiter to each arm that carries a stream basis.
    max_stream_ee_velocity_m_s: PositiveFinite,
    /// Largest rate (opening fraction per second) the coordinator's chase may
    /// drive an opening: the opening analog of the joint speed cap, bounding
    /// each tick's opening step. The `DofSpeed` clamp and the floor scan's
    /// probe sizing key off it, so raising it buys stroke speed at the cost of
    /// probes per tick. The gripper node and its motor own the real opening
    /// speed; this only bounds what the governor has to scan.
    max_gripper_rate_frac_s: f64,
    enabled: bool,
    guard: Guard,
    /// Whether the measured-state monitor is currently holding. Latched with
    /// hysteresis: set when the real clearance closes past `MONITOR_TRIP_FRACTION *
    /// d_stop`, cleared once it recovers past `d_stop`.
    monitor_tripped: bool,
}

impl Governor {
    /// Build the self-collision model of the robot `description` describes, its
    /// collision meshes in `meshes_dir`, governed by `settings`. Fails loudly on a bad
    /// mesh dir, so a misconfigured backbone aborts at bringup instead of running
    /// ungoverned.
    pub fn build(
        description: &RobotDescription,
        meshes_dir: &str,
        settings: Settings,
    ) -> Result<Self, GovernorError> {
        let model = ConfiguredModel::new(SelfCollisionModel::from_description(
            description,
            meshes_dir,
        )?);
        let Settings {
            d_stop,
            d_safe,
            max_joint_velocity_rad_s,
            max_stream_ee_velocity_m_s,
            max_gripper_rate_frac_s,
            enabled,
        } = settings;
        Ok(Self {
            model,
            d_stop,
            d_safe,
            max_joint_velocity_rad_s,
            max_stream_ee_velocity_m_s,
            max_gripper_rate_frac_s,
            enabled,
            guard: Guard::Clear,
            monitor_tripped: false,
        })
    }

    /// Flip the governor on/off at runtime (the operator toggle). Disabling resets
    /// the transition state so the next throttle re-logs from clear.
    pub fn set_enabled(&mut self, enabled: bool) {
        if enabled == self.enabled {
            return;
        }
        info!(
            "collision avoidance {}",
            if enabled {
                "ENABLED"
            } else {
                "DISABLED (speed caps only)"
            }
        );
        self.enabled = enabled;
        if !enabled {
            // Only the log/readout state resets. The tripwire latch is a fact
            // about where the bodies are, not about the toggle: dropping it here
            // would re-arm at the weaker untripped threshold and free closing
            // commands while the measured clearance is still inside the band.
            self.guard = Guard::Clear;
        }
    }

    /// The nearest checked pair's signed surface distance and link names at this
    /// configuration (fingers placed at its grippers), for the operator readout.
    /// Excluded pairs are never returned (the model drops them), and this is
    /// independent of the enabled state so the readout is live even in
    /// passthrough. `None` if the distance query fails.
    pub fn proximity(&mut self, state: &GovState) -> Option<NearestPair> {
        self.model.proximity(&concat(state))
    }

    /// Disposition of the last governed cycle, for the status readout. Clear
    /// while disabled (the collision machinery stands down; the speed caps
    /// still shape motion but are not collision events), except the non-finite
    /// candidate hold, which reports Stopped in either mode.
    pub fn guard(&self) -> Guard {
        self.guard
    }

    /// Retune the band at runtime (the operator's stop/safe controls). Rejects an
    /// invalid band (`0 < d_stop < d_safe` required), keeping the current one, and
    /// is a no-op when unchanged so it can be called every tick.
    pub fn set_band(&mut self, d_stop: f64, d_safe: f64) {
        if d_stop == self.d_stop && d_safe == self.d_safe {
            return;
        }
        if !valid_band(d_stop, d_safe) {
            warn!("collision: ignoring invalid band (d_stop={d_stop}, d_safe={d_safe})");
            return;
        }
        info!("collision band set to d_stop={d_stop} d_safe={d_safe}");
        self.d_stop = d_stop;
        self.d_safe = d_safe;
    }

    /// Retune the end-effector speed cap at runtime (the operator's speed
    /// control). Rejects a non-positive or non-finite value, keeping the
    /// current cap, and is a no-op when unchanged so it can be called every tick.
    pub fn set_stream_ee_cap(&mut self, max_stream_ee_velocity_m_s: f64) {
        if max_stream_ee_velocity_m_s == self.max_stream_ee_velocity_m_s.get() {
            return;
        }
        let Ok(cap) = PositiveFinite::parse(max_stream_ee_velocity_m_s) else {
            warn!("collision: ignoring invalid EE speed cap ({max_stream_ee_velocity_m_s})");
            return;
        };
        info!("EE speed cap set to {max_stream_ee_velocity_m_s} m/s");
        self.max_stream_ee_velocity_m_s = cap;
    }

    /// Govern one bimanual step from `prev` to `cand` over `dt`, returning the
    /// governed configuration. Arms and grippers ride the same vector,
    /// so every guarantee the joints get covers the fingers identically.
    ///
    /// Six stages, in this order, each contractive with respect to the last:
    ///
    /// 1. **Parse.** A non-finite endpoint is an upstream fault, not a step. It
    ///    has no representation in [`Step`], so every stage below may assume
    ///    finite arithmetic.
    /// 2. **Limit (speed).** The per-DOF rate bound and the operator's
    ///    end-effector speed cap, as independent allowances combined by keeping
    ///    the most restrictive. These are motion-shaping controls, not
    ///    collision guards: they run in both modes, so the operator toggle
    ///    gates collision avoidance and nothing else.
    /// 3. **Sense.** One immutable snapshot of everything the limiters and
    ///    the projection decide on, so neither can perturb the other's view.
    ///    Only the clip stage queries the model after this, and every query
    ///    goes through [`model::ConfiguredModel`], which takes the whole
    ///    configuration per call: a read at a stale finger placement is
    ///    unrepresentable.
    /// 4. **Limit (tripwire).** The measured-state tripwire's allowance joins
    ///    the combination. Order-free with stage 2 by construction, and the
    ///    binding limiter falls out of the combination rather than being
    ///    threaded out of it.
    /// 5. **Project.** The closing-velocity barrier removes just enough of the
    ///    gap-closing component that the clearance loses no more than
    ///    `allowed_closing(d) * dt`, leaving tangential and separating motion
    ///    untouched. Directional, so no per-DOF fraction can express it and it
    ///    is not a limiter; it runs *after* them so its guarantee holds on the
    ///    step that is actually published.
    /// 6. **Clip.** The exact floor scan. Surface distance is not monotone
    ///    along a joint-space segment, so this is the only stage that can prove
    ///    the realized path stays clear, and it is what makes the limiters'
    ///    order-independence safe rather than merely convenient.
    ///
    /// `measured` is the real joint state and opening fractions, which only the
    /// measured-state tripwire reads. `hands` carries each arm's [`HandBasis`]
    /// while that arm follows the operator's stream; a planned move rides with
    /// `None` there, because the joint limits timed it and the cap covers streams.
    /// The arms of each path in `paths` are
    /// governed along their step: the limits take one fraction across the
    /// path's joints ([`Limits::along_paths`]), the barrier removes closing
    /// motion along the step alone ([`along_paths`]), and the floor scan
    /// retracts along the step, its separating hold never parting the arms of
    /// a path of both, so the governed setpoints stay on the step. A disabled
    /// governor skips stages 3 through 6; the stage 1 fault hold and the stage
    /// 2 speed caps still apply, so a non-finite candidate is never streamed
    /// and the speed controls do not vanish with the collision toggle.
    pub fn govern_along(
        &mut self,
        prev: &GovState,
        cand: &GovState,
        measured: &GovState,
        hands: &PerArm<Option<HandBasis>, ARMS>,
        paths: &[PathArms],
        dt: f64,
    ) -> GovState {
        // The tick period is an input like any other: a non-finite or
        // non-positive dt would make every speed budget infinite and the
        // overlap floor unbounded, so it holds exactly as a non-finite
        // candidate does. Production cannot produce one (the control rate is
        // bringup-asserted), which is no reason for the boundary to trust it.
        if PositiveFinite::parse(dt).is_err() {
            self.report(Guard::Stopped, None, None);
            return *prev;
        }
        let Some(step) = Step::new(prev, cand) else {
            self.report(Guard::Stopped, None, None);
            return *prev;
        };
        let speed_limits = self.limit_speed(&step, hands, dt);
        if !self.enabled {
            self.report(Guard::Clear, None, None);
            return split(&speed_limits.along_paths(paths).apply(&step));
        }
        let Some(sensed) = self.sense(prev, cand, measured) else {
            self.report(Guard::Stopped, None, None);
            return *prev;
        };

        // The tripwire's allowance is folded into the same combination as the
        // speed caps, but judged separately: it is the only limiter that is a
        // collision guard, so it alone feeds the operator readout below.
        let tripwire = MeasuredTripwire {
            d_prev: sensed.d_prev,
            tripwire: sensed.tripwire.as_ref(),
        };
        let trip_allowance = tripwire.allow(&step);
        let trip_limits = Limits::unrestricted().add(tripwire.name(), trip_allowance);
        let limited = speed_limits
            .add(tripwire.name(), trip_allowance)
            .along_paths(paths)
            .apply(&step);

        // The barrier stands down at a touch: with the witness points
        // coincident there is no separating direction to steer on. The floor
        // scan below still lets the operator drive out and still refuses to let
        // the contact deepen, so standing down never traps them in it.
        let (projected, throttled) = match sensed.grad {
            Some(grad) => self.project_closing(
                &step.prev,
                &limited,
                &along_paths(&grad, &step, paths),
                sensed.d_prev,
                dt,
            ),
            None => (limited, false),
        };

        let (governed, clipped) =
            match self.clip_to_floor_along(&step.prev, &projected, paths, sensed.d_prev, dt) {
                Clip::Clear => (projected, false),
                Clip::Clipped(q) => (q, true),
            };

        let guard = self.disposition(&sensed, &trip_limits, throttled || clipped);
        self.report(guard, Some(&sensed.pair), trip_limits.tightest());
        split(&governed)
    }

    /// The always-on limiters: the per-DOF rate bound and the end-effector
    /// speed cap. Nothing here reads the model or another limiter's output, so
    /// the order of this list changes only which name is recorded on a tie,
    /// never the governed step.
    fn limit_speed(&self, step: &Step, hands: &PerArm<Option<HandBasis>, ARMS>, dt: f64) -> Limits {
        let dof_speed = DofSpeed {
            max_step: std::array::from_fn(|i| self.dof_speed_limit(i) * dt),
        };
        let ee_speed = EeSpeed {
            cap_m_s: self.max_stream_ee_velocity_m_s.get(),
            hands,
            dt,
        };
        let limiters: [&dyn Limiter; 2] = [&dof_speed, &ee_speed];
        limiters.iter().fold(Limits::unrestricted(), |limits, l| {
            limits.add(l.name(), l.allow(step))
        })
    }

    /// This tick's collision disposition, judged from the collision mechanisms
    /// alone (the tripwire's limits plus the barrier and floor scan): the speed
    /// caps shape ordinary motion and must not read as a collision event. An
    /// arm denied outright, or a step already at the wall, reads as a stop;
    /// anything else the collision machinery restricted reads as throttling.
    fn disposition(&self, sensed: &Sensed, trip_limits: &Limits, shaped: bool) -> Guard {
        if !(shaped || trip_limits.restricted()) {
            return Guard::Clear;
        }
        if trip_limits.frozen() || sensed.d_prev <= self.d_stop {
            Guard::Stopped
        } else {
            Guard::Throttling
        }
    }

    /// Largest rate (fraction/s) the coordinator's chase may drive an opening
    /// candidate; the floor scan's probe sizing and the `DofSpeed` clamp are
    /// keyed to the same value.
    pub fn max_gripper_rate_frac_s(&self) -> f64 {
        self.max_gripper_rate_frac_s
    }

    /// Retune the opening rate at runtime, mirroring [`set_ee_cap`]. Rejects a
    /// value the governor cannot scan against, keeping the current rate, and is
    /// a no-op when unchanged so it can be called every tick.
    pub fn set_gripper_rate(&mut self, max_gripper_rate_frac_s: f64) {
        if max_gripper_rate_frac_s == self.max_gripper_rate_frac_s {
            return;
        }
        if !valid_gripper_rate(max_gripper_rate_frac_s) {
            warn!("collision: ignoring invalid gripper opening rate ({max_gripper_rate_frac_s})");
            return;
        }
        info!("gripper opening rate set to {max_gripper_rate_frac_s} /s");
        self.max_gripper_rate_frac_s = max_gripper_rate_frac_s;
    }

    /// Largest per-tick step governed DOF `i` may take, from the chase's arm
    /// velocity limit or the opening rate limit. The floor scan's probe count
    /// and the `DofSpeed` clamp both key off this.
    fn dof_speed_limit(&self, i: usize) -> f64 {
        if i < DUAL_DOF {
            self.max_joint_velocity_rad_s
        } else {
            self.max_gripper_rate_frac_s()
        }
    }

    /// Signed clearance at a governed configuration. `None` on a query error
    /// so callers fail safe.
    fn distance_at(&mut self, q: &[f64; GOV_DOF]) -> Option<f64> {
        self.model.distance(q)
    }

    /// Record and log this tick's disposition, once per transition rather than
    /// at the control rate.
    ///
    /// The only place `guard` is assigned while running, so a fault taken on one
    /// path can never strand the readout on another. Every return recomputes it,
    /// including the passthrough one.
    fn report(&mut self, next: Guard, pair: Option<&NearestPair>, by: Option<&'static str>) {
        if next == self.guard {
            return;
        }
        let by = by.unwrap_or("barrier");
        match (next, pair) {
            (Guard::Stopped, Some(p)) => warn!(
                "collision: STOP - motion halted by {by} at d={:+.4} m between {} and {}",
                p.distance, p.link_a, p.link_b
            ),
            (Guard::Stopped, None) => warn!("collision: STOP - motion halted on a fault hold"),
            (Guard::Throttling, Some(p)) => warn!(
                "collision: throttling approach ({by}), d={:+.4} m, pair {}/{}",
                p.distance, p.link_a, p.link_b
            ),
            (Guard::Throttling, None) => warn!("collision: throttling approach ({by})"),
            (Guard::Clear, _) => info!("collision: clear, resuming full speed"),
        }
        self.guard = next;
    }
}

/// A valid band requires finite `0 < d_stop < d_safe` (the ramp denominator
/// `d_safe - d_stop` is then positive).
fn valid_band(d_stop: f64, d_safe: f64) -> bool {
    d_stop.is_finite() && d_safe.is_finite() && d_stop > 0.0 && d_safe > d_stop
}

/// A valid opening rate is finite and at least [`MIN_GRIPPER_RATE_FRAC_S`], so
/// the chase always makes progress and the floor scan's probe count stays
/// finite.
fn valid_gripper_rate(rate_frac_s: f64) -> bool {
    rate_frac_s.is_finite() && rate_frac_s >= MIN_GRIPPER_RATE_FRAC_S
}

/// Pack a governed configuration into one vector: every arm's joints, then
/// every arm's opening, each in place order.
fn concat(s: &GovState) -> [f64; GOV_DOF] {
    let joints = dual_joints(&s.arms);
    std::array::from_fn(|i| match i {
        i if i < DUAL_DOF => joints[i],
        i => s.grippers[ArmId::new(i - DUAL_DOF)],
    })
}

/// Split a governed vector back into the configuration.
fn split(q: &[f64; GOV_DOF]) -> GovState {
    let joints: &DualJointVec = q[..DUAL_DOF].try_into().expect("every arm's joints");
    GovState {
        arms: PerArm::from_fn(|arm| arm_joints(joints, arm)),
        grippers: PerArm::from_fn(|arm| q[gripper_dof(arm)]),
    }
}

/// The change of every governed DOF from `prev` to `target`.
fn step_change(prev: &[f64; GOV_DOF], target: &[f64; GOV_DOF]) -> GovState {
    split(&std::array::from_fn(|i| target[i] - prev[i]))
}

/// Pack the collision model's distance gradient into one governed vector, in
/// the layout [`concat`] packs a configuration in.
fn governed_gradient(g: &DistanceGradient<'_, ARM_DOF, ARMS>) -> [f64; GOV_DOF] {
    concat(&GovState::new(
        PerArm::from_fn(|arm| g.joints[arm.place()]),
        PerArm::from_fn(|arm| g.openings[arm.place()]),
    ))
}

/// The clearance gradient `grad` with the joints of each of `paths` reduced
/// to their component along that path's step: the barrier removes closing
/// motion along the gradient it is handed, so a joint path's step is then
/// scaled along its path, never turned off it. The barrier's predicted change
/// of clearance is unchanged, since the step of such a path lies along its
/// own direction.
fn along_paths(grad: &[f64; GOV_DOF], step: &Step, paths: &[PathArms]) -> [f64; GOV_DOF] {
    let mut along = *grad;
    for arms in paths {
        let delta = |i: usize| step.target[i] - step.prev[i];
        let length_sq: f64 = arms.joints().map(|i| delta(i) * delta(i)).sum();
        let rate = if length_sq > 0.0 {
            arms.joints().map(|i| grad[i] * delta(i)).sum::<f64>() / length_sq
        } else {
            0.0
        };
        for i in arms.joints() {
            along[i] = rate * delta(i);
        }
    }
    along
}

/// The arm governed DOF `i` belongs to: the joints of the arm and its
/// gripper's opening.
fn dof_arm(i: usize) -> ArmId {
    match i {
        i if i < DUAL_DOF => ArmId::new(i / ARM_DOF),
        i => ArmId::new(i - DUAL_DOF),
    }
}

fn dot(a: &[f64; GOV_DOF], b: &[f64; GOV_DOF]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[cfg(test)]
#[expect(
    clippy::disallowed_methods,
    reason = "a test reads the machine's clock for the instant its values count from"
)]
mod tests {
    use std::collections::BTreeSet;
    use std::sync::atomic::AtomicBool;

    use super::limiters::measured_tripwire::MONITOR_TRIP_FRACTION;
    use super::*;
    use crate::robot::LIMBS;
    use crate::test_support::{
        LEFT, NO_PATHS, NO_STOP, RIGHT, V1, V2, bundled_arm, description, postures, standing_at,
    };
    use control_core::chase::{chase_step, rate_limited};
    use control_core::path_timing::RoundedPath;
    use robot_description::states;

    /// Materialize a model's bundled collision meshes so the file-based collision
    /// builder can fit hulls; the description itself is the same model's.
    /// Written once per model into a unique tempdir held for the test process:
    /// `cargo test` runs these in parallel, so re-writing per call would let one test
    /// truncate a mesh mid-read of another's `build()`; a unique path also avoids
    /// clashing with a concurrent test process on the same host.
    fn fixture_meshes_dir(model: &str) -> std::path::PathBuf {
        static V1_DIR: std::sync::OnceLock<tempfile::TempDir> = std::sync::OnceLock::new();
        static V2_DIR: std::sync::OnceLock<tempfile::TempDir> = std::sync::OnceLock::new();
        let cell = match model {
            V1 => &V1_DIR,
            V2 => &V2_DIR,
            other => panic!("no meshes dir for {other}"),
        };
        cell.get_or_init(|| {
            let dir = tempfile::tempdir().expect("create scratch dir for collision meshes");
            robot_description::model(model)
                .expect("a bundled model")
                .write_meshes_to(dir.path())
                .expect("materialize collision meshes");
            dir
        })
        .path()
        .to_path_buf()
    }

    const D_STOP: f64 = 0.005;
    const D_SAFE: f64 = 0.02;
    const DT: f64 = 0.01;
    /// No arm carries a stream basis: collision scenarios exercise the
    /// collision stages, not the EE cap.
    const NO_HANDS: &PerArm<Option<HandBasis>, ARMS> = &PerArm::new([None, None]);
    /// Generous so the `DofSpeed` clamp never binds on the synthetic
    /// direct-jump configs these tests use; the clamp itself is covered separately.
    const MAX_JOINT_VELOCITY_RAD_S: f64 = 1000.0;
    /// Positive as build requires; irrelevant to these tests, which pass no
    /// stream basis, so the EE limiter never engages.
    const TEST_EE_CAP_M_S: f64 = 0.5;

    /// [`TEST_EE_CAP_M_S`] as build takes it.
    fn test_ee_cap() -> PositiveFinite {
        PositiveFinite::parse(TEST_EE_CAP_M_S).expect("the test EE cap is positive and finite")
    }
    /// Fast enough that a test never sees the opening rate bind first.
    const TEST_GRIPPER_RATE_FRAC_S: f64 = 6.0;

    /// Both arms in the Home posture of [`V2`]'s description.
    fn home() -> PerArm<JointVec, ARMS> {
        postures(V2, states::HOME)
    }

    /// An arm hanging straight down beside the torso, its elbow bent 0.05 rad:
    /// there an opening jaw comes under the stop against the torso.
    const HANGING: JointVec = [0.0, 0.0, 0.0, 0.05, 0.0, 0.0, 0.0];

    /// Arms at `arms` with both grippers fully open: the widest finger envelope, which
    /// is what the arm-barrier scenarios governed against before grippers were
    /// governed DOF, so their tuned poses and distances carry over unchanged.
    fn at(arms: PerArm<JointVec, ARMS>) -> GovState {
        GovState::new(arms, PerArm::new([1.0, 1.0]))
    }

    fn governor_for(model: &str, enabled: bool) -> Governor {
        let meshes_dir = fixture_meshes_dir(model);
        Governor::build(
            description(model),
            meshes_dir.to_str().expect("meshes dir path is valid UTF-8"),
            Settings::parse(
                D_STOP,
                D_SAFE,
                MAX_JOINT_VELOCITY_RAD_S,
                test_ee_cap(),
                TEST_GRIPPER_RATE_FRAC_S,
                enabled,
            )
            .expect("the test settings"),
        )
        .expect("build governor from bundled description")
    }

    fn governor(enabled: bool) -> Governor {
        governor_for(V1, enabled)
    }

    fn v2_governor(enabled: bool) -> Governor {
        governor_for(V2, enabled)
    }

    /// Both arms in the Ready posture of [`V2`]'s description, the resting posture
    /// a bring-up moves to.
    fn ready() -> PerArm<JointVec, ARMS> {
        postures(V2, states::READY)
    }

    /// The left wrist swung up and back over the pedestal's head, the right arm
    /// left at Ready. A sweep of the shoulder and elbow ranges puts the deepest
    /// overlap with the head camera here: 52 mm of wrist inside the camera when
    /// nothing governs it.
    fn over_the_head() -> PerArm<JointVec, ARMS> {
        let mut arms = ready();
        arms[LEFT] = [
            -2.8798,
            -0.6981,
            std::f64::consts::FRAC_PI_2,
            2.4435,
            0.0,
            0.0,
            0.0,
        ];
        arms
    }

    #[test]
    fn the_v2_head_camera_leaves_the_resting_postures_free() {
        // The camera stands where the arms rest below it, so it must not become
        // the binding body at Home or Ready, and a bring-up must still reach
        // Ready with it modeled.
        let mut g = v2_governor(true);
        for (name, arms) in [("home", home()), ("ready", ready())] {
            let p = g.proximity(&at(arms)).expect("query");
            let names = format!("{} <-> {}", p.link_a, p.link_b);
            assert!(
                !names.contains("head_camera"),
                "{name}: the head camera binds a resting posture at {:+.4} ({names})",
                p.distance
            );
        }
        let arrived = drive(&mut g, at(home()), &at(ready()), 300);
        for arm in PerArm::<(), ARMS>::ids() {
            let (reached, ready) = (arrived.arms[arm], ready()[arm]);
            assert!(
                reached.iter().zip(ready).all(|(q, r)| (q - r).abs() < 1e-3),
                "the governed move to Ready stalled {} at {reached:?}",
                LIMBS.arm_name(arm)
            );
        }
    }

    /// The governor keeps the robot's own bodies apart, and only them: the
    /// bodies of the checked pairs are the links of the v2 URDF that carry
    /// collision geometry, the torso and the camera on it, the links of each
    /// arm and the fingers of each gripper. Thus the floor, a table, an object
    /// or a held item is in no pair.
    #[test]
    fn the_governor_checks_only_the_robots_own_links() {
        let g = v2_governor(true);
        let robot_links: BTreeSet<&str> = description(V2)
            .robot()
            .links
            .iter()
            .filter(|link| !link.collision.is_empty())
            .map(|link| link.name.as_str())
            .collect();
        let checked: BTreeSet<&str> = g
            .model
            .checked_pairs()
            .into_iter()
            .flat_map(|(a, b)| [a, b])
            .collect();
        assert_eq!(checked, robot_links);
    }

    /// On openarm_v2 with both grippers fully open, the jaws at Home stand
    /// farther from the torso than the band reaches. So a move from Ready
    /// arrives at Home, the grippers open or closed.
    #[test]
    fn the_v2_open_jaws_at_home_stand_outside_the_band_and_a_move_arrives() {
        let mut g = v2_governor(true);
        let p = g.proximity(&at(home())).expect("query");
        assert!(
            p.distance > D_SAFE,
            "open jaws at Home sit {:+.5} m from {} <-> {}",
            p.distance,
            p.link_a,
            p.link_b
        );
        for opening in [0.0, 1.0] {
            let gripped = |arms| GovState::new(arms, PerArm::new([opening, opening]));
            let arrived = drive(&mut g, gripped(ready()), &gripped(home()), 1000);
            for arm in PerArm::<(), ARMS>::ids() {
                let (reached, rest) = (arrived.arms[arm], home()[arm]);
                assert!(
                    reached.iter().zip(rest).all(|(q, r)| (q - r).abs() < 1e-3),
                    "with the grippers at {opening} {} stalled at {reached:?}",
                    LIMBS.arm_name(arm)
                );
            }
        }
    }

    #[test]
    fn the_v2_head_camera_stops_an_arm_reaching_over_the_head() {
        let mut g = v2_governor(true);
        let target = over_the_head();

        let reach = g.proximity(&at(target)).expect("query");
        let names = format!("{} <-> {}", reach.link_a, reach.link_b);
        assert!(
            reach.distance < 0.0 && names.contains("head_camera"),
            "setup: the reach should drive into the head camera, got {:+.4} on {names}",
            reach.distance
        );

        let mut q = at(ready());
        for _ in 0..250 {
            let prev = q;
            let cand = at(chase(&prev.arms, &target, 0.02));
            q = g.govern_along(&prev, &cand, &prev, NO_HANDS, NO_PATHS, DT);
            let d = distance(&mut g, &q);
            assert!(
                d >= D_STOP,
                "the head camera barrier was breached: d={d:+.5}"
            );
            assert!(
                segment_min(&mut g, &prev, &q, 16) >= D_STOP - 1e-3,
                "the prev->governed path dipped below the stop"
            );
        }
        let held = g.proximity(&q).expect("query");
        let names = format!("{} <-> {}", held.link_a, held.link_b);
        assert!(
            names.contains("head_camera"),
            "the reach should come to rest on the head camera, got {names}"
        );
        assert!(
            distance(&mut g, &q) < D_STOP + 4e-3,
            "did not settle near the stop distance"
        );
    }

    #[test]
    fn v2_governor_builds_with_the_revolute_gripper() {
        // The v2 revolute finger joints must parse into live-placed finger
        // bodies; a build failure here means the revolute finger path regressed.
        v2_governor(true);
    }

    #[test]
    fn v2_finger_opening_changes_live_clearance_on_both_arms() {
        // The real v2 assets, not a fixture: sweep the wrists inward until a
        // finger (ee_link) is the nearest body with the grippers open, then pin
        // that closing the grippers strictly recovers clearance. v2 mirrors its
        // right gripper by flipping the finger joint limit range, so this fails
        // if either arm's open/closed sense is read off the URDF limit order
        // instead of the meshes.
        let mut g = v2_governor(true);
        let pose_at = |t: f64| {
            let mut p = home();
            p[LEFT][2] = t;
            p[RIGHT][2] = -t;
            p
        };
        let pose = (0..=40)
            .map(|i| pose_at(i as f64 * 0.05))
            .find(|p| {
                g.proximity(&at(*p))
                    .is_some_and(|n| n.link_a.contains("ee_link") || n.link_b.contains("ee_link"))
            })
            .expect("some wrists-inward pose has a finger as the nearest body when open");
        let d_open = g.proximity(&at(pose)).expect("query").distance;
        let d_closed = g
            .proximity(&GovState::new(pose, PerArm::new([0.0, 0.0])))
            .expect("query")
            .distance;
        assert!(
            d_closed > d_open + 1e-4,
            "closing the v2 grippers should recover clearance: open {d_open:+.4}, closed {d_closed:+.4}"
        );
    }

    #[test]
    fn a_step_beyond_the_velocity_limit_is_clamped_not_panicked() {
        // A tiny velocity makes the bound (max_joint_velocity * DT) 5e-4 rad,
        // so any real step exceeds it. The scan sizes its probe count from that
        // bound, so an over-limit step would under-resolve the segment; this
        // `DofSpeed` clamps to the bound, so the scan keeps its resolution
        // precondition without the node going down over an upstream bug.
        let velocity = 0.05;
        let meshes_dir = fixture_meshes_dir(V1);
        let mut g = Governor::build(
            description(V1),
            meshes_dir.to_str().expect("meshes dir path is valid UTF-8"),
            Settings::parse(
                D_STOP,
                D_SAFE,
                velocity,
                test_ee_cap(),
                TEST_GRIPPER_RATE_FRAC_S,
                true,
            )
            .expect("the test settings"),
        )
        .expect("build governor from bundled description");
        let prev = at(home());
        let mut cand = prev;
        cand.arms[LEFT][0] += 0.5; // 0.5 rad >> the 5e-4 rad velocity-limited bound

        let governed = g.govern_along(&prev, &cand, &prev, NO_HANDS, NO_PATHS, DT);
        let bound = velocity * DT;
        let taken = governed.arms[LEFT][0] - prev.arms[LEFT][0];
        assert!(
            taken > 0.0,
            "an over-limit command must still move, just slower"
        );
        assert!(
            taken <= bound * (1.0 + 1e-9),
            "step {taken:.6} exceeded its velocity-limited bound {bound:.6}"
        );
        for (i, (&q, &p)) in governed.arms[RIGHT]
            .iter()
            .zip(prev.arms[RIGHT].iter())
            .enumerate()
        {
            assert_eq!(q, p, "uncommanded right joint {i} moved");
        }
    }

    /// Both arms elbow-bent, j3 wrapping the wrists toward the centerline by `t`.
    fn wrists_inward(t: f64) -> PerArm<JointVec, ARMS> {
        PerArm::new([
            [0.0, 0.0, t, 0.4, 0.0, 0.0, 0.0],
            [0.0, 0.0, -t, 0.4, 0.0, 0.0, 0.0],
        ])
    }

    /// Signed clearance at a governed configuration (fingers placed at its grippers).
    fn distance(g: &mut Governor, s: &GovState) -> f64 {
        g.distance_at(&concat(s)).expect("finite config")
    }

    /// Step `from` toward `to` by at most `max` rad on each joint: one tick of
    /// the velocity-limited chase that feeds the governor in the real loop.
    fn chase(
        from: &PerArm<JointVec, ARMS>,
        to: &PerArm<JointVec, ARMS>,
        max: f64,
    ) -> PerArm<JointVec, ARMS> {
        let one = |f: &JointVec, t: &JointVec| chase_step(f, t, &[max; ARM_DOF], 1.0);
        PerArm::from_fn(|arm| one(&from[arm], &to[arm]))
    }

    /// Govern a chase from home toward a deeply folded pose until the clearance
    /// first drops just inside the band, so a test starts in the positive-clearance
    /// regime the barrier is designed for (not deep penetration).
    fn drive_into_band(g: &mut Governor) -> GovState {
        let target = wrists_inward(1.2);
        let mut q = at(home());
        for _ in 0..400 {
            if distance(g, &q) < D_SAFE {
                break;
            }
            let cand = at(chase(&q.arms, &target, 0.05));
            q = g.govern_along(&q, &cand, &q, NO_HANDS, NO_PATHS, DT);
        }
        q
    }

    /// The arm of the one-arm paths of these tests.
    const LEFT_ARM: PathArms = PathArms::One(LEFT);

    /// The path through `waypoints`, each both arms' joints, its corners
    /// rounded as a joint path's.
    fn path_through(waypoints: &[PerArm<JointVec, ARMS>]) -> RoundedPath {
        let waypoints: Vec<Vec<f64>> = waypoints
            .iter()
            .map(|arms| dual_joints(arms).to_vec())
            .collect();
        RoundedPath::joint_path(&waypoints)
    }

    /// The left arm at `left`, the right arm at home.
    fn left_at(left: JointVec) -> PerArm<JointVec, ARMS> {
        PerArm::new([left, home()[RIGHT]])
    }

    // A left path that folds the wrist into the torso fails the check, naming
    // the pair inside the stop distance, and one that stays out passes; a
    // disabled guard passes both. From a start already inside the stop
    // distance, a path fails only where it closes in further.
    #[test]
    fn a_path_the_guard_would_hold_short_fails_the_check_and_a_clear_one_passes() {
        let mut g = governor(true);
        let mut checker = g.path_checker();
        let held = at(home());
        let guard = g.guard_at(held);
        let folded = at(left_at(wrists_inward(1.2)[LEFT]));
        assert!(distance(&mut g, &held) > D_SAFE, "the arms start clear");
        assert!(
            distance(&mut g, &folded) < D_STOP,
            "the fold meets the body"
        );
        let clear = path_through(&[home(), left_at(wrists_inward(0.4)[LEFT])]);
        assert!(
            checker
                .check_path(LEFT_ARM, &guard, &clear, &NO_STOP)
                .is_ok()
        );
        let into = path_through(&[home(), folded.arms]);
        let blocked = checker
            .check_path(LEFT_ARM, &guard, &into, &NO_STOP)
            .expect_err("a path into the body fails the check");
        assert!(
            matches!(blocked, PathBlocked::UnderStop { .. }),
            "{blocked}"
        );
        assert!(blocked.to_string().contains("stop distance"), "{blocked}");
        let disabled = governor(false).guard_at(held);
        assert!(
            checker
                .check_path(LEFT_ARM, &disabled, &into, &NO_STOP)
                .is_ok()
        );

        let inside = at(left_at(wrists_inward(0.8)[LEFT]));
        assert!(distance(&mut g, &inside) < D_STOP, "the start is inside");
        let deeper = path_through(&[inside.arms, folded.arms]);
        assert!(matches!(
            checker.check_path(LEFT_ARM, &g.guard_at(inside), &deeper, &NO_STOP),
            Err(PathBlocked::ClosesInsideStop { .. } | PathBlocked::DeeperInContact { .. })
        ));
        let back_out = path_through(&[inside.arms, home()]);
        assert!(
            checker
                .check_path(LEFT_ARM, &g.guard_at(inside), &back_out, &NO_STOP)
                .is_ok()
        );
    }

    // The guard of a path is the governor's when the path starts: a toggle
    // after it leaves the check of that path as it was, and the check of a
    // path that starts after it takes the toggle.
    #[test]
    fn a_path_is_checked_against_the_guard_the_governor_held_when_it_started() {
        let mut g = governor(true);
        let mut checker = g.path_checker();
        let held = at(home());
        let into = path_through(&[home(), left_at(wrists_inward(1.2)[LEFT])]);
        let enabled = g.guard_at(held);
        g.set_enabled(false);
        assert!(matches!(
            checker.check_path(LEFT_ARM, &enabled, &into, &NO_STOP),
            Err(PathBlocked::UnderStop { .. })
        ));
        assert!(
            checker
                .check_path(LEFT_ARM, &g.guard_at(held), &into, &NO_STOP)
                .is_ok()
        );
    }

    // A check whose stop is raised ends at the first probe it measures, on a
    // path that fails the check with its stop down.
    #[test]
    fn a_raised_stop_ends_the_path_check_at_its_next_probe() {
        let g = governor(true);
        let mut checker = g.path_checker();
        let guard = g.guard_at(at(home()));
        let into = path_through(&[home(), left_at(wrists_inward(1.2)[LEFT])]);
        assert!(matches!(
            checker.check_path(LEFT_ARM, &guard, &into, &NO_STOP),
            Err(PathBlocked::UnderStop { .. })
        ));
        let stop = AtomicBool::new(true);
        assert!(matches!(
            checker.check_path(LEFT_ARM, &guard, &into, &stop),
            Err(PathBlocked::Stopped)
        ));
    }

    // The check judges a path from its start, the arms it moves standing
    // there, wherever the guard holds them: a path that starts inside the
    // stop distance passes its way out and fails its way further in as alike
    // with the guard holding its arm clear at home as with the guard holding
    // it at the start. A path whose start and whole run are clear passes
    // though the straight step to its start from where the guard holds the
    // arm dips under the stop: the left shoulder swung from home round the
    // right arm.
    #[test]
    fn the_check_judges_a_path_from_its_start_wherever_the_guard_holds_its_arms() {
        let mut g = governor(true);
        let mut checker = g.path_checker();
        let inside = at(left_at(wrists_inward(0.8)[LEFT]));
        assert!(distance(&mut g, &inside) < D_STOP, "the start is inside");
        let out = path_through(&[inside.arms, home()]);
        let deeper = path_through(&[inside.arms, left_at(wrists_inward(1.2)[LEFT])]);
        for held in [at(home()), inside] {
            let guard = g.guard_at(held);
            assert!(checker.check_path(LEFT_ARM, &guard, &out, &NO_STOP).is_ok());
            assert!(matches!(
                checker.check_path(LEFT_ARM, &guard, &deeper, &NO_STOP),
                Err(PathBlocked::ClosesInsideStop { .. } | PathBlocked::DeeperInContact { .. })
            ));
        }

        let swung = |shoulder: f64| {
            let mut q = at(home());
            q.arms[LEFT][1] = shoulder;
            q
        };
        let (far, farther) = (swung(3.2), swung(3.3));
        assert!(
            segment_min(&mut g, &far, &farther, 128) >= D_SAFE,
            "the path runs clear"
        );
        assert!(
            segment_min(&mut g, &at(home()), &far, 128) < D_STOP,
            "the step in from home dips under the stop"
        );
        let clear_run = path_through(&[far.arms, farther.arms]);
        assert!(
            checker
                .check_path(LEFT_ARM, &g.guard_at(at(home())), &clear_run, &NO_STOP)
                .is_ok()
        );
    }

    // A path that starts inside the stop distance, opens past it and closes
    // back inside fails the check, as the guard holds each tick's step at the
    // floor from where the step starts: once the limbs stand past the stop
    // distance, it holds them there. The same path without the way back
    // passes.
    #[test]
    fn a_path_that_opens_past_the_stop_and_closes_back_inside_fails_the_check() {
        let mut g = governor(true);
        let mut checker = g.path_checker();
        let inside = at(left_at(wrists_inward(0.8)[LEFT]));
        assert!(distance(&mut g, &inside) < D_STOP, "the start is inside");
        assert!(
            distance(&mut g, &at(home())) > D_STOP,
            "home stands past it"
        );
        let guard = g.guard_at(inside);
        let out = path_through(&[inside.arms, home()]);
        assert!(checker.check_path(LEFT_ARM, &guard, &out, &NO_STOP).is_ok());
        let out_and_back = path_through(&[inside.arms, home(), inside.arms]);
        assert!(matches!(
            checker.check_path(LEFT_ARM, &guard, &out_and_back, &NO_STOP),
            Err(PathBlocked::UnderStop { .. })
        ));
    }

    // A path that starts inside the stop distance and closes the gap before
    // it opens it, within one probe's spacing, fails the check: each of its
    // probes stands at or above the clearance before it, or past the stop
    // distance, but the guard's closing barrier holds its first step however
    // short, so the path would stall at its start. The left wrist turns in
    // 0.002 rad past its start, then out 0.3 rad on a corner the path rounds,
    // rolling 0.03 rad as it goes.
    #[test]
    fn a_path_that_closes_the_gap_between_its_probes_inside_the_stop_fails_the_check() {
        let mut g = governor(true);
        let mut checker = g.path_checker();
        let wrist_in = |t: f64| left_at(wrists_inward(t)[LEFT]);
        let t = (400..1200)
            .map(|k| f64::from(k) * 0.001)
            .find(|&t| distance(&mut g, &at(wrist_in(t))) < D_STOP)
            .expect("the wrist turns in to the stop distance");
        let inside = at(wrist_in(t));
        assert!(distance(&mut g, &inside) > 0.0, "the start is clear");
        let mut out = wrist_in(t - 0.3);
        out[LEFT][6] += 0.03;
        let path = path_through(&[inside.arms, wrist_in(t + 0.002), out]);
        let spacing = PositiveFinite::parse(MAX_PROBE_ARC_RAD).expect("a positive resolution");
        let probed: Vec<f64> = path
            .arcs_every(spacing)
            .iter()
            .map(|&s| distance(&mut g, &LEFT_ARM.placed(&inside, &path.at(s))))
            .collect();
        assert!(
            probed.windows(2).all(|w| w[1] >= w[0].min(D_STOP)),
            "the probes alone pass the path: {probed:?}"
        );
        let first_step = LEFT_ARM.placed(&inside, &path.at(1e-4));
        assert!(distance(&mut g, &first_step) < distance(&mut g, &inside));
        assert_eq!(
            g.govern_along(&inside, &first_step, &inside, NO_HANDS, &[LEFT_ARM], DT),
            inside,
            "the guard holds the path's first step"
        );
        let blocked = checker
            .check_path(LEFT_ARM, &g.guard_at(inside), &path, &NO_STOP)
            .expect_err("the guard holds the path's first step");
        assert!(
            matches!(blocked, PathBlocked::ClosesInsideStop { .. }),
            "{blocked}"
        );
        let from_turn = path_through(&[wrist_in(t + 0.002), out]);
        let turned = at(wrist_in(t + 0.002));
        assert!(
            checker
                .check_path(LEFT_ARM, &g.guard_at(turned), &from_turn, &NO_STOP)
                .is_ok(),
            "the path out from its turn passes"
        );
    }

    // A path that starts inside the stop distance, opens the gap and closes
    // it again, inside the stop distance and farther apart than it started,
    // fails the check, its refusal naming the clearance it starts from and
    // the one where it closes the gap, the farther of the two: the left
    // wrist turns out 0.006 rad and back in 0.003, all within one probe's
    // spacing, and the path rests where it turns.
    #[test]
    fn a_path_that_opens_the_gap_and_closes_it_inside_the_stop_names_where_it_closes_it() {
        let mut g = governor(true);
        let mut checker = g.path_checker();
        let wrist_in = |t: f64| left_at(wrists_inward(t)[LEFT]);
        let t = (400..1200)
            .map(|k| f64::from(k) * 0.001)
            .find(|&t| distance(&mut g, &at(wrist_in(t))) < D_STOP)
            .expect("the wrist turns in to the stop distance")
            + 0.01;
        let inside = at(wrist_in(t));
        let d_start = distance(&mut g, &inside);
        assert!(d_start > 0.0, "the start is clear");
        let path = path_through(&[inside.arms, wrist_in(t - 0.006), wrist_in(t - 0.003)]);
        assert!(
            distance(&mut g, &at(wrist_in(t - 0.006))) < D_STOP,
            "the path stays inside the stop distance"
        );
        let blocked = checker
            .check_path(LEFT_ARM, &g.guard_at(inside), &path, &NO_STOP)
            .expect_err("the path closes the gap inside the stop distance");
        let PathBlocked::ClosesInsideStop { pair, start } = &blocked else {
            panic!("{blocked}");
        };
        assert_eq!(*start, d_start);
        assert!(pair.distance > d_start, "{blocked}");
        let words = blocked.to_string();
        let mm = |m: f64| m * 1000.0;
        assert!(
            words.contains(&format!(
                "starts with two of its links {:.1} mm apart",
                mm(d_start)
            )) && words.contains(&format!(
                "where they stand {:.1} mm apart",
                mm(pair.distance)
            )),
            "{words}"
        );
    }

    // A path that starts in contact and sweeps deeper fails the check, its
    // refusal saying that the guard lets a step lose clearance at its
    // recovery rate there and the check lets it lose none; the same start
    // passes on a path out of the contact.
    #[test]
    fn a_path_that_starts_in_contact_and_sweeps_deeper_fails_in_the_words_of_a_contact() {
        let mut g = governor(true);
        let mut checker = g.path_checker();
        let wrist_in = |t: f64| left_at(wrists_inward(t)[LEFT]);
        let t = (400..1200)
            .map(|k| f64::from(k) * 0.001)
            .find(|&t| distance(&mut g, &at(wrist_in(t))) < -0.001)
            .expect("the wrist turns in to a contact 1 mm deep");
        let contact = at(wrist_in(t));
        let guard = g.guard_at(contact);
        let deeper = path_through(&[contact.arms, wrist_in(t + 0.05)]);
        let blocked = checker
            .check_path(LEFT_ARM, &guard, &deeper, &NO_STOP)
            .expect_err("the path sweeps deeper");
        assert!(
            matches!(blocked, PathBlocked::DeeperInContact { .. }),
            "{blocked}"
        );
        let words = blocked.to_string();
        assert!(
            words.contains("mm deep in contact with itself")
                && words.contains("lose clearance at up to 200 mm/s while the arm escapes"),
            "{words}"
        );
        let out = path_through(&[contact.arms, wrist_in(t - 0.3)]);
        assert!(checker.check_path(LEFT_ARM, &guard, &out, &NO_STOP).is_ok());
    }

    // Inside the stop distance no stretch of a path is vouched for between
    // its probes: the floor there is the clearance itself, so a probe leaves
    // no margin over it, and the check measures the next probe however short
    // the step to it. A raised stop, which ends the check at its next
    // measured probe, ends there a path that rolls the left wrist 0.0011 rad
    // the way that keeps the gap, a step whose lever bound lies under 1 mm;
    // with no stop the same path passes.
    #[test]
    fn inside_the_stop_distance_a_probe_vouches_for_no_stretch_after_it() {
        let mut g = governor(true);
        let mut checker = g.path_checker();
        let wrist_in = |t: f64| left_at(wrists_inward(t)[LEFT]);
        let t = (400..1200)
            .map(|k| f64::from(k) * 0.001)
            .find(|&t| distance(&mut g, &at(wrist_in(t))) < D_STOP)
            .expect("the wrist turns in to the stop distance");
        let inside = at(wrist_in(t));
        assert!(distance(&mut g, &inside) > 0.0, "the start is clear");
        let guard = g.guard_at(inside);
        let rolled = |roll: f64| {
            let mut q = inside;
            q.arms[LEFT][6] += roll;
            q
        };
        let roll_out = |roll: f64| path_through(&[inside.arms, rolled(roll).arms]);
        let roll = [0.0011, -0.0011]
            .into_iter()
            .find(|&roll| {
                checker
                    .check_path(LEFT_ARM, &guard, &roll_out(roll), &NO_STOP)
                    .is_ok()
            })
            .expect("a roll of the wrist one way or the other keeps the gap");
        let bound = g
            .model
            .step_bound(&step_change(&concat(&inside), &concat(&rolled(roll))));
        assert!(bound < 1e-3, "the roll may close the gap by {bound} m");
        let out = roll_out(roll);
        let stop = AtomicBool::new(true);
        assert!(matches!(
            checker.check_path(LEFT_ARM, &guard, &out, &stop),
            Err(PathBlocked::Stopped)
        ));
    }

    // A path of both arms puts both arms where each probe puts them: a path
    // whose left half stands still and whose right half folds the right
    // wrist into the body fails the check, where the same path of the left
    // arm alone, the right arm where it stands, passes.
    #[test]
    fn a_path_is_checked_with_its_arms_where_it_puts_them_and_the_others_where_they_stand() {
        let mut g = governor(true);
        let mut checker = g.path_checker();
        let guard = g.guard_at(at(home()));
        let folded = PerArm::new([home()[LEFT], wrists_inward(1.2)[RIGHT]]);
        assert!(
            distance(&mut g, &at(folded)) < D_STOP,
            "the right fold meets the body"
        );
        let path = path_through(&[home(), folded]);
        let blocked = checker
            .check_path(PathArms::Both, &guard, &path, &NO_STOP)
            .expect_err("the right half folds into the body");
        assert!(blocked.to_string().contains("stop distance"), "{blocked}");
        assert!(
            checker
                .check_path(LEFT_ARM, &guard, &path, &NO_STOP)
                .is_ok()
        );
    }

    // A path the check passes from where the left arm stood when the goal
    // was taken, whose arm moves 0.008 rad out while the path is judged, is
    // judged again from where the arm then stands, before it plays, and
    // fails there with `unreachable`, the arm's command holding where it
    // stood: from there the path's first leg heads back in, inside the stop
    // distance, where the guard holds it. The left wrist stands 4.0 mm from
    // the body when the goal is taken and 4.8 mm when the path would start.
    #[tokio::test]
    async fn a_path_whose_arm_moved_while_judged_is_judged_again_before_it_plays() {
        use std::sync::Arc;
        use std::time::{Duration, Instant};

        use crate::arm_order::ArmOrder;
        use crate::failure::PathFailure;
        use crate::planner::{Outcome, Resumed, judge_path, resume_judged_path, start_path};
        use crate::settle::Settle;
        use crate::test_support::{claimed, path_goal_through, planner_holding, share_reply};

        let mut g = governor(true);
        let mut checker = g.path_checker();
        let wrist_in = |t: f64| left_at(wrists_inward(t)[LEFT]);
        let t = (400..1200)
            .map(|k| f64::from(k) * 0.001)
            .find(|&t| distance(&mut g, &at(wrist_in(t))) < D_STOP)
            .expect("the wrist turns in to the stop distance");
        let (taken, run) = (at(wrist_in(t + 0.01)), at(wrist_in(t + 0.002)));
        assert!(
            (0.0..D_STOP).contains(&distance(&mut g, &taken))
                && (0.0..D_STOP).contains(&distance(&mut g, &run)),
            "both starts stand inside the stop distance"
        );
        let mut planners = PerArm::from_fn(|arm| planner_holding(arm, taken.arms[arm]));
        let arms = ArmOrder::parse(&["left_arm"]).expect("the left arm");
        let (_, claims) = claimed(&arms);
        let (reply, mut done_rx) = share_reply(&Arc::new(AtomicBool::new(false)));
        let settle = Settle {
            tolerance: vec![0.1; ARM_DOF],
            timeout: Duration::from_secs(1),
        };
        let goal = path_goal_through(
            &arms,
            &[wrist_in(t + 0.008), wrist_in(t - 0.3)],
            Duration::ZERO,
            settle,
            reply,
            claims,
        );
        let measuring = |q: &GovState| PerArm::from_fn(|arm| Ok(standing_at(q.arms[arm])));
        let judgment =
            start_path(&mut planners, goal, &measuring(&taken)).expect("the goal is taken");
        let guard = g.guard_at(taken);
        let verdict = judge_path(
            &judgment.plan,
            judgment.arms,
            &guard,
            &mut checker,
            &NO_STOP,
            Instant::now(),
        );
        assert_eq!(verdict, Ok(()), "the path passes from where the arm stood");
        let now = Instant::now();
        let resumed = resume_judged_path(&mut planners, &judgment, &verdict, &measuring(&run), now);
        assert_eq!(
            planners[LEFT].setpoint(),
            taken.arms[LEFT],
            "the command holds while the path is judged again"
        );
        let Resumed::JudgeAgain(again) = resumed else {
            panic!("the path is judged again from where the arm stands");
        };
        let guard = g.guard_at(run);
        let verdict = judge_path(
            &again.plan,
            again.arms,
            &guard,
            &mut checker,
            &NO_STOP,
            Instant::now(),
        );
        let failure = verdict
            .clone()
            .expect_err("from where the arm stands, the guard holds the path");
        assert!(
            matches!(failure, PathFailure::Unreachable(_)),
            "{failure:?}"
        );
        let resumed = resume_judged_path(&mut planners, &again, &verdict, &measuring(&run), now);
        assert!(matches!(resumed, Resumed::Done), "the path ends");
        assert!(!again.is_awaited(&planners), "no share waits for the path");
        assert_eq!(
            planners[LEFT].setpoint(),
            taken.arms[LEFT],
            "the command holds"
        );
        let report = done_rx.try_recv().expect("the share reports");
        assert_eq!(report.outcome, Outcome::Failed(failure));
    }

    // A path of both arms that turns the wrists in toward each other, the
    // v2's open fingers meeting across the centerline, fails its judgment
    // with `unreachable`, naming a link of each arm. Each arm alone along the
    // same path, the other where it stands, stays clear, so the check walks
    // both arms at once.
    #[test]
    fn a_path_of_both_arms_into_each_other_fails_its_judgment_unreachable() {
        use crate::failure::PathFailure;
        use crate::planner::{PathPlan, judge_path};
        use std::time::Instant;

        let mut g = v2_governor(true);
        let mut checker = g.path_checker();
        let start = wrists_inward(0.0);
        let guard = g.guard_at(at(start));
        let meet = wrists_inward(0.3);
        assert!(distance(&mut g, &at(meet)) < D_STOP, "the hands meet");
        let plan = PathPlan::through(
            vec![dual_joints(&start), dual_joints(&meet)],
            [1.0; DUAL_DOF],
            [1.0; DUAL_DOF],
            std::time::Duration::ZERO,
        );
        for alone in [PathArms::One(LEFT), PathArms::One(RIGHT)] {
            let judged = judge_path(&plan, alone, &guard, &mut checker, &NO_STOP, Instant::now());
            assert!(judged.is_ok(), "{alone:?} alone stays clear: {judged:?}");
        }
        let judged = judge_path(
            &plan,
            PathArms::Both,
            &guard,
            &mut checker,
            &NO_STOP,
            Instant::now(),
        )
        .expect_err("the hands meet on the path");
        let PathFailure::Unreachable(message) = judged else {
            panic!("the path is judged unreachable: {judged:?}");
        };
        let pair = message
            .strip_prefix("the path brings ")
            .and_then(|rest| rest.split_once(" to "))
            .and_then(|(names, _)| names.split_once(" and "));
        let Some((a, b)) = pair else {
            panic!("the path brings a pair under the stop: {message}");
        };
        // The place of the arm whose base link `link` is or hangs below.
        let robot = description(V2).robot();
        let arm_of = |link: &str| {
            description(V2).arms().iter().position(|arm| {
                let mut at = link;
                loop {
                    if at == arm.base_link {
                        return true;
                    }
                    let Some(joint) = robot.joints.iter().find(|joint| joint.child.link == at)
                    else {
                        return false;
                    };
                    at = &joint.parent.link;
                }
            })
        };
        let mut arms = [arm_of(a), arm_of(b)];
        arms.sort();
        assert_eq!(arms, [Some(0), Some(1)], "a link of each arm: {a} and {b}");
    }

    // A joint path's step that the barrier throttles stays on its line:
    // the governed step of the arm on its path is one share of the commanded
    // step in every joint, where the same step streamed is shaped joint by
    // joint and turned off the line.
    #[test]
    fn a_step_along_a_path_is_scaled_along_it_and_never_turned() {
        let mut g = governor(true);
        let folded = PerArm::new([wrists_inward(1.2)[LEFT], home()[RIGHT]]);
        let mut start = at(home());
        while distance(&mut g, &start) >= D_SAFE {
            let cand = at(chase(&start.arms, &folded, 0.01));
            start = g.govern_along(&start, &cand, &start, NO_HANDS, NO_PATHS, DT);
        }
        // Closing on the wrist and moving two more joints, so the step is not
        // a single joint's and the gradient lies off it.
        let mut cand = start;
        for (joint, by) in [(1, 0.005), (2, 0.04), (4, 0.03)] {
            cand.arms[LEFT][joint] += by;
        }
        let step: JointVec = std::array::from_fn(|i| cand.arms[LEFT][i] - start.arms[LEFT][i]);
        let taken = |governed: &GovState| -> JointVec {
            std::array::from_fn(|i| governed.arms[LEFT][i] - start.arms[LEFT][i])
        };
        let share_of = |taken: &JointVec| {
            taken.iter().zip(&step).map(|(t, s)| t * s).sum::<f64>()
                / step.iter().map(|s| s * s).sum::<f64>()
        };
        let off_line = |taken: &JointVec| {
            let share = share_of(taken);
            (0..ARM_DOF)
                .map(|i| (taken[i] - share * step[i]).abs())
                .fold(0.0, f64::max)
        };
        let on_left = &[PathArms::One(LEFT)];
        let along = taken(&g.govern_along(&start, &cand, &start, NO_HANDS, on_left, DT));
        assert!(share_of(&along) < 1.0, "the barrier throttles the step");
        assert!(
            off_line(&along) <= 1e-12,
            "the path step turned by {}",
            off_line(&along)
        );
        let streamed = taken(&g.govern_along(&start, &cand, &start, NO_HANDS, NO_PATHS, DT));
        assert!(
            off_line(&streamed) > 1e-6,
            "the streamed step stayed on the line, so this case shows nothing"
        );
    }

    // A step along a path through both arms' joints that the barrier
    // throttles stays on its line: both arms take one share of the commanded
    // step in every joint, the arm the barrier does not close on included.
    #[test]
    fn a_step_along_a_both_arms_path_is_scaled_as_one() {
        let mut g = governor(true);
        let folded = PerArm::new([wrists_inward(1.2)[LEFT], home()[RIGHT]]);
        let mut start = at(home());
        while distance(&mut g, &start) >= D_SAFE {
            let cand = at(chase(&start.arms, &folded, 0.01));
            start = g.govern_along(&start, &cand, &start, NO_HANDS, NO_PATHS, DT);
        }
        let mut cand = start;
        for (joint, by) in [(1, 0.005), (2, 0.04), (4, 0.03)] {
            cand.arms[LEFT][joint] += by;
        }
        cand.arms[RIGHT][3] += 0.02;
        let step = dual_joints(&PerArm::from_fn(|arm| {
            std::array::from_fn(|i| cand.arms[arm][i] - start.arms[arm][i])
        }));
        let governed = g.govern_along(&start, &cand, &start, NO_HANDS, &[PathArms::Both], DT);
        let taken = dual_joints(&PerArm::from_fn(|arm| {
            std::array::from_fn(|i| governed.arms[arm][i] - start.arms[arm][i])
        }));
        let share = taken.iter().zip(&step).map(|(t, s)| t * s).sum::<f64>()
            / step.iter().map(|s| s * s).sum::<f64>();
        assert!(share < 1.0, "the barrier throttles the step");
        let off_line = (0..DUAL_DOF)
            .map(|i| (taken[i] - share * step[i]).abs())
            .fold(0.0, f64::max);
        assert!(off_line <= 1e-12, "the path step turned by {off_line}");
    }

    // On v2 with both arms hanging beside the torso ([`HANGING`]), the left
    // gripper opening toward the torso brings its jaw under the stop while
    // both arms take a step of a path of both arms, so
    // the floor scan clips the step. Both arms take one share of their step:
    // the right arm, whose own step leaves the clearance where it is, stops
    // with the left. The same step streamed lets the right arm take its whole
    // step while the left is clipped, so this case exercises the separating
    // hold.
    #[test]
    fn a_clip_keeps_the_arms_of_a_path_of_both_on_one_share_of_their_step() {
        let mut g = v2_governor(true);
        let prev = GovState::new(PerArm::new([HANGING, HANGING]), PerArm::new([0.0, 0.0]));
        let mut target = prev;
        target.grippers[LEFT] = 1.0;
        target.arms[LEFT][0] += 0.004;
        target.arms[RIGHT][0] += 0.004;
        let d_now = distance(&mut g, &prev);
        let clip = |g: &mut Governor, paths: &[PathArms]| match g.clip_to_floor_along(
            &concat(&prev),
            &concat(&target),
            paths,
            d_now,
            DT,
        ) {
            Clip::Clipped(q) => split(&q),
            Clip::Clear => panic!("the opening jaw is not clipped: d_now {d_now:+.5}"),
        };
        let step = dual_joints(&PerArm::from_fn(|arm| {
            std::array::from_fn(|i| target.arms[arm][i] - prev.arms[arm][i])
        }));
        let taken = |governed: &GovState| {
            dual_joints(&PerArm::from_fn(|arm| {
                std::array::from_fn(|i| governed.arms[arm][i] - prev.arms[arm][i])
            }))
        };

        let along = taken(&clip(&mut g, &[PathArms::Both]));
        let share = along.iter().zip(&step).map(|(t, s)| t * s).sum::<f64>()
            / step.iter().map(|s| s * s).sum::<f64>();
        assert!(share < 1.0, "the floor scan clips the step");
        let off_line = (0..DUAL_DOF)
            .map(|i| (along[i] - share * step[i]).abs())
            .fold(0.0, f64::max);
        assert!(off_line <= 1e-12, "the arms parted by {off_line} rad");

        let streamed = clip(&mut g, NO_PATHS);
        assert_eq!(
            streamed.arms[RIGHT], target.arms[RIGHT],
            "the streamed right arm did not take its whole step, so this case shows nothing"
        );
        assert_ne!(
            streamed.arms[LEFT], target.arms[LEFT],
            "the left arm is clipped"
        );
    }

    #[test]
    fn disabled_passes_a_speed_legal_step_bit_exact() {
        // With the collision machinery down and no speed limiter binding (the
        // test velocity bound is huge; no arm carries a stream basis), the
        // candidate must come back bit-exact: the followers require an
        // unrestricted DOF to carry the commanded value itself.
        let mut g = governor(false);
        let deep = at(wrists_inward(1.2));
        assert_eq!(
            g.govern_along(&at(home()), &deep, &at(home()), NO_HANDS, NO_PATHS, DT),
            deep
        );
        assert_eq!(g.guard(), Guard::Clear, "disabled restricts no collision");
    }

    #[test]
    fn far_apart_is_unthrottled() {
        let mut g = governor(true);
        // Home clearance is outside the band, so any step passes untouched.
        let cand = at(wrists_inward(0.2));
        assert!(
            distance(&mut g, &at(home())) >= D_SAFE,
            "home should sit outside the band"
        );
        assert_eq!(
            g.govern_along(&at(home()), &cand, &at(home()), NO_HANDS, NO_PATHS, DT),
            cand
        );
        assert_eq!(g.guard(), Guard::Clear, "unrestricted motion reads clear");
    }

    #[test]
    fn a_fast_approach_outside_the_band_is_not_throttled() {
        // The band's outer edge is where the barrier stops shaping motion:
        // past d_safe it is not an active constraint, and the exact floor scan
        // is what backstops the steps it passes.
        let mut g = governor(true);
        let start = at(wrists_inward(0.40));
        let cand = at(wrists_inward(0.52));
        let d_start = distance(&mut g, &start);
        assert!(d_start > D_SAFE, "the step must start outside the band");
        let closing = d_start - distance(&mut g, &cand);
        assert!(
            closing / DT > APPROACH_VELOCITY_AT_SAFE_M_S,
            "the step must close faster than the in-band allowance or it proves \
             nothing: closed {closing:.4} m in {DT} s"
        );
        assert_eq!(
            g.govern_along(&start, &cand, &start, NO_HANDS, NO_PATHS, DT),
            cand
        );
        assert_eq!(g.guard(), Guard::Clear, "outside the band reads clear");
    }

    #[test]
    fn separating_motion_always_passes() {
        let mut g = governor(true);
        // Drive just into the band, then step back toward home: separating motion
        // (clearance increasing) is never throttled.
        let q = drive_into_band(&mut g);
        let cand = at(chase(&q.arms, &home(), 0.02));
        assert_eq!(g.govern_along(&q, &cand, &q, NO_HANDS, NO_PATHS, DT), cand);
    }

    #[test]
    fn the_clip_stage_alone_allows_escape_and_never_deepens() {
        // At a touch the witnesses coincide, no gradient exists, and the
        // barrier stands down: `govern` runs the clip stage alone. That stage
        // by itself must still let the operator drive out and still refuse to
        // let the penetration deepen, so exercise it directly, deep in an
        // overlap.
        let mut g = governor(true);
        let deep = at(wrists_inward(1.5));
        let d0 = distance(&mut g, &deep);
        let floor = d0.min(D_STOP);
        let clip_only = |g: &mut Governor, from: &GovState, to: &GovState| match g
            .clip_to_floor_along(&concat(from), &concat(to), NO_PATHS, d0, DT)
        {
            Clip::Clear => *to,
            Clip::Clipped(q) => split(&q),
        };
        // Escape toward home increases clearance: allowed, never frozen.
        let escape = at(chase(&deep.arms, &home(), 0.02));
        // While overlapping the floor decays at RECOVERY_LOSS_M_PER_S so a
        // recovery can cross a pocket; the step may lose at most that much.
        let slack = RECOVERY_LOSS_M_PER_S * DT + 1e-3;
        let out = clip_only(&mut g, &deep, &escape);
        assert_ne!(out, deep, "escape was frozen in place");
        assert!(
            distance(&mut g, &out) >= floor - slack,
            "escape dropped below the floor"
        );
        // A deeper command is still bounded: it may not run away past the slack.
        let deeper = at(chase(&deep.arms, &wrists_inward(2.0), 0.02));
        let held = clip_only(&mut g, &deep, &deeper);
        assert!(
            distance(&mut g, &held) >= floor - slack,
            "guard let penetration deepen without bound"
        );
    }

    #[test]
    fn held_arm_is_not_jogged_and_commanded_joints_never_reverse() {
        let mut g = governor(true);
        let q = drive_into_band(&mut g);
        // Command only the left arm further toward the centerline (closing); hold
        // the right exactly where it is.
        let pushed = chase(&q.arms, &wrists_inward(1.5), 0.02);
        let cand = GovState::new(PerArm::new([pushed[LEFT], q.arms[RIGHT]]), q.grippers);
        let governed = g.govern_along(&q, &cand, &q, NO_HANDS, NO_PATHS, DT);
        // The held right arm must not be jogged by the barrier's correction.
        assert_eq!(
            governed.arms[RIGHT], q.arms[RIGHT],
            "held right arm was jogged"
        );
        // Each commanded left joint's governed step stays within [0, commanded]:
        // same sign as the command, never larger, never reversed.
        for i in 0..ARM_DOF {
            let cmd = cand.arms[LEFT][i] - q.arms[LEFT][i];
            let gov = governed.arms[LEFT][i] - q.arms[LEFT][i];
            assert!(
                gov * cmd >= -1e-12 && gov.abs() <= cmd.abs() + 1e-12,
                "left joint {i}: governed step {gov} outside [0, {cmd}]"
            );
        }
    }

    #[test]
    fn tangential_motion_passes_unthrottled() {
        let mut g = governor(true);
        let q = drive_into_band(&mut g);
        // Build a step orthogonal to the distance gradient (purely tangential): it
        // does not change clearance, so the barrier must pass it unthrottled.
        let grad = governed_gradient(&g.model.gradient(&concat(&q)).expect("gradient"));
        let raw: [f64; GOV_DOF] = std::array::from_fn(|i| {
            if i < DUAL_DOF {
                ((i % 3) as f64 - 1.0) * 0.01
            } else {
                0.0
            }
        });
        let comp = dot(&raw, &grad) / dot(&grad, &grad);
        let tangential: [f64; GOV_DOF] = std::array::from_fn(|i| raw[i] - comp * grad[i]);
        let q16 = concat(&q);
        let cand = split(&std::array::from_fn(|i| q16[i] + tangential[i]));
        let governed = g.govern_along(&q, &cand, &q, NO_HANDS, NO_PATHS, DT);
        for i in 0..ARM_DOF {
            assert!(
                (governed.arms[LEFT][i] - cand.arms[LEFT][i]).abs() < 1e-9,
                "left tangential joint {i} was throttled"
            );
            assert!(
                (governed.arms[RIGHT][i] - cand.arms[RIGHT][i]).abs() < 1e-9,
                "right tangential joint {i} was throttled"
            );
        }
    }

    #[test]
    fn floor_holds_on_both_sides_of_the_scan_skip_boundary() {
        // The Lipschitz early-out skips the floor scan when the margin above
        // the floor exceeds the model's step bound. Engineer one closing step
        // whose bound sits just under that margin (skip may fire) and one just
        // over (the scan must run), and require the floor contract to hold on
        // both arms, so an off-by-margin or an underestimating bound cannot
        // silently reintroduce endpoint-trusting.
        let mut g = governor(true);
        let q = drive_into_band(&mut g);
        let d_now = distance(&mut g, &q);
        let margin = d_now - D_STOP;
        assert!(margin > 0.0, "setup: in band, above the stop");

        let prev16 = concat(&q);
        let toward16 = concat(&at(chase(&q.arms, &wrists_inward(1.5), 0.02)));
        let step16: [f64; GOV_DOF] = std::array::from_fn(|i| toward16[i] - prev16[i]);
        let bound = g.model.step_bound(&split(&step16));
        assert!(bound > 0.0, "setup: a closing step has a positive bound");

        for (scale, expect_skip) in [(0.9 * margin / bound, true), (1.1 * margin / bound, false)] {
            let target16: [f64; GOV_DOF] = std::array::from_fn(|i| prev16[i] + scale * step16[i]);
            // The two cases must actually straddle the skip predicate
            // (margin > bound of the scaled step), or a reshaped bound would
            // quietly turn this into a generic floor sweep.
            let scaled_bound = g.model.step_bound(&step_change(&prev16, &target16));
            assert_eq!(
                margin > scaled_bound,
                expect_skip,
                "scale {scale} does not straddle the skip predicate (margin {margin:.5}, bound {scaled_bound:.5})"
            );
            // No hold: this exercises the shared-segment skip predicate directly.
            match g.scan_to_floor(&prev16, &target16, &[false; GOV_DOF], d_now, DT) {
                Clip::Clear => {
                    // Whether cleared by the skip or by the scan, no point of
                    // the accepted segment may sit below the stop floor.
                    assert!(
                        segment_min(&mut g, &q, &split(&target16), 32) >= D_STOP - 1e-3,
                        "cleared segment dips below the stop at scale {scale}"
                    );
                }
                Clip::Clipped(p) => {
                    assert!(
                        distance(&mut g, &split(&p)) >= D_STOP - 1e-9,
                        "clipped point below the stop at scale {scale}"
                    );
                }
            }
        }
    }

    #[test]
    fn barrier_keeps_clearance_above_stop() {
        let mut g = governor(true);
        let target = wrists_inward(1.5);
        let mut q = at(home());
        let mut entered_band = false;
        for _ in 0..250 {
            let prev = q;
            let cand = at(chase(&prev.arms, &target, 0.02));
            q = g.govern_along(&prev, &cand, &prev, NO_HANDS, NO_PATHS, DT);
            let d = distance(&mut g, &q);
            entered_band |= d < D_SAFE;
            // The exact backstop holds the realized clearance at the floor, so the
            // stop distance is never breached on any tick.
            assert!(d >= D_STOP, "barrier breached: d={d:+.5}");
            // The whole realized path prev->governed, not just its endpoint, stays at
            // or above the floor (the step is small, so a coarse sweep resolves it).
            assert!(
                segment_min(&mut g, &prev, &q, 16) >= D_STOP - 1e-3,
                "the prev->governed path dipped below the stop"
            );
        }
        assert!(entered_band, "arms never approached into the band");
        // It should converge near the stop boundary, not stall far away.
        assert!(
            distance(&mut g, &q) < D_STOP + 4e-3,
            "did not settle near the stop distance"
        );
    }

    // The band is entered at whatever the always-on speed limiters allow, which
    // is well above the in-band allowance, so the floor has to hold for an
    // approach that arrives fast: the ramp shapes the crossing and the exact
    // scan is what guarantees it. The chase here is an order of magnitude
    // quicker than the one above.
    #[test]
    fn a_fast_approach_into_the_band_still_holds_the_floor() {
        let mut g = governor(true);
        let target = wrists_inward(1.5);
        let mut q = at(home());
        let mut crossed_fast = false;
        for _ in 0..250 {
            let prev = q;
            let d_prev = distance(&mut g, &prev);
            let cand = at(chase(&prev.arms, &target, 0.25));
            q = g.govern_along(&prev, &cand, &prev, NO_HANDS, NO_PATHS, DT);
            let d = distance(&mut g, &q);
            // What makes this a fast entry rather than a slower rerun: the tick
            // that crosses d_safe closes faster than the in-band allowance.
            crossed_fast |=
                d_prev > D_SAFE && d < D_SAFE && (d_prev - d) / DT > APPROACH_VELOCITY_AT_SAFE_M_S;
            assert!(d >= D_STOP, "barrier breached: d={d:+.5}");
            assert!(
                segment_min(&mut g, &prev, &q, 64) >= D_STOP - 1e-3,
                "the prev->governed path dipped below the stop"
            );
        }
        assert!(
            crossed_fast,
            "never crossed d_safe faster than the in-band allowance"
        );
    }

    /// Deterministic pseudo-random configurations, so a walk that finds
    /// something can be replayed from its seed.
    struct Lcg(u64);
    impl Lcg {
        fn next_f64(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
        }
        fn in_range(&mut self, lo: f64, hi: f64) -> f64 {
            lo + (hi - lo) * self.next_f64()
        }
        fn pose(&mut self) -> PerArm<JointVec, ARMS> {
            let mut one = || -> JointVec {
                [
                    self.in_range(-1.6, 1.6),
                    self.in_range(-1.6, 1.6),
                    self.in_range(-1.6, 1.6),
                    self.in_range(0.05, 2.2),
                    self.in_range(-1.2, 1.2),
                    self.in_range(-1.2, 1.2),
                    self.in_range(-1.2, 1.2),
                ]
            };
            PerArm::from_fn(|_| one())
        }
    }

    /// The floor scan proves its probes clear, not the space between them, so a
    /// realized path may dip this far under the floor before the next probe
    /// catches it. Sized from the measured worst case with headroom: at the
    /// shipped 5 mm stop it is a 5% erosion, and it is the residue the scan's
    /// probe spacing buys back only by spending queries per tick.
    const SCAN_PATH_RESIDUE_M: f64 = 2.5e-4;

    /// Whether a faster control loop is affordable. A jog is a speed, so a
    /// shorter period means a shorter segment and fewer probes per tick, while
    /// the budget shrinks in step: this reports which side wins. Run by hand:
    /// `cargo test --release control_rate_sweep -- --ignored --nocapture`
    #[test]
    #[ignore = "rate sweep, run by hand in release"]
    fn control_rate_sweep() {
        use std::time::Instant;

        /// The fastest joint-velocity limit the chase drives (J1/J2, rad/s), so
        /// each rate is measured at the longest segment it can be asked for.
        const J12_LIMIT_RAD_S: f64 = 16.754666;
        for rate_hz in [100.0_f64, 250.0, 500.0, 1000.0] {
            let dt = 1.0 / rate_hz;
            let budget_us = 1e6 / rate_hz;
            let mut g = v2_governor(true);
            let mut rng = Lcg(0x5eed_1729);
            let mut q = GovState::new(home(), PerArm::new([0.0, 0.0]));
            let mut target = rng.pose();
            let ticks = (rate_hz as usize) * 20;
            let mut times = Vec::with_capacity(ticks);
            for tick in 0..ticks {
                if tick % (ticks / 20) == 0 {
                    target = rng.pose();
                }
                let cand = GovState::new(chase(&q.arms, &target, J12_LIMIT_RAD_S * dt), q.grippers);
                let t0 = Instant::now();
                q = g.govern_along(&q, &cand, &q, NO_HANDS, NO_PATHS, dt);
                times.push(t0.elapsed().as_micros());
            }
            let over = times.iter().filter(|&&t| t as f64 > budget_us).count();
            times.sort_unstable();
            let pct = |p: usize| times[(times.len() - 1) * p / 100];
            println!(
                "TIMING rate {rate_hz:.0} Hz (budget {budget_us:.0} us): p50={} p95={} p99={} \
max={} us | over budget {over}/{}",
                pct(50),
                pct(95),
                pct(99),
                times[times.len() - 1],
                times.len()
            );
        }
    }

    /// Hand-run timing report (ignored in normal runs; timing asserts nothing):
    /// `cargo test --release governor_tick_timing_report -- --ignored --nocapture`
    #[test]
    #[ignore = "timing report, run by hand in release"]
    fn governor_tick_timing_report() {
        use std::time::Instant;

        let time_us = |label: &str, iters: u32, mut f: Box<dyn FnMut() + '_>| {
            let t0 = Instant::now();
            for _ in 0..iters {
                f();
            }
            let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            println!("TIMING {label}: {us:.1} us/call");
            us
        };

        // The raw queries.
        let far = concat(&at(home()));
        let mut g2 = v2_governor(true);
        time_us(
            "distance (far)",
            2000,
            Box::new(move || {
                g2.model.distance(&far).unwrap();
            }),
        );
        let near = concat(&at(wrists_inward(1.05)));
        let mut g3 = v2_governor(true);
        time_us(
            "distance (in band)",
            2000,
            Box::new(move || {
                g3.model.distance(&near).unwrap();
            }),
        );
        let mut g4 = v2_governor(true);
        time_us(
            "gradient (in band)",
            2000,
            Box::new(move || {
                g4.model.gradient(&near).map(|_| ()).unwrap();
            }),
        );

        // The speed limiters alone (no model).
        let hands = PerArm::new([
            Some(HandBasis::flat(srs_model::Jacobian::zeros())),
            Some(HandBasis::flat(srs_model::Jacobian::zeros())),
        ]);
        let prev = at(home());
        let mut cand = prev;
        cand.arms[LEFT][2] += 0.01;
        let step = Step::new(&prev, &cand).unwrap();
        let gl = governor(true);
        time_us(
            "speed limiters fold",
            20000,
            Box::new(move || {
                std::hint::black_box(gl.limit_speed(&step, &hands, DT));
            }),
        );

        // Whole ticks by regime. `closed` keeps the v2 home pose out of the
        // wide-gripper torso overlap, so "far apart" really is far apart; the
        // overlap gets its own regime at the end.
        let closed = |arms: PerArm<JointVec, ARMS>| GovState::new(arms, PerArm::new([0.0, 0.0]));
        let regimes: [(&str, GovState, GovState, GovState); 5] = [
            (
                "tick: far apart (skip)",
                closed(home()),
                closed(chase(&home(), &wrists_inward(0.4), 0.02)),
                closed(home()),
            ),
            (
                "tick: in-band approach",
                at(wrists_inward(1.05)),
                at(chase(&wrists_inward(1.05), &wrists_inward(1.5), 0.02)),
                at(wrists_inward(1.05)),
            ),
            (
                "tick: hold at the wall",
                at(wrists_inward(1.093)),
                at(chase(&wrists_inward(1.093), &wrists_inward(1.5), 0.02)),
                at(wrists_inward(1.093)),
            ),
            (
                "tick: tripwire latched",
                at(wrists_inward(1.05)),
                at(chase(&wrists_inward(1.05), &wrists_inward(1.5), 0.02)),
                at(wrists_inward(1.15)),
            ),
            (
                "tick: penetration escape",
                at(home()),
                at(chase(&home(), &wrists_inward(0.4), 0.02)),
                at(home()),
            ),
        ];
        // The disabled tick: parse + speed limiters + apply, no model at all.
        {
            let mut g = v2_governor(false);
            let prev = at(wrists_inward(1.05));
            let cand = at(chase(&wrists_inward(1.05), &wrists_inward(1.5), 0.02));
            time_us(
                "tick: governor disabled",
                20000,
                Box::new(move || {
                    std::hint::black_box(
                        g.govern_along(&prev, &cand, &prev, NO_HANDS, NO_PATHS, DT),
                    );
                }),
            );
        }
        // The planner's per-tick kinematics outside the governor, for the
        // whole-loop picture: the Jacobian a streamed tick hands out.
        {
            let arm = bundled_arm(V2, LEFT);
            let q = [0.1, -0.2, 0.3, 0.5, 0.1, -0.1, 0.2];
            time_us(
                "planner: jacobian at measured",
                5000,
                Box::new(move || {
                    std::hint::black_box(arm.at(&q).jacobian());
                }),
            );
        }
        // The exemption path stacks the most queries: parked at the wall,
        // one arm escaping (its solo scan must prove itself) while the other
        // keeps pushing (its clip bisects). Built from the live fixture
        // rather than a synthetic pose so the hold is actually granted.
        {
            let mut g = v2_governor(true);
            // Park AT the stop (not merely in-band): govern an approach until
            // it settles, so the pushing arm's clip and the escaping arm's
            // exemption both actually engage.
            let mut parked = at(wrists_inward(1.05));
            for _ in 0..250 {
                let cand = at(chase(&parked.arms, &wrists_inward(1.5), 0.02));
                parked = g.govern_along(&parked, &cand, &parked, NO_HANDS, NO_PATHS, DT);
            }
            let mut cand = parked;
            cand.arms[LEFT] = chase(&parked.arms, &home(), 0.02)[LEFT];
            cand.arms[RIGHT] = chase(&parked.arms, &wrists_inward(1.5), 0.02)[RIGHT];
            time_us(
                "tick: wall, one arm escaping (exemption)",
                300,
                Box::new(move || {
                    std::hint::black_box(
                        g.govern_along(&parked, &cand, &parked, NO_HANDS, NO_PATHS, DT),
                    );
                }),
            );
        }
        for (label, prev, cand, measured) in regimes {
            let mut g = v2_governor(true);
            time_us(
                label,
                500,
                Box::new(move || {
                    std::hint::black_box(
                        g.govern_along(&prev, &cand, &measured, NO_HANDS, NO_PATHS, DT),
                    );
                }),
            );
        }

        // The check of a joint path runs beside the control loop, on the
        // path checker's own model, and the tick goes on without it. A long
        // path of both arms, ten times from Home to the wrists folded in
        // toward each other and back, probes densely where it passes through
        // the band: the fold is the deepest of the wrists' folds, 0.05 rad
        // apart, that stays 3 mm clear of the stop.
        {
            let mut g = v2_governor(true);
            let mut checker = g.path_checker();
            let guard = g.guard_at(closed(home()));
            let fold = (0..=24)
                .map(|k| wrists_inward(1.2 - 0.05 * k as f64))
                .find(|arms| distance(&mut g, &closed(*arms)) > D_STOP + 0.003)
                .expect("a fold clear of the stop");
            assert!(
                distance(&mut g, &closed(fold)) < D_SAFE,
                "the fold passes through the band"
            );
            let waypoints: Vec<PerArm<JointVec, ARMS>> = std::iter::once(home())
                .chain((0..10).flat_map(|_| [fold, home()]))
                .collect();
            let path = path_through(&waypoints);
            let checked = checker.check_path(PathArms::Both, &guard, &path, &NO_STOP);
            assert!(checked.is_ok(), "the path runs whole: {checked:?}");
            println!(
                "TIMING path check: {:.1} rad of path through both arms' joints",
                path.length()
            );
            time_us(
                "path check: 20 legs of both arms into the band",
                20,
                Box::new(move || {
                    std::hint::black_box(
                        checker
                            .check_path(PathArms::Both, &guard, &path, &NO_STOP)
                            .is_ok(),
                    );
                }),
            );
        }

        // The judgment of the longest path a goal admits, as the coordinator
        // judges an execute_joint_path goal before the path plays: the same
        // legs of both arms into the band and back, as many as the
        // launcher's joint limits run within 60 s.
        {
            use crate::planner::{PathPlan, judge_path};
            use control_core::move_seconds::MAX_MOVE_DURATION_S;

            let mut g = v2_governor(true);
            let mut checker = g.path_checker();
            let guard = g.guard_at(closed(home()));
            let fold = (0..=24)
                .map(|k| wrists_inward(1.2 - 0.05 * k as f64))
                .find(|arms| distance(&mut g, &closed(*arms)) > D_STOP + 0.003)
                .expect("a fold clear of the stop");
            let arm_velocity = [
                16.754666, 16.754666, 5.445426, 5.445426, 20.943946, 20.943946, 20.943946,
            ];
            let plan_of = |legs: usize| {
                let waypoints = std::iter::once(home())
                    .chain((0..legs).map(|leg| if leg % 2 == 0 { fold } else { home() }))
                    .map(|arms| dual_joints(&arms))
                    .collect();
                PathPlan::through(
                    waypoints,
                    dual_joints(&PerArm::new([arm_velocity, arm_velocity])),
                    [5.0; DUAL_DOF],
                    std::time::Duration::ZERO,
                )
            };
            let legs = (1..)
                .take_while(|&legs| plan_of(legs).duration().as_secs_f64() <= MAX_MOVE_DURATION_S)
                .last()
                .expect("a leg runs within the ceiling");
            let plan = plan_of(legs);
            let judged = judge_path(
                &plan,
                PathArms::Both,
                &guard,
                &mut checker,
                &NO_STOP,
                Instant::now(),
            );
            assert!(judged.is_ok(), "the path runs whole: {judged:?}");
            println!(
                "TIMING judge_path: {legs} legs of both arms, {:.1} s at the launcher's limits",
                plan.duration().as_secs_f64()
            );
            time_us(
                "judge_path: the longest path a goal admits",
                5,
                Box::new(move || {
                    std::hint::black_box(
                        judge_path(
                            &plan,
                            PathArms::Both,
                            &guard,
                            &mut checker,
                            &NO_STOP,
                            Instant::now(),
                        )
                        .is_ok(),
                    );
                }),
            );
        }

        // The regimes above are steady states: each holds one pose pair, so the
        // step is small and the scan clears in a handful of probes. A jog does
        // neither. This walk commands a fresh pose every tick, so segments are
        // long enough to need their full probe density and the clip stage runs
        // its exemption machinery, which is where the tick's real tail lives.
        // Percentiles, not a mean: the deadline is missed by the tail, and the
        // tail is what a mean hides.
        //
        // Speeds are stated in rad/s and turned into a per-tick excursion here,
        // because that is the rate-independent quantity: the probe count a tick
        // pays is `speed * dt / MAX_PROBE_ARC_RAD`, so the same jog costs fewer
        // probes per tick on a faster loop (against a proportionally smaller
        // budget). The fastest entry is the shipped J1/J2 limit, the fastest
        // any joint is chased at; J3/J4 are clamped to their own lower limits
        // by `DofSpeed` before the scan sees them.
        for jog_rad_s in [2.0_f64, 5.0, 16.754666] {
            let chase_rad = jog_rad_s * DT;
            let mut g = v2_governor(true);
            let mut rng = Lcg(0x5eed_1729);
            let mut q = GovState::new(home(), PerArm::new([0.0, 0.0]));
            let mut target = rng.pose();
            let mut times = Vec::with_capacity(4000);
            for tick in 0..4000 {
                if tick % 150 == 0 {
                    target = rng.pose();
                }
                let cand = GovState::new(chase(&q.arms, &target, chase_rad), q.grippers);
                let t0 = Instant::now();
                q = g.govern_along(&q, &cand, &q, NO_HANDS, NO_PATHS, DT);
                times.push(t0.elapsed().as_micros());
            }
            times.sort_unstable();
            let pct = |p: usize| times[(times.len() - 1) * p / 100];
            let max = *times.last().expect("4000 ticks timed");
            println!(
                "TIMING jog {jog_rad_s:.1} rad/s ({chase_rad:.4} rad/tick at {:.0} Hz): \
                 p50={} p95={} p99={} max={} us -> {:.0} Hz ceiling",
                1.0 / DT,
                pct(50),
                pct(95),
                pct(99),
                max,
                1e6 / max as f64
            );
        }
    }

    /// Captured live (MuJoCo v2): wrists swept in with the grippers wide, parked
    /// against the stop with an open finger near the torso. An operator's
    /// "retreat" to a tucked pose from here is actually a closing command for
    /// the binding pair, and the governor refused it for 19 s straight.
    fn wedged_open_gripper_at_the_torso() -> GovState {
        GovState::new(
            PerArm::new([
                [-0.0743, -0.0735, 0.8353, 0.3973, 0.0009, -0.0074, 0.1502],
                [0.0682, 0.0724, -0.8067, 0.3973, 0.0006, 0.0076, -0.1422],
            ]),
            PerArm::new([1.0, 1.0]),
        )
    }

    /// The field wedge above is not a trap: the refused command was genuinely
    /// closing (a tucked "safe" pose swings the open fingers toward the
    /// torso), and both real escapes pass. Closing the grippers alone opens the
    /// binding gap immediately, and swinging the wrists outward with the grippers
    /// closing drives the whole configuration to clear air.
    #[test]
    fn the_open_gripper_torso_wedge_is_refused_but_never_a_trap() {
        let mut g = v2_governor(true);
        let wedge = wedged_open_gripper_at_the_torso();
        let d0 = distance(&mut g, &wedge);
        assert!(
            (0.0..D_SAFE).contains(&d0),
            "setup: the wedge parks inside the band, got {d0:+.6}"
        );

        // The escape that failed in the field: a tucked pose with the wrists
        // inward. It closes the torso-finger gap, so whatever the governor
        // passes must not breach the floor.
        let tucked = PerArm::new([
            [0.0, 0.0, 0.2, 0.5, 0.0, 0.0, 0.0],
            [0.0, 0.0, -0.2, 0.5, 0.0, 0.0, 0.0],
        ]);
        let mut q = wedge;
        for _ in 0..100 {
            let cand = GovState::new(chase(&q.arms, &tucked, 0.02), q.grippers);
            q = g.govern_along(&q, &cand, &q, NO_HANDS, NO_PATHS, DT);
            let d = distance(&mut g, &q);
            assert!(
                d >= d0.min(D_STOP) - 1e-9,
                "tucked escape breached: {d:+.6}"
            );
        }

        // Real escape 1: closing the grippers alone opens the binding gap.
        let rate = g.max_gripper_rate_frac_s();
        q = wedge;
        for _ in 0..200 {
            let cand = GovState::new(
                q.arms,
                PerArm::from_fn(|arm| rate_limited(q.grippers[arm], 0.0, rate, DT)),
            );
            q = g.govern_along(&q, &cand, &q, NO_HANDS, NO_PATHS, DT);
        }
        let grippers_closed = distance(&mut g, &q);
        assert!(
            grippers_closed > d0 + 0.005,
            "closing the grippers must open the torso gap materially: {grippers_closed:+.6}"
        );

        // Real escape 2, from where escape 1 leaves off: with the grippers closed
        // and the gap reopened, swinging the wrists outward reaches clear air.
        // (Sequencing matters: bundling the outward swing with the still-open
        // grippers is itself a closing command here, since the chase's first step
        // toward a distant pose sweeps the fingers through the torso.)
        let outward = PerArm::new([
            [0.0, 0.0, -0.4, 0.5, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.4, 0.5, 0.0, 0.0, 0.0],
        ]);
        for _ in 0..300 {
            let cand = GovState::new(chase(&q.arms, &outward, 0.02), q.grippers);
            q = g.govern_along(&q, &cand, &q, NO_HANDS, NO_PATHS, DT);
        }
        let out = distance(&mut g, &q);
        assert!(
            out >= D_SAFE,
            "the outward escape must reach clear air: {out:+.6}"
        );
    }

    /// Random-walk the governor the way an operator jogs it, and check every
    /// in-band tick against the invariants the whole design rests on:
    ///
    /// 1. the governed configuration never sits below the step floor;
    /// 2. the straight line the arms actually travel to reach it never dips
    ///    more than [`SCAN_PATH_RESIDUE_M`] under that floor;
    /// 3. a commanded step is never frozen outright while its own endpoint is
    ///    admissible, so no jog can be refused with somewhere to go.
    ///
    /// Invariant 2 is what caught the separating-arm exemption scanning a
    /// two-leg path the arms never travel; a scalar endpoint check cannot see
    /// that, so the path is sampled rather than assumed.
    #[test]
    fn the_realized_path_holds_the_floor_under_a_random_walk() {
        for model in [V1, V2] {
            let mut g = governor_for(model, true);
            let rate = g.max_gripper_rate_frac_s();
            let mut rng = Lcg(0x5EED_1234_ABCD_0001);
            let mut q = at(home());
            let mut target = q;
            let mut in_band = 0u32;
            let mut worst_dip = 0.0_f64;
            for k in 0..5_000 {
                // Re-aim periodically, so the walk both approaches and retreats
                // rather than parking on one wall.
                if k % 60 == 0 {
                    target = GovState::new(
                        rng.pose(),
                        PerArm::new([rng.in_range(0.0, 1.0), rng.in_range(0.0, 1.0)]),
                    );
                }
                let prev = q;
                let Some(d_prev) = g.distance_at(&concat(&prev)) else {
                    q = at(home());
                    continue;
                };
                let cand = GovState::new(
                    chase(&prev.arms, &target.arms, 0.02),
                    PerArm::from_fn(|arm| {
                        rate_limited(prev.grippers[arm], target.grippers[arm], rate, DT)
                    }),
                );
                q = g.govern_along(&prev, &cand, &prev, NO_HANDS, NO_PATHS, DT);
                if d_prev >= D_SAFE {
                    continue;
                }
                in_band += 1;
                let floor = if d_prev >= 0.0 {
                    d_prev.min(D_STOP)
                } else {
                    d_prev - RECOVERY_LOSS_M_PER_S * DT
                };

                let d_governed = g.distance_at(&concat(&q)).unwrap_or(f64::NEG_INFINITY);
                assert!(
                    d_governed >= floor - 1e-9,
                    "{model} k={k}: governed below the floor, {d_governed:+.6} < {floor:+.6}"
                );

                worst_dip = worst_dip.max(floor - segment_min(&mut g, &prev, &q, 16));

                let moved: f64 = (0..GOV_DOF)
                    .map(|i| (concat(&q)[i] - concat(&prev)[i]).abs())
                    .fold(0.0, f64::max);
                let commanded: f64 = (0..GOV_DOF)
                    .map(|i| (concat(&cand)[i] - concat(&prev)[i]).abs())
                    .fold(0.0, f64::max);
                let d_cand = g.distance_at(&concat(&cand)).unwrap_or(f64::NEG_INFINITY);
                assert!(
                    moved > 0.0 || commanded <= 1e-12 || d_cand < floor,
                    "{model} k={k}: frozen with a way out, d_cand={d_cand:+.6} floor={floor:+.6}"
                );
            }
            assert!(
                in_band > 1_000,
                "{model}: the walk barely entered the band ({in_band} ticks); it proves nothing"
            );
            assert!(
                worst_dip <= SCAN_PATH_RESIDUE_M,
                "{model}: the realized path dipped {worst_dip:.6} m under the floor, over the {SCAN_PATH_RESIDUE_M:.6} m scan residue"
            );
        }
    }

    /// An operator who opens the grippers with the arms down and tucked drives a
    /// fully-splayed finger into the torso proxy. What must hold is that the
    /// governor never makes that overlap a trap: two independent escapes work.
    ///
    /// The overlap is *constructed* rather than read off a fixed pose. How deep
    /// any given configuration sits inside the proxy depends on how tightly the
    /// collision meshes are fitted, which is a property of the model and not of
    /// this invariant, so the test bisects to a definite overlap and proves the
    /// escapes from there. Pinning a pose instead makes this test silently stop
    /// exercising its own escapes the day the fit changes.
    #[test]
    fn a_wide_gripper_overlapping_the_torso_is_never_a_trap() {
        let mut g = v2_governor(true);
        let wide = GovState::new(home(), PerArm::new([1.0, 1.0]));
        // Tucking the shoulders swings the splayed fingers into the torso; stop
        // short of the depth where a whole link, not a finger, becomes nearest.
        let tucked = GovState::new(
            {
                let mut arms = home();
                arms[LEFT][1] = 0.1;
                arms[RIGHT][1] = 0.1;
                arms
            },
            PerArm::new([1.0, 1.0]),
        );
        let overlapped = config_at_distance(&mut g, &wide, &tucked, -0.003);
        let d0 = distance(&mut g, &overlapped);
        assert!(
            d0 < 0.0,
            "setup: the constructed pose should overlap, got {d0:+.6}"
        );
        let pair = g.proximity(&overlapped).expect("a nearest pair");
        let names = format!("{} <-> {}", pair.link_a, pair.link_b);
        assert!(
            names.contains("body") && names.contains("ee_link"),
            "setup: the overlap should be a finger against the torso, got {names}"
        );

        // Closing the grippers is the direct way out, and it must not be refused.
        let rate = g.max_gripper_rate_frac_s();
        let mut q = overlapped;
        for _ in 0..200 {
            let cand = GovState::new(
                q.arms,
                PerArm::from_fn(|arm| rate_limited(q.grippers[arm], 0.0, rate, DT)),
            );
            q = g.govern_along(&q, &cand, &q, NO_HANDS, NO_PATHS, DT);
        }
        assert!(
            distance(&mut g, &q) > 0.0,
            "closing the grippers must clear the torso overlap"
        );

        // So is swinging the arms out with the grippers left wide.
        let mut q = overlapped;
        let mut out = home();
        out[LEFT][1] = -0.6;
        out[RIGHT][1] = 0.6;
        for _ in 0..200 {
            let cand = GovState::new(chase(&q.arms, &out, 0.02), q.grippers);
            q = g.govern_along(&q, &cand, &q, NO_HANDS, NO_PATHS, DT);
        }
        assert!(
            distance(&mut g, &q) > 0.0,
            "swinging the arms clear must also resolve the overlap"
        );
    }

    #[test]
    fn outside_band_large_jump_is_floored() {
        let mut g = governor(true);
        // Start clear (outside the band) and command a single oversized step that
        // would vault straight past the stop floor in one tick. The outside-band
        // fast path must still run the backstop and retract to the floor.
        let start = at(home());
        assert!(
            distance(&mut g, &start) >= D_SAFE,
            "start should sit outside the band"
        );
        let deep = at(wrists_inward(1.5));
        assert!(
            distance(&mut g, &deep) < D_STOP,
            "target should be past the stop floor"
        );
        let governed = g.govern_along(&start, &deep, &start, NO_HANDS, NO_PATHS, DT);
        assert_ne!(governed, deep, "oversized step passed unfloored");
        assert!(
            distance(&mut g, &governed) >= D_STOP,
            "large jump breached the stop floor"
        );
    }

    #[test]
    fn an_invalid_tick_period_holds_prev() {
        let mut g = governor(true);
        let prev = at(home());
        let cand = at(wrists_inward(0.4));
        for dt in [0.0, -0.01, f64::NAN, f64::INFINITY] {
            assert_eq!(
                g.govern_along(&prev, &cand, &prev, NO_HANDS, NO_PATHS, dt),
                prev,
                "dt={dt} must hold"
            );
            assert_eq!(g.guard(), Guard::Stopped);
        }
        // A valid tick immediately after is unaffected.
        assert_eq!(
            g.govern_along(&prev, &cand, &prev, NO_HANDS, NO_PATHS, DT),
            cand
        );
    }

    #[test]
    fn non_finite_candidate_holds_prev() {
        let mut g = governor(true);
        let prev = at(home());
        let mut bad = at(wrists_inward(0.2));
        bad.arms[LEFT][0] = f64::NAN;
        // Enabled: the up-front guard holds prev rather than steering on NaN.
        assert_eq!(
            g.govern_along(&prev, &bad, &prev, NO_HANDS, NO_PATHS, DT),
            prev
        );
        assert_eq!(g.guard(), Guard::Stopped, "a fault hold reads stopped");
        // A non-finite OPENING is the same class of upstream glitch.
        let mut bad_opening = at(wrists_inward(0.2));
        bad_opening.grippers[LEFT] = f64::NAN;
        assert_eq!(
            g.govern_along(&prev, &bad_opening, &prev, NO_HANDS, NO_PATHS, DT),
            prev
        );
        // Disabled fast path: still never passes a non-finite candidate through.
        g.set_enabled(false);
        assert_eq!(
            g.govern_along(&prev, &bad, &prev, NO_HANDS, NO_PATHS, DT),
            prev
        );
    }

    #[test]
    fn set_enabled_toggles_barrier() {
        let mut g = governor(true);
        // An in-band closing step is throttled when enabled, passed when disabled.
        let near = at(wrists_inward(1.0));
        let closer = at(wrists_inward(1.3));
        assert!(
            distance(&mut g, &near) < D_SAFE,
            "near pose should be in the band"
        );
        assert_ne!(
            g.govern_along(&near, &closer, &near, NO_HANDS, NO_PATHS, DT),
            closer
        );
        assert_ne!(
            g.guard(),
            Guard::Clear,
            "a limited step must read restricted"
        );
        g.set_enabled(false);
        assert_eq!(
            g.govern_along(&near, &closer, &near, NO_HANDS, NO_PATHS, DT),
            closer
        );
        assert_eq!(g.guard(), Guard::Clear, "disabling resets the readout");
    }

    /// Blends the segment from `lo_pose` to `hi_pose` and returns the
    /// configuration where the real clearance first falls to `target`: a
    /// measured pose at a chosen clearance, for the scenarios whose setup needs
    /// one.
    ///
    /// Searching is a scan, and only the refinement is a bisection. Clearance
    /// along a joint-space segment is not monotone (a finger sweeps through the
    /// other arm and back out, so both endpoints can sit above a target an
    /// interior stretch dips below), and a bisection handed the whole segment
    /// is not a search at all: it only converges on a crossing when the
    /// midpoints it happens to pick straddle one, and it steps over anything
    /// narrower. The scan states its resolution instead of leaving it to that
    /// accident, and the bisection then runs inside a bracket it was given
    /// rather than one it assumed.
    const CROSSING_SCAN_STEPS: usize = 256;

    fn config_at_distance(
        g: &mut Governor,
        lo_pose: &GovState,
        hi_pose: &GovState,
        target: f64,
    ) -> GovState {
        let lo = concat(lo_pose);
        let hi = concat(hi_pose);
        let point_at = |t: f64| split(&std::array::from_fn(|i| lo[i] + t * (hi[i] - lo[i])));
        // Walk the segment for the first adjacent pair straddling the target.
        // Anything thinner than one scan cell is invisible to this, which is
        // what the resolution above buys and the panic below reports.
        let cell = 1.0 / CROSSING_SCAN_STEPS as f64;
        let mut left = (0.0_f64, distance(g, &point_at(0.0)));
        let bracket = (1..=CROSSING_SCAN_STEPS).find_map(|k| {
            let right = (k as f64 * cell, distance(g, &point_at(k as f64 * cell)));
            let straddles = left.1 >= target && right.1 < target;
            let found = straddles.then_some((left.0, right.0));
            left = right;
            found
        });
        let Some((mut a, mut b)) = bracket else {
            panic!(
                "config_at_distance found no crossing of {target:+.6} at {CROSSING_SCAN_STEPS} \
                 steps: endpoints are {:+.6} and {:+.6}",
                distance(g, lo_pose),
                distance(g, hi_pose)
            );
        };
        for _ in 0..50 {
            let m = 0.5 * (a + b);
            if distance(g, &point_at(m)) >= target {
                a = m
            } else {
                b = m
            }
        }
        point_at(a)
    }

    /// The fixture builder's own guard, both ways round. Every collision
    /// scenario's setup rests on it, so it has to find an interior crossing its
    /// endpoints do not reveal, and it has to fail loudly rather than hand back
    /// an endpoint at some unrelated clearance when there is none to find.
    #[test]
    fn config_at_distance_finds_a_crossing_neither_endpoint_reveals() {
        let mut g = v2_governor(true);
        let arms = finger_into_other_arm();
        let (shut, wide) = (
            GovState::new(arms, PerArm::new([0.0, 0.0])),
            GovState::new(arms, PerArm::new([1.0, 0.0])),
        );
        // The finger sweeps through the other arm and back out, so the dip is
        // strictly interior: a bisection over the whole segment can miss it.
        let target = 0.5 * MONITOR_TRIP_FRACTION * D_STOP;
        assert!(
            distance(&mut g, &shut) > target && distance(&mut g, &wide) > target,
            "setup: both ends must sit above the target for this to mean anything"
        );
        let found = config_at_distance(&mut g, &shut, &wide, target);
        assert!(
            (distance(&mut g, &found) - target).abs() < 1e-6,
            "the scan should land on the target, got {:+.6}",
            distance(&mut g, &found)
        );
    }

    #[test]
    #[should_panic(expected = "found no crossing")]
    fn config_at_distance_refuses_a_segment_that_never_crosses() {
        let mut g = v2_governor(true);
        let clear = at(home());
        let also_clear = at(wrists_inward(0.1));
        assert!(
            distance(&mut g, &clear) > 0.0 && distance(&mut g, &also_clear) > 0.0,
            "setup: both poses are clear, so no point between them overlaps"
        );
        config_at_distance(&mut g, &clear, &also_clear, -0.05);
    }

    #[test]
    fn monitor_always_allows_separation_when_measured_breaches() {
        let mut g = governor(true);
        // The MEASURED arms are past the monitor floor (a real near-collision). A
        // command that opens the gap must ALWAYS pass: the operator can never be
        // trapped inside a near-collision, even while the monitor is tripped.
        let measured = at(wrists_inward(2.0));
        assert!(
            distance(&mut g, &measured) < MONITOR_TRIP_FRACTION * D_STOP,
            "measured pose must breach the monitor floor"
        );
        let prev = measured;
        let retreat = at(wrists_inward(1.4)); // a more-open configuration
        assert!(
            distance(&mut g, &retreat) > distance(&mut g, &measured),
            "retreat opens the gap"
        );
        let governed = g.govern_along(&prev, &retreat, &measured, NO_HANDS, NO_PATHS, DT);
        assert_ne!(
            governed, prev,
            "separation was blocked while the monitor was tripped"
        );
        assert!(
            distance(&mut g, &governed) > distance(&mut g, &measured),
            "the governed step did not open the gap"
        );
    }

    /// The left shoulder swung in is a deep self-collision; interpolating home toward
    /// it gives configurations at any chosen clearance for the monitor tests.
    fn deep_collision() -> GovState {
        let mut p = at(home());
        p.arms[LEFT][1] = 1.4;
        p
    }

    #[test]
    fn barrier_frees_a_retreating_arm_while_the_other_pushes() {
        // The field scenario at the BARRIER (monitor untripped): parked in the
        // band, one operator keeps pushing an arm in (its solo motion closes
        // past the stop floor) while the other retreats (its solo motion
        // opens). The shared-segment clip retracts both arms to the same
        // parameter; the separating-arm hold must let the retreating arm move
        // its full commanded step while the pushing arm is held at the floor.
        // The retreating arm parks deeper than the pushing one, so its finger
        // alone binds the clearance and its retreat opens it. Either arm can
        // be the one retreating.
        for (pushing, retreating) in [(LEFT, RIGHT), (RIGHT, LEFT)] {
            let retreating_name = LIMBS.arm_name(retreating);
            let mut g = governor(true);
            let mut parked = wrists_inward(0.6);
            parked[pushing] = wrists_inward(0.55)[pushing];
            let q = at(parked);
            let d_wall = distance(&mut g, &q);
            assert!(
                (D_STOP..D_SAFE).contains(&d_wall),
                "setup: parked in the band, got {d_wall:+.5}"
            );
            // `q` with the joints of `arm` at `joints`.
            let with = |arm: ArmId, joints: JointVec| {
                let mut arms = q.arms;
                arms[arm] = joints;
                GovState::new(arms, q.grippers)
            };
            let pushed = chase(&q.arms, &wrists_inward(1.6), 0.2)[pushing];
            let pulled = chase(&q.arms, &home(), 0.05)[retreating];
            assert!(
                distance(&mut g, &with(pushing, pushed)) < D_STOP,
                "setup: the push alone closes past the stop floor"
            );
            let solo_retreat = distance(&mut g, &with(retreating, pulled));
            assert!(
                solo_retreat > d_wall + 1e-3,
                "setup: the {retreating_name} retreat alone opens the clearance, got {solo_retreat:+.5}"
            );

            let mut commanded = q.arms;
            commanded[pushing] = pushed;
            commanded[retreating] = pulled;
            let governed = g.govern_along(
                &q,
                &GovState::new(commanded, q.grippers),
                &q,
                NO_HANDS,
                NO_PATHS,
                DT,
            );
            assert!(
                distance(&mut g, &governed) >= D_STOP - 1e-6,
                "the governed step breached the stop floor, {retreating_name} retreating"
            );
            // The shared clip alone would cut the retreat with the push.
            let opened = distance(&mut g, &with(retreating, governed.arms[retreating]));
            assert!(
                opened >= d_wall + 0.9 * (solo_retreat - d_wall),
                "the {retreating_name} retreat was cut short: opened to {opened:+.5} of solo \
                 {solo_retreat:+.5} from wall {d_wall:+.5}"
            );
        }
    }

    #[test]
    fn monitor_frees_a_retreating_arm_while_the_other_pushes() {
        // The field scenario: with the monitor tripped, one operator keeps
        // pushing arm A into the breach while the other retreats arm B. The
        // joint candidate closes (A dominates), but B's own motion opens the
        // real gap, so the per-arm gate must hold A and let B escape; a
        // whole-candidate hold would freeze B for as long as A pushes.
        let mut g = governor(true);
        // A shallow breach (positive clearance under the trip floor) keeps the
        // distance field smooth, and this asymmetric converging pose binds a
        // CROSS-ARM pair, so both arms' motion genuinely moves the gap (a
        // torso-bound pair would make the retreating arm irrelevant).
        let deep = at(PerArm::new([
            [0.0, 0.0, 1.15, 0.4, 0.1, 0.0, 0.2],
            [0.0, 0.0, -1.25, 0.4, -0.1, 0.1, 0.0],
        ]));
        assert!(
            distance(&mut g, &deep) < 0.5 * MONITOR_TRIP_FRACTION * D_STOP,
            "setup: the deep pose must pass the breach target"
        );
        let measured = config_at_distance(
            &mut g,
            &at(home()),
            &deep,
            0.5 * MONITOR_TRIP_FRACTION * D_STOP,
        );
        let d_measured = distance(&mut g, &measured);
        assert!(
            d_measured < MONITOR_TRIP_FRACTION * D_STOP,
            "setup: measured pose must breach the monitor floor"
        );
        let prev = measured;
        // Find a push/pull step pair where the joint candidate closes (the push
        // dominates) while the retreating arm alone opens: the mixed case the
        // per-arm gate exists for.
        let mut found = None;
        for (push_step, pull_step) in [(0.05, 0.01), (0.1, 0.01), (0.15, 0.02), (0.2, 0.02)] {
            let push = chase(&measured.arms, &deep.arms, push_step);
            let pull = chase(&measured.arms, &home(), pull_step);
            let cand = GovState::new(PerArm::new([push[LEFT], pull[RIGHT]]), measured.grippers);
            let solo_right = GovState::new(
                PerArm::new([prev.arms[LEFT], cand.arms[RIGHT]]),
                measured.grippers,
            );
            let solo_left = GovState::new(
                PerArm::new([cand.arms[LEFT], prev.arms[RIGHT]]),
                measured.grippers,
            );
            if distance(&mut g, &cand) <= d_measured
                && distance(&mut g, &solo_right) > d_measured
                && distance(&mut g, &solo_left) <= d_measured
            {
                found = Some(cand);
                break;
            }
        }
        let cand = found.expect("setup: some push/pull pair produces the mixed case");

        let governed = g.govern_along(&prev, &cand, &measured, NO_HANDS, NO_PATHS, DT);
        assert_eq!(
            governed.arms[LEFT], prev.arms[LEFT],
            "the pushing arm must be held"
        );
        assert_ne!(
            governed.arms[RIGHT], prev.arms[RIGHT],
            "the retreating arm was frozen"
        );
        assert!(
            distance(&mut g, &governed) > d_measured,
            "the freed motion must open the real gap"
        );
    }

    #[test]
    fn monitor_holds_a_closing_command_when_measured_breaches() {
        let mut g = governor(true);
        // Same breach, but the command would close the gap further: that is held.
        let deep = deep_collision();
        assert!(
            distance(&mut g, &deep) < 0.0,
            "deep pose must be in penetration"
        );
        let measured = config_at_distance(
            &mut g,
            &at(home()),
            &deep,
            0.5 * MONITOR_TRIP_FRACTION * D_STOP,
        );
        assert!(
            distance(&mut g, &measured) < MONITOR_TRIP_FRACTION * D_STOP,
            "measured must breach the floor"
        );
        let prev = measured;
        // `deep` is more closed than the measured pose: a closing command, held at prev.
        assert!(
            distance(&mut g, &deep) < distance(&mut g, &measured),
            "deep is a closing command"
        );
        assert_eq!(
            g.govern_along(&prev, &deep, &measured, NO_HANDS, NO_PATHS, DT),
            prev,
            "a closing command was not held on a measured breach"
        );
    }

    #[test]
    fn monitor_judges_closing_in_the_commanded_space_under_a_tracking_offset() {
        let mut g = governor(true);
        // A systematic tracking offset: the measured arms breach the monitor
        // floor while the commanded setpoints still read ~15 mm clear. Judged
        // against the measured clearance (across spaces), every
        // velocity-limited closing candidate would read as "opening" (~15 mm vs
        // ~2 mm) and pass; judged in the commanded space, a candidate that
        // closes on the held setpoint is held.
        let deep = deep_collision();
        let measured = config_at_distance(
            &mut g,
            &at(home()),
            &deep,
            0.5 * MONITOR_TRIP_FRACTION * D_STOP,
        );
        let prev = config_at_distance(&mut g, &at(home()), &deep, 0.015);
        let cand = at(chase(&prev.arms, &deep.arms, 0.02));
        assert!(
            distance(&mut g, &cand) < distance(&mut g, &prev),
            "setup: the candidate closes on the held setpoint"
        );
        assert_eq!(
            g.govern_along(&prev, &cand, &measured, NO_HANDS, NO_PATHS, DT),
            prev,
            "a closing command passed the tripped monitor under a tracking offset"
        );
        // The escape is still free under the same offset: opening on the held
        // setpoint passes even though its clearance is far above the measured.
        let retreat = at(chase(&prev.arms, &home(), 0.02));
        assert!(
            distance(&mut g, &retreat) > distance(&mut g, &prev),
            "setup: the retreat opens on the held setpoint"
        );
        assert_ne!(
            g.govern_along(&prev, &retreat, &measured, NO_HANDS, NO_PATHS, DT),
            prev,
            "a separating command was frozen by the cross-space baseline"
        );
    }

    #[test]
    fn monitor_inert_under_good_tracking() {
        let mut g = governor(true);
        // Measured == commanded (perfect tracking), far apart: the monitor never
        // trips and the commanded step passes as it would without it.
        let prev = at(home());
        let cand = at(wrists_inward(0.2));
        assert!(
            distance(&mut g, &prev) >= D_SAFE,
            "precondition: home sits outside the band"
        );
        assert_eq!(
            g.govern_along(&prev, &cand, &prev, NO_HANDS, NO_PATHS, DT),
            cand,
            "monitor tripped under good tracking"
        );
    }

    #[test]
    fn monitor_hysteresis_holds_a_closing_command_until_recovered_past_d_stop() {
        let mut g = governor(true);
        // `deep` is a closing command vs every measured pose below, so the monitor's
        // hold, not a separation pass, is what is under test.
        let deep = deep_collision();
        let prev = at(home());
        let breaching = config_at_distance(
            &mut g,
            &at(home()),
            &deep,
            0.5 * MONITOR_TRIP_FRACTION * D_STOP,
        );
        assert!(distance(&mut g, &breaching) < MONITOR_TRIP_FRACTION * D_STOP);

        // A measured pose whose real clearance sits inside the hysteresis band
        // [trip floor, d_stop): below the commanded stop but above the trip floor.
        let in_band = config_at_distance(
            &mut g,
            &at(home()),
            &deep,
            0.5 * (MONITOR_TRIP_FRACTION * D_STOP + D_STOP),
        );
        assert!(
            (MONITOR_TRIP_FRACTION * D_STOP..D_STOP).contains(&distance(&mut g, &in_band)),
            "setup: in_band not in the hysteresis band"
        );

        // Breach trips the latch: the closing command is held at prev.
        assert_eq!(
            g.govern_along(&prev, &deep, &breaching, NO_HANDS, NO_PATHS, DT),
            prev,
            "closing command not held on a breach"
        );
        // In-band measurement (above the trip floor, below d_stop): still held (hysteresis).
        assert_eq!(
            g.govern_along(&prev, &deep, &in_band, NO_HANDS, NO_PATHS, DT),
            prev,
            "released before recovering past d_stop"
        );
        // Recovered past d_stop: the latch releases, so the command is governed
        // normally (clipped toward the floor), not force-held at prev.
        assert_ne!(
            g.govern_along(&prev, &deep, &at(home()), NO_HANDS, NO_PATHS, DT),
            prev,
            "did not release after recovery"
        );
        // The release must actually clear the LATCH, not just pass this call: a
        // later in-band measurement (inside the hysteresis band) must be judged
        // from the untripped threshold and not re-hold. A latch stuck set would
        // force-hold here forever.
        assert_ne!(
            g.govern_along(&prev, &deep, &in_band, NO_HANDS, NO_PATHS, DT),
            prev,
            "the latch did not clear on recovery"
        );
    }

    #[test]
    fn monitor_inert_when_disabled() {
        let mut g = governor(false);
        // Tied to the operator toggle: disabled is passthrough even though the
        // measured arms breach the floor.
        let cand = at(wrists_inward(0.2));
        let breaching = at(wrists_inward(2.0));
        assert_eq!(
            g.govern_along(&at(home()), &cand, &breaching, NO_HANDS, NO_PATHS, DT),
            cand
        );
    }

    #[test]
    fn monitor_defers_when_the_measured_query_fails_so_separation_is_never_blocked() {
        let mut g = governor(true);
        // A non-finite measured state makes the distance query fail. The monitor must
        // not hold (which would block escape); it defers to the main governing, so the
        // command is never force-held at prev.
        let prev = at(home());
        let cand = at(wrists_inward(0.2));
        let mut measured = at(home());
        measured.arms[LEFT][0] = f64::NAN;
        assert_eq!(
            g.govern_along(&prev, &cand, &measured, NO_HANDS, NO_PATHS, DT),
            cand,
            "monitor blocked a command on a failed measured query"
        );
    }

    #[test]
    fn monitor_does_not_trip_from_clear_on_an_in_band_measurement() {
        let mut g = governor(true);
        // Hysteresis asymmetry: from an untripped state the trip threshold is the trip
        // floor, not d_stop, so a measurement in [trip floor, d_stop) must NOT trip. A
        // closing command is then governed normally, not force-held at prev.
        let deep = deep_collision();
        let in_band = config_at_distance(
            &mut g,
            &at(home()),
            &deep,
            0.5 * (MONITOR_TRIP_FRACTION * D_STOP + D_STOP),
        );
        assert!(
            (MONITOR_TRIP_FRACTION * D_STOP..D_STOP).contains(&distance(&mut g, &in_band)),
            "setup: in_band not in the hysteresis band"
        );
        assert_ne!(
            g.govern_along(&at(home()), &deep, &in_band, NO_HANDS, NO_PATHS, DT),
            at(home()),
            "an in-band measurement tripped from a clear state"
        );
    }

    #[test]
    fn a_penetrated_arm_can_still_drive_out_when_the_way_out_dips_deeper() {
        // Field repro (MuJoCo v2): with the wrists swept in, the arms sat
        // interpenetrating and every escape command was refused, because the
        // way out sweeps DEEPER before it separates and the floor scan rejected
        // the whole segment on every tick. The operator's only recourse was to
        // switch the governor off, which is the worst moment to have no guard.
        //
        // `wrists_inward` has exactly that shape: t = 1.20 is a local clearance
        // maximum inside a penetrating pocket, so retreating toward home makes
        // the clearance worse before it makes it better.
        let mut g = v2_governor(true);
        let trapped = at(wrists_inward(1.20));
        let d0 = distance(&mut g, &trapped);
        assert!(d0 < 0.0, "setup: the repro pose must overlap, got {d0:+.5}");
        let backed_off = distance(&mut g, &at(wrists_inward(1.15)));
        assert!(
            backed_off < d0,
            "setup: retreating must dip deeper first ({backed_off:+.5} vs {d0:+.5})"
        );

        // One velocity-limited tick toward home must not be frozen.
        let one = at(chase(&trapped.arms, &home(), 0.02));
        let governed = g.govern_along(&trapped, &one, &trapped, NO_HANDS, NO_PATHS, DT);
        assert_ne!(
            governed, trapped,
            "escape frozen: a penetrated arm must never be trapped by the governor"
        );

        // And driving out must actually work: the operator reaches clear air.
        let mut state = trapped;
        let budget = RECOVERY_LOSS_M_PER_S * DT + 1e-6;
        for _ in 0..400 {
            let before = distance(&mut g, &state);
            let cand = GovState::new(chase(&state.arms, &home(), 0.02), state.grippers);
            state = g.govern_along(&state, &cand, &state, NO_HANDS, NO_PATHS, DT);
            let after = distance(&mut g, &state);
            assert!(
                after >= before - budget,
                "recovery gave up {:.5} m in one tick, over the {budget:.5} m budget",
                before - after
            );
        }
        let out = distance(&mut g, &state);
        assert!(
            out > 0.0,
            "the operator could not drive out of the collision: d={out:+.5}"
        );
    }

    #[test]
    fn each_governed_dof_belongs_to_the_arm_concat_packs_it_from() {
        let marked = GovState::new(
            PerArm::new([[1.0; ARM_DOF], [-1.0; ARM_DOF]]),
            PerArm::new([1.0, -1.0]),
        );
        for (i, value) in concat(&marked).into_iter().enumerate() {
            let packed_from = if value > 0.0 { LEFT } else { RIGHT };
            assert_eq!(dof_arm(i), packed_from, "governed DOF {i}");
        }
    }

    #[test]
    fn concat_split_round_trip() {
        let state = GovState::new(
            PerArm::new([
                [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
                [8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0],
            ]),
            PerArm::new([0.25, 0.75]),
        );
        assert_eq!(split(&concat(&state)), state);
        let flat: [f64; GOV_DOF] = std::array::from_fn(|i| i as f64);
        assert_eq!(concat(&split(&flat)), flat);
    }

    /// Minimum clearance sampled along the straight segment `prev`->`cand`.
    fn segment_min(g: &mut Governor, prev: &GovState, cand: &GovState, n: usize) -> f64 {
        let p = concat(prev);
        let c = concat(cand);
        let mut m = f64::INFINITY;
        for i in 0..=n {
            let t = i as f64 / n as f64;
            m = m.min(distance(
                g,
                &split(&std::array::from_fn(|j| p[j] + t * (c[j] - p[j]))),
            ));
        }
        m
    }

    #[test]
    fn outside_band_segment_is_scanned_even_when_both_ends_are_clear() {
        let mut g = governor(true);
        // Bimanual distance is not monotone along a joint-space segment, and the
        // governor must not trust the endpoints even when both are clear of the band.
        // Sweeping the left shoulder (j1) swings the left arm around the right one:
        // from home the clearance dives into deep penetration near j1=1.4 and
        // resurfaces by j1~3.15. So home and a far shoulder angle are both clear of
        // d_safe, yet the straight segment between them crosses well below the stop.
        let prev = at(home());
        let cand = {
            let mut p = at(home());
            p.arms[LEFT][1] = 3.2;
            p
        };
        assert!(
            distance(&mut g, &prev) >= D_SAFE,
            "home end is clear of the band"
        );
        assert!(
            distance(&mut g, &cand) >= D_SAFE,
            "far-shoulder end is clear of the band"
        );
        assert!(
            segment_min(&mut g, &prev, &cand, 128) < D_STOP,
            "the segment dips below the stop"
        );

        // Trusting the (clear) endpoints would pass `cand` through; the segment scan
        // must clip it to a setpoint that is itself clear of the stop.
        let governed = g.govern_along(&prev, &cand, &prev, NO_HANDS, NO_PATHS, DT);
        assert_ne!(
            governed, cand,
            "a clear-ended segment with a sub-stop interior was passed unclipped"
        );
        assert!(
            distance(&mut g, &governed) >= D_STOP - 1e-6,
            "the clipped setpoint is below the stop"
        );
    }

    // --- Gripper scenarios (v2, whose fingers travel the farthest) -----------
    //
    // The grippers are ordinary governed DOF, so every arm guarantee above
    // already applies to them; these pin the finger-specific geometry paths:
    // opening into the other arm, bilateral grippers sharing one clearance,
    // closing as separation, and the monitor judging measured fingers.

    /// A wrists-inward v2 pose whose left finger sweeps toward the right palm as
    /// the gripper opens: with the grippers closed the palms are ~23 mm clear, fully open
    /// the finger penetrates. The gripper scenarios open into it.
    fn finger_into_other_arm() -> PerArm<JointVec, ARMS> {
        PerArm::new([
            [0.0, 0.0, 0.6, 0.4, -0.4, 0.4, -0.4],
            [0.0, 0.0, -0.6, 0.4, 0.0, 0.0, 0.0],
        ])
    }

    /// Drive `start` toward `target` through the governor tick by tick with
    /// velocity-limited candidates (arms and grippers alike), asserting the
    /// realized clearance never crosses the stop floor on any tick; measured
    /// tracks commanded (perfect tracking). Returns the settled state.
    fn drive(g: &mut Governor, start: GovState, target: &GovState, ticks: usize) -> GovState {
        let rate = g.max_gripper_rate_frac_s();
        let chase_frac = |from: f64, to: f64| rate_limited(from, to, rate, DT);
        let mut s = start;
        for _ in 0..ticks {
            let cand = GovState::new(
                chase(&s.arms, &target.arms, 0.02),
                PerArm::from_fn(|arm| chase_frac(s.grippers[arm], target.grippers[arm])),
            );
            s = g.govern_along(&s, &cand, &s, NO_HANDS, NO_PATHS, DT);
            let d = distance(g, &s);
            assert!(d >= D_STOP - 1e-9, "floor breached mid-drive: d={d:+.6}");
        }
        s
    }

    #[test]
    fn gripper_opening_into_the_other_arm_settles_at_the_stop() {
        let mut g = v2_governor(true);
        let arms = finger_into_other_arm();
        let start = GovState::new(arms, PerArm::new([0.0, 0.0]));
        assert!(
            distance(&mut g, &start) >= D_SAFE,
            "setup: closed grippers start clear of the band"
        );
        // Command the left gripper fully open; the barrier admits a useful partial
        // opening and parks it at the floor, holding the floor on every tick.
        let target = GovState::new(arms, PerArm::new([1.0, 0.0]));
        let settled = drive(&mut g, start, &target, 300);
        assert!(
            (1e-4..1.0 - 1e-4).contains(&settled.grippers[LEFT]),
            "opening into the other arm should settle to a safe partial, got {}",
            settled.grippers[LEFT]
        );
        assert_eq!(
            settled.grippers[RIGHT], 0.0,
            "uncommanded right gripper opened"
        );
        // Settled NEAR the stop, not stalled far above it.
        let d = distance(&mut g, &settled);
        assert!(
            d < D_STOP + 4e-3,
            "did not settle near the stop distance: d={d:+.5}"
        );
        assert_ne!(
            g.guard(),
            Guard::Clear,
            "parked at the floor with open still commanded must read restricted"
        );
    }

    #[test]
    fn gripper_closing_recovers_clearance_under_the_same_barrier() {
        let mut g = v2_governor(true);
        let arms = finger_into_other_arm();
        // Park the left opening at the floor, then command fully closed. Closing
        // is NOT exempt from governing: a gripper has two fingers, and at an angled
        // pose retracting the near finger advances the far one, so a closing
        // sub-motion can itself reduce clearance and gets budgeted like any
        // other. The invariants are the floor holding on every tick (asserted
        // inside `drive`), steady progress to fully closed, and the clearance
        // recovering past the parked value.
        let parked = drive(
            &mut g,
            GovState::new(arms, PerArm::new([0.0, 0.0])),
            &GovState::new(arms, PerArm::new([1.0, 0.0])),
            300,
        );
        let d_parked = distance(&mut g, &parked);
        let closed = drive(
            &mut g,
            parked,
            &GovState::new(arms, PerArm::new([0.0, 0.0])),
            300,
        );
        assert!(
            closed.grippers[LEFT] < 1e-6,
            "the gripper did not close: settled at {}",
            closed.grippers[LEFT]
        );
        assert!(
            distance(&mut g, &closed) > d_parked,
            "closing the gripper should recover clearance"
        );
    }

    #[test]
    fn bilateral_grippers_share_one_clearance_budget() {
        let mut g = v2_governor(true);
        // Two grippers facing each other across the centerline: with the grippers
        // closed the pose is clear of the band, with both fully open the fingers
        // interpenetrate, so opening EITHER gripper closes the same gap.
        let pose = wrists_inward(0.55);
        let start = GovState::new(pose, PerArm::new([0.0, 0.0]));
        assert!(
            distance(&mut g, &start) >= D_SAFE,
            "setup: closed grippers start clear of the band"
        );
        assert!(
            distance(&mut g, &GovState::new(pose, PerArm::new([1.0, 1.0]))) < 0.0,
            "setup: both grippers open must interpenetrate"
        );
        // Command BOTH grippers fully open at once. One shared barrier budgets the
        // joint motion, so the combined opening still holds the floor on every
        // tick (asserted inside drive); two independent barriers would each
        // spend the full budget and jointly breach it.
        let settled = drive(
            &mut g,
            start,
            &GovState::new(pose, PerArm::new([1.0, 1.0])),
            300,
        );
        let d = distance(&mut g, &settled);
        assert!(
            (D_STOP - 1e-9..D_STOP + 4e-3).contains(&d),
            "bilateral grippers should park the shared clearance at the stop, got {d:+.5}"
        );
        // Both grippers made real progress: the budget was shared, not starved onto
        // one arm.
        assert!(
            settled.grippers[LEFT] > 1e-3 && settled.grippers[RIGHT] > 1e-3,
            "both grippers should open partially, got {:?}",
            settled.grippers
        );
    }

    #[test]
    fn mixed_arm_push_and_opening_same_tick_holds_the_floor() {
        let mut g = v2_governor(true);
        let arms = finger_into_other_arm();
        let start = GovState::new(arms, PerArm::new([0.0, 0.0]));
        // Drive the left arm further inward AND its gripper open in the same ticks:
        // the shared barrier budgets the combined closing motion, and the floor
        // holds on every tick (asserted inside drive).
        let mut pushed = arms;
        pushed[LEFT][2] += 0.3;
        let target = GovState::new(pushed, PerArm::new([1.0, 0.0]));
        let settled = drive(&mut g, start, &target, 300);
        let d = distance(&mut g, &settled);
        assert!(
            d < D_STOP + 4e-3,
            "the mixed push should converge near the stop, got {d:+.5}"
        );
    }

    #[test]
    fn opening_below_the_floor_recovers_by_closing_never_deepens() {
        let mut g = v2_governor(true);
        let arms = finger_into_other_arm();
        // Force a sub-floor state (finger opened into the other arm, as an
        // upstream fault or disabled-period motion would leave it). The stuck
        // opening must sit on the near side of the finger's sweep minimum
        // (~0.55 at this pose) so closing is the motion that retracts it;
        // asserted below so a geometry change fails as setup, not as a
        // governor regression.
        let stuck = GovState::new(arms, PerArm::new([0.5, 0.0]));
        let d_stuck = distance(&mut g, &stuck);
        assert!(
            d_stuck < D_STOP,
            "setup: the forced state breaches the floor"
        );
        let gripper_step = g.max_gripper_rate_frac_s() * DT;
        let deeper = GovState::new(arms, PerArm::new([0.5 + gripper_step, 0.0]));
        let closing = GovState::new(arms, PerArm::new([0.5 - gripper_step, 0.0]));
        assert!(
            distance(&mut g, &deeper) < d_stuck && distance(&mut g, &closing) > d_stuck,
            "setup: at this pose opening must deepen and closing must recover"
        );
        // Opening further is fully frozen (the floor is the current clearance).
        let held = g.govern_along(&stuck, &deeper, &stuck, NO_HANDS, NO_PATHS, DT);
        assert!(
            distance(&mut g, &held) >= d_stuck - 1e-9,
            "an opening below the floor deepened the breach"
        );
        // Closing recovers: the escape passes and clearance increases.
        let governed = g.govern_along(&stuck, &closing, &stuck, NO_HANDS, NO_PATHS, DT);
        assert_eq!(governed, closing, "the closing escape was throttled");
        assert!(
            distance(&mut g, &governed) > d_stuck,
            "closing did not recover clearance"
        );
    }

    #[test]
    fn a_streamed_hand_is_capped_and_the_toggle_does_not_uncap_it() {
        // A basis-carrying arm is capped through the whole pipeline, enabled
        // or not, and the guard does not read a comfort cap as a collision
        // event. Joint 0 moves the hand 1 m/rad, so a 0.1 rad step over DT is
        // 10 m/s against the 0.5 m/s test cap: the governed step must be the
        // cap's fraction of the command, on the streamed arm only.
        for enabled in [true, false] {
            let mut g = governor(enabled);
            let mut jac = srs_model::Jacobian::zeros();
            jac[(0, 0)] = 1.0;
            let hands = PerArm::new([Some(HandBasis::flat(jac)), None]);
            let prev = at(home());
            let mut cand = prev;
            cand.arms[LEFT][0] += 0.1;
            cand.arms[RIGHT][0] += 0.1;
            let governed = g.govern_along(&prev, &cand, &prev, &hands, NO_PATHS, DT);
            let expected = prev.arms[LEFT][0] + TEST_EE_CAP_M_S * DT;
            assert!(
                (governed.arms[LEFT][0] - expected).abs() < 1e-12,
                "streamed arm not at the cap (enabled={enabled}): {}",
                governed.arms[LEFT][0]
            );
            assert_eq!(
                governed.arms[RIGHT][0], cand.arms[RIGHT][0],
                "the basis-free arm is not capped"
            );
            assert_eq!(
                g.guard(),
                Guard::Clear,
                "a speed cap must not read as a collision event"
            );
        }
    }

    #[test]
    fn disabled_passes_a_colliding_opening_through() {
        // The toggle stands down the collision machinery and nothing else: a
        // rate-legal opening into a collision passes bit-exact, while an
        // over-rate jump is still clamped to the opening rate (the speed
        // limiters are motion shaping, not collision avoidance, so they do not
        // vanish with the toggle).
        let mut g = v2_governor(false);
        let arms = finger_into_other_arm();
        let legal_step = g.max_gripper_rate_frac_s() * DT;
        let prev = GovState::new(arms, PerArm::new([0.0, 0.0]));
        let open = GovState::new(arms, PerArm::new([legal_step, 0.0]));
        assert_eq!(
            g.govern_along(&prev, &open, &prev, NO_HANDS, NO_PATHS, DT),
            open,
            "disabled governor throttled a rate-legal colliding opening"
        );
        let jump = GovState::new(arms, PerArm::new([1.0, 0.0]));
        assert_eq!(
            g.govern_along(&prev, &jump, &prev, NO_HANDS, NO_PATHS, DT)
                .grippers[LEFT],
            legal_step,
            "an over-rate jump is rate-limited even while disabled"
        );
    }

    #[test]
    fn monitor_blocks_an_opening_on_a_measured_finger_breach() {
        let mut g = v2_governor(true);
        let arms = finger_into_other_arm();
        // The MEASURED fingers are open into the other arm past the trip floor
        // (tracking divergence: the commanded gripper is still nearly closed).
        let measured = config_at_distance(
            &mut g,
            &GovState::new(arms, PerArm::new([0.0, 0.0])),
            &GovState::new(arms, PerArm::new([1.0, 0.0])),
            0.5 * MONITOR_TRIP_FRACTION * D_STOP,
        );
        assert!(
            distance(&mut g, &measured) < MONITOR_TRIP_FRACTION * D_STOP,
            "setup: measured fingers breach the monitor floor"
        );
        let prev = GovState::new(arms, PerArm::new([0.1, 0.0]));
        let gripper_step = g.max_gripper_rate_frac_s() * DT;
        // Opening further closes the commanded-space gap: held.
        let open_more = GovState::new(arms, PerArm::new([0.1 + gripper_step, 0.0]));
        assert!(
            distance(&mut g, &open_more) < distance(&mut g, &prev),
            "setup: opening closes the gap"
        );
        assert_eq!(
            g.govern_along(&prev, &open_more, &measured, NO_HANDS, NO_PATHS, DT),
            prev,
            "the monitor passed an opening during a measured finger breach"
        );
        assert_eq!(g.guard(), Guard::Stopped, "a monitor hold reads stopped");
        // Closing (separation) still passes: the operator is never trapped.
        let close = GovState::new(arms, PerArm::new([0.1 - gripper_step, 0.0]));
        assert_ne!(
            g.govern_along(&prev, &close, &measured, NO_HANDS, NO_PATHS, DT),
            prev,
            "the monitor froze the closing escape"
        );
    }

    // Both kinds of stream, engaged far from the arm through the planner and the governor at
    // the launcher's velocity limits: the grasp point, read by forward kinematics of what
    // each tick commands, holds the stream cap, and every joint its velocity limit. The
    // margin covers one tick's curvature, the arc the tip travels off the chord the cap
    // sized.
    #[hegel::test(test_cases = 12, seed = Some(2))]
    fn a_stream_holds_the_linear_cap_and_the_velocity_limits(tc: hegel::TestCase) {
        use crate::planner::{PlanConfig, Planner};
        use crate::test_support::{claimed_move_slot, clear_hold, plan_config};
        use crate::upstream::Upstream;
        use srs_model::JointVec;
        use tokio::sync::mpsc;

        const VELOCITY_RAD_S: JointVec = [
            16.754666, 16.754666, 5.445426, 5.445426, 20.943946, 20.943946, 20.943946,
        ];
        let model = bundled_arm(V2, LEFT);
        let limits = model.limits();
        let cfg = PlanConfig {
            max_joint_velocity_rad_s: VELOCITY_RAD_S,
            stream_ee_velocity_m_s: TEST_EE_CAP_M_S,
            limits,
            cycle_period: std::time::Duration::from_secs_f64(DT),
            ..plan_config()
        };
        let start = ready();
        let far: JointVec = std::array::from_fn(|i| {
            let (lo, hi) = (limits[i].lo, limits[i].hi);
            tc.draw(
                hegel::generators::floats()
                    .min_value(lo + 0.1 * (hi - lo))
                    .max_value(hi - 0.1 * (hi - lo)),
            )
        });
        let streams_pose = tc.draw(hegel::generators::booleans());
        let mut planner = Planner::new(LEFT, model, cfg);
        planner.commit(start[LEFT]);
        let command = if streams_pose {
            Upstream::Pose(planner.root_ee_pose(&far))
        } else {
            Upstream::Joints(far)
        };
        let mut governor = v2_governor(false);
        let (_goal_tx, mut goals) = mpsc::channel(1);
        let (move_slot, _claim) = claimed_move_slot();
        let t0 = std::time::Instant::now();
        let period = std::time::Duration::from_secs_f64(DT);
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("a runtime");
        let mut held = at(start);
        let mut fastest = 0.0_f64;
        for k in 0..300u32 {
            let tick = runtime.block_on(planner.tick(
                standing_at(held.arms[LEFT]),
                Some(command),
                &mut goals,
                &move_slot,
                &clear_hold(),
                t0 + period * k,
            ));
            let mut candidate = held;
            candidate.arms[LEFT] = tick.candidate;
            let hands = PerArm::new([tick.streamed_hand, None]);
            let governed = governor.govern_along(&held, &candidate, &held, &hands, NO_PATHS, DT);
            for (i, limit) in VELOCITY_RAD_S.iter().enumerate() {
                let speed = (governed.arms[LEFT][i] - held.arms[LEFT][i]).abs() / DT;
                assert!(
                    speed <= limit * (1.0 + 1e-9),
                    "joint {i} at {speed} rad/s at tick {k}"
                );
            }
            let (from, to) = (
                planner.root_ee_pose(&held.arms[LEFT]),
                planner.root_ee_pose(&governed.arms[LEFT]),
            );
            fastest = fastest.max((to.translation.vector - from.translation.vector).norm() / DT);
            planner.commit(governed.arms[LEFT]);
            held = governed;
        }
        assert!(
            fastest <= TEST_EE_CAP_M_S * 1.05,
            "the grasp point reached {fastest} m/s"
        );
        assert!(
            fastest >= TEST_EE_CAP_M_S * 0.5,
            "the stream never pressed against the cap: {fastest} m/s"
        );
    }
    // A teleop stream through the straight arm: the operator streams the right arm
    // from Ready out to where it stands straight, its elbow at its lower limit, then
    // back to Ready, as joint targets (KER's stream) and as poses (a headset's).
    // Through the planner's tick and the governor, the governed joint targets reach
    // the straight arm, the governed poses bring the hand to its pose within the
    // precision a line holds, and each tick moves each joint by no more than its
    // velocity limit takes in a control period.
    #[test]
    fn a_teleop_stream_through_the_straight_arm_steps_within_the_velocity_limits() {
        use crate::planner::{PlanConfig, Planner};
        use crate::test_support::{claimed_move_slot, clear_hold, plan_config};
        use crate::upstream::Upstream;
        use srs_model::chain_kinematics::{PRECISION_M, pose_miss};
        use srs_model::{ELBOW, JointVec};
        use tokio::sync::mpsc;

        const VELOCITY_RAD_S: JointVec = [
            16.754666, 16.754666, 5.445426, 5.445426, 20.943946, 20.943946, 20.943946,
        ];
        /// Ticks the stream holds each way: 5 s at the test period.
        const TICKS_EACH_WAY: u32 = 500;
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("a runtime");
        let start = ready();
        for streams_pose in [false, true] {
            let model = bundled_arm(V2, RIGHT);
            let cfg = PlanConfig {
                max_joint_velocity_rad_s: VELOCITY_RAD_S,
                stream_ee_velocity_m_s: TEST_EE_CAP_M_S,
                limits: model.limits(),
                cycle_period: std::time::Duration::from_secs_f64(DT),
                ..plan_config()
            };
            let mut straight = start[RIGHT];
            straight[ELBOW] = cfg.limits[ELBOW].lo;
            let bound: JointVec = std::array::from_fn(|i| {
                cfg.max_joint_velocity_rad_s[i] * cfg.cycle_period.as_secs_f64()
            });
            let mut planner = Planner::new(RIGHT, model, cfg);
            planner.commit(start[RIGHT]);
            let straight_pose = planner.root_ee_pose(&straight);
            let commands = if streams_pose {
                [
                    Upstream::Pose(straight_pose),
                    Upstream::Pose(planner.root_ee_pose(&start[RIGHT])),
                ]
            } else {
                [Upstream::Joints(straight), Upstream::Joints(start[RIGHT])]
            };
            let mut governor = v2_governor(true);
            let (_goal_tx, mut goals) = mpsc::channel(1);
            let (move_slot, _claim) = claimed_move_slot();
            let t0 = std::time::Instant::now();
            let period = std::time::Duration::from_secs_f64(DT);
            let mut held = at(start);
            let mut straightest = held.arms[RIGHT][ELBOW];
            let mut closest = f64::INFINITY;
            for (way, command) in (0u32..).zip(commands) {
                for k in 0..TICKS_EACH_WAY {
                    let now = t0 + period * (way * TICKS_EACH_WAY + k);
                    let tick = runtime.block_on(planner.tick(
                        standing_at(held.arms[RIGHT]),
                        Some(command),
                        &mut goals,
                        &move_slot,
                        &clear_hold(),
                        now,
                    ));
                    let mut candidate = held;
                    candidate.arms[RIGHT] = tick.candidate;
                    let hands = PerArm::new([None, tick.streamed_hand]);
                    let governed =
                        governor.govern_along(&held, &candidate, &held, &hands, NO_PATHS, DT);
                    let steps = governed.arms[RIGHT]
                        .iter()
                        .zip(&held.arms[RIGHT])
                        .map(|(to, from)| (to - from).abs());
                    for (i, (step, bound)) in steps.zip(bound).enumerate() {
                        assert!(
                            step <= bound * (1.0 + 1e-9),
                            "joint {i} steps {step} rad at tick {k} of way {way}, past its \
                             {bound} rad (pose stream: {streams_pose})"
                        );
                    }
                    straightest = straightest.min(governed.arms[RIGHT][ELBOW]);
                    let hand = planner.root_ee_pose(&governed.arms[RIGHT]);
                    closest = closest.min(pose_miss(&hand, &straight_pose).position_m);
                    planner.commit(governed.arms[RIGHT]);
                    held = governed;
                }
            }
            if streams_pose {
                assert!(
                    closest <= PRECISION_M,
                    "the hand came {closest} m from the straight arm's pose"
                );
            } else {
                assert_eq!(straightest, straight[ELBOW], "the elbow reaches straight");
            }
        }
    }
}
