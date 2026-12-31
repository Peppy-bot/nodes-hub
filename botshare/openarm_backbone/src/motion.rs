//! The arm and lift admissions share one lock. BaseStatus arbitrates the
//! resulting hold with wheel commands at receipt, admission and application.
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

use arm_control_core::failure::{Failure as ArmFailure, FailureKind as ArmKind};
use arm_control_core::liveness::MountFailure;
use arm_control_core::planner::POSTURE_SETTLE;
use arm_control_core::robot::ARMS;
use arm_control_core::streams::{ArmState, GripperState, LeaderActivity};
use base_control_core::failure::{Failure as BaseFailure, FailureKind as BaseKind};
use control_core::move_slot::MoveSlot;
use control_core::stream_window::StreamWindow;
use control_core::sync::lock_ignoring_poison;
use lift_control_core::{
    End, Failure, FailureKind, LiftControl, LiftGoalFields, LiftState, Signal, Step,
};
use peppygen::{NodeRunner, clock::PeppyClock};
use robot_description::{Outline, PerArm};
use self_collision_model::SelfCollisionModel;
use srs_model::{ARM_DOF, JointVec};
use tokio::sync::{oneshot, watch};

use crate::{
    clock,
    failure::{Member, refusal},
    fleet::Fleet,
};

const STILL_RAD_S: f64 = 0.01;
type Geometry = SelfCollisionModel<ARM_DOF, ARMS>;

pub struct Limbs {
    pub arms: PerArm<watch::Receiver<Option<ArmState>>, ARMS>,
    pub grippers: PerArm<watch::Receiver<Option<GripperState>>, ARMS>,
    pub arm_slots: PerArm<MoveSlot, ARMS>,
    pub gripper_slots: PerArm<MoveSlot, ARMS>,
    pub arm_activity: PerArm<LeaderActivity, ARMS>,
    pub gripper_activity: PerArm<LeaderActivity, ARMS>,
    pub home: PerArm<JointVec, ARMS>,
    pub window: StreamWindow<Duration>,
}

#[derive(Clone)]
pub struct Motion {
    pub fleet: Fleet,
    pub base_slot: MoveSlot,
    pub clock: PeppyClock,
    state: Arc<Mutex<State>>,
}

struct State {
    limbs: Limbs,
    geometry: Geometry,
    outline: Outline,
    lift: LiftControl,
    goal: Option<LiftGoal>,
    epoch: u64,
    resets: u64,
    pending_arms: usize,
}

struct LiftGoal {
    id: u64,
    reply: oneshot::Sender<End>,
    halts: watch::Receiver<String>,
}

impl LiftGoal {
    // The lift loop can wake for a hold that cleared before this admission.
    fn interruption(&self) -> Option<String> {
        self.halts
            .has_changed()
            .ok()?
            .then(|| self.halts.borrow().clone())
    }
}

pub struct LiftStep {
    pub ns: i64,
    pub step: Step,
    pub reply: Option<oneshot::Sender<End>>,
    pub report: Option<LiftState>,
}

#[derive(Clone, Copy)]
struct Posture {
    within: bool,
    home: bool,
    still: bool,
}

fn stale() -> Failure {
    Failure::new(
        FailureKind::ResourceUnavailable,
        "wait for fresh measurements from both arms, both grippers and the lift",
    )
}

fn current<T: Copy>(rx: &watch::Receiver<Option<T>>) -> Option<T> {
    rx.has_changed().ok()?.then(|| *rx.borrow()).flatten()
}

fn lift_refusal(f: BaseFailure) -> Failure {
    Failure::new(
        match f.kind {
            BaseKind::LeaderStreaming => FailureKind::LeaderStreaming,
            BaseKind::ResourceUnavailable => FailureKind::ResourceUnavailable,
            BaseKind::Halted => FailureKind::Halted,
            _ => FailureKind::PreconditionFailed,
        },
        f.message,
    )
}

impl State {
    fn posture(&mut self, now: Instant, now_ns: i64) -> Result<Posture, Failure> {
        let lift = self.lift.measured(now_ns).ok_or_else(stale)?;
        // Each receiver has a new version only after its own first report
        // in this clock epoch. Reading a value leaves the version unchanged.
        let arms = PerArm::<_, ARMS>::from_fn(|i| current(&self.limbs.arms[i]))
            .transpose()
            .ok_or_else(stale)?;
        let grippers = PerArm::<_, ARMS>::from_fn(|i| current(&self.limbs.grippers[i]))
            .transpose()
            .ok_or_else(stale)?;
        let fresh = |at| self.limbs.window.streams(Some(at), now);
        if !arms.iter().all(|a| fresh(a.received)) || !grippers.iter().all(|g| fresh(g.received)) {
            return Err(stale());
        }
        let home = PerArm::<(), ARMS>::ids().all(|i| {
            arms[i]
                .positions
                .iter()
                .zip(self.limbs.home[i])
                .zip(POSTURE_SETTLE.tolerance)
                .all(|((&q, home), tolerance)| (q - home).abs() <= tolerance)
        });
        let still = arms
            .iter()
            .flat_map(|arm| arm.velocities)
            .all(|v| v.abs() <= STILL_RAD_S);
        let joints = arms.map(|_, a| a.positions).into_array();
        self.geometry
            .set_lift_position(lift.position)
            .map_err(|_| stale())?;
        self.geometry
            .set_gripper_openings(&grippers.map(|_, g| g.fraction).into_array());
        let bounds = self.outline;
        let within = (0..ARMS).all(|i| {
            self.geometry
                .pieces_of_chain_in_root(i, &joints)
                .is_ok_and(|pieces| {
                    pieces.into_iter().flat_map(|(_, p)| p).all(|piece| {
                        let radius = piece.hull().inflation();
                        piece.vertices().all(|v| {
                            v.x >= bounds.rear + radius
                                && v.x <= bounds.front - radius
                                && v.y >= bounds.right + radius
                                && v.y <= bounds.left - radius
                        })
                    })
                })
        });
        Ok(Posture {
            home,
            within,
            still,
        })
    }

    fn planned(&self) -> bool {
        self.pending_arms > 0
            || self
                .limbs
                .arm_slots
                .iter()
                .chain(self.limbs.gripper_slots.iter())
                .any(MoveSlot::is_claimed)
    }

    fn streaming(&self, now: Instant) -> bool {
        self.limbs
            .arm_activity
            .iter()
            .chain(self.limbs.gripper_activity.iter())
            .any(|a| a.streaming(now))
    }

    fn drive(&mut self, now: Instant, ns: i64) -> Result<(), BaseFailure> {
        if self.streaming(now) {
            return Err(BaseFailure::new(
                BaseKind::LeaderStreaming,
                "stop the arm and gripper streams before driving",
            ));
        }
        if self.planned() || self.lift.active() {
            return Err(BaseFailure::new(
                BaseKind::PreconditionFailed,
                "wait for the limb or lift move to finish",
            ));
        }
        let posture = self
            .posture(now, ns)
            .map_err(|f| BaseFailure::new(BaseKind::ResourceUnavailable, f.message))?;
        if !self.lift.at_rest(ns) || !posture.still || !posture.within {
            return Err(BaseFailure::new(
                BaseKind::PreconditionFailed,
                "call robot.move_to_home and wait for the arms and lift to settle before driving",
            ));
        }
        Ok(())
    }

    fn stowed(&mut self, now: Instant, ns: i64) -> Result<(), Failure> {
        let posture = self.posture(now, ns)?;
        if !posture.home || !posture.within || !posture.still {
            return Err(Failure::new(
                FailureKind::PreconditionFailed,
                "settle both arms at home with the grippers inside the footprint before moving the lift",
            ));
        }
        Ok(())
    }

    fn rewind(&mut self) {
        for i in PerArm::<(), ARMS>::ids() {
            self.limbs.arms[i].mark_unchanged();
            self.limbs.grippers[i].mark_unchanged();
        }
        self.epoch = self.epoch.wrapping_add(1);
        for activity in self
            .limbs
            .arm_activity
            .iter()
            .chain(self.limbs.gripper_activity.iter())
        {
            activity.forget();
        }
    }
}

impl Motion {
    pub fn new(
        fleet: Fleet,
        clock: PeppyClock,
        limbs: Limbs,
        lift: LiftControl,
        geometry: Geometry,
        outline: Outline,
    ) -> Self {
        fleet.base.set_interlock(Some(BaseFailure::new(
            BaseKind::ResourceUnavailable,
            stale().message,
        )));
        let resets = clock.steps_back();
        Self {
            fleet,
            clock,
            base_slot: MoveSlot::default(),
            state: Arc::new(Mutex::new(State {
                lift,
                limbs,
                geometry,
                outline,
                epoch: 0,
                resets,
                pending_arms: 0,
                goal: None,
            })),
        }
    }

    pub fn stream_epoch(&self) -> Option<(u64, u64)> {
        let s = lock_ignoring_poison(&self.state);
        self.arm_ready(&s, false).ok()?;
        Some((s.epoch, s.resets))
    }

    pub fn flush(&self) {
        let mut s = lock_ignoring_poison(&self.state);
        s.epoch = s.epoch.wrapping_add(1);
    }

    fn update_drive_hold(&self, s: &mut State) {
        let result = match clock::now_ns() {
            Some(ns) if s.resets == self.clock.steps_back() => s.drive(self.clock.monotonic(), ns),
            _ => Err(BaseFailure::new(
                BaseKind::ResourceUnavailable,
                stale().message,
            )),
        };
        self.fleet.base.set_interlock(result.err());
    }

    pub fn refresh_drive(&self) {
        self.update_drive_hold(&mut lock_ignoring_poison(&self.state));
    }

    pub fn within(&self, at: SystemTime) -> bool {
        let mut s = lock_ignoring_poison(&self.state);
        let Some(ns) = clock::now_ns() else {
            return false;
        };
        if s.resets != self.clock.steps_back() {
            return false;
        }
        let close = |t: SystemTime| {
            s.limbs.window.streams(
                Some(Duration::ZERO),
                at.duration_since(t).unwrap_or_else(|e| e.duration()),
            )
        };
        if !s
            .limbs
            .arms
            .iter()
            .all(|a| a.borrow().is_some_and(|v| close(v.timestamp)))
            || !s
                .limbs
                .grippers
                .iter()
                .all(|g| g.borrow().is_some_and(|v| close(v.timestamp)))
            || !s.lift.measured(ns).is_some_and(|v| close(v.timestamp))
        {
            return false;
        }
        s.posture(self.clock.monotonic(), ns)
            .is_ok_and(|p| p.within)
    }

    pub fn check_arm(&self, runner: &NodeRunner) -> Result<(), ArmFailure> {
        self.fleet.confirm(runner);
        self.arm_ready(&lock_ignoring_poison(&self.state), false)
    }

    fn arm_ready(&self, s: &State, claim: bool) -> Result<(), ArmFailure> {
        let ns = clock::now_ns().ok_or_else(|| {
            ArmFailure::new(
                ArmKind::ResourceUnavailable,
                "wait for the first clock tick",
            )
        })?;
        if s.lift.measured(ns).is_none() || s.resets != self.clock.steps_back() {
            return Err(ArmFailure::new(
                ArmKind::ResourceUnavailable,
                "wait for a fresh lift measurement",
            ));
        }
        if !s.lift.at_rest(ns) {
            return Err(ArmFailure::new(
                ArmKind::PreconditionFailed,
                "wait for the lift to stop",
            ));
        }
        let base = &self.fleet.base;
        if claim {
            base.hold_for_part(&self.base_slot, ns)
        } else {
            base.check_for_part(&self.base_slot, ns)
        }
        .map_err(|f| {
            ArmFailure::new(
                match f.kind {
                    BaseKind::LeaderStreaming => ArmKind::LeaderStreaming,
                    BaseKind::ResourceUnavailable => ArmKind::ResourceUnavailable,
                    BaseKind::Halted => ArmKind::Halted,
                    _ => ArmKind::PreconditionFailed,
                },
                f.message,
            )
        })
    }

    pub fn arm_goal<T, K>(
        &self,
        runner: &NodeRunner,
        admit: impl FnOnce() -> Result<T, (K, String)>,
    ) -> Result<T, (K, String)>
    where
        Member<K>: From<ArmKind>,
    {
        self.fleet.confirm(runner);
        let epoch = {
            let mut s = lock_ignoring_poison(&self.state);
            self.arm_ready(&s, true).map_err(refusal)?;
            s.pending_arms += 1;
            (s.epoch, s.resets)
        };
        let result = admit();
        let mut s = lock_ignoring_poison(&self.state);
        s.pending_arms -= 1;
        self.update_drive_hold(&mut s);
        if epoch != (s.epoch, self.clock.steps_back()) {
            return Err(refusal(ArmFailure::new(
                ArmKind::PreconditionFailed,
                "the robot stopped during admission. Retry the move",
            )));
        }
        result
    }

    pub fn stream(&self, epoch: Option<(u64, u64)>, apply: impl FnOnce()) {
        let s = lock_ignoring_poison(&self.state);
        if epoch == Some((s.epoch, s.resets)) && self.arm_ready(&s, true).is_ok() {
            apply();
        }
    }

    pub fn arm_mount_height(&self) -> Result<f64, MountFailure> {
        let s = lock_ignoring_poison(&self.state);
        let silent = MountFailure::Unavailable("wait for a fresh lift measurement before retrying");
        let ns = clock::now_ns().ok_or(silent)?;
        if s.resets != self.clock.steps_back() {
            return Err(silent);
        }
        let height = s.lift.measured(ns).ok_or(silent)?.position;
        // Idle arms still follow the carriage for telemetry and collision checks.
        if s.planned() || s.streaming(self.clock.monotonic()) {
            if !s.lift.at_rest(ns) {
                return Err(MountFailure::Moving(
                    "the lift moved. Wait for the lift to settle before retrying",
                ));
            }
            // The arm coordinator cancels goals on a fleet hold.
            if let Err(failure) = self.fleet.base.check_held(ns)
                && !self.fleet.base.gate().holds()
            {
                return Err(match failure.kind {
                    BaseKind::PreconditionFailed => MountFailure::Moving(
                        "the base moved. Wait for the wheels to stop before retrying",
                    ),
                    _ => MountFailure::Unavailable(
                        "wait for fresh wheel measurements before retrying",
                    ),
                });
            }
        }
        Ok(height)
    }

    pub fn observe(&self, state: LiftState, ns: i64) -> bool {
        let mut s = lock_ignoring_poison(&self.state);
        s.resets == self.clock.steps_back() && s.lift.observe(state, ns)
    }

    pub fn lost_lift(&self) {
        let mut s = lock_ignoring_poison(&self.state);
        s.epoch = s.epoch.wrapping_add(1);
        s.lift.reset();
        if let Some(goal) = s.goal.take() {
            let _ = goal.reply.send(End::Failed(Failure::new(
                FailureKind::ResourceUnavailable,
                "the lift lost write access. Reconnect the lift and wait for lift_states before retrying",
            )));
        }
        self.update_drive_hold(&mut s);
    }

    pub fn owns_lift(&self, id: u64) -> bool {
        let s = lock_ignoring_poison(&self.state);
        s.goal.as_ref().is_some_and(|goal| goal.id == id)
    }

    pub fn start_lift(
        &self,
        id: u64,
        fields: LiftGoalFields,
    ) -> Result<oneshot::Receiver<End>, Failure> {
        let mut s = lock_ignoring_poison(&self.state);
        let ns = clock::now_ns().ok_or_else(stale)?;
        let now = self.clock.monotonic();
        if s.resets != self.clock.steps_back() {
            return Err(stale());
        }
        if s.streaming(now) {
            return Err(Failure::new(
                FailureKind::LeaderStreaming,
                "stop the arm and gripper streams before lifting",
            ));
        }
        if s.planned() {
            return Err(Failure::new(
                FailureKind::PreconditionFailed,
                "wait for the arm or gripper move to finish",
            ));
        }
        let halts = self.fleet.interruptions.subscribe();
        self.fleet
            .base
            .hold_for_part(&self.base_slot, ns)
            .map_err(lift_refusal)?;
        if let Err(f) = s.stowed(now, ns).and_then(|()| s.lift.start(fields, ns)) {
            self.update_drive_hold(&mut s);
            return Err(f);
        }
        s.epoch = s.epoch.wrapping_add(1);
        let (tx, rx) = oneshot::channel();
        s.goal = Some(LiftGoal {
            id,
            reply: tx,
            halts,
        });
        Ok(rx)
    }

    pub async fn wait_for_reset(&self, ticks: &mut PeppyClock) {
        let resets = lock_ignoring_poison(&self.state).resets;
        while ticks.steps_back() == resets {
            ticks.next_tick().await;
        }
    }

    pub fn step(&self, signal: Signal, fleet_hold: Option<String>) -> Option<LiftStep> {
        let mut s = lock_ignoring_poison(&self.state);
        // Admission takes the same lock before reading the start time.
        let ns = clock::now_ns()?;
        let now = self.clock.monotonic();
        let resets = self.clock.steps_back();
        let mut report = None;
        let step = if s.resets != resets {
            s.rewind();
            s.resets = resets;
            Step {
                command: None,
                end: s.lift.reset(),
            }
        } else {
            report = s.lift.advance(ns);
            // A queued hold can predate the active goal. Its own subscription
            // determines whether the hold interrupts it.
            let signal = if !s.lift.active() {
                fleet_hold.map_or(signal, Signal::Cancel)
            } else if matches!(signal, Signal::Run) {
                if let Some(reason) = s
                    .goal
                    .as_ref()
                    .and_then(LiftGoal::interruption)
                    .or_else(|| self.fleet.base.gate().state().hold_reason())
                {
                    Signal::Cancel(reason)
                } else if let Err(f) = self.fleet.base.check_held(ns) {
                    Signal::Fail(lift_refusal(f))
                } else if let Err(f) = s.stowed(now, ns) {
                    Signal::Fail(f)
                } else {
                    signal
                }
            } else {
                signal
            };
            s.lift.tick(ns, signal)
        };
        let reply = if step.end.is_some() {
            s.goal.take().map(|goal| goal.reply)
        } else {
            None
        };
        self.update_drive_hold(&mut s);
        Some(LiftStep {
            ns,
            step,
            reply,
            report,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_queued_halt_only_interrupts_lift_goals_that_predate_it() {
        let (halts, _) = watch::channel(String::new());
        let goal = |id| LiftGoal {
            id,
            reply: oneshot::channel().0,
            halts: halts.subscribe(),
        };
        let first = goal(1);
        halts.send_replace("operator".to_owned());
        let second = goal(2);
        assert_eq!(first.interruption().as_deref(), Some("operator"));
        assert_eq!(second.interruption(), None);
        halts.send_replace("operator".to_owned());
        assert_eq!(second.interruption().as_deref(), Some("operator"));
    }
}
