//! The shares of an execute_joint_path goal's path. The path moves the arms
//! its goal names ([`ArmOrder`]) along one trajectory through both arms'
//! joints, the arms it does not name held at their setpoints: [`start_path`]
//! starts it on every named arm at once, each arm's planner following its
//! arm's share of it. The shares hold their arms' commands where they stand
//! while the coordinator judges the path beside the loop ([`judge_path`]),
//! from where each named arm measured when the coordinator took the goal.
//! Once a judgment lets the path run, each named arm's run start is where it
//! measures on that tick. While a run start stands farther than
//! `RUN_START_SLACK_RAD` from the start the path was judged from, the path is
//! judged again from the run starts, the shares still holding, so the path
//! that plays is the path a judgment passed. Each named arm's command then
//! moves onto the path's start, within that slack of where the arm stands, as
//! a recovered follower's moves onto its measured pose, and follows the path
//! ([`resume_judged_path`]). Each tick a share
//! proposes the next point of the path at full pace, the governor scales the
//! step of the path's arms as one, and the path's clock plays on by the share
//! of the step the governor allowed ([`commit_both`] plays the clocks of a
//! path's two shares at one pace), so the arms stay on the path while the
//! guard slows them and pass each waypoint together. A share is judged on
//! each tick ([`verdict`]): from the first tick at or after its planned end
//! it completes once its clock has played to the end and every joint stands
//! within its tolerance; on any tick it completes on contact once an arm of
//! its path stands past the goal's contact gap; and it fails with `timeout`
//! `settle_timeout_s` after the planned end.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use control_core::move_slot::SlotRelease;
use control_core::path_timing::{JointTrajectory, MIN_JOINT_CHANGE_RAD, RoundedPath};
use control_core::time::ticks_within;
use control_core::timing::{MotionClock, Pace};
use peppylib::runtime::CancellationToken;
use robot_description::{ArmId, PerArm};
use srs_model::chain_kinematics::clamp_into;
use srs_model::{ARM_DOF, JointVec};
use tokio::sync::mpsc;
use tracing::{error, info};

use super::{
    ANOTHER_MOVE_IN_FLIGHT, Advance, Contact, Measurement, Mode, Origin, Outcome, Planner,
    Unmeasured, planned_end,
};
use crate::arm_order::ArmOrder;
use crate::failure::{Failure, FailureKind, PathFailure, stale_failure};
use crate::goal_queue::{Cancellable, Cancelled};
use crate::governor::{GuardAt, PathArms, PathBlocked};
use crate::robot::{ARMS, DUAL_DOF, LIMBS};
use crate::settle::{ContactGap, Settle, farthest_outside, joint_shortfall, verdict};
use crate::streams::ArmState;
use crate::types::{DualJointVec, arm_joints, dual_joints};
use control_core::move_seconds::MAX_MOVE_DURATION_S;

/// The outcome of a share whose goal was cancelled: the action ends its goal
/// with the reason of its own cancel.
const SHARE_CANCELLED: &str = "its goal was cancelled";

/// The failure of a share of a path whose other share failed: the goal fails
/// with the other share's failure, which ended first.
pub(crate) const OTHER_SHARE_FAILED: &str = "the other arm's share of the move failed";

/// Where a share stands that has not played its path to the end, in the
/// words of its `timeout` failure: the collision guard held it back.
const PATH_UNFINISHED: &str = "short of the end of its path";

/// The check of a joint path against the robot's own body, before any arm
/// moves along it, against the guard as the governor held it when the path
/// started, the limbs the path does not move held where they stood then.
pub trait PathGuard: Send {
    /// Whether `guard` lets `arms` along `path`, whose points carry both
    /// arms' joints; the words of the failure when it would hold an arm
    /// short. Once `stop` is raised, the check ends at its next measured
    /// probe with the words of a stopped check.
    fn check(
        &mut self,
        arms: PathArms,
        guard: &GuardAt,
        path: &RoundedPath,
        stop: &AtomicBool,
    ) -> Result<(), String>;
}

/// What the backbone reads of the arms a goal names besides their order: the
/// arms the governor steps along the path as one, and a share's failure in
/// the words of the goal.
pub trait PathOrder {
    /// `failure` of the arm `arm` in a goal of these arms, as
    /// [`share_failure`] gives it.
    fn failure_of(&self, arm: ArmId, failure: Failure) -> Failure;

    /// The arms the governor steps along the path as one.
    fn path_arms(&self) -> PathArms;
}

impl PathOrder for ArmOrder {
    fn failure_of(&self, arm: ArmId, failure: Failure) -> Failure {
        share_failure(failure, arm, self.path_arms())
    }

    fn path_arms(&self) -> PathArms {
        match self.ids() {
            [arm] => PathArms::One(*arm),
            _ => PathArms::Both,
        }
    }
}

/// A joint path of the arms `arms` names: from where they stand through
/// `waypoints` in turn, the last of which is where it ends, over `duration`
/// at least. `duration` is a requested duration off the wire, at most
/// [`MAX_MOVE_DURATION_S`].
pub struct JointPath {
    pub arms: ArmOrder,
    /// One or more, each an array in the order of `arms`.
    pub waypoints: Vec<Vec<f64>>,
    pub duration: Duration,
}

/// An execute_joint_path goal as [`start_path`] starts it: the path; the
/// expected start of each arm, none for an arm whose start is not checked;
/// the settle each arm's share ends by; the contact gap the goal names for
/// every arm; where the shares report; and the release of the move slot of
/// each arm, which the goal's admission claimed: dropping the goal frees
/// them. The expected starts, the settle's tolerance and the releases are in
/// the order of the path's arms.
pub struct PathGoal {
    pub path: JointPath,
    pub expected_starts: Vec<Option<JointVec>>,
    pub settle: Settle<Vec<f64>>,
    pub contact: ContactGap,
    pub reply: ShareReply,
    pub move_slots: Vec<SlotRelease>,
}

impl PathGoal {
    /// End the goal before its path starts, cancelled for `reason`, the robot
    /// stop's or the one of its own cancel: each arm reports the joints
    /// `measured` gives it, as an arm move that ends before it starts does,
    /// and its move slot is freed.
    pub fn stop(
        self,
        reason: &str,
        measured: &PerArm<Measurement, ARMS>,
        planners: &PerArm<Planner, ARMS>,
    ) {
        for &arm in self.path.arms.ids() {
            let report = ShareReport::ended(
                arm,
                Outcome::Cancelled(reason.to_string()),
                &planners[arm],
                &measured[arm],
                0.0,
            );
            self.reply.send(report);
        }
    }
}

/// The timing of a joint path: from where the path starts through each
/// waypoint, as both arms' joints, under both arms' limits, over the
/// requested duration at least. A trajectory built from it at any time runs
/// the same path.
#[derive(Clone)]
pub struct PathPlan {
    waypoints: Vec<DualJointVec>,
    max_velocity: DualJointVec,
    max_acceleration: DualJointVec,
    duration: Duration,
}

impl PathPlan {
    /// The plan of the path from the first of `waypoints` through the
    /// others, under the limits, over `duration` at least: a path the timing
    /// reports judge.
    #[cfg(test)]
    pub fn through(
        waypoints: Vec<DualJointVec>,
        max_velocity: DualJointVec,
        max_acceleration: DualJointVec,
        duration: Duration,
    ) -> Self {
        Self {
            waypoints,
            max_velocity,
            max_acceleration,
            duration,
        }
    }

    /// How long the path's trajectory takes, the same whenever it starts.
    #[cfg(test)]
    pub fn duration(&self) -> Duration {
        self.trajectory(Instant::now()).clock().duration()
    }

    /// The path's trajectory, starting at `now`.
    fn trajectory(&self, now: Instant) -> JointTrajectory<DUAL_DOF> {
        JointTrajectory::through(
            &self.waypoints,
            &self.max_velocity,
            &self.max_acceleration,
            self.duration,
            now,
        )
    }

    /// Where the path starts: its first waypoint.
    fn start(&self) -> DualJointVec {
        self.waypoints[0]
    }

    /// The plan of the same path from `start`: through the same waypoints,
    /// under the same limits, over the requested duration at least.
    fn with_start(&self, start: DualJointVec) -> Self {
        let mut waypoints = self.waypoints.clone();
        waypoints[0] = start;
        Self { waypoints, ..*self }
    }
}

/// The judgment of one joint path that the shares of its arms wait for.
#[derive(Clone, Copy, PartialEq)]
struct JudgmentId(u64);

impl JudgmentId {
    /// An id no other judgment of this process has.
    fn next() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        Self(NEXT.fetch_add(1, Ordering::Relaxed))
    }
}

/// A joint path whose shares hold their arms until it is judged: the
/// judgment they wait for, the path's timing from the start it is judged
/// from, the arms it moves, and how many times the path has been judged, this
/// judgment included.
pub struct PathJudgment {
    id: JudgmentId,
    pub plan: PathPlan,
    pub arms: PathArms,
    judgments: u32,
}

impl PathJudgment {
    /// The judgment of the same path from `start`, which the shares of its
    /// arms wait for in its turn: the path judged once more.
    fn again_from(&self, start: DualJointVec) -> Self {
        Self {
            id: self.id,
            plan: self.plan.with_start(start),
            arms: self.arms,
            judgments: self.judgments + 1,
        }
    }

    /// Whether a share of the path still waits for this judgment: none does
    /// once its goal's cancel, the stop or a stale follower ended it.
    pub fn is_awaited(&self, planners: &PerArm<Planner, ARMS>) -> bool {
        PerArm::<(), ARMS>::ids().any(|arm| planners[arm].awaits(self.id))
    }
}

/// How the share of the arm `arm` ended: its outcome, and what its
/// arm's result gives when the goal completes or ends cancelled: the joints
/// [`Planner::reported_joints`] reports for `measured`, the arm's
/// measurement when the share ended, and the wall-clock seconds since its
/// path started.
#[derive(Clone, Debug, PartialEq)]
pub struct ShareReport {
    pub arm: ArmId,
    pub outcome: Outcome<PathFailure>,
    pub joints: JointVec,
    pub measured: Measurement,
    pub elapsed_s: f64,
}

impl ShareReport {
    /// The report of the share of `planner`'s arm `arm` that ended on
    /// `outcome`, the arm measuring `measured`, `elapsed_s` wall-clock
    /// seconds after its path started.
    fn ended(
        arm: ArmId,
        outcome: Outcome<PathFailure>,
        planner: &Planner,
        measured: &Measurement,
        elapsed_s: f64,
    ) -> Self {
        Self {
            arm,
            outcome,
            joints: planner.reported_joints(measured),
            measured: *measured,
            elapsed_s,
        }
    }

    /// The report of the share of `planner`'s arm that failed with
    /// `failure`, before its path started or with no measurement to vouch
    /// for: the joints commanded last.
    fn failed(planner: &Planner, failure: PathFailure) -> Self {
        Self::ended(
            planner.arm,
            Outcome::Failed(failure),
            planner,
            &Err(Unmeasured::NotYet),
            0.0,
        )
    }
}

/// Where the shares of one joint path report: each share's terminal on
/// `done_tx`, which holds a report for each arm of the path, the token the
/// path's action cancels on the goal's cancel, and the flag a share raises
/// when it fails, which ends the other shares.
#[derive(Clone)]
pub struct ShareReply {
    pub done_tx: mpsc::Sender<ShareReport>,
    pub cancelled: CancellationToken,
    pub failed: Arc<AtomicBool>,
}

impl Cancellable for ShareReply {
    fn cancelled(&self) -> Cancelled<'_> {
        Box::pin(self.cancelled.cancelled())
    }

    fn cancel_reason(&self) -> Option<String> {
        self.cancelled
            .is_cancelled()
            .then(|| SHARE_CANCELLED.to_string())
    }
}

impl ShareReply {
    /// How the share ends before its path does, or `None` while nothing ends
    /// it: cancelled once the goal is, failed once another share failed.
    fn interruption(&self) -> Option<Outcome> {
        if let Some(reason) = self.cancel_reason() {
            return Some(Outcome::Cancelled(reason));
        }
        self.failed
            .load(Ordering::Acquire)
            .then(|| Outcome::Failed(Failure::new(FailureKind::AttemptFailed, OTHER_SHARE_FAILED)))
    }

    /// `failure` of the share of the arm `arm` in a path of `arms`, as
    /// [`share_failure`] gives it, with the flag that ends the other shares
    /// raised.
    fn share_failed(&self, failure: Failure, arm: ArmId, arms: PathArms) -> PathFailure {
        self.failed.store(true, Ordering::Release);
        share_failure(failure, arm, arms).into()
    }

    /// Send `report` to the path's action. Its channel holds a report for
    /// each arm of the path, and each share reports once, so the send finds
    /// room while the action waits.
    fn send(&self, report: ShareReport) {
        let arm = LIMBS.arm_name(report.arm);
        if self.done_tx.try_send(report).is_err() {
            error!("{arm}: the action of the joint path stopped waiting for its shares");
        }
    }
}

/// `failure` of the share of the arm `arm` in a path of `arms`: labelled
/// with the arm's name on a path of both arms, and as it is on a path of
/// one, whose goal names that arm.
fn share_failure(failure: Failure, arm: ArmId, arms: PathArms) -> Failure {
    match arms {
        PathArms::Both => failure.labelled(LIMBS.arm_name(arm)),
        PathArms::One(_) => failure,
    }
}

/// One arm's share of a joint path: where it stands on the path, the arms
/// the path moves, where the share reports, the settle it ends by, and the
/// contact gap of the path's goal.
pub(super) struct PathShare {
    stage: ShareStage,
    arms: PathArms,
    reply: ShareReply,
    settle: Settle<JointVec>,
    contact: ContactGap,
    _move_slot: SlotRelease,
}

/// Where a share of a joint path stands on its path.
enum ShareStage {
    /// Holding the arm's command where it stands until a judgment of the
    /// path, `judgment` its id, lets the path run, `start` what the arm's
    /// run start is checked against.
    Awaiting {
        judgment: JudgmentId,
        start: ShareStart,
    },
    /// Following the trajectory through both arms' joints, of which the arm
    /// follows its own joints, on the path's clock: the clock plays on by the
    /// share of each step the governor allows, and the path is played to its
    /// end once the clock is. `started` is when the path started on the
    /// machine's clock, which `action_time` counts from.
    Following {
        traj: JointTrajectory<DUAL_DOF>,
        started: tokio::time::Instant,
    },
}

/// What a share's arm is checked against on the tick its path starts: its
/// joints where it measured when the coordinator took the goal, clamped into
/// its joint limits, and the goal's expected start of the arm, none when the
/// goal gives none.
#[derive(Clone, Copy)]
struct ShareStart {
    taken: JointVec,
    expected: Option<JointVec>,
}

impl ShareStart {
    /// Fail the path where the arm `arm` measures `measured` on the tick
    /// the path starts, `run` clamped into its joint limits: farther than
    /// `tolerance` in a joint from the goal's expected start, as the
    /// coordinator checks it when it takes the goal, or `run` farther than
    /// that from where it measured then ([`check_start`]).
    fn check_run_start(
        &self,
        arm: ArmId,
        measured: &JointVec,
        run: &JointVec,
        tolerance: f64,
    ) -> Result<(), Failure> {
        if let Some(expected) = &self.expected {
            check_start(arm, StartCheck::Expected, expected, measured, tolerance)?;
        }
        check_start(arm, StartCheck::Taken, &self.taken, run, tolerance)
    }
}

impl PathShare {
    /// Whether the share's path runs: its arm follows it, where a share that
    /// waits for the path's judgment still holds its arm's command.
    pub(super) fn runs(&self) -> bool {
        matches!(self.stage, ShareStage::Following { .. })
    }

    /// The goal of the share's path.
    pub(super) fn goal(&self) -> &dyn Cancellable {
        &self.reply
    }

    /// Fail the share of `planner`'s arm with `failure`, as
    /// [`ShareReply::share_failed`] gives it, with no result.
    pub(super) fn fail(self, planner: &Planner, failure: Failure) {
        let failure = self.reply.share_failed(failure, planner.arm, self.arms);
        self.reply.send(ShareReport::failed(planner, failure));
    }

    /// End the share of `planner`'s arm on `outcome`, its failure as
    /// [`ShareReply::share_failed`] gives it, the arm measuring `measured`:
    /// the wall-clock seconds since its path started, none for a share whose
    /// path has not started.
    pub(super) fn end(self, planner: &Planner, outcome: Outcome, measured: Measurement) {
        let elapsed_s = match &self.stage {
            ShareStage::Awaiting { .. } => 0.0,
            ShareStage::Following { started, .. } => started.elapsed().as_secs_f64(),
        };
        let outcome =
            outcome.map_failure(|failure| self.reply.share_failed(failure, planner.arm, self.arms));
        let report = ShareReport::ended(planner.arm, outcome, planner, &measured, elapsed_s);
        self.reply.send(report);
    }
}

/// What a tick finds of the contact of a path's arms: the contact the share's
/// own arm stands on, and whether an arm of the path stands on one. A contact
/// of one arm ends every share of its path on that tick.
#[derive(Clone, Copy)]
pub(super) struct PathContact {
    this_arm: Option<Contact>,
    on_the_path: bool,
}

impl PathContact {
    /// The contact of a share whose path moves its arm alone.
    pub(super) fn of_one(this_arm: Option<Contact>) -> Self {
        Self {
            this_arm,
            on_the_path: this_arm.is_some(),
        }
    }

    /// `outcome` as the share of this arm reports it: an end on contact
    /// names whether the contact is this arm's own.
    fn of_this_arm(self, outcome: Outcome) -> Outcome {
        match outcome {
            Outcome::Contact { .. } => Outcome::Contact {
                this_arm: self.this_arm.is_some(),
            },
            other => other,
        }
    }
}

/// The step a share of a path proposed this tick: from the held setpoint
/// toward the next point of its path, or to the held setpoint itself while
/// the path is judged, at `at`, the arm measuring `measured`.
/// The share of it the governor allows is the pace the path's clock plays on
/// at.
#[derive(Clone, Copy)]
pub(super) struct ProposedStep {
    pub(super) from: JointVec,
    pub(super) to: JointVec,
    pub(super) at: Instant,
    pub(super) measured: ArmState,
}

impl ProposedStep {
    /// The point `share` of the way from `from` to `to`: `to` itself for
    /// the whole step, so a whole step lands on the path's point.
    fn along(&self, share: Pace) -> JointVec {
        if share == Pace::FULL {
            return self.to;
        }
        std::array::from_fn(|i| self.from[i] + share.get() * (self.to[i] - self.from[i]))
    }

    /// The share of the step `governed` covers along it, from 0 at `from` to
    /// 1 at `to`; a step that moves nothing is all covered.
    fn pace(&self, governed: &JointVec) -> Pace {
        let step: JointVec = std::array::from_fn(|i| self.to[i] - self.from[i]);
        let length_sq: f64 = step.iter().map(|d| d * d).sum();
        if length_sq == 0.0 {
            return Pace::FULL;
        }
        let covered: f64 = (0..ARM_DOF)
            .map(|i| (governed[i] - self.from[i]) * step[i])
            .sum();
        Pace::clamped(covered / length_sq)
    }
}

impl Planner {
    /// Whether the arm runs a move.
    fn moving(&self) -> bool {
        !matches!(self.mode, Mode::Follow)
    }

    /// The arms of the joint path whose share the arm holds, if it holds one,
    /// whether the share waits for the path's judgment or follows the path.
    fn path_arms(&self) -> Option<PathArms> {
        match &self.mode {
            Mode::PathShare(PathShare { arms, .. }) => Some(*arms),
            _ => None,
        }
    }

    /// The share of the step a joint path proposed this tick that `governed`
    /// covers, when one did.
    pub(super) fn pace_of(&self, governed: &JointVec) -> Option<Pace> {
        self.proposed.map(|step| step.pace(governed))
    }

    /// The contact the arm of a share that follows its path stands on, on the
    /// step it proposed this tick and before its commit
    /// ([`Planner::find_contact`]). The plan is over once the step plays the
    /// path to its end, which a path that the guard holds back reaches after
    /// its planned end, or once the settle timeout has passed.
    pub(super) fn find_path_contact(&mut self) -> Option<Contact> {
        let step = self.proposed?;
        let Mode::PathShare(PathShare {
            stage: ShareStage::Following { traj, .. },
            settle,
            contact,
            ..
        }) = &self.mode
        else {
            return None;
        };
        let (gap, clock) = (*contact, traj.clock());
        let over = clock.fraction(step.at) >= 1.0 || step.at >= planned_end(clock) + settle.timeout;
        self.find_contact(gap, &step.measured, over)
    }

    /// Adopt `governed`, play a joint path's clock on at `pace`, and end the
    /// arm's share as [`verdict`] judges the arm the step was proposed at:
    /// settled once the arm stands within the tolerance of the path's end
    /// with the path played to it; on contact once an arm of the path stands
    /// on one, as `contact` says; timed out once the settle timeout has
    /// passed since the planned end, with the arm short of the end or with
    /// the path unfinished, which the guard held back. A share that settled
    /// holds the governed setpoint, and any other leaves its arm where it
    /// stands ([`Planner::hold_where_it_stands`]).
    pub(super) fn commit_paced(
        &mut self,
        governed: JointVec,
        pace: Option<Pace>,
        contact: PathContact,
    ) {
        self.setpoint = governed;
        let (Some(step), Some(pace)) = (self.proposed.take(), pace) else {
            return;
        };
        let Mode::PathShare(PathShare {
            stage: ShareStage::Following { traj, .. },
            settle,
            ..
        }) = &mut self.mode
        else {
            return;
        };
        traj.advance(step.at, pace);
        let end = arm_joints(&traj.end(), self.arm);
        let judged = settle_outcome(
            &step.measured.positions,
            &end,
            contact.on_the_path,
            settle,
            traj.clock(),
            step.at,
        );
        let Some(outcome) = judged.map(|outcome| contact.of_this_arm(outcome)) else {
            return;
        };
        if let Some(found) = contact.this_arm.filter(|_| outcome.ended_on_contact()) {
            self.log_contact(&found, &step.measured);
        }
        if outcome.ended_short() {
            self.hold_where_it_stands(step.measured.positions);
        }
        if let Mode::PathShare(share) = std::mem::replace(&mut self.mode, Mode::Follow) {
            share.end(self, outcome, Ok(step.measured));
        }
    }

    /// One tick of the arm's share of a joint path: end the share as its
    /// reply's interruption says, which leaves the arm where it stands once
    /// its path runs and its command as it is before ([`Planner::end_move`]);
    /// while the path waits for its judgment, hold the arm's command where it
    /// stands; once it runs, propose the arm's half of the path's next point.
    /// The share settles in its commit ([`Planner::commit_paced`]). A
    /// terminal drops `m` (and with it the slot release), releasing the move
    /// slot.
    pub(super) fn advance_path_share(
        &mut self,
        m: PathShare,
        measured: ArmState,
        now: Instant,
    ) -> Advance {
        if let Some(outcome) = m.reply.interruption() {
            let end = self.end_move(
                &outcome,
                self.setpoint,
                m.runs().then_some(measured.positions),
            );
            m.end(self, outcome, Ok(measured));
            return end;
        }
        let origin = Origin::OnPath(m.arms);
        let traj = match &m.stage {
            ShareStage::Awaiting { .. } => {
                return Advance {
                    target: self.setpoint,
                    next_mode: Mode::PathShare(m),
                    origin,
                };
            }
            ShareStage::Following { traj, .. } => traj,
        };
        let target = arm_joints(&traj.sample(now), self.arm);
        Advance {
            target,
            next_mode: Mode::PathShare(m),
            origin,
        }
    }

    /// Start the arm's share that waits for `judgment`, if it holds one, on
    /// `traj`, the judged path, the arm's command moved onto `start`, the
    /// arm's joints at the path's start, and its contact check started over.
    fn start_awaited(
        &mut self,
        judgment: JudgmentId,
        traj: &JointTrajectory<DUAL_DOF>,
        start: JointVec,
    ) {
        if !self.awaits(judgment) {
            return;
        }
        if let Mode::PathShare(m) = &mut self.mode {
            m.stage = ShareStage::Following {
                traj: traj.clone(),
                started: tokio::time::Instant::now(),
            };
        }
        self.setpoint = start;
        self.reset_contact_check();
        self.stream_smoothing.reset();
    }

    /// End the arm's share that waits for `judgment`, if it holds one, with
    /// `failure`, handing the arm back to Follow with its command where it
    /// held.
    fn fail_awaited(&mut self, judgment: JudgmentId, failure: &PathFailure) {
        if !self.awaits(judgment) {
            return;
        }
        if let Mode::PathShare(m) = std::mem::replace(&mut self.mode, Mode::Follow) {
            m.reply.send(ShareReport::failed(self, failure.clone()));
        }
    }

    /// Whether the arm holds a share that waits for `judgment`.
    fn awaits(&self, judgment: JudgmentId) -> bool {
        self.awaited_start(judgment).is_some()
    }

    /// What the arm's run start is checked against on the path whose
    /// `judgment` the arm's share waits for, if it holds one.
    fn awaited_start(&self, judgment: JudgmentId) -> Option<ShareStart> {
        match &self.mode {
            Mode::PathShare(PathShare {
                stage:
                    ShareStage::Awaiting {
                        judgment: id,
                        start,
                    },
                ..
            }) if *id == judgment => Some(*start),
            _ => None,
        }
    }

    /// Fail the arm's share of a path with `failure`, if it holds one,
    /// handing the arm back to Follow; any other move runs on.
    pub fn fail_path_share(&mut self, failure: Failure) {
        match std::mem::replace(&mut self.mode, Mode::Follow) {
            Mode::PathShare(share) => share.fail(self, failure),
            other => self.mode = other,
        }
    }

    /// Drop the arm's share of a path whose action is gone, handing the arm
    /// back to Follow where it holds its setpoint, and freeing its move slot.
    pub fn drop_share(&mut self) {
        if matches!(self.mode, Mode::PathShare(_)) {
            self.mode = Mode::Follow;
        }
    }
}

/// How a share with `settle` ends with the arm measuring `measured` against
/// `end`, the path's end, its clock at `clock`, at `now`, as [`verdict`]
/// judges it: settled, from the planned end on, once the arm stands within
/// the tolerance with the clock played to the end; on contact when `contact`
/// says the arm stands past the goal's contact gap; timed out once the
/// timeout has passed since the planned end, with how far the arm stands
/// from the end or with the path unfinished.
fn settle_outcome(
    measured: &JointVec,
    end: &JointVec,
    contact: bool,
    settle: &Settle<JointVec>,
    clock: &MotionClock,
    now: Instant,
) -> Option<Outcome> {
    let shortfall = || match joint_shortfall(measured, end, &settle.tolerance) {
        None if !clock.is_complete() => Some(PATH_UNFINISHED.to_string()),
        shortfall => shortfall,
    };
    verdict(shortfall, contact, planned_end(clock), now, settle.timeout).map(Outcome::from)
}

/// Start `goal` on every arm its path names at once, or fail it before any
/// arm moves, freeing its arms:
/// - with `precondition_failed` when an arm runs another move, and with the
///   stale failure when an arm has no fresh measurement in `measured`, each
///   as [`PathOrder::failure_of`] gives it;
/// - with `precondition_failed` when an arm measures outside the start
///   tolerance of its expected start ([`check_start`]).
///
/// The path starts at the joints each named arm measures in `measured`,
/// clamped into the arm's joint limits, the arms it does not name held at
/// their setpoints, and runs from there through each waypoint, timed under
/// both arms' limits. Each named arm's planner holds its share and its arm's
/// slot release, and holds its arm's command where it stands until the path
/// is judged. The path's judgment is what this gives: [`judge_path`] judges
/// it, and [`resume_judged_path`] starts the shares on the judgment, judges
/// the path again from where the arms stand, or fails them.
pub fn start_path(
    planners: &mut PerArm<Planner, ARMS>,
    goal: PathGoal,
    measured: &PerArm<Measurement, ARMS>,
) -> Result<PathJudgment, Failure> {
    let PathGoal {
        path,
        expected_starts,
        settle,
        contact,
        reply,
        move_slots,
    } = goal;
    let arms = &path.arms;
    let path_arms = arms.path_arms();
    let starts = arms
        .ids()
        .iter()
        .zip(&expected_starts)
        .map(|(&arm, expected)| {
            let planner = &planners[arm];
            if planner.moving() {
                let busy = Failure::new(FailureKind::PreconditionFailed, ANOTHER_MOVE_IN_FLIGHT);
                return Err(arms.failure_of(arm, busy));
            }
            let measured = measured[arm]
                .map_err(|_| arms.failure_of(arm, stale_failure()))?
                .positions;
            if let Some(expected) = expected {
                let tolerance = planner.cfg.start_tolerance_rad;
                check_start(arm, StartCheck::Expected, expected, &measured, tolerance)?;
            }
            Ok(clamp_into(&planner.cfg.limits, &measured))
        })
        .collect::<Result<Vec<JointVec>, Failure>>()?;
    let joined =
        |of: &dyn Fn(&Planner) -> JointVec| dual_joints(&PerArm::from_fn(|arm| of(&planners[arm])));
    let held = PerArm::from_fn(|arm| planners[arm].setpoint);
    let start = arms.placed(&starts.concat(), &held);
    let plan = PathPlan {
        waypoints: std::iter::once(dual_joints(&start))
            .chain(
                path.waypoints
                    .iter()
                    .map(|waypoint| dual_joints(&arms.placed(waypoint, &start))),
            )
            .collect(),
        max_velocity: joined(&|p: &Planner| p.cfg.max_joint_velocity_rad_s),
        max_acceleration: joined(&|p: &Planner| p.cfg.max_joint_acceleration_rad_s2),
        duration: path.duration,
    };
    let id = JudgmentId::next();
    for ((&arm, move_slot), expected) in arms.ids().iter().zip(move_slots).zip(expected_starts) {
        planners[arm].mode = Mode::PathShare(PathShare {
            stage: ShareStage::Awaiting {
                judgment: id,
                start: ShareStart {
                    taken: start[arm],
                    expected,
                },
            },
            arms: path_arms,
            reply: reply.clone(),
            settle: Settle {
                tolerance: arms
                    .joints_of(&settle.tolerance, arm)
                    .expect("a tolerance for each arm of the path"),
                timeout: settle.timeout,
            },
            contact,
            _move_slot: move_slot,
        });
    }
    Ok(PathJudgment {
        id,
        plan,
        arms: path_arms,
        judgments: 1,
    })
}

/// Judge the path `plan` times from `now` for `arms` against `guard`, before
/// any arm moves along it: `rejected` when the joint velocity and acceleration
/// caps cannot run it within [`MAX_MOVE_DURATION_S`] ([`check_move_time`]),
/// and `unreachable` when `checker` finds that the guard would hold an arm
/// short of it, both from the path's start. The coordinator runs it beside the
/// loop, so it takes as long as the path is long and the loop ticks on, and
/// raises `stop` once the path's goal ends: a judgment that finds `stop`
/// raised when it begins times nothing, and the check ends at its next
/// measured probe.
pub fn judge_path(
    plan: &PathPlan,
    arms: PathArms,
    guard: &GuardAt,
    checker: &mut dyn PathGuard,
    stop: &AtomicBool,
    now: Instant,
) -> Result<(), PathFailure> {
    if stop.load(Ordering::Acquire) {
        return Err(PathFailure::Unreachable(PathBlocked::Stopped.to_string()));
    }
    let traj = plan.trajectory(now);
    check_move_time(&traj, "path", "split it into paths of fewer waypoints")?;
    checker
        .check(arms, guard, traj.path(), stop)
        .map_err(PathFailure::Unreachable)
}

/// The most an arm of a joint path may stand from the start the path was
/// judged from, in every joint, on the tick the path starts, for the path to
/// play as judged: the change in every joint under which a joint path takes a
/// waypoint as a repeat of the one before it, 0.001 rad.
const RUN_START_SLACK_RAD: f64 = MIN_JOINT_CHANGE_RAD;

/// How long, at least, an arm has to settle before a joint path plays: an arm
/// still farther than [`RUN_START_SLACK_RAD`] from the start of the last
/// judgment fails the path. In simulation at a 10 ms control period, an OpenArm
/// sent a path the moment its move completed settled within 9 judgments.
const PATH_SETTLE_WINDOW: Duration = Duration::from_millis(200);

/// How many times a joint path may be judged before it plays, the first judgment
/// included, in a loop of `cycle_period`: each judgment is read on a tick after
/// the one before it, so the judgments span [`PATH_SETTLE_WINDOW`] at least.
fn max_path_judgments(cycle_period: Duration) -> u32 {
    ticks_within(PATH_SETTLE_WINDOW, cycle_period)
}

/// Whether the shares of a judged path still wait for it.
pub enum Resumed {
    /// Each share that waited for the path started on it or ended.
    Done,
    /// An arm of the path has no measurement yet: the path waits for a later
    /// tick.
    AwaitsMeasurement,
    /// An arm of the path stands farther than [`RUN_START_SLACK_RAD`] from
    /// the start the path was judged from: the shares wait for this judgment
    /// of the path from where its arms stand now.
    JudgeAgain(Box<PathJudgment>),
}

/// Start the shares that wait for `judgment` when `verdict` lets them, at
/// `now`, on the path the judgment judged, each named arm's command moved
/// onto its joints at the path's start; or end each share with the verdict's
/// failure, the path's own and no arm's, running none of the path, each
/// command where it held. The shares start once every share's arm has a
/// measurement: while one does not, the path waits for a later tick. Each
/// named arm's run start is its joints in `measured`, clamped into its joint
/// limits as its start is when the coordinator takes the goal, and:
/// - an arm that measures farther than its start tolerance from the goal's
///   expected start in a joint, or whose run start stands that far from where
///   it measured when the coordinator took the goal, ends each share with
///   `precondition_failed`, naming the arm and the joint
///   ([`ShareStart::check_run_start`]);
/// - a run start farther than [`RUN_START_SLACK_RAD`] from the path's start
///   in a joint has the path judged again from the run starts, the arm the
///   path does not name where the path holds it ([`Resumed::JudgeAgain`]),
///   and after [`max_path_judgments`] judgments ends each share with
///   `precondition_failed`, naming the arm that still moves.
///
/// A share its goal's cancel, the stop or a stale follower already ended
/// waits for nothing, so the verdict leaves it.
pub fn resume_judged_path(
    planners: &mut PerArm<Planner, ARMS>,
    judgment: &PathJudgment,
    verdict: &Result<(), PathFailure>,
    measured: &PerArm<Measurement, ARMS>,
    now: Instant,
) -> Resumed {
    let awaited: Vec<(ArmId, ShareStart)> = PerArm::<(), ARMS>::ids()
        .filter_map(|arm| Some((arm, planners[arm].awaited_start(judgment.id)?)))
        .collect();
    if awaited.is_empty() {
        return Resumed::Done;
    }
    if let Err(failure) = verdict {
        fail_awaiting_shares(planners, judgment.id, failure);
        return Resumed::Done;
    }
    let measured_at_start = awaited
        .iter()
        .map(|&(arm, start)| Some((arm, start, measured[arm].ok()?.positions)))
        .collect::<Option<Vec<(ArmId, ShareStart, JointVec)>>>();
    let Some(measured_at_start) = measured_at_start else {
        return Resumed::AwaitsMeasurement;
    };
    let run_starts: Vec<(ArmId, JointVec)> = measured_at_start
        .iter()
        .map(|&(arm, _, at)| (arm, clamp_into(&planners[arm].cfg.limits, &at)))
        .collect();
    let refused =
        measured_at_start
            .iter()
            .zip(&run_starts)
            .find_map(|(&(arm, start, at), (_, run))| {
                let tolerance = planners[arm].cfg.start_tolerance_rad;
                start.check_run_start(arm, &at, run, tolerance).err()
            });
    if let Some(failure) = refused {
        fail_awaiting_shares(planners, judgment.id, &failure.into());
        return Resumed::Done;
    }
    let path_start = judgment.plan.start();
    let still_moving = run_starts
        .iter()
        .filter_map(|&(arm, run)| {
            let judged = arm_joints(&path_start, arm);
            let (joint, off) = farthest_outside(&run, &judged, &[RUN_START_SLACK_RAD; ARM_DOF])?;
            Some((arm, joint, off))
        })
        .max_by(|a, b| a.2.total_cmp(&b.2));
    if let Some((arm, joint, off)) = still_moving {
        if judgment.judgments >= max_path_judgments(planners[arm].cfg.cycle_period) {
            let failure = unsettled(arm, joint, off, judgment.judgments);
            fail_awaiting_shares(planners, judgment.id, &failure.into());
            return Resumed::Done;
        }
        let run_start = PerArm::from_fn(|arm| {
            run_starts
                .iter()
                .find_map(|&(named, run)| (named == arm).then_some(run))
                .unwrap_or_else(|| arm_joints(&path_start, arm))
        });
        return Resumed::JudgeAgain(Box::new(judgment.again_from(dual_joints(&run_start))));
    }
    let traj = judgment.plan.trajectory(now);
    info!(
        "joint path start for {:?} through {} waypoint(s), duration={:.3}s, judged {} time(s)",
        judgment.arms,
        judgment.plan.waypoints.len() - 1,
        traj.clock().duration().as_secs_f64(),
        judgment.judgments
    );
    for &(arm, _) in &run_starts {
        planners[arm].start_awaited(judgment.id, &traj, arm_joints(&path_start, arm));
    }
    Resumed::Done
}

/// The failure of a path whose arm `arm` still stands `off` rad from
/// the start of its last of `judgments` judgments at `joint`, counted from 0.
fn unsettled(arm: ArmId, joint: usize, off: f64, judgments: u32) -> Failure {
    Failure::new(
        FailureKind::PreconditionFailed,
        format!(
            "{} still moved {off:.3} rad at joint {} while its path was judged {judgments} \
             times; let the arm settle and send the path again",
            LIMBS.arm_name(arm),
            joint + 1
        ),
    )
}

/// End each arm's share that waits for `judgment` with `failure`
/// ([`Planner::fail_awaited`]).
fn fail_awaiting_shares(
    planners: &mut PerArm<Planner, ARMS>,
    judgment: JudgmentId,
    failure: &PathFailure,
) {
    for arm in PerArm::<(), ARMS>::ids() {
        planners[arm].fail_awaited(judgment, failure);
    }
}

/// What a path's start check compares an arm's joints with.
enum StartCheck {
    /// The goal's expected start, against the joints the arm measures when
    /// the coordinator takes the goal, and on the tick the path starts.
    Expected,
    /// Where the arm measured when the coordinator took the goal, clamped
    /// into its joint limits, against its run start, the joints it measures
    /// once the path is judged, clamped the same way.
    Taken,
}

/// Fail the path where the arm `arm` stands at `joints`, farther than
/// `tolerance` from `reference`, what `check` compares with, in a joint,
/// naming the arm and the joint farthest past it, counted from 1 in the
/// arm's joint order, and what to do: plan the path from where the arm
/// stands, or send it again once the arm moved while it was planned.
fn check_start(
    arm: ArmId,
    check: StartCheck,
    reference: &JointVec,
    joints: &JointVec,
    tolerance: f64,
) -> Result<(), Failure> {
    let Some((joint, off)) = farthest_outside(joints, reference, &[tolerance; ARM_DOF]) else {
        return Ok(());
    };
    let (arm, joint) = (LIMBS.arm_name(arm), joint + 1);
    let message = match check {
        StartCheck::Expected => format!(
            "{arm} stands {off:.3} rad from expected_start_joint_positions at joint {joint}, past \
             the {tolerance:.3} rad start tolerance; plan the path from where the arm stands"
        ),
        StartCheck::Taken => format!(
            "{arm} stands {off:.3} rad at joint {joint} from where it stood when the path was \
             taken, past the {tolerance:.3} rad start tolerance; send the path again"
        ),
    };
    Err(Failure::new(FailureKind::PreconditionFailed, message))
}

/// Fail a move whose trajectory `traj` takes longer than
/// [`MAX_MOVE_DURATION_S`], with `rejected` and its time. The duration a goal
/// requests lies within that ceiling, so such a trajectory takes the time
/// the joint velocity and acceleration caps run it in. `what` names the move
/// and `remedy` what the caller does about it.
pub(super) fn check_move_time<const N: usize>(
    traj: &JointTrajectory<N>,
    what: &str,
    remedy: &str,
) -> Result<(), Failure> {
    let time_s = traj.clock().duration().as_secs_f64();
    if time_s <= MAX_MOVE_DURATION_S {
        return Ok(());
    }
    Err(Failure::new(
        FailureKind::Rejected,
        format!(
            "the joint velocity and acceleration caps take {time_s:.1} s to run this {what}, \
             past the {MAX_MOVE_DURATION_S:.0} s a move may take; {remedy}"
        ),
    ))
}

/// Whether both planners hold their shares of one path of both arms.
fn on_one_path(planners: &PerArm<Planner, ARMS>) -> bool {
    planners
        .iter()
        .all(|planner| planner.path_arms() == Some(PathArms::Both))
}

/// `candidates`, the shares of a path of both arms stepped one share along
/// their proposed steps along the path: the smallest of the shares each arm's
/// chase took, so the step through every arm's joints keeps its line whatever
/// caps one arm's chase. Any other candidates as they are.
pub fn chase_together(
    planners: &PerArm<Planner, ARMS>,
    candidates: PerArm<JointVec, ARMS>,
) -> PerArm<JointVec, ARMS> {
    if !on_one_path(planners) {
        return candidates;
    }
    let Some(proposed) = PerArm::from_fn(|arm| planners[arm].proposed).transpose() else {
        return candidates;
    };
    let share = PerArm::<(), ARMS>::ids()
        .map(|arm| proposed[arm].pace(&candidates[arm]))
        .reduce(slower)
        .expect("a robot of one arm or more");
    proposed.map(|_, step| step.along(share))
}

/// The slower of two paces.
fn slower(a: Pace, b: Pace) -> Pace {
    if a <= b { a } else { b }
}

/// Commit each arm's governed setpoint as [`Planner::commit`] does, except
/// that the shares of a path of both arms, each holding a clone of the path's
/// trajectory, play their clocks on at one pace, the smaller of the two arms'
/// shares of their steps, so the two clocks stay together. The governor
/// scales the step of a path of both arms as one, so the two shares agree.
/// The two shares are judged on one reading of the contact of both arms, so
/// the contact of one arm ends both on that tick.
pub fn commit_both(planners: &mut PerArm<Planner, ARMS>, governed: &PerArm<JointVec, ARMS>) {
    let shared = on_one_path(planners)
        .then(|| {
            PerArm::<_, ARMS>::from_fn(|arm| planners[arm].pace_of(&governed[arm])).transpose()
        })
        .flatten()
        .map(|paces| {
            paces
                .into_iter()
                .reduce(slower)
                .expect("a robot of one arm or more")
        });
    let Some(pace) = shared else {
        for arm in PerArm::<(), ARMS>::ids() {
            planners[arm].commit(governed[arm]);
        }
        return;
    };
    let on_contact = PerArm::<_, ARMS>::from_fn(|arm| planners[arm].find_path_contact());
    let on_the_path = on_contact.iter().any(Option::is_some);
    for arm in PerArm::<(), ARMS>::ids() {
        let contact = PathContact {
            this_arm: on_contact[arm],
            on_the_path,
        };
        planners[arm].commit_paced(governed[arm], Some(pace), contact);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::goal_queue::goal_queue;
    use crate::test_support::{LEFT, RIGHT};

    use std::sync::atomic::AtomicBool;

    use control_core::positive_finite::PositiveFinite;

    use crate::planner::Tick;
    use crate::planner::{Goal, MAX_STEPS_PAST_GAP};
    use crate::test_support::{
        ARMS_WOULD_MEET, BOTH_HELD, NO_STOP, OpenGuard, Refusing, claimed, claimed_move_slot,
        clear_hold, distance_to_segment, measured_at, measured_at_setpoints, path_goal_through,
        plan_config, planner_holding, share_reply, standing_at, stopped_by, test_guard,
        test_settle,
    };
    use control_core::move_slot::{MoveSlot, SlotRelease};

    /// Where the path tests take the arms from [`BOTH_HELD`], inside v1's
    /// limits: the left shoulder 0.4 rad out, the right elbow 0.1 rad in.
    const BOTH_TO: PerArm<JointVec, ARMS> = PerArm::new([
        [0.0, -1.2, 0.0, 1.2, 0.0, 0.0, 0.0],
        [0.0, 0.8, 0.0, 1.3, 0.0, 0.0, 0.0],
    ]);

    /// The order of the arms `arm_names` names.
    fn order(arm_names: &[&str]) -> ArmOrder {
        ArmOrder::parse(arm_names).expect("the arms of this robot, each once")
    }

    /// Both arms' planners, each holding its arm at `held`.
    fn planners_holding(held: PerArm<JointVec, ARMS>) -> PerArm<Planner, ARMS> {
        PerArm::from_fn(|arm| planner_holding(arm, held[arm]))
    }

    /// The outcome of the report `received` holds.
    fn outcome(
        received: Result<ShareReport, mpsc::error::TryRecvError>,
    ) -> Option<Outcome<PathFailure>> {
        received.ok().map(|report| report.outcome)
    }

    /// A goal of a path of `arms` to `to` over `duration` at least, with
    /// no expected start and [`test_settle`], reporting on `reply`, holding
    /// `claims`, the releases of the claims on its arms in their order.
    fn path_goal(
        arms: &ArmOrder,
        to: &PerArm<JointVec, ARMS>,
        duration: Duration,
        reply: ShareReply,
        claims: Vec<SlotRelease>,
    ) -> PathGoal {
        path_goal_through(arms, &[*to], duration, test_settle(arms), reply, claims)
    }

    /// Start `goal` on `planners` at `now`, each arm measured where it is
    /// held, and judge its path at once with `checker`: the failure of the
    /// start, or of the judgment.
    fn start(
        planners: &mut PerArm<Planner, ARMS>,
        goal: PathGoal,
        checker: &mut dyn PathGuard,
        now: Instant,
    ) -> Result<(), PathFailure> {
        let measured = measured_at_setpoints(planners);
        let guard = test_guard(planners);
        let judgment = start_path(planners, goal, &measured)?;
        let verdict = judge_path(
            &judgment.plan,
            judgment.arms,
            &guard,
            checker,
            &NO_STOP,
            Instant::now(),
        );
        let resumed = resume_judged_path(planners, &judgment, &verdict, &measured, now);
        assert!(matches!(resumed, Resumed::Done), "the path starts or ends");
        verdict
    }

    /// One tick of both planners at `now`, each arm measuring where it was
    /// governed last, with no goal queued.
    async fn tick_both(planners: &mut PerArm<Planner, ARMS>, now: Instant) -> PerArm<Tick, ARMS> {
        let measured = PerArm::from_fn(|arm| planners[arm].setpoint());
        tick_both_measuring(planners, &measured, now).await
    }

    /// One tick of both planners at `now`, each arm measuring its joints in
    /// `measured`, with no goal queued.
    async fn tick_both_measuring(
        planners: &mut PerArm<Planner, ARMS>,
        measured: &PerArm<JointVec, ARMS>,
        now: Instant,
    ) -> PerArm<Tick, ARMS> {
        let measured = PerArm::from_fn(|arm| standing_at(measured[arm]));
        tick_both_reporting(planners, measured, now).await
    }

    /// One tick of both planners at `now`, the latest state of each arm in
    /// `states`, with no goal queued.
    async fn tick_both_reporting(
        planners: &mut PerArm<Planner, ARMS>,
        states: PerArm<ArmState, ARMS>,
        now: Instant,
    ) -> PerArm<Tick, ARMS> {
        let (_goal_tx, mut goals) = goal_queue(1);
        let move_slot = MoveSlot::default();
        let mut ticks = Vec::new();
        for arm in PerArm::<(), ARMS>::ids() {
            ticks.push(
                planners[arm]
                    .tick(
                        states[arm],
                        None,
                        &mut goals,
                        &move_slot,
                        &clear_hold(),
                        now,
                    )
                    .await,
            );
        }
        let [left, right]: [Tick; 2] = ticks.try_into().ok().expect("a tick per arm");
        PerArm::new([left, right])
    }

    /// The trajectory through both arms' joints whose share `planner`
    /// follows.
    fn path_of(planner: &Planner) -> &JointTrajectory<DUAL_DOF> {
        let Mode::PathShare(PathShare {
            stage: ShareStage::Following { traj, .. },
            ..
        }) = &planner.mode
        else {
            panic!("the arm follows its share of a joint path");
        };
        traj
    }

    // --- Arm orders ---------------------------------------------------------

    /// The governor steps the arms of a goal of both arms as one, and the arm
    /// of a goal of one arm alone.
    #[test]
    fn the_governor_steps_the_arms_a_goal_names() {
        assert_eq!(
            order(&["right_arm", "left_arm"]).path_arms(),
            PathArms::Both
        );
        assert_eq!(order(&["left_arm"]).path_arms(), PathArms::One(LEFT));
    }

    // --- Starting a path ----------------------------------------------------

    /// Where the tests' left arm measures when its setpoint lags it: 0.3 rad
    /// past [`BOTH_HELD`] at its first and third joints, inside v1's limits.
    fn lagging_left() -> JointVec {
        let mut lagging = BOTH_HELD[LEFT];
        lagging[0] += 0.3;
        lagging[2] += 0.3;
        lagging
    }

    /// A left-arm path through `waypoints` with `settle`, started on planners
    /// holding [`BOTH_HELD`] while the left arm measures `left`, and judged
    /// at once: the planners, the judgment, its verdict, and where the share
    /// reports.
    fn left_path_measured_at(
        left: JointVec,
        waypoints: &[PerArm<JointVec, ARMS>],
        settle: Duration,
    ) -> (
        PerArm<Planner, ARMS>,
        PathJudgment,
        Result<(), PathFailure>,
        mpsc::Receiver<ShareReport>,
    ) {
        let mut planners = planners_holding(BOTH_HELD);
        let arms = order(&["left_arm"]);
        let (_, claims) = claimed(&arms);
        let (reply, done_rx) = share_reply(&CancellationToken::new());
        let settle = Settle {
            timeout: settle,
            ..test_settle(&arms)
        };
        let goal = path_goal_through(&arms, waypoints, Duration::ZERO, settle, reply, claims);
        let measured = PerArm::new([Ok(standing_at(left)), Ok(standing_at(BOTH_HELD[RIGHT]))]);
        let judgment = start_path(&mut planners, goal, &measured).expect("the path starts");
        let verdict = judge_path(
            &judgment.plan,
            judgment.arms,
            &test_guard(&planners),
            &mut OpenGuard,
            &NO_STOP,
            Instant::now(),
        );
        (planners, judgment, verdict, done_rx)
    }

    /// The left arm measuring `left`, the right arm where the tests hold it.
    fn left_measuring(left: JointVec) -> PerArm<Measurement, ARMS> {
        PerArm::new([Ok(standing_at(left)), Ok(standing_at(BOTH_HELD[RIGHT]))])
    }

    /// A path starts at the joints each arm it names measures, the arm it
    /// does not name at its setpoint, whether or not the goal gives an
    /// expected start, here one within the start tolerance of the measured
    /// joints: the trajectory's first sample stands there. While the path is
    /// judged the arm's command holds at its lagging setpoint; on the tick
    /// the judgment lets the path run, the arm measuring where it did, the
    /// command moves onto the path's run start and the path's clock starts.
    #[tokio::test]
    async fn a_path_starts_at_the_joints_its_arms_measure() {
        let lagging = lagging_left();
        let mut near = lagging;
        near[1] += 0.005;
        for expected in [None, Some(near)] {
            let mut planners = planners_holding(BOTH_HELD);
            let arms = order(&["left_arm"]);
            let (_, claims) = claimed(&arms);
            let (reply, _done_rx) = share_reply(&CancellationToken::new());
            let mut goal = path_goal(&arms, &BOTH_TO, Duration::ZERO, reply, claims);
            goal.expected_starts = vec![expected];
            let measured = left_measuring(lagging);
            let judgment = start_path(&mut planners, goal, &measured).expect("the path starts");
            let t0 = Instant::now();
            let start = dual_joints(&PerArm::new([lagging, BOTH_HELD[RIGHT]]));
            assert_eq!(judgment.plan.trajectory(t0).sample(t0), start);

            let ticks = tick_both(&mut planners, t0).await;
            let candidates = ticks.map(|_, tick| tick.candidate);
            assert_eq!(
                candidates, BOTH_HELD,
                "the commands hold while the path is judged"
            );
            commit_both(&mut planners, &candidates);
            let verdict = judge_path(
                &judgment.plan,
                judgment.arms,
                &test_guard(&planners),
                &mut OpenGuard,
                &NO_STOP,
                Instant::now(),
            );
            let judged_at = t0 + plan_config().cycle_period;
            let resumed =
                resume_judged_path(&mut planners, &judgment, &verdict, &measured, judged_at);
            assert!(matches!(resumed, Resumed::Done), "the path starts");
            assert_eq!(
                planners[LEFT].setpoint(),
                lagging,
                "the command moves onto the path's run start"
            );
            assert_eq!(planners[RIGHT].setpoint(), BOTH_HELD[RIGHT]);
            assert_eq!(path_of(&planners[LEFT]).clock().motion_start(), judged_at);
            assert_eq!(path_of(&planners[LEFT]).sample(judged_at), start);
        }
    }

    /// From a setpoint that lags the measured joints, every command from the
    /// tick the path starts to its end lies on the rounded path from the
    /// measured start, where the command moves, and the path ends at its last
    /// waypoint.
    #[tokio::test]
    async fn every_command_of_a_started_path_lies_on_the_path_from_the_measured_start() {
        let lagging = lagging_left();
        let mut turn = BOTH_TO[LEFT];
        turn[3] -= 0.2;
        let waypoints = [BOTH_TO, PerArm::new([turn, BOTH_TO[RIGHT]])];
        let (mut planners, judgment, verdict, _done_rx) =
            left_path_measured_at(lagging, &waypoints, Duration::from_secs(1));
        let started = Instant::now();
        let measured = left_measuring(lagging);
        let resumed = resume_judged_path(&mut planners, &judgment, &verdict, &measured, started);
        assert!(matches!(resumed, Resumed::Done), "the path starts");

        let tick = plan_config().cycle_period;
        let mut commanded = Vec::new();
        for k in 0..2000 {
            if !planners[LEFT].moving() {
                break;
            }
            let ticks = tick_both(&mut planners, started + tick * k).await;
            commit_both(&mut planners, &ticks.map(|_, tick| tick.candidate));
            commanded.push(planners[LEFT].setpoint());
        }
        assert!(!planners[LEFT].moving(), "the path ends");
        assert_eq!(planners[LEFT].setpoint(), turn, "at its last waypoint");

        let corners: Vec<Vec<f64>> = std::iter::once(lagging)
            .chain(waypoints.iter().map(|w| w[LEFT]))
            .map(|left| dual_joints(&PerArm::new([left, BOTH_HELD[RIGHT]])).to_vec())
            .collect();
        let spacing = PositiveFinite::parse(1e-4).expect("a positive spacing");
        let path = RoundedPath::joint_path(&corners);
        let drawn: Vec<Vec<f64>> = path
            .arcs_every(spacing)
            .iter()
            .map(|&s| path.at(s))
            .collect();
        for (k, q) in commanded.iter().enumerate() {
            let at = dual_joints(&PerArm::new([*q, BOTH_HELD[RIGHT]]));
            let off = drawn
                .windows(2)
                .map(|w| distance_to_segment(&at, &w[0], &w[1]))
                .fold(f64::INFINITY, f64::min);
            assert!(off < 1e-6, "tick {k} commands {off} rad off the path");
        }
    }

    /// A path whose arm's setpoint lags its measured joints, settling with
    /// no time to spare, completes on the tick of its planned end: its clock
    /// starts on the tick the arm's command moves onto the path's run start.
    #[tokio::test]
    async fn a_path_with_no_settle_time_from_a_lagging_setpoint_completes() {
        let lagging = lagging_left();
        let (mut planners, judgment, verdict, mut done_rx) =
            left_path_measured_at(lagging, &[BOTH_TO], Duration::ZERO);
        let started = Instant::now();
        let measured = left_measuring(lagging);
        let resumed = resume_judged_path(&mut planners, &judgment, &verdict, &measured, started);
        assert!(matches!(resumed, Resumed::Done), "the path starts");
        let tick = plan_config().cycle_period;
        let end = started + path_of(&planners[LEFT]).clock().duration();
        let mut k = 0;
        while planners[LEFT].moving() {
            let now = started + tick * k;
            assert!(
                now < end + tick,
                "the share ends on the first tick from its planned end"
            );
            let ticks = tick_both(&mut planners, now).await;
            commit_both(&mut planners, &ticks.map(|_, tick| tick.candidate));
            k += 1;
        }
        let report = done_rx.try_recv().expect("the share reports");
        assert_eq!(report.outcome, Outcome::Complete);
    }

    /// A path of both arms started where they measure, `measured`, the
    /// planners holding [`BOTH_HELD`], and judged at once: the planners, the
    /// judgment and its verdict.
    fn both_path_measured_at(
        measured: PerArm<JointVec, ARMS>,
    ) -> (PerArm<Planner, ARMS>, PathJudgment, Result<(), PathFailure>) {
        let mut planners = planners_holding(BOTH_HELD);
        let arms = order(&["left_arm", "right_arm"]);
        let (_, claims) = claimed(&arms);
        let (reply, _done_rx) = share_reply(&CancellationToken::new());
        let goal = path_goal(&arms, &BOTH_TO, Duration::ZERO, reply, claims);
        let judgment = start_path(
            &mut planners,
            goal,
            &measured.map(|_, q| Ok(standing_at(q))),
        )
        .expect("the path starts");
        let verdict = judge_path(
            &judgment.plan,
            judgment.arms,
            &test_guard(&planners),
            &mut OpenGuard,
            &NO_STOP,
            Instant::now(),
        );
        (planners, judgment, verdict)
    }

    /// The arms of a path of both, their commands off where they measure,
    /// hold their commands while the path is judged, and start the path on
    /// one tick, the judgment's, both commands moved onto the path's run
    /// start, where the arms measure, and both shares' clocks started then:
    /// the left arm's command stands 0.3 rad off its start at joint 1 and
    /// 0.1 rad at joint 3, the right arm's 0.1 rad at joint 4.
    #[tokio::test]
    async fn the_arms_of_a_path_of_both_start_it_together_on_their_measured_start() {
        let mut start = BOTH_HELD;
        start[LEFT][0] += 0.3;
        start[LEFT][2] += 0.1;
        start[RIGHT][3] += 0.1;
        let (mut planners, judgment, verdict) = both_path_measured_at(start);
        let t0 = Instant::now();
        let tick = plan_config().cycle_period;
        for k in 0..3 {
            let ticks = tick_both(&mut planners, t0 + tick * k).await;
            let candidates = chase_together(&planners, ticks.map(|_, tick| tick.candidate));
            assert_eq!(
                candidates, BOTH_HELD,
                "the commands hold while the path is judged"
            );
            commit_both(&mut planners, &candidates);
        }
        let judged_at = t0 + tick * 3;
        let measured = start.map(|_, q| Ok(standing_at(q)));
        let resumed = resume_judged_path(&mut planners, &judgment, &verdict, &measured, judged_at);
        assert!(matches!(resumed, Resumed::Done), "the path starts");
        assert_eq!(
            PerArm::from_fn(|arm| planners[arm].setpoint()),
            start,
            "both commands move onto the path's run start"
        );
        for arm in PerArm::<(), ARMS>::ids() {
            assert_eq!(path_of(&planners[arm]).clock().motion_start(), judged_at);
        }
        assert_eq!(
            path_of(&planners[LEFT]).sample(judged_at),
            dual_joints(&start)
        );
    }

    /// An arm that measures farther than its start tolerance from the path's
    /// start once the path is judged ends the path with
    /// `precondition_failed`, naming the arm and the joint, before the path
    /// plays.
    #[tokio::test]
    async fn an_arm_moved_off_the_path_start_while_judged_fails_the_path() {
        let (mut planners, judgment, verdict, mut done_rx) =
            left_path_measured_at(BOTH_HELD[LEFT], &[BOTH_TO], Duration::from_secs(1));
        let mut moved = BOTH_HELD[LEFT];
        moved[1] += 0.02;
        let resumed = resume_judged_path(
            &mut planners,
            &judgment,
            &verdict,
            &left_measuring(moved),
            Instant::now(),
        );
        assert!(matches!(resumed, Resumed::Done), "the path ends");
        assert!(!planners[LEFT].moving(), "before it plays");
        assert_eq!(
            outcome(done_rx.try_recv()),
            Some(Outcome::Failed(PathFailure::Failed(Failure::new(
                FailureKind::PreconditionFailed,
                "left_arm stands 0.020 rad at joint 2 from where it stood when the path was \
                 taken, past the 0.010 rad start tolerance; send the path again"
            ))))
        );
    }

    /// An arm that stands within its start tolerance of the goal's expected
    /// start when the coordinator takes the goal, and moves while the path is
    /// judged to a run start within the tolerance of where it was taken but
    /// farther than it from the expected start, ends the path with
    /// `precondition_failed` in the words of an expected start, before the
    /// path plays: the expected start lies 0.006 rad past where the arm was
    /// taken at joint 2, and the run start 0.006 rad short of it.
    #[tokio::test]
    async fn a_run_start_off_the_expected_start_fails_the_path_in_its_words() {
        let mut planners = planners_holding(BOTH_HELD);
        let arms = order(&["left_arm"]);
        let (_, claims) = claimed(&arms);
        let (reply, mut done_rx) = share_reply(&CancellationToken::new());
        let mut expected = BOTH_HELD[LEFT];
        expected[1] += 0.006;
        let goal = PathGoal {
            expected_starts: vec![Some(expected)],
            ..path_goal(&arms, &BOTH_TO, Duration::ZERO, reply, claims)
        };
        let measured = measured_at_setpoints(&planners);
        let judgment = start_path(&mut planners, goal, &measured).expect("the path starts");
        let verdict = judge_path(
            &judgment.plan,
            judgment.arms,
            &test_guard(&planners),
            &mut OpenGuard,
            &NO_STOP,
            Instant::now(),
        );
        let mut moved = BOTH_HELD[LEFT];
        moved[1] -= 0.006;
        let resumed = resume_judged_path(
            &mut planners,
            &judgment,
            &verdict,
            &left_measuring(moved),
            Instant::now(),
        );
        assert!(matches!(resumed, Resumed::Done), "the path ends");
        assert!(!planners[LEFT].moving(), "before it plays");
        assert_eq!(
            planners[LEFT].setpoint(),
            BOTH_HELD[LEFT],
            "the command holds"
        );
        assert_eq!(
            outcome(done_rx.try_recv()),
            Some(Outcome::Failed(PathFailure::Failed(Failure::new(
                FailureKind::PreconditionFailed,
                "left_arm stands 0.012 rad from expected_start_joint_positions at joint 2, past \
                 the 0.010 rad start tolerance; plan the path from where the arm stands"
            ))))
        );
    }

    /// Judge `judgment`'s path with `checker`, and resume its shares at
    /// `now`, the arms measuring `measured`, judging the path again from where
    /// they stand as often as the resume asks: how many times the path was
    /// judged, and how the shares came out of the last resume.
    fn judge_until_resumed(
        planners: &mut PerArm<Planner, ARMS>,
        mut judgment: PathJudgment,
        measured: &PerArm<Measurement, ARMS>,
        checker: &mut dyn PathGuard,
        now: Instant,
    ) -> (u32, Resumed) {
        let mut judged = 0;
        loop {
            let guard = test_guard(planners);
            let verdict = judge_path(
                &judgment.plan,
                judgment.arms,
                &guard,
                checker,
                &NO_STOP,
                Instant::now(),
            );
            judged += 1;
            match resume_judged_path(planners, &judgment, &verdict, measured, now) {
                Resumed::JudgeAgain(again) => judgment = *again,
                resumed => return (judged, resumed),
            }
        }
    }

    /// An arm still moving while its path is judged, within its start
    /// tolerance of where it measured when the coordinator took the goal,
    /// has the path judged again from where it measures, and then runs the
    /// path from there: its command moves there, the path's first point
    /// stands there, and no command of the path steps back toward where the
    /// arm measured when the goal was taken. The commands hold while the path
    /// is judged again.
    #[tokio::test]
    async fn an_arm_moving_while_its_path_is_judged_runs_the_path_from_where_it_then_measures() {
        let taken = BOTH_HELD[LEFT];
        let mut moved = taken;
        moved[1] -= 0.008;
        let (mut planners, judgment, verdict, _done_rx) =
            left_path_measured_at(taken, &[BOTH_TO], Duration::from_secs(1));
        let started = Instant::now();
        let measured = left_measuring(moved);
        let Resumed::JudgeAgain(again) =
            resume_judged_path(&mut planners, &judgment, &verdict, &measured, started)
        else {
            panic!("the path is judged again from where the arm stands");
        };
        assert_eq!(
            planners[LEFT].setpoint(),
            BOTH_HELD[LEFT],
            "the command holds"
        );
        assert_eq!(arm_joints(&again.plan.start(), LEFT), moved);
        let (judged, resumed) =
            judge_until_resumed(&mut planners, *again, &measured, &mut OpenGuard, started);
        assert!(matches!(resumed, Resumed::Done), "the path starts");
        assert_eq!(judged, 1, "judged once more");
        assert_eq!(
            planners[LEFT].setpoint(),
            moved,
            "the command moves onto where the arm measures"
        );
        assert_eq!(
            arm_joints(&path_of(&planners[LEFT]).sample(started), LEFT),
            moved,
            "the path runs from there"
        );
        let tick = plan_config().cycle_period;
        let mut k = 0;
        while planners[LEFT].moving() {
            let ticks = tick_both(&mut planners, started + tick * k).await;
            commit_both(&mut planners, &ticks.map(|_, tick| tick.candidate));
            assert!(
                planners[LEFT].setpoint()[1] <= moved[1],
                "tick {k} steps the command back toward where the goal was taken"
            );
            k += 1;
        }
    }

    /// The arms of a path of both, one of them moving while the path is
    /// judged, have the path judged again from where both measure, and start
    /// it together from there on one trajectory: the right elbow moves 0.005
    /// rad, and the left arm stands where it was taken.
    #[tokio::test]
    async fn a_path_of_both_arms_one_of_which_moved_while_judged_runs_from_where_both_measure() {
        let mut moved = BOTH_HELD;
        moved[RIGHT][3] += 0.005;
        let (mut planners, judgment, verdict) = both_path_measured_at(BOTH_HELD);
        let now = Instant::now();
        let measured = moved.map(|_, q| Ok(standing_at(q)));
        let Resumed::JudgeAgain(again) =
            resume_judged_path(&mut planners, &judgment, &verdict, &measured, now)
        else {
            panic!("the path is judged again from where both arms stand");
        };
        assert_eq!(again.plan.start(), dual_joints(&moved));
        let (_, resumed) =
            judge_until_resumed(&mut planners, *again, &measured, &mut OpenGuard, now);
        assert!(matches!(resumed, Resumed::Done), "the path starts");
        assert_eq!(PerArm::from_fn(|arm| planners[arm].setpoint()), moved);
        assert_eq!(path_of(&planners[LEFT]).sample(now), dual_joints(&moved));
        assert_eq!(path_of(&planners[RIGHT]).sample(now), dual_joints(&moved));
    }

    #[test]
    fn a_path_is_judged_for_its_settle_window_at_any_rate() {
        let judgments = |period_ms| max_path_judgments(Duration::from_millis(period_ms));
        assert_eq!(judgments(10), 20);
        assert_eq!(judgments(4), 50);
        assert_eq!(judgments(1), 200);
    }

    /// An arm that never comes to rest within 0.001 rad of where it stood
    /// when its path was last judged, though within its start tolerance of
    /// where the goal was taken, fails the path with `precondition_failed`
    /// once its judgments span the settle window, naming the arm and the joint,
    /// before the path plays: the left shoulder swings 0.004 rad either side
    /// of where it was taken.
    #[tokio::test]
    async fn an_arm_that_will_not_settle_fails_its_path_after_its_settle_window() {
        for (period_ms, last) in [(10, 20), (4, 50)] {
            let (mut planners, mut judgment, mut verdict, mut done_rx) =
                left_path_measured_at(BOTH_HELD[LEFT], &[BOTH_TO], Duration::from_secs(1));
            for arm in PerArm::<(), ARMS>::ids() {
                planners[arm].cfg.cycle_period = Duration::from_millis(period_ms);
            }
            let now = Instant::now();
            let swung = |k: u32| {
                let mut q = BOTH_HELD[LEFT];
                q[0] += if k.is_multiple_of(2) { 0.004 } else { -0.004 };
                left_measuring(q)
            };
            for k in 1..last {
                let Resumed::JudgeAgain(again) =
                    resume_judged_path(&mut planners, &judgment, &verdict, &swung(k), now)
                else {
                    panic!("judgment {k}: the path is judged again");
                };
                judgment = *again;
                verdict = judge_path(
                    &judgment.plan,
                    judgment.arms,
                    &test_guard(&planners),
                    &mut OpenGuard,
                    &NO_STOP,
                    Instant::now(),
                );
            }
            let resumed = resume_judged_path(&mut planners, &judgment, &verdict, &swung(last), now);
            assert!(matches!(resumed, Resumed::Done), "the path ends");
            assert!(!planners[LEFT].moving(), "before it plays");
            assert_eq!(
                planners[LEFT].setpoint(),
                BOTH_HELD[LEFT],
                "the command holds"
            );
            assert_eq!(
                outcome(done_rx.try_recv()),
                Some(Outcome::Failed(PathFailure::Failed(Failure::new(
                    FailureKind::PreconditionFailed,
                    format!(
                        "left_arm still moved 0.008 rad at joint 1 while its path was judged {last} \
                         times; let the arm settle and send the path again"
                    )
                ))))
            );
        }
    }

    /// A path the joint caps run within 60 s from where the arm stood when
    /// the goal was taken, and past the 60 s a move may take from where it
    /// stands when the path would start, fails with `rejected` when it is
    /// judged again from there, before it plays: the left shoulder swings
    /// between 1 and -3 rad at 0.5 rad/s, and the arm measures 0.9 rad
    /// behind where it was taken when the path would start, within a start
    /// tolerance of 1 rad.
    #[tokio::test]
    async fn a_path_the_caps_run_past_60_s_from_its_run_start_fails_rejected() {
        let mut planners = planners_holding(BOTH_HELD);
        for arm in PerArm::<(), ARMS>::ids() {
            planners[arm].cfg.max_joint_velocity_rad_s = [0.5; ARM_DOF];
            planners[arm].cfg.start_tolerance_rad = 1.0;
        }
        let shoulder = planners[LEFT].cfg.limits[0];
        assert!(shoulder.lo < -3.0 && shoulder.hi > 1.0, "{shoulder:?}");
        let swung = |q0: f64| {
            let mut q = BOTH_HELD;
            q[LEFT][0] = q0;
            q
        };
        let waypoints: Vec<PerArm<JointVec, ARMS>> = (0..8)
            .map(|k| swung(if k % 2 == 0 { 1.0 } else { -3.0 }))
            .collect();
        let arms = order(&["left_arm"]);
        let (_, claims) = claimed(&arms);
        let (reply, mut done_rx) = share_reply(&CancellationToken::new());
        let goal = path_goal_through(
            &arms,
            &waypoints,
            Duration::ZERO,
            test_settle(&arms),
            reply,
            claims,
        );
        let measured = measured_at_setpoints(&planners);
        let judgment = start_path(&mut planners, goal, &measured).expect("the path starts");
        let judged_s = judgment.plan.duration().as_secs_f64();
        assert!(
            (58.0..MAX_MOVE_DURATION_S).contains(&judged_s),
            "{judged_s} s from where the goal was taken"
        );
        let verdict = judge_path(
            &judgment.plan,
            judgment.arms,
            &test_guard(&planners),
            &mut OpenGuard,
            &NO_STOP,
            Instant::now(),
        );
        assert_eq!(verdict, Ok(()), "the judgment lets the path run");
        let behind = left_measuring(swung(-0.9)[LEFT]);
        let Resumed::JudgeAgain(again) =
            resume_judged_path(&mut planners, &judgment, &verdict, &behind, Instant::now())
        else {
            panic!("the path is judged again from where the arm stands");
        };
        let (_, resumed) = judge_until_resumed(
            &mut planners,
            *again,
            &behind,
            &mut OpenGuard,
            Instant::now(),
        );
        assert!(matches!(resumed, Resumed::Done), "the path ends");
        assert!(!planners[LEFT].moving(), "before it plays");
        assert_eq!(
            planners[LEFT].setpoint(),
            BOTH_HELD[LEFT],
            "the command holds"
        );
        let Some(Outcome::Failed(PathFailure::Failed(failure))) = outcome(done_rx.try_recv())
        else {
            panic!("the share fails with a failure of the moves");
        };
        assert_eq!(failure.kind, FailureKind::Rejected, "{}", failure.message);
        assert!(
            failure.message.ends_with(
                " s to run this path, past the 60 s a move may take; split it into paths of \
                 fewer waypoints"
            ),
            "{}",
            failure.message
        );
    }

    /// A path starts at the measured joints clamped into the joint limits:
    /// an elbow measuring just under its lower limit starts the path at the
    /// limit, where its command moves, and the path's first leg moves the arm.
    /// So does an elbow 0.03 rad under its lower limit, past the 0.01 rad start
    /// tolerance: once the path is planned, the arm's measured joints,
    /// clamped as the start was, stand at the start.
    #[tokio::test]
    async fn a_path_starts_at_the_measured_joints_clamped_into_the_limits() {
        let lower = planners_holding(BOTH_HELD)[LEFT].cfg.limits[3].lo;
        for below in [0.004, 0.03] {
            let mut under = BOTH_HELD[LEFT];
            under[3] = lower - below;
            let mut clamped = under;
            clamped[3] = lower;
            let (mut planners, judgment, verdict, mut done_rx) =
                left_path_measured_at(under, &[BOTH_TO], Duration::from_secs(1));
            let started = Instant::now();
            let start = dual_joints(&PerArm::new([clamped, BOTH_HELD[RIGHT]]));
            assert_eq!(judgment.plan.trajectory(started).sample(started), start);
            let measured = left_measuring(under);
            let resumed =
                resume_judged_path(&mut planners, &judgment, &verdict, &measured, started);
            assert!(
                matches!(resumed, Resumed::Done),
                "{below} rad under: the path starts"
            );
            assert_eq!(
                planners[LEFT].setpoint(),
                clamped,
                "{below} rad under: the command moves onto the clamped start"
            );
            assert!(
                done_rx.try_recv().is_err(),
                "{below} rad under: the path runs"
            );
            let tick = plan_config().cycle_period;
            for k in 1..=10 {
                let ticks = tick_both(&mut planners, started + tick * k).await;
                commit_both(&mut planners, &ticks.map(|_, tick| tick.candidate));
            }
            assert_ne!(
                planners[LEFT].setpoint(),
                clamped,
                "{below} rad under: the first leg moves the arm"
            );
        }
    }

    /// A path of one arm moves that arm alone: the other arm's planner keeps
    /// following its stream, and the guard checks the path with the other
    /// arm where it is held, the path's arms named as one arm.
    #[tokio::test]
    async fn a_path_of_one_arm_holds_the_other_where_it_stands() {
        struct Recording(Vec<(PathArms, Vec<f64>, Vec<f64>)>);
        impl PathGuard for Recording {
            fn check(
                &mut self,
                arms: PathArms,
                _guard: &GuardAt,
                path: &RoundedPath,
                _stop: &AtomicBool,
            ) -> Result<(), String> {
                self.0.push((arms, path.at(0.0), path.end().to_vec()));
                Ok(())
            }
        }
        let mut planners = planners_holding(BOTH_HELD);
        let arms = order(&["left_arm"]);
        let (move_slots, claims) = claimed(&arms);
        let (reply, _done_rx) = share_reply(&CancellationToken::new());
        let goal = path_goal(&arms, &BOTH_TO, Duration::ZERO, reply, claims);
        let mut guard = Recording(Vec::new());
        start(&mut planners, goal, &mut guard, Instant::now()).expect("the path starts");
        let [(checked, from, to)] = &guard.0[..] else {
            panic!("the guard checks the path once: {:?}", guard.0);
        };
        assert_eq!(*checked, PathArms::One(LEFT));
        assert_eq!(from[..], dual_joints(&BOTH_HELD));
        assert_eq!(
            to[..],
            dual_joints(&PerArm::new([BOTH_TO[LEFT], BOTH_HELD[RIGHT]]))
        );
        assert_eq!(planners[LEFT].path_arms(), Some(PathArms::One(LEFT)));
        assert!(
            !planners[RIGHT].moving(),
            "the right arm is not on the path"
        );
        assert!(move_slots[LEFT].is_claimed() && !move_slots[RIGHT].is_claimed());
    }

    /// A share whose arm stands within its settle tolerance of the path's
    /// end, but whose clock the guard held back, fails at the settle timeout
    /// naming the path it did not finish.
    #[tokio::test]
    async fn a_share_the_guard_holds_short_of_its_path_fails_its_settle_naming_the_path() {
        let mut planners = planners_holding(BOTH_HELD);
        let arms = order(&["left_arm"]);
        let (move_slots, claims) = claimed(&arms);
        let (reply, mut done_rx) = share_reply(&CancellationToken::new());
        let mut to = BOTH_HELD;
        to[LEFT][0] += 0.005;
        let second = Duration::from_secs(1);
        let goal = path_goal(&arms, &to, second, reply, claims);
        let start_at = Instant::now();
        start(&mut planners, goal, &mut OpenGuard, start_at).expect("the path starts");
        // The guard holds every step: each tick commits where the arm is held.
        for ms in [0, 500, 1000, 1500, 1990] {
            tick_both(&mut planners, start_at + Duration::from_millis(ms)).await;
            commit_both(&mut planners, &BOTH_HELD);
        }
        assert!(done_rx.try_recv().is_err(), "the share settles on");
        tick_both(&mut planners, start_at + 2 * second).await;
        commit_both(&mut planners, &BOTH_HELD);
        assert_eq!(
            outcome(done_rx.try_recv()),
            Some(Outcome::Failed(PathFailure::Failed(Failure::new(
                FailureKind::Timeout,
                "still short of the end of its path, 1.0 s after the planned end"
            ))))
        );
        assert!(!move_slots[LEFT].is_claimed(), "the failure frees the arm");
    }

    /// A share is judged from the first tick at or after its planned end:
    /// with a settle timeout of 0, or one under a tick, an arm that tracks
    /// its setpoints completes on the tick of the planned end. Its
    /// report gives the joints the arm measured then, one tick behind the
    /// path's end and within the tolerance of it.
    #[tokio::test]
    async fn a_share_with_no_settle_time_completes_on_the_tick_that_ends_its_path() {
        let tick = Duration::from_millis(10);
        let second = Duration::from_secs(1);
        for timeout in [Duration::ZERO, Duration::from_millis(5)] {
            let mut planners = planners_holding(BOTH_HELD);
            let arms = order(&["left_arm"]);
            let (_, claims) = claimed(&arms);
            let (reply, mut done_rx) = share_reply(&CancellationToken::new());
            let settle = Settle {
                tolerance: vec![0.01; ARM_DOF],
                timeout,
            };
            let goal = path_goal_through(&arms, &[BOTH_TO], second, settle, reply, claims);
            let t0 = Instant::now();
            start(&mut planners, goal, &mut OpenGuard, t0).expect("the path starts");
            let mut ended = None;
            for k in 0..150 {
                let measured = planners[LEFT].setpoint();
                let ticks = tick_both(&mut planners, t0 + tick * k).await;
                commit_both(&mut planners, &ticks.map(|_, tick| tick.candidate));
                if let Ok(report) = done_rx.try_recv() {
                    ended = Some((tick * k, measured, report));
                    break;
                }
            }
            let (at, measured, report) = ended.expect("the share ends");
            assert_eq!(at, second, "timeout {timeout:?}");
            assert_eq!(report.outcome, Outcome::Complete, "timeout {timeout:?}");
            assert_eq!(report.joints, measured);
        }
    }

    /// A share reports the wall-clock time since its path started, whatever
    /// time its path's clock played: here the path plays its second while
    /// the machine's clock moves on 1.5 s.
    #[tokio::test(start_paused = true)]
    async fn a_share_reports_the_wall_time_since_its_path_started() {
        let tick = Duration::from_millis(10);
        let second = Duration::from_secs(1);
        let mut planners = planners_holding(BOTH_HELD);
        let arms = order(&["left_arm"]);
        let (_, claims) = claimed(&arms);
        let (reply, mut done_rx) = share_reply(&CancellationToken::new());
        let settle = Settle {
            tolerance: vec![0.01; ARM_DOF],
            timeout: Duration::ZERO,
        };
        let goal = path_goal_through(&arms, &[BOTH_TO], second, settle, reply, claims);
        let t0 = Instant::now();
        start(&mut planners, goal, &mut OpenGuard, t0).expect("the path starts");
        tokio::time::advance(Duration::from_millis(1500)).await;
        for k in 0..=100 {
            let ticks = tick_both(&mut planners, t0 + tick * k).await;
            commit_both(&mut planners, &ticks.map(|_, tick| tick.candidate));
        }
        let report = done_rx
            .try_recv()
            .expect("the share ends at its planned end");
        assert_eq!(report.outcome, Outcome::Complete);
        assert_eq!(report.elapsed_s, 1.5);
    }

    /// An execute_joint_path goal whose expected start of an arm lies past
    /// the start tolerance of where that arm measures fails before any arm
    /// moves, naming the arm and the joint; one within the tolerance starts,
    /// and an arm with no expected start starts wherever it measures.
    #[tokio::test]
    async fn an_expected_start_off_the_measured_arm_fails_the_path_naming_the_arm_and_joint() {
        let arms = order(&["right_arm", "left_arm"]);
        let expecting = |right: Option<JointVec>, left: Option<JointVec>| vec![right, left];
        let measured_off = |by: f64| {
            let mut right = BOTH_HELD[RIGHT];
            right[2] += by;
            PerArm::new([Ok(standing_at(BOTH_HELD[LEFT])), Ok(standing_at(right))])
        };
        let try_start = |expected_starts: Vec<Option<JointVec>>,
                         measured: PerArm<Measurement, ARMS>| {
            let mut planners = planners_holding(BOTH_HELD);
            let (move_slots, claims) = claimed(&arms);
            let (reply, mut done_rx) = share_reply(&CancellationToken::new());
            let goal = PathGoal {
                expected_starts,
                ..path_goal(&arms, &BOTH_TO, Duration::ZERO, reply, claims)
            };
            let started = start_path(&mut planners, goal, &measured).map(|_| ());
            let moving = PerArm::from_fn(|arm| planners[arm].moving());
            let held = move_slots.map(|_, slot| slot.is_claimed());
            assert!(done_rx.try_recv().is_err(), "no share ends at its start");
            (started, moving, held)
        };
        let both_expected = expecting(Some(BOTH_HELD[RIGHT]), Some(BOTH_HELD[LEFT]));

        let (failed, moving, held) = try_start(both_expected.clone(), measured_off(0.1));
        assert_eq!(
            failed,
            Err(Failure::new(
                FailureKind::PreconditionFailed,
                "right_arm stands 0.100 rad from expected_start_joint_positions at joint 3, past \
                 the 0.010 rad start tolerance; plan the path from where the arm stands"
            ))
        );
        assert_eq!(moving, PerArm::new([false, false]), "no arm moves");
        assert_eq!(
            held,
            PerArm::new([false, false]),
            "the failure frees both arms"
        );

        let (started, moving, _) = try_start(both_expected, measured_off(0.005));
        assert_eq!(started, Ok(()), "an arm within the tolerance starts");
        assert_eq!(moving, PerArm::new([true, true]));

        let (started, _, _) = try_start(expecting(None, Some(BOTH_HELD[LEFT])), measured_off(0.5));
        assert_eq!(
            started,
            Ok(()),
            "an arm with no expected start is not checked"
        );
    }

    /// A path on an arm that runs another move, or whose follower is stale,
    /// fails before any arm moves, labelled with that arm on a path of both
    /// arms; the move in flight goes on.
    #[tokio::test]
    async fn a_path_on_a_busy_or_stale_arm_fails_before_any_arm_moves() {
        let mut planners = planners_holding(BOTH_HELD);
        let left = order(&["left_arm"]);
        let (running_slots, running_claims) = claimed(&left);
        let (reply, mut running) = share_reply(&CancellationToken::new());
        let goal = path_goal(&left, &BOTH_TO, Duration::ZERO, reply, running_claims);
        start(&mut planners, goal, &mut OpenGuard, Instant::now()).expect("the path starts");

        let both = order(&["left_arm", "right_arm"]);
        let (reply, _done_rx) = share_reply(&CancellationToken::new());
        // An admission claims one goal per slot, so the second goal holds
        // claims of its own.
        let (_second_slots, second_claims) = claimed(&both);
        let goal = path_goal(&both, &BOTH_TO, Duration::ZERO, reply, second_claims);
        let failed = start(&mut planners, goal, &mut OpenGuard, Instant::now());
        assert_eq!(
            failed,
            Err(
                Failure::new(FailureKind::PreconditionFailed, ANOTHER_MOVE_IN_FLIGHT)
                    .labelled(LIMBS.arm_name(LEFT))
                    .into()
            )
        );
        assert!(!planners[RIGHT].moving(), "the right arm does not start");
        assert!(running.try_recv().is_err(), "the move in flight goes on");
        assert!(running_slots[LEFT].is_claimed(), "and holds its slot");

        let mut planners = planners_holding(BOTH_HELD);
        let (move_slots, claims) = claimed(&both);
        let (reply, _done_rx) = share_reply(&CancellationToken::new());
        let goal = path_goal(&both, &BOTH_TO, Duration::ZERO, reply, claims);
        let measured = PerArm::new([Ok(standing_at(BOTH_HELD[LEFT])), Err(Unmeasured::Stale)]);
        let failed = start_path(&mut planners, goal, &measured).map(|_| ());
        assert_eq!(failed, Err(stale_failure().labelled(LIMBS.arm_name(RIGHT))));
        assert!(!planners[LEFT].moving() && !planners[RIGHT].moving());
        assert!(move_slots.iter().all(|slot| !slot.is_claimed()));

        let mut planners = planners_holding(BOTH_HELD);
        let (move_slots, claims) = claimed(&left);
        let (reply, _done_rx) = share_reply(&CancellationToken::new());
        let goal = path_goal(&left, &BOTH_TO, Duration::ZERO, reply, claims);
        let measured = PerArm::new([Err(Unmeasured::Stale), Ok(standing_at(BOTH_HELD[RIGHT]))]);
        let failed = start_path(&mut planners, goal, &measured).map(|_| ());
        assert_eq!(
            failed,
            Err(stale_failure()),
            "a goal of one arm names its arm"
        );
        assert!(!move_slots[LEFT].is_claimed());
    }

    /// A path the guard would hold short fails with `unreachable`, running none
    /// of the path: each of its shares ends with the failure of the path, which
    /// names no arm, and frees its arm.
    #[tokio::test]
    async fn a_path_the_guard_would_hold_short_fails_each_share_and_frees_its_arms() {
        let arms = order(&["left_arm", "right_arm"]);
        let mut planners = planners_holding(BOTH_HELD);
        let (move_slots, claims) = claimed(&arms);
        let (reply, mut done_rx) = share_reply(&CancellationToken::new());
        let goal = path_goal(&arms, &BOTH_TO, Duration::ZERO, reply, claims);
        let unreachable = PathFailure::Unreachable(ARMS_WOULD_MEET.to_string());
        let started = start(&mut planners, goal, &mut Refusing, Instant::now());
        assert_eq!(started, Err(unreachable.clone()));
        assert!(!planners[LEFT].moving() && !planners[RIGHT].moving());
        assert!(move_slots.iter().all(|slot| !slot.is_claimed()));
        for _ in PerArm::<(), ARMS>::ids() {
            assert_eq!(
                outcome(done_rx.try_recv()),
                Some(Outcome::Failed(unreachable.clone()))
            );
        }
    }

    /// A path the joint velocity and acceleration caps cannot run within 60 s
    /// is judged `rejected`, the message giving the time they take, before
    /// the guard is asked.
    #[test]
    fn a_path_the_caps_cannot_run_within_60_s_is_judged_rejected() {
        let planners = planners_holding(BOTH_HELD);
        let plan = PathPlan {
            waypoints: (0..=100)
                .map(|k| {
                    let mut arms = BOTH_HELD;
                    arms[LEFT][1] -= if k % 2 == 1 { 0.8 } else { 0.0 };
                    dual_joints(&arms)
                })
                .collect(),
            max_velocity: [0.5; DUAL_DOF],
            max_acceleration: [0.5; DUAL_DOF],
            duration: Duration::ZERO,
        };
        let judged = judge_path(
            &plan,
            PathArms::One(LEFT),
            &test_guard(&planners),
            &mut Refusing,
            &NO_STOP,
            Instant::now(),
        )
        .expect_err("past 60 s");
        let PathFailure::Failed(judged) = judged else {
            panic!("the path is judged with a failure of the moves: {judged:?}");
        };
        assert_eq!(judged.kind, FailureKind::Rejected);
        assert!(
            judged
                .message
                .starts_with("the joint velocity and acceleration caps take ")
                && judged.message.ends_with(
                    " s to run this path, past the 60 s a move may take; split it into paths \
                     of fewer waypoints"
                ),
            "{}",
            judged.message
        );
    }

    /// A judgment that finds its stop raised when it begins ends at once with
    /// the failure of a stopped check, never asking the guard, which here
    /// refuses every path in words of its own.
    #[test]
    fn a_judgment_stopped_before_it_begins_asks_no_guard() {
        let planners = planners_holding(BOTH_HELD);
        let plan = PathPlan::through(
            vec![dual_joints(&BOTH_HELD), dual_joints(&BOTH_TO)],
            [1.0; DUAL_DOF],
            [1.0; DUAL_DOF],
            Duration::ZERO,
        );
        let judged = judge_path(
            &plan,
            PathArms::Both,
            &test_guard(&planners),
            &mut Refusing,
            &AtomicBool::new(true),
            Instant::now(),
        );
        assert_eq!(
            judged,
            Err(PathFailure::Unreachable(PathBlocked::Stopped.to_string()))
        );
    }

    /// Failing an arm's share of a path leaves any other move of the arm
    /// running: a joint move runs on and reports nothing.
    #[tokio::test]
    async fn failing_a_path_share_leaves_a_joint_move_running() {
        let mut planner = planner_holding(LEFT, BOTH_HELD[LEFT]);
        let (goal_tx, mut goals) = goal_queue(1);
        let (move_slot, claim) = claimed_move_slot();
        let (done_tx, mut done_rx) = mpsc::channel(1);
        goal_tx
            .send(Goal::posture_share(BOTH_TO[LEFT], done_tx, claim))
            .await
            .expect("queue the goal");
        planner
            .tick(
                standing_at(BOTH_HELD[LEFT]),
                None,
                &mut goals,
                &move_slot,
                &clear_hold(),
                Instant::now(),
            )
            .await;
        assert!(planner.moving(), "the joint move runs");
        planner.fail_path_share(stale_failure());
        assert!(planner.moving(), "the joint move runs on");
        assert!(done_rx.try_recv().is_err(), "and reports nothing");
    }

    /// The shares of an execute_joint_path goal hold their arms until the
    /// path is judged, whatever time passes, and start on the judgment, the
    /// path's clock from the judgment on; a judgment for shares that ended
    /// before it moves nothing.
    #[tokio::test]
    async fn the_shares_of_a_judged_path_hold_until_the_judgment_and_start_on_it() {
        let mut planners = planners_holding(BOTH_HELD);
        let arms = order(&["left_arm", "right_arm"]);
        let (_, claims) = claimed(&arms);
        let (reply, mut done_rx) = share_reply(&CancellationToken::new());
        let second = Duration::from_secs(1);
        let goal = path_goal(&arms, &BOTH_TO, second, reply, claims);
        let t0 = Instant::now();
        let measured = measured_at_setpoints(&planners);
        let judgment = start_path(&mut planners, goal, &measured).expect("the path starts");
        for ms in [0, 500, 5000] {
            let ticks = tick_both(&mut planners, t0 + Duration::from_millis(ms)).await;
            assert!(
                ticks
                    .iter()
                    .all(|tick| tick.on_path == Some(PathArms::Both))
            );
            let candidates = ticks.map(|_, tick| tick.candidate);
            assert_eq!(candidates, BOTH_HELD, "the arms hold until the judgment");
            commit_both(&mut planners, &candidates);
        }
        assert!(done_rx.try_recv().is_err(), "the shares wait");

        let judged_at = t0 + Duration::from_secs(5);
        let guard = test_guard(&planners);
        let verdict = judge_path(
            &judgment.plan,
            judgment.arms,
            &guard,
            &mut OpenGuard,
            &NO_STOP,
            Instant::now(),
        );
        let held = measured_at_setpoints(&planners);
        let resumed = resume_judged_path(&mut planners, &judgment, &verdict, &held, judged_at);
        assert!(matches!(resumed, Resumed::Done), "the path starts");
        assert!(on_one_path(&planners), "both shares follow the path");
        let clock = path_of(&planners[LEFT]).clock();
        assert_eq!(clock.motion_start(), judged_at);
        assert_eq!(
            path_of(&planners[LEFT]).sample(judged_at),
            dual_joints(&BOTH_HELD),
            "the path starts where the arms held"
        );

        let mut planners = planners_holding(BOTH_HELD);
        let (move_slots, claims) = claimed(&arms);
        let (reply, mut done_rx) = share_reply(&CancellationToken::new());
        let goal = path_goal(&arms, &BOTH_TO, second, reply, claims);
        let measured = measured_at_setpoints(&planners);
        let judgment = start_path(&mut planners, goal, &measured).expect("the path starts");
        for arm in PerArm::<(), ARMS>::ids() {
            assert!(
                planners[arm]
                    .end_active(stopped_by("operator"), Ok(standing_at(BOTH_HELD[arm])))
                    .await,
                "a share waiting for its judgment is a move in flight"
            );
            let report = done_rx.try_recv().expect("the stopped share reports");
            assert_eq!(
                report.outcome,
                Outcome::Cancelled("stopped: operator".to_string())
            );
            assert_eq!(report.joints, BOTH_HELD[arm], "with the joints measured");
            assert_eq!(report.elapsed_s, 0.0, "its path never started");
        }
        assert!(move_slots.iter().all(|slot| !slot.is_claimed()));
        let guard = test_guard(&planners);
        let verdict = judge_path(
            &judgment.plan,
            judgment.arms,
            &guard,
            &mut OpenGuard,
            &NO_STOP,
            Instant::now(),
        );
        let held = measured_at_setpoints(&planners);
        let resumed = resume_judged_path(&mut planners, &judgment, &verdict, &held, t0);
        assert!(
            matches!(resumed, Resumed::Done),
            "no share waits for the judgment"
        );
        assert!(
            !planners[LEFT].moving() && !planners[RIGHT].moving(),
            "the judgment of a stopped path moves nothing"
        );
    }

    /// A path of both arms stops where both arms repeat their waypoint
    /// before, exactly or within 0.001 rad in every joint, and runs on
    /// through a waypoint only one arm repeats: there the other arm keeps
    /// moving.
    #[tokio::test]
    async fn a_path_of_both_arms_stops_only_where_both_arms_repeat_a_waypoint() {
        let arms = order(&["left_arm", "right_arm"]);
        let first = BOTH_TO;
        let mut moved_on = first;
        moved_on[LEFT][0] += 0.3;
        moved_on[RIGHT][3] += 0.2;
        let mut right_only = first;
        right_only[RIGHT][3] += 0.1;
        let last = moved_on;
        // The speed (rad/s) of each arm and of both together, at the tick of
        // the path's trajectory nearest `second`.
        let speeds_at_second = async |second: PerArm<JointVec, ARMS>| {
            let mut planners = planners_holding(BOTH_HELD);
            let (_, claims) = claimed(&arms);
            let (reply, _done_rx) = share_reply(&CancellationToken::new());
            let goal = path_goal_through(
                &arms,
                &[first, second, last],
                Duration::ZERO,
                test_settle(&arms),
                reply,
                claims,
            );
            let t0 = Instant::now();
            start(&mut planners, goal, &mut OpenGuard, t0).expect("the path starts");
            let traj = path_of(&planners[LEFT]);
            let tick = Duration::from_millis(1);
            let ticks = traj.clock().duration().div_duration_f64(tick).ceil() as u32;
            let at = |k: u32| traj.sample(t0 + tick * k);
            let to_second = |k: u32| {
                let q = at(k);
                let target = dual_joints(&second);
                (0..DUAL_DOF)
                    .map(|i| (q[i] - target[i]).powi(2))
                    .sum::<f64>()
            };
            let k = (1..ticks)
                .min_by(|&a, &b| to_second(a).total_cmp(&to_second(b)))
                .expect("a tick inside the path");
            let (before, after) = (at(k - 1), at(k + 1));
            let speed = |joints: std::ops::Range<usize>| {
                joints
                    .map(|i| (after[i] - before[i]).powi(2))
                    .sum::<f64>()
                    .sqrt()
                    / (2.0 * tick.as_secs_f64())
            };
            (
                speed(0..ARM_DOF),
                speed(ARM_DOF..DUAL_DOF),
                speed(0..DUAL_DOF),
            )
        };

        let (_, right, both) = speeds_at_second(right_only).await;
        assert!(both > 0.05, "the path runs on through it at {both} rad/s");
        assert!(right > 0.05, "the right arm keeps moving at {right} rad/s");

        let (left, right, both) = speeds_at_second(first).await;
        assert!(
            both < 0.01,
            "the arms come to rest at the waypoint both repeat: {left} and {right} rad/s"
        );

        let mut near = first;
        near[LEFT][1] += 0.0008;
        near[RIGHT][2] -= 0.0008;
        let (left, right, both) = speeds_at_second(near).await;
        assert!(
            both < 0.01,
            "the arms come to rest at the waypoint within 0.001 rad of the one before: \
             {left} and {right} rad/s"
        );
    }

    // --- Following a path ---------------------------------------------------

    /// The governor's share of each proposed step paces the path's clock: a
    /// held step plays nothing, so the next tick proposes the same point
    /// again, and a half step plays half the tick, so the tick after that
    /// proposes the point of the path the clock has really reached.
    #[tokio::test]
    async fn the_governed_share_of_each_step_paces_the_path_clock() {
        let mut planners = planners_holding(BOTH_HELD);
        let arms = order(&["left_arm"]);
        let (_, claims) = claimed(&arms);
        let (reply, _done_rx) = share_reply(&CancellationToken::new());
        let second = Duration::from_secs(1);
        let goal = path_goal(&arms, &BOTH_TO, second, reply, claims);
        let t0 = Instant::now();
        start(&mut planners, goal, &mut OpenGuard, t0).expect("the path starts");
        let held = BOTH_HELD[LEFT];
        let first = propose(&mut planners[LEFT], t0).await;
        planners[LEFT].commit(first);
        let tenth = Duration::from_millis(100);
        let proposed = propose(&mut planners[LEFT], t0 + tenth).await;
        planners[LEFT].commit(held);
        let again = propose(&mut planners[LEFT], t0 + 2 * tenth).await;
        assert_eq!(again, proposed, "a held step plays nothing");
        let half: JointVec = std::array::from_fn(|i| held[i] + 0.5 * (again[i] - held[i]));
        planners[LEFT].commit(half);
        let next = propose(&mut planners[LEFT], t0 + 3 * tenth).await;
        let fresh = JointTrajectory::through(
            &[
                dual_joints(&BOTH_HELD),
                dual_joints(&PerArm::new([BOTH_TO[LEFT], BOTH_HELD[RIGHT]])),
            ],
            &[plan_config().max_joint_velocity_rad_s[0]; DUAL_DOF],
            &[plan_config().max_joint_acceleration_rad_s2[0]; DUAL_DOF],
            second,
            t0,
        );
        let want = arm_joints(&fresh.sample(t0 + Duration::from_millis(150)), LEFT);
        for i in 0..ARM_DOF {
            assert!(
                (next[i] - want[i]).abs() <= 1e-9,
                "joint {i} proposed at {}, the path's point at 0.15 s is {}",
                next[i],
                want[i]
            );
        }
    }

    /// The candidate `planner` proposes at `at`, the arm measured where it
    /// was governed last.
    async fn propose(planner: &mut Planner, at: Instant) -> JointVec {
        let (_goal_tx, mut goals) = goal_queue(1);
        let held = planner.setpoint();
        planner
            .tick(
                standing_at(held),
                None,
                &mut goals,
                &MoveSlot::default(),
                &clear_hold(),
                at,
            )
            .await
            .candidate
    }

    /// How far both arms' setpoints, together, stand off the straight path
    /// through both arms' joints from [`BOTH_HELD`] to [`BOTH_TO`], the path
    /// of one waypoint the tests start from there.
    fn off_the_path_of_both(planners: &PerArm<Planner, ARMS>) -> f64 {
        let (from, to) = (dual_joints(&BOTH_HELD), dual_joints(&BOTH_TO));
        let at = dual_joints(&PerArm::from_fn(|arm| planners[arm].setpoint()));
        let run: DualJointVec = std::array::from_fn(|i| to[i] - from[i]);
        let share = (0..DUAL_DOF)
            .map(|i| (at[i] - from[i]) * run[i])
            .sum::<f64>()
            / run.iter().map(|r| r * r).sum::<f64>();
        (0..DUAL_DOF)
            .map(|i| (at[i] - from[i] - share * run[i]).abs())
            .fold(0.0, f64::max)
    }

    /// Both arms start together on one trajectory, step along it as one path
    /// and play their clocks at one pace: a tick the governor holds both arms
    /// to half their step plays both clocks on by that half, and after every
    /// tick both arms' setpoints, together, lie on the path through both
    /// arms' joints.
    /// Both arms end at the last waypoint, each share completing once its arm
    /// settles.
    #[tokio::test]
    async fn both_shares_play_their_clocks_at_one_pace_and_end_together() {
        let mut planners = planners_holding(BOTH_HELD);
        let arms = order(&["right_arm", "left_arm"]);
        let (move_slots, claims) = claimed(&arms);
        let (reply, mut done_rx) = share_reply(&CancellationToken::new());
        let goal = path_goal(&arms, &BOTH_TO, Duration::ZERO, reply, claims);
        let start_at = Instant::now();
        start(&mut planners, goal, &mut OpenGuard, start_at).expect("the move starts");
        assert!(on_one_path(&planners));
        let on_the_path = |planners: &PerArm<Planner, ARMS>| {
            let off = off_the_path_of_both(planners);
            assert!(off <= 1e-12, "the arms stand {off} rad off their path");
        };

        let at = start_at + Duration::from_millis(100);
        let ticks = tick_both(&mut planners, at).await;
        assert!(PerArm::<(), ARMS>::ids().all(|arm| ticks[arm].on_path == Some(PathArms::Both)));
        let halves = PerArm::from_fn(|arm| -> JointVec {
            let held = planners[arm].setpoint();
            std::array::from_fn(|i| (held[i] + ticks[arm].candidate[i]) / 2.0)
        });
        commit_both(&mut planners, &halves);
        on_the_path(&planners);
        let later = at + Duration::from_millis(50);
        assert_eq!(
            path_of(&planners[LEFT]).sample(later),
            path_of(&planners[RIGHT]).sample(later),
            "both shares play at one pace"
        );
        assert!(
            path_of(&planners[LEFT]).sample(later) != path_of(&planners[LEFT]).sample(at),
            "the clock moved on"
        );

        let mut now = later;
        let mut outcomes = Vec::new();
        while outcomes.len() < 2 && now < start_at + Duration::from_secs(30) {
            let ticks = tick_both(&mut planners, now).await;
            let candidates = chase_together(&planners, ticks.map(|_, tick| tick.candidate));
            commit_both(&mut planners, &candidates);
            on_the_path(&planners);
            if on_one_path(&planners) {
                assert_eq!(
                    path_of(&planners[LEFT]).sample(now),
                    path_of(&planners[RIGHT]).sample(now),
                    "both shares play at one pace"
                );
            }
            while let Ok(report) = done_rx.try_recv() {
                outcomes.push(report.outcome);
            }
            now += Duration::from_millis(10);
        }
        assert_eq!(outcomes, [Outcome::Complete, Outcome::Complete]);
        assert_eq!(PerArm::from_fn(|arm| planners[arm].setpoint()), BOTH_TO);
        assert!(move_slots.iter().all(|slot| !slot.is_claimed()));
    }

    /// A late tick that caps one share's chase at its velocity limit steps
    /// the other share by the same share of its step, so both stay on one
    /// line through both arms' joints.
    #[tokio::test]
    async fn a_capped_share_holds_the_other_to_its_share() {
        let mut planners = planners_holding(BOTH_HELD);
        let arms = order(&["left_arm", "right_arm"]);
        let mut to = BOTH_TO;
        to[LEFT][1] = BOTH_HELD[LEFT][1] - 1.0;
        let (_, claims) = claimed(&arms);
        let (reply, _done_rx) = share_reply(&CancellationToken::new());
        let goal = path_goal(&arms, &to, Duration::ZERO, reply, claims);
        let start_at = Instant::now();
        start(&mut planners, goal, &mut OpenGuard, start_at).expect("the move starts");
        let ticks = tick_both(&mut planners, start_at + Duration::from_millis(400)).await;
        let shares = |candidates: &PerArm<JointVec, ARMS>| {
            PerArm::<_, ARMS>::from_fn(|arm| {
                planners[arm]
                    .proposed
                    .expect("a share proposes its step")
                    .pace(&candidates[arm])
            })
        };
        let chased = ticks.map(|_, tick| tick.candidate);
        let alone = shares(&chased);
        assert!(
            alone[LEFT] < alone[RIGHT],
            "the left share's chase is capped"
        );
        let together = shares(&chase_together(&planners, chased));
        assert!((together[LEFT].get() - alone[LEFT].get()).abs() < 1e-12);
        assert!((together[RIGHT].get() - together[LEFT].get()).abs() < 1e-12);
    }

    /// A share that fails ends the other on its next tick, which holds its
    /// arm where it stands; a cancel ends both, each holding its arm.
    #[tokio::test]
    async fn a_failed_share_ends_the_other_and_a_cancel_ends_both() {
        let arms = order(&["left_arm", "right_arm"]);
        let start_at = Instant::now();
        let started = async |cancelled: &CancellationToken| {
            let mut planners = planners_holding(BOTH_HELD);
            let (move_slots, claims) = claimed(&arms);
            let (reply, done_rx) = share_reply(cancelled);
            let goal = path_goal(&arms, &BOTH_TO, Duration::ZERO, reply, claims);
            start(&mut planners, goal, &mut OpenGuard, start_at).expect("the move starts");
            (planners, done_rx, move_slots)
        };

        let (mut planners, mut done_rx, move_slots) = started(&CancellationToken::new()).await;
        let ticks = tick_both(&mut planners, start_at + Duration::from_millis(200)).await;
        commit_both(&mut planners, &ticks.map(|_, tick| tick.candidate));
        planners[RIGHT].fail_active(stale_failure()).await;
        let Some(Outcome::Failed(PathFailure::Failed(stale))) = outcome(done_rx.try_recv()) else {
            panic!("the stale share fails");
        };
        assert_eq!(stale, stale_failure().labelled(LIMBS.arm_name(RIGHT)));
        let held_left = planners[LEFT].setpoint();
        let tick = tick_both(&mut planners, start_at + Duration::from_millis(300)).await;
        let Some(Outcome::Failed(PathFailure::Failed(ended))) = outcome(done_rx.try_recv()) else {
            panic!("the other share fails");
        };
        assert_eq!(
            ended,
            Failure::new(FailureKind::AttemptFailed, OTHER_SHARE_FAILED)
                .labelled(LIMBS.arm_name(LEFT))
        );
        assert_eq!(tick[LEFT].candidate, held_left, "the other arm holds");
        assert!(move_slots.iter().all(|slot| !slot.is_claimed()));

        let cancelled = CancellationToken::new();
        let (mut planners, mut done_rx, _move_slots) = started(&cancelled).await;
        tick_both(&mut planners, start_at + Duration::from_millis(100)).await;
        let held: PerArm<_, ARMS> = PerArm::from_fn(|arm| planners[arm].setpoint());
        cancelled.cancel();
        let ticks = tick_both(&mut planners, start_at + Duration::from_millis(200)).await;
        for arm in PerArm::<(), ARMS>::ids() {
            assert_eq!(
                outcome(done_rx.try_recv()),
                Some(Outcome::Cancelled(SHARE_CANCELLED.to_string()))
            );
            assert_eq!(
                ticks[arm].candidate,
                held[arm],
                "{} holds",
                LIMBS.arm_name(arm)
            );
        }
    }

    /// Play the path of `planners` from `t0`, a tick each cycle period, the
    /// governor letting every step through, each arm measuring what
    /// `measured` gives for the joints both arms are commanded to, until a
    /// share reports: the report, and the joints the arms were commanded to
    /// on each tick, the tick of the report last.
    async fn play_to_a_report(
        planners: &mut PerArm<Planner, ARMS>,
        done_rx: &mut mpsc::Receiver<ShareReport>,
        measured: impl Fn(&PerArm<JointVec, ARMS>) -> PerArm<JointVec, ARMS>,
        t0: Instant,
    ) -> (ShareReport, Vec<PerArm<JointVec, ARMS>>) {
        let period = plan_config().cycle_period;
        let mut commands = Vec::new();
        for k in 1..=1000 {
            let commanded = PerArm::from_fn(|arm| planners[arm].setpoint());
            let ticks = tick_both_measuring(planners, &measured(&commanded), t0 + period * k).await;
            commit_both(planners, &ticks.map(|_, tick| tick.candidate));
            commands.push(commanded);
            if let Ok(report) = done_rx.try_recv() {
                return (report, commands);
            }
        }
        panic!("no share reported in 1000 ticks of its path");
    }

    /// Tick both planners from `at`, a cycle period apart, each arm
    /// measuring its joints in `stood` and the governor letting every step
    /// through, until each command stands on its arm's joints in `stood`,
    /// within 100 ticks.
    async fn commands_come_to(
        planners: &mut PerArm<Planner, ARMS>,
        stood: &PerArm<JointVec, ARMS>,
        at: Instant,
    ) {
        let period = plan_config().cycle_period;
        for k in 1..=100 {
            if PerArm::<(), ARMS>::ids().all(|arm| planners[arm].setpoint() == stood[arm]) {
                return;
            }
            let ticks = tick_both_measuring(planners, stood, at + period * k).await;
            commit_both(planners, &ticks.map(|_, tick| tick.candidate));
        }
        panic!("the commands did not come to where the arms stand in 100 ticks");
    }

    /// A share whose arm stands short of its path's end at the settle
    /// timeout holds the arm where it stands. Here the arm never leaves its
    /// start, as an arm that an object blocks, while the command plays the
    /// path. From the `timeout` on the command moves to the joints the arm
    /// measures.
    #[tokio::test]
    async fn a_share_that_times_out_holds_its_arm_where_it_stands() {
        let mut planners = planners_holding(BOTH_HELD);
        let arms = order(&["left_arm"]);
        let (move_slots, claims) = claimed(&arms);
        let (reply, mut done_rx) = share_reply(&CancellationToken::new());
        let goal = path_goal(&arms, &BOTH_TO, Duration::ZERO, reply, claims);
        let t0 = Instant::now();
        start(&mut planners, goal, &mut OpenGuard, t0).expect("the path starts");

        let (report, commands) =
            play_to_a_report(&mut planners, &mut done_rx, |_| BOTH_HELD, t0).await;
        assert!(
            matches!(
                &report.outcome,
                Outcome::Failed(PathFailure::Failed(failure)) if failure.kind == FailureKind::Timeout
            ),
            "an arm that stands short cannot settle: {:?}",
            report.outcome
        );
        let commanded = commands.last().expect("the tick of the report");
        assert_ne!(
            commanded[LEFT], BOTH_HELD[LEFT],
            "the command ran ahead of the arm"
        );
        assert!(!move_slots[LEFT].is_claimed(), "the failure frees the arm");
        let ended_at = t0 + plan_config().cycle_period * commands.len() as u32;
        commands_come_to(&mut planners, &BOTH_HELD, ended_at).await;
        let later = ended_at + Duration::from_secs(60);
        let ticks = tick_both_measuring(&mut planners, &BOTH_TO, later).await;
        assert_eq!(
            ticks[LEFT].candidate, BOTH_HELD[LEFT],
            "the arm holds where it stood"
        );
    }

    /// A path that waits for its judgment leaves a hold standing, and the
    /// hold goes on when the path never runs. Here the left arm's share of
    /// a path times out with the arm at its start; a second path is taken
    /// while the command is on its way back, waits a tick for its judgment,
    /// and is refused. The command then comes to where the arm stands.
    #[tokio::test]
    async fn a_hold_stands_while_a_path_waits_and_goes_on_when_the_path_never_runs() {
        let mut planners = planners_holding(BOTH_HELD);
        let arms = order(&["left_arm"]);
        let (move_slots, claims) = claimed(&arms);
        let (reply, mut done_rx) = share_reply(&CancellationToken::new());
        let goal = path_goal(&arms, &BOTH_TO, Duration::ZERO, reply, claims);
        let t0 = Instant::now();
        start(&mut planners, goal, &mut OpenGuard, t0).expect("the path starts");
        let (report, commands) =
            play_to_a_report(&mut planners, &mut done_rx, |_| BOTH_HELD, t0).await;
        assert!(matches!(report.outcome, Outcome::Failed(_)));
        let period = plan_config().cycle_period;
        let ended_at = t0 + period * commands.len() as u32;
        let on_the_way = planners[LEFT].setpoint();
        assert_ne!(
            on_the_way, BOTH_HELD[LEFT],
            "the command is on its way back"
        );

        let claims = vec![
            move_slots[LEFT]
                .claim()
                .expect("the next goal's admission claims the arm"),
        ];
        let (reply, mut done_rx) = share_reply(&CancellationToken::new());
        let second = path_goal(&arms, &BOTH_TO, Duration::ZERO, reply, claims);
        let measured = measured_at_setpoints(&planners);
        let judgment = start_path(&mut planners, second, &measured).expect("the path is taken");
        let waiting = tick_both_measuring(&mut planners, &BOTH_HELD, ended_at + period).await;
        let waiting = waiting.map(|_, tick| tick.candidate);
        commit_both(&mut planners, &waiting);
        assert_eq!(
            waiting[LEFT], on_the_way,
            "the waiting share holds the command"
        );
        let verdict = judge_path(
            &judgment.plan,
            judgment.arms,
            &test_guard(&planners),
            &mut Refusing,
            &NO_STOP,
            Instant::now(),
        );
        let resumed = resume_judged_path(&mut planners, &judgment, &verdict, &measured, ended_at);
        assert!(matches!(resumed, Resumed::Done), "the refused path ends");
        assert!(matches!(
            outcome(done_rx.try_recv()),
            Some(Outcome::Failed(_))
        ));
        commands_come_to(&mut planners, &BOTH_HELD, ended_at + period).await;
    }

    /// The joints the tests' right arm measures while it follows its
    /// commands: 0.001 rad behind `commanded` at its first joint.
    fn trailing(commanded: JointVec) -> JointVec {
        let mut measured = commanded;
        measured[0] -= 0.001;
        measured
    }

    /// The contact gap of the path goals below that ask for a contact check.
    const GAP_M: f64 = 0.01;

    /// The goal of a path of both arms to [`BOTH_TO`], as fast as the limits
    /// run it, with the contact gap [`GAP_M`].
    fn path_goal_with_a_gap(reply: ShareReply, claims: Vec<SlotRelease>) -> PathGoal {
        let arms = order(&["left_arm", "right_arm"]);
        PathGoal {
            contact: ContactGap::of(PositiveFinite::parse(GAP_M).expect("a positive gap")),
            ..path_goal(&arms, &BOTH_TO, Duration::ZERO, reply, claims)
        }
    }

    /// A path whose goal names a contact gap ends on the contact of the arm
    /// that an object blocks. Here the left arm never leaves its start and
    /// the right arm follows its commands. The path ends on the first tick
    /// the left arm's commanded grasp point stands past the gap from its
    /// measured one, before the path's planned end. Both shares end on that
    /// tick, the left one on its own contact, and each arm holds where it
    /// stands: its command moves to the joints it measures, the right arm's
    /// behind its last command.
    #[tokio::test]
    async fn a_path_ends_on_the_contact_of_one_arm_and_each_arm_holds_where_it_stands() {
        let mut planners = planners_holding(BOTH_HELD);
        let (move_slots, claims) = claimed(&order(&["left_arm", "right_arm"]));
        let (reply, mut done_rx) = share_reply(&CancellationToken::new());
        let t0 = Instant::now();
        let goal = path_goal_with_a_gap(reply, claims);
        start(&mut planners, goal, &mut OpenGuard, t0).expect("the path starts");
        let planned_end = planned_end(path_of(&planners[LEFT]).clock());
        let measured = |commanded: &PerArm<JointVec, ARMS>| {
            PerArm::new([BOTH_HELD[LEFT], trailing(commanded[RIGHT])])
        };

        let (report, commands) = play_to_a_report(&mut planners, &mut done_rx, measured, t0).await;
        assert_eq!(report.arm, LEFT);
        assert_eq!(report.outcome, Outcome::Contact { this_arm: true });
        assert_eq!(report.joints, BOTH_HELD[LEFT]);
        let other = done_rx
            .try_recv()
            .expect("the right share ends on that tick");
        assert_eq!(other.arm, RIGHT);
        assert_eq!(other.outcome, Outcome::Contact { this_arm: false });
        assert!(move_slots.iter().all(|slot| !slot.is_claimed()));

        let period = plan_config().cycle_period;
        let ended_at = t0 + period * u32::try_from(commands.len()).expect("a count of ticks");
        assert!(ended_at < planned_end, "the contact ends the path early");
        let grasp_point = |q: &JointVec| planners[LEFT].root_ee_pose(q).translation.vector;
        let left_gaps_m: Vec<f64> = commands
            .iter()
            .map(|commanded| (grasp_point(&commanded[LEFT]) - grasp_point(&BOTH_HELD[LEFT])).norm())
            .collect();
        let (on_contact, before) = left_gaps_m.split_last().expect("the tick of the report");
        assert!(*on_contact > GAP_M, "{on_contact} m on the tick of the end");
        assert!(
            before.iter().all(|&apart_m| apart_m <= GAP_M),
            "the path ends on the first tick past the gap: {before:?}"
        );

        let last = commands.last().expect("the tick of the report");
        let stood = PerArm::new([BOTH_HELD[LEFT], trailing(last[RIGHT])]);
        commands_come_to(&mut planners, &stood, ended_at).await;
    }

    /// The contact of one arm comes before the settle timeout of the other.
    /// Here both arms follow their commands 0.02 rad behind at a joint, past
    /// their settle tolerance and inside the gap, to the tick the settle
    /// times out. On that tick the left arm measures at its start, past the
    /// gap: both shares end on the left arm's contact, and none times out.
    #[tokio::test]
    async fn the_contact_of_one_arm_ends_the_other_share_before_its_timeout() {
        let mut planners = planners_holding(BOTH_HELD);
        let (_, claims) = claimed(&order(&["left_arm", "right_arm"]));
        let (reply, mut done_rx) = share_reply(&CancellationToken::new());
        let t0 = Instant::now();
        let goal = path_goal_with_a_gap(reply, claims);
        start(&mut planners, goal, &mut OpenGuard, t0).expect("the path starts");
        let timed_out = planned_end(path_of(&planners[LEFT]).clock())
            + test_settle(&order(&["left_arm"])).timeout;
        let short = |commanded: JointVec| {
            let mut measured = commanded;
            measured[3] -= 0.02;
            measured
        };
        let period = plan_config().cycle_period;
        let mut k = 0;
        loop {
            k += 1;
            let at = t0 + period * k;
            let commanded: PerArm<JointVec, ARMS> = PerArm::from_fn(|arm| planners[arm].setpoint());
            let left = if at >= timed_out {
                BOTH_HELD[LEFT]
            } else {
                short(commanded[LEFT])
            };
            let measured = PerArm::new([left, short(commanded[RIGHT])]);
            let ticks = tick_both_measuring(&mut planners, &measured, at).await;
            commit_both(&mut planners, &ticks.map(|_, tick| tick.candidate));
            if at >= timed_out {
                break;
            }
            assert!(done_rx.try_recv().is_err(), "the shares settle on");
        }
        let reports = [done_rx.try_recv(), done_rx.try_recv()].map(|report| {
            let report = report.expect("both shares end on the tick of the contact");
            (report.arm, report.outcome)
        });
        assert_eq!(
            reports,
            [
                (LEFT, Outcome::Contact { this_arm: true }),
                (RIGHT, Outcome::Contact { this_arm: false })
            ]
        );
    }

    /// A path with a contact gap whose arms follow their commands runs to
    /// its end and settles: the path travels many times the gap, and no arm
    /// stands past it from its command.
    #[tokio::test]
    async fn a_path_with_a_contact_gap_that_nothing_blocks_settles() {
        let mut planners = planners_holding(BOTH_HELD);
        let (_, claims) = claimed(&order(&["left_arm", "right_arm"]));
        let (reply, mut done_rx) = share_reply(&CancellationToken::new());
        let t0 = Instant::now();
        let goal = path_goal_with_a_gap(reply, claims);
        start(&mut planners, goal, &mut OpenGuard, t0).expect("the path starts");
        let grasp_point = |q: &JointVec| planners[LEFT].root_ee_pose(q).translation.vector;
        let travel_m = (grasp_point(&BOTH_TO[LEFT]) - grasp_point(&BOTH_HELD[LEFT])).norm();
        assert!(travel_m > 5.0 * GAP_M, "the path travels {travel_m} m");

        let follows = |commanded: &PerArm<JointVec, ARMS>| *commanded;
        let (report, _) = play_to_a_report(&mut planners, &mut done_rx, follows, t0).await;
        assert_eq!(report.outcome, Outcome::Complete);
        let other = done_rx.try_recv().expect("both shares settle on one tick");
        assert_eq!(other.outcome, Outcome::Complete);
    }

    /// How the followers of a test report what their arms measure.
    #[derive(Clone, Copy, Debug)]
    enum Reports {
        /// Each measurement comes this many ticks late, under its own stamp.
        Late(u32),
        /// Each measurement comes at once, its stamp standing still from this
        /// tick on.
        StampedUntil(u32),
        /// Each measurement comes at once but the one after the tick `after`,
        /// which comes `late` ticks late, and those behind it wait for it.
        Stall { after: u32, late: u32 },
    }

    impl Reports {
        /// The tick of the measurement that is the latest on tick `k`, and
        /// the tick its stamp gives.
        fn latest_on(self, k: u32) -> (u32, u32) {
            match self {
                Self::Late(ticks) => (k.saturating_sub(ticks), k.saturating_sub(ticks)),
                Self::StampedUntil(last) => (k, k.min(last)),
                Self::Stall { after, late } if k > after && k <= after + late => (after, after),
                Self::Stall { .. } => (k, k),
            }
        }
    }

    /// A path of `arms` from [`BOTH_HELD`] to [`BOTH_TO`] that a test plays.
    #[derive(Clone)]
    struct Run<'a> {
        arms: &'a [&'a str],
        /// The least time the path takes.
        duration: Duration,
        gap_m: f64,
        settle_timeout: Duration,
        /// The ticks on which the collision guard holds the arms.
        held: std::ops::Range<u32>,
    }

    impl<'a> Run<'a> {
        /// As fast as the limits run it, with the contact gap [`GAP_M`].
        fn fast(arms: &'a [&'a str]) -> Self {
            Self {
                arms,
                duration: Duration::ZERO,
                gap_m: GAP_M,
                settle_timeout: Duration::from_secs(1),
                held: 0..0,
            }
        }
    }

    /// How a path of [`play_sent`] ended.
    struct Played {
        ends: Vec<(ArmId, Outcome<PathFailure>)>,
        /// The joints both arms were commanded to on each tick from the start
        /// of the path on, that of the tick of the end last.
        commands: Vec<PerArm<JointVec, ARMS>>,
    }

    impl Played {
        /// How far (m) the grasp point of `arm` was commanded past the joints
        /// `stood` by the tick of the end.
        fn past_m(&self, arm: ArmId, stood: &JointVec) -> f64 {
            let last = self.commands.last().expect("the tick of the end");
            planner_holding(arm, *stood).grasp_points_apart_m(&last[arm], stood)
        }

        /// The farthest (m) the grasp point of `arm` was commanded in `ticks`
        /// ticks.
        fn farthest_m(&self, arm: ArmId, ticks: usize) -> f64 {
            let planner = planner_holding(arm, BOTH_HELD[arm]);
            let later = self.commands.iter().skip(ticks);
            later
                .zip(&self.commands)
                .map(|(to, from)| planner.grasp_points_apart_m(&to[arm], &from[arm]))
                .fold(0.0, f64::max)
        }
    }

    /// Play `run` to its end as the loop does: a tick each cycle period, the
    /// governor letting every step through but where it holds the arms, and
    /// each setpoint sent on its tick. A tick later each arm stands where
    /// `stands` puts an arm commanded there, and its follower reports that as
    /// `reports` says.
    async fn play_sent(
        run: &Run<'_>,
        reports: Reports,
        stands: impl Fn(ArmId, JointVec) -> JointVec,
    ) -> Played {
        let arms = order(run.arms);
        let mut planners = planners_holding(BOTH_HELD);
        let (_, claims) = claimed(&arms);
        let (reply, mut done_rx) = share_reply(&CancellationToken::new());
        let t0 = Instant::now();
        let mut goal = path_goal(&arms, &BOTH_TO, run.duration, reply, claims);
        goal.contact = ContactGap::of(PositiveFinite::parse(run.gap_m).expect("a positive gap"));
        goal.settle.timeout = run.settle_timeout;
        start(&mut planners, goal, &mut OpenGuard, t0).expect("the path starts");

        let period = plan_config().cycle_period;
        let mut commands = vec![BOTH_HELD];
        let mut ends = Vec::new();
        for k in 1..=1000 {
            let (taken, stamped) = reports.latest_on(k);
            let commanded = commands[taken.saturating_sub(1) as usize];
            let states = PerArm::from_fn(|arm| ArmState {
                timestamp: measured_at() + period * stamped,
                ..standing_at(stands(arm, commanded[arm]))
            });
            let ticks = tick_both_reporting(&mut planners, states, t0 + period * k).await;
            let governed = PerArm::from_fn(|arm| {
                if run.held.contains(&k) {
                    planners[arm].setpoint()
                } else {
                    ticks[arm].candidate
                }
            });
            commit_both(&mut planners, &governed);
            for arm in PerArm::<(), ARMS>::ids() {
                planners[arm].note_sent(measured_at() + period * k);
            }
            commands.push(PerArm::from_fn(|arm| planners[arm].setpoint()));
            while let Ok(report) = done_rx.try_recv() {
                ends.push((report.arm, report.outcome));
            }
            if ends.len() == arms.ids().len() {
                return Played { ends, commands };
            }
        }
        panic!("the path did not end in 1000 ticks");
    }

    /// Where an object blocks the arm `arm` on its way to [`BOTH_TO`]:
    /// halfway.
    fn blocked_at(arm: ArmId) -> JointVec {
        std::array::from_fn(|j| 0.5 * (BOTH_HELD[arm][j] + BOTH_TO[arm][j]))
    }

    /// Where an arm commanded to `commanded` stands with an object at
    /// [`blocked_at`]: on its command up to there.
    fn blocked(arm: ArmId, commanded: JointVec) -> JointVec {
        let from = BOTH_HELD[arm];
        let block = blocked_at(arm);
        let beyond =
            (0..ARM_DOF).any(|j| (commanded[j] - from[j]).abs() > (block[j] - from[j]).abs());
        if beyond { block } else { commanded }
    }

    /// A free arm of which one measurement comes late, wherever on a fast
    /// path that is, runs the path to its end: in the time it takes, the
    /// command goes on by three times the contact gap.
    #[tokio::test]
    async fn one_late_measurement_of_a_free_arm_ends_no_path_on_contact() {
        const LATE: u32 = 6;
        for arms in [&["left_arm"][..], &["left_arm", "right_arm"]] {
            let run = Run::fast(arms);
            let steady = [Reports::Late(0), Reports::Late(1)].into_iter();
            let stalls = (1..60)
                .step_by(3)
                .map(|after| Reports::Stall { after, late: LATE });
            for reports in steady.chain(stalls) {
                let played = play_sent(&run, reports, |_, q| q).await;
                assert_eq!(played.ends.len(), arms.len());
                for (arm, outcome) in &played.ends {
                    assert_eq!(*outcome, Outcome::Complete, "{arm:?}, {reports:?}");
                }
                let farthest_m = played.farthest_m(LEFT, LATE as usize);
                assert!(farthest_m > 2.9 * GAP_M, "{farthest_m} m in {LATE} ticks");
            }
        }
    }

    /// A path that the collision guard holds for a while plays on past its
    /// planned end, its command still moving: a late measurement of a free
    /// arm ends it on no contact there either.
    #[tokio::test]
    async fn a_late_measurement_ends_no_path_that_plays_past_its_planned_end() {
        let run = Run {
            held: 20..80,
            ..Run::fast(&["left_arm"])
        };
        for after in (81..100).step_by(3) {
            let reports = Reports::Stall { after, late: 6 };
            let played = play_sent(&run, reports, |_, q| q).await;
            assert_eq!(played.ends, [(LEFT, Outcome::Complete)], "{reports:?}");
        }
    }

    /// An arm that drags behind its command by more than the contact gap ends
    /// its path on contact, though its follower's clock runs behind by as
    /// much time as the arm does: the setpoint in force at each stamp is then
    /// the one the arm stands at.
    #[tokio::test]
    async fn a_dragging_arm_ends_its_path_on_contact_though_its_clock_runs_behind() {
        let arms = ["left_arm", "right_arm"];
        let played = play_sent(&Run::fast(&arms), Reports::Late(5), |_, q| q).await;
        let ends = [
            (LEFT, Outcome::Contact { this_arm: true }),
            (RIGHT, Outcome::Contact { this_arm: false }),
        ];
        assert_eq!(played.ends, ends);
    }

    /// A path on which an object blocks an arm ends on the contact of that
    /// arm, however its measurements come, fast and at the 0.05 m/s of a
    /// guarded line. With measurements on time the setpoint that ends the
    /// path stands past the gap by a tick at most, and the path sends one
    /// more on the tick of its end. Late measurements add the ticks they are
    /// late, and at most [`MAX_STEPS_PAST_GAP`]: 2.5 mm at 0.05 m/s.
    #[tokio::test]
    async fn a_blocked_arm_ends_its_path_on_contact_however_its_measurements_come() {
        let arms = ["left_arm", "right_arm"];
        let fast = Run::fast(&arms);
        let guarded = Run {
            duration: Duration::from_secs(6),
            ..fast.clone()
        };
        let mut cases = vec![
            (&fast, Reports::Late(0), 0),
            (&fast, Reports::Late(1), 1),
            (&guarded, Reports::Late(0), 0),
            (&guarded, Reports::Late(1), 1),
            (&guarded, Reports::Late(5), 5),
            (&guarded, Reports::StampedUntil(20), MAX_STEPS_PAST_GAP),
        ];
        // The arms reach the object on about the 30th tick of the fast path.
        cases.extend((20..44).map(|after| (&fast, Reports::Stall { after, late: 5 }, 5)));
        for (run, reports, added_ticks) in cases {
            for arm in PerArm::<(), ARMS>::ids() {
                let case = format!("{arm:?} blocked, {reports:?}, over {:?}", run.duration);
                let stands = |a: ArmId, q: JointVec| if a == arm { blocked(a, q) } else { q };
                let played = play_sent(run, reports, stands).await;
                for (ended, outcome) in &played.ends {
                    let this_arm = *ended == arm;
                    assert_eq!(*outcome, Outcome::Contact { this_arm }, "{case}");
                }
                let past_m = played.past_m(arm, &blocked_at(arm));
                let tick_m = played.farthest_m(arm, 1);
                if !run.duration.is_zero() {
                    assert!(tick_m <= 0.05 * 0.01, "{case}: {tick_m} m a tick");
                }
                assert!(past_m > GAP_M, "{case}: {past_m} m");
                assert!(
                    past_m <= GAP_M + tick_m * f64::from(2 + added_ticks),
                    "{case}: {past_m} m, {tick_m} m a tick"
                );
            }
        }
    }

    /// An arm that an object blocks, its command past the contact gap just
    /// before the end of the path, ends the path on contact though its
    /// measurements come 50 ms late, not on the settle timeout that passes on
    /// the tick of the end.
    #[tokio::test]
    async fn a_contact_just_before_the_end_of_a_path_is_no_timeout() {
        for (arm, name) in [(LEFT, "left_arm"), (RIGHT, "right_arm")] {
            let arms = [name];
            let free = play_sent(&Run::fast(&arms), Reports::Late(0), |_, q| q).await;
            // The free arm settles on the tick after its command arrives.
            let arrives = free
                .commands
                .iter()
                .position(|commanded| commanded[arm] == BOTH_TO[arm])
                .expect("the command arrives");
            let run = Run {
                gap_m: planner_holding(arm, BOTH_HELD[arm])
                    .grasp_points_apart_m(&free.commands[arrives - 3][arm], &blocked_at(arm)),
                settle_timeout: Duration::ZERO,
                ..Run::fast(&arms)
            };
            let played = play_sent(&run, Reports::Late(5), blocked).await;
            assert_eq!(played.ends, [(arm, Outcome::Contact { this_arm: true })]);
            assert_eq!(played.commands.len(), arrives + 1, "on the tick of the end");
        }
    }

    /// A share that waits for its path's judgment has moved no command: a
    /// cancel or a stop that ends it leaves its arm's command where it is,
    /// though the arm measures elsewhere.
    #[tokio::test]
    async fn a_share_that_ends_before_its_path_plays_leaves_its_command() {
        let elsewhere = lagging_left();
        let at = Instant::now();
        let period = plan_config().cycle_period;
        let measured = PerArm::new([elsewhere, BOTH_HELD[RIGHT]]);

        let (mut planners, _judgment, _verdict, mut done_rx) =
            left_path_measured_at(BOTH_HELD[LEFT], &[BOTH_TO], Duration::from_secs(1));
        let stopped = planners[LEFT]
            .end_active(stopped_by("operator"), Ok(standing_at(elsewhere)))
            .await;
        assert!(stopped, "the share was in flight");
        assert!(matches!(
            outcome(done_rx.try_recv()),
            Some(Outcome::Cancelled(_))
        ));
        for k in 1..=3 {
            let ticks = tick_both_measuring(&mut planners, &measured, at + period * k).await;
            let candidates = ticks.map(|_, tick| tick.candidate);
            commit_both(&mut planners, &candidates);
            assert_eq!(
                candidates[LEFT], BOTH_HELD[LEFT],
                "the stop moves no command"
            );
        }

        let cancelled = CancellationToken::new();
        let mut planners = planners_holding(BOTH_HELD);
        let arms = order(&["left_arm"]);
        let (_, claims) = claimed(&arms);
        let (reply, mut done_rx) = share_reply(&cancelled);
        let goal = path_goal(&arms, &BOTH_TO, Duration::ZERO, reply, claims);
        let at_setpoints = measured_at_setpoints(&planners);
        start_path(&mut planners, goal, &at_setpoints).expect("the path starts");
        cancelled.cancel();
        for k in 1..=3 {
            let ticks = tick_both_measuring(&mut planners, &measured, at + period * k).await;
            let candidates = ticks.map(|_, tick| tick.candidate);
            commit_both(&mut planners, &candidates);
            assert_eq!(
                candidates[LEFT], BOTH_HELD[LEFT],
                "the cancel moves no command"
            );
        }
        assert!(matches!(
            outcome(done_rx.try_recv()),
            Some(Outcome::Cancelled(_))
        ));
    }
}
