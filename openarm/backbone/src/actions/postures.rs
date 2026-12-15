//! The postures contract's moves (move_to_ready, move_to_home). Each claims
//! the limbs it moves, runs their shares of the goal, and ends the one
//! action goal from their terminals:
//! - move_to_ready claims both arms and hands each planner an ordinary joint
//!   goal to the posture. It sends no command to the grippers.
//! - move_to_home claims both arms and both grippers. It closes both
//!   grippers, a gripper move each that the coordinator runs, then hands each
//!   planner its joint goal to the posture. The arms keep their claims
//!   through the close, and they move only once both closes completed: jaws
//!   that an item stops close on it, under the effort cap of the last
//!   setpoint of their gripper, and the arms go home with it. A gripper whose
//!   follower delivers no fresh state when the coordinator takes its close
//!   gets no command, and the goal goes on.
//!
//! Cancel flips a shared flag the shares poll, so each limb stops the way a
//! cancelled move of its own stops; the robot stop ends the shares in
//! flight the same way, and the goal ends cancelled for the stop's reason.
//! A cancel, a stop or a failure during the close ends the goal before the
//! arms move. A stop that comes while the goal holds a limb and the
//! coordinator holds no share of it, as between the end of the close and the
//! arms' moves, marks the move slot of the limb, and the coordinator ends the
//! share cancelled when it takes it ([`MoveSlot::stop_unstarted`]). The two
//! actions share the arms' move slots, so a posture goal arriving while the
//! other posture runs is refused with `precondition_failed`.
//!
//! A goal that completes or ends cancelled gives the grasp pose of each arm,
//! in limb_state's arm order, in the robot frame at the newest of the arms'
//! joint-state times. The coordinator measures both arms then, after the
//! shares of both arms ended. When an arm has no fresh measurement then, the
//! result gives no pose, at the time on the node's clock of that check. A
//! goal that fails gives no result.

use std::future::Future;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

use control_core::asking::ask_loop;
use control_core::geometry::pose_arrays;
use control_core::halt::HaltState;
use control_core::move_seconds::MoveSeconds;
use control_core::move_slot::{MoveSlot, SlotRelease};
use control_core::sync::lock_ignoring_poison;
use peppygen::exposed_actions::postures::{move_to_home, move_to_ready};
use peppygen::{NodeRunner, Result};
use robot_description::{ArmId, PerArm};
use srs_model::JointVec;
use tokio::sync::{mpsc, oneshot};
use tracing::{error, warn};

use crate::actions::{
    ARM_WORDS, COORDINATOR, COORDINATOR_REPLY_TIMEOUT, GRIPPER_WORDS, LimbWords, check_fleet_hold,
    check_limb_free, claim_slots, collect_ends,
};
use crate::coordinator::{
    CoordinatorRequest, GraspMeasurement, Immediate, MeasuredGrasp, newest_of,
};
use crate::failure::{Failure, FailureKind};
use crate::fleet::FleetHold;
use crate::gripper_move::GripperGoal;
use crate::planner::{Goal, JointReply, Outcome, PostureShare, Unmeasured};
use crate::robot::{ARMS, LIMBS};
use crate::streams::Leaders;
use crate::types::limb_names;

/// What a posture action needs of one kind of limb, the arms or the
/// grippers, by arm: the queue that takes its goals, its move slots, and
/// its leaders.
pub struct Limbs<G> {
    pub goal_txs: PerArm<mpsc::Sender<G>, ARMS>,
    pub move_slots: PerArm<MoveSlot, ARMS>,
    pub leaders: Leaders,
}

// Written by hand: a derive would ask for goals that clone, and each field
// clones whatever the goal.
impl<G> Clone for Limbs<G> {
    fn clone(&self) -> Self {
        Self {
            goal_txs: self.goal_txs.clone(),
            move_slots: self.move_slots.clone(),
            leaders: self.leaders.clone(),
        }
    }
}

impl<G> Limbs<G> {
    /// Whether a leader streams one of the limbs at `now`.
    fn leader_streams(&self, now: Instant) -> bool {
        self.leaders
            .activity
            .iter()
            .any(|leader| leader.streaming(now))
    }

    /// Claim the move slots of both limbs, giving the release of each in the
    /// order of the arms, or refuse with `precondition_failed`, naming the
    /// busy limb in `words`. A failure on the second claim drops the release
    /// of the first, so a refusal never leaves a slot held.
    fn claim_both(&self, words: &LimbWords) -> std::result::Result<Vec<SlotRelease>, Failure> {
        let arms: Vec<ArmId> = PerArm::<(), ARMS>::ids().collect();
        claim_slots(&arms, &self.move_slots).map_err(|arm| {
            Failure::new(FailureKind::PreconditionFailed, words.busy).labelled((words.limb)(arm))
        })
    }
}

/// The claims of an admitted posture goal: the release of each arm's move
/// slot, and for a goal that closes the grippers, the grippers it closes with
/// the release of each gripper's, each in the order of the arms. The goal's
/// shares carry them, and dropping one frees its limb.
struct PostureClaims<'g> {
    arms: Vec<SlotRelease>,
    closes: Option<(&'g Limbs<GripperGoal>, Vec<SlotRelease>)>,
}

/// Admit a posture goal of `duration_s` at `now` that moves both arms and
/// first closes `grippers`, when it has some: the goal then holds the move
/// slot of every limb it moves. The refusals, in their order, the arms ahead
/// of the grippers in each, so both postures refuse a robot whose arms cannot
/// move in the same words:
/// - a duration the robot does not take: `rejected`;
/// - robot_stop's fleet hold, its state as `hold` gives it once the duration
///   is taken ([`check_fleet_hold`]);
/// - an arm that cannot take a move ([`check_limb_free`] over both arms,
///   `arms_fresh` telling whether their followers deliver fresh state);
/// - a leader that streams a gripper the goal closes: `leader_streaming`.
///   A gripper whose follower delivers no fresh state refuses nothing: the
///   coordinator gives it no command
///   ([`GripperGoal::end_on_stale_follower`]), so a robot with a silent
///   gripper still parks its arms;
/// - a limb that executes another move: `precondition_failed`.
///
/// A refusal leaves no slot held.
fn admit_posture<'g>(
    duration_s: f64,
    hold: impl FnOnce() -> HaltState,
    arms: &Limbs<Goal>,
    arms_fresh: &PerArm<Arc<AtomicBool>, ARMS>,
    grippers: Option<&'g Limbs<GripperGoal>>,
    now: Instant,
) -> std::result::Result<PostureClaims<'g>, Failure> {
    MoveSeconds::from_wire("duration_s", duration_s)
        .map_err(|reason| Failure::new(FailureKind::Rejected, reason))?;
    check_fleet_hold(&hold())?;
    let fresh = arms_fresh.iter().all(|fresh| fresh.load(Ordering::Acquire));
    check_limb_free(fresh, arms.leader_streams(now), &ARM_WORDS)?;
    let Some(grippers) = grippers else {
        return Ok(PostureClaims {
            arms: arms.claim_both(&ARM_WORDS)?,
            closes: None,
        });
    };
    if grippers.leader_streams(now) {
        return Err(Failure::new(
            FailureKind::LeaderStreaming,
            GRIPPER_WORDS.leader_streaming,
        ));
    }
    let arm_claims = arms.claim_both(&ARM_WORDS)?;
    Ok(PostureClaims {
        arms: arm_claims,
        closes: Some((grippers, grippers.claim_both(&GRIPPER_WORDS)?)),
    })
}

/// How a posture goal, or its close, ends.
#[derive(Debug, PartialEq)]
enum PostureEnd {
    /// Both limbs ended their shares: both arms settled at the posture
    /// ([`crate::planner::POSTURE_SETTLE`]), or both grippers closed.
    Completed,
    /// Cancelled for this reason: by the goal's caller, or by the stop.
    Cancelled(String),
    /// A share failed, or its limb did not take or answer it.
    Failed(Failure),
}

/// The words of the failures of a posture goal whose shares on one kind of
/// limb did not all start, or did not all report.
struct ShareWords {
    /// A limb did not take its share.
    unavailable: &'static str,
    /// A limb took its share and did not report how it ended.
    dropped: &'static str,
}

/// The failures of the arms' shares, which the planners run.
const ARM_SHARES: ShareWords = ShareWords {
    unavailable: "an arm's planner is unavailable",
    dropped: "a planner dropped the move",
};

/// The failures of the grippers' shares, which the coordinator runs.
const GRIPPER_SHARES: ShareWords = ShareWords {
    unavailable: "the coordinator takes no gripper close",
    dropped: "the coordinator dropped a gripper close",
};

/// The shares of a posture goal on one kind of limb, as they came back: how
/// many were dispatched, and how those that reported ended.
struct Shares {
    pending: usize,
    outcomes: Vec<Outcome>,
}

/// Judge the end of the shares of a posture goal on one kind of limb from
/// what actually came back: the shares dispatched, the outcomes received,
/// and `cancel`, the reason of the goal's own cancel. The goal's own cancel
/// wins whatever the outcomes say; a share the stop ended ends the goal
/// cancelled for the stop's reason; otherwise the shares complete when both
/// limbs were dispatched and both shares completed, and fail with the first
/// thing that went wrong, in `words`.
fn summarize(shares: &Shares, cancel: Option<String>, words: &ShareWords) -> PostureEnd {
    let Shares { pending, outcomes } = shares;
    if let Some(reason) = cancel {
        return PostureEnd::Cancelled(reason);
    }
    let stop = outcomes.iter().find_map(|outcome| match outcome {
        Outcome::Cancelled(reason) => Some(reason),
        _ => None,
    });
    if let Some(reason) = stop {
        return PostureEnd::Cancelled(reason.clone());
    }
    let share_failure = |message: &str| Failure::new(FailureKind::AttemptFailed, message);
    if *pending < 2 {
        return PostureEnd::Failed(share_failure(words.unavailable));
    }
    if outcomes.len() < *pending {
        return PostureEnd::Failed(share_failure(words.dropped));
    }
    let failure = outcomes.iter().find_map(|outcome| match outcome {
        Outcome::Failed(failure) => Some(failure),
        _ => None,
    });
    match failure {
        Some(failure) => PostureEnd::Failed(failure.clone()),
        None => PostureEnd::Completed,
    }
}

/// The cancel of a posture goal, as the goal context of either postures
/// action gives it: the two generated contexts are distinct types with an
/// identical surface.
trait PostureGoal {
    /// Resolves once the goal received its cancel signal.
    fn cancel_signal(&self) -> impl Future<Output = ()>;

    /// The reason of the cancel the goal received, or `None` before one.
    fn cancel_reason(&self) -> Option<String>;
}

/// Give each limb of `limbs` its share of the goal `ctx` of `action`, with
/// the release of its claim in `claims`, in the order of the arms, `goal_of`
/// making the goal that carries both, and wait until both shares reported how
/// they ended ([`collect_ends`]). The cancel of the goal raises `cancelled`,
/// which the shares poll. A limb whose queue is closed gets no share, and the
/// goal it refuses drops its claim.
async fn run_shares<G>(
    action: &str,
    ctx: &impl PostureGoal,
    limbs: &Limbs<G>,
    claims: Vec<SlotRelease>,
    goal_of: impl Fn(ArmId, PostureShare, SlotRelease) -> G,
    cancelled: &Arc<AtomicBool>,
) -> Shares {
    let (done_tx, mut done_rx) = mpsc::channel::<Outcome>(2);
    let mut pending = 0usize;
    for (arm, claim) in PerArm::<(), ARMS>::ids().zip(claims) {
        let share = PostureShare {
            done_tx: done_tx.clone(),
            cancelled: cancelled.clone(),
        };
        if limbs.goal_txs[arm]
            .send(goal_of(arm, share, claim))
            .await
            .is_err()
        {
            error!("{action}: {} goal channel closed", LIMBS.arm_name(arm));
            continue;
        }
        pending += 1;
    }
    drop(done_tx);
    let outcomes = collect_ends(pending, &mut done_rx, ctx.cancel_signal(), cancelled).await;
    Shares { pending, outcomes }
}

/// Run the admitted goal `ctx` of `action`, its `claims` the ones its
/// admission made, and give how it ends:
/// - close the grippers of its claims, when it has some. A close that does
///   not complete ends the goal there, and the arms, which no planner took,
///   are freed;
/// - move each arm to its `posture` over `duration`. A stop that came since the
///   admission of the goal, the time of the close included, marked the arms'
///   move slots, and each planner ends its share cancelled when it takes it.
async fn run_posture(
    action: &str,
    ctx: &impl PostureGoal,
    arms: &Limbs<Goal>,
    claims: PostureClaims<'_>,
    posture: &PerArm<JointVec, ARMS>,
    duration: Duration,
) -> PostureEnd {
    let PostureClaims {
        arms: arm_claims,
        closes,
    } = claims;
    let cancelled = Arc::new(AtomicBool::new(false));
    if let Some((grippers, gripper_claims)) = closes {
        let closes = run_shares(
            action,
            ctx,
            grippers,
            gripper_claims,
            GripperGoal::close,
            &cancelled,
        )
        .await;
        let closed = summarize(&closes, ctx.cancel_reason(), &GRIPPER_SHARES);
        if closed != PostureEnd::Completed {
            return closed;
        }
    }
    let arm_goal = |arm, share, move_slot| Goal::Joint {
        target: posture[arm],
        duration,
        reply: JointReply::Posture(share),
        move_slot,
    };
    let moves = run_shares(action, ctx, arms, arm_claims, arm_goal, &cancelled).await;
    summarize(&moves, ctx.cancel_reason(), &ARM_SHARES)
}

/// The poses a posture result gives: the grasp pose of each arm in place
/// order, each a position and an orientation [x, y, z, w] in the robot frame,
/// at `timestamp`, the newest of the arms' joint-state times; or none, at the
/// time of the check that found no fresh pose.
#[derive(Debug)]
struct ArmPoses {
    timestamp: SystemTime,
    arm_names: Vec<String>,
    grasp_points: Vec<([f64; 3], [f64; 4])>,
}

/// What the coordinator answers when the goal asks for the grasp pose of
/// each arm, or why it did not answer.
type GraspAnswer = std::result::Result<PerArm<GraspMeasurement, ARMS>, String>;

/// Ask the coordinator for the grasp pose of each arm, measured when it
/// serves the request.
async fn measure_grasps(requests: &mpsc::Sender<CoordinatorRequest>) -> GraspAnswer {
    let (reply, answer) = oneshot::channel();
    ask_loop(
        COORDINATOR,
        requests,
        CoordinatorRequest::Immediate(Immediate::MeasureGrasps { reply }),
        answer,
        COORDINATOR_REPLY_TIMEOUT,
    )
    .await
}

/// The grasp pose of each arm in `answer`, or why the result gives none:
/// - the coordinator did not answer;
/// - the seed wait is not over, so the robot has not measured every limb;
/// - the follower of an arm stopped reporting.
fn measured_poses(answer: GraspAnswer) -> std::result::Result<PerArm<MeasuredGrasp, ARMS>, String> {
    let grasps = answer?;
    let pose = |arm: ArmId| {
        let grasp: GraspMeasurement = grasps[arm];
        grasp.map_err(|unmeasured| match unmeasured {
            Unmeasured::NotYet => "the robot has not measured every limb yet".to_string(),
            Unmeasured::Stale => format!("{} stopped reporting its joints", LIMBS.arm_name(arm)),
        })
    };
    PerArm::from_fn(pose).transpose()
}

/// The poses of a posture result from `answer`: every arm's grasp pose, at
/// the newest of the arms' joint-state times ([`newest_of`]), or no pose at
/// all, at `checked_at`, when an arm has no fresh measurement or the
/// coordinator does not answer. The log of `action` says why there is none.
fn arm_poses(answer: GraspAnswer, checked_at: SystemTime, action: &str) -> ArmPoses {
    match measured_poses(answer) {
        Ok(grasps) => ArmPoses {
            timestamp: newest_of(grasps.map(|_, grasp| grasp.timestamp)),
            arm_names: limb_names().arm_names,
            grasp_points: grasps
                .iter()
                .map(|grasp| pose_arrays(&grasp.pose))
                .collect(),
        },
        Err(reason) => {
            warn!("{action}: the result gives no arm poses: {reason}");
            ArmPoses {
                timestamp: checked_at,
                arm_names: Vec::new(),
                grasp_points: Vec::new(),
            }
        }
    }
}

/// The poses of a posture result, as the coordinator measures them now
/// ([`arm_poses`]), checked at the time on the node's clock its answer comes;
/// a node clock that has not ticked then gives no time, and the goal fails
/// with `attempt_failed`.
async fn measured_arm_poses(
    requests: &mpsc::Sender<CoordinatorRequest>,
    action: &str,
) -> std::result::Result<ArmPoses, Failure> {
    let answer = measure_grasps(requests).await;
    let checked_at = peppygen::clock::now().map_err(|reason| {
        Failure::new(
            FailureKind::AttemptFailed,
            format!("the result's check of the arms has no time: {reason}"),
        )
    })?;
    Ok(arm_poses(answer, checked_at, action))
}

/// Expand one posture action's run loop: expose it, admit each goal
/// ([`admit_posture`]), run it ([`run_posture`]) and end it: a goal that
/// completes or ends cancelled gives the grasp poses that the coordinator
/// measures then, in `robot_frame`, as `$grasp_point`, the action's item of
/// its grasp points. `posture` is each arm's posture the action moves it to.
/// `arms_fresh` tells whether the followers of the arms deliver fresh state.
/// `grippers` are the grippers that the action closes
/// ahead of the arms, or `None` for an action that sends them no command.
/// One goal at a time; a goal arriving mid-move waits unread until this one
/// ends, then claims the freed limbs. Written once here because the two
/// generated action modules carry distinct types with an identical surface.
macro_rules! posture_runner {
    ($fn_name:ident, $action:ident, $grasp_point:ident, $name:literal) => {
        impl PostureGoal for $action::GoalContext {
            fn cancel_signal(&self) -> impl Future<Output = ()> {
                $action::GoalContext::cancel_signal(self)
            }

            fn cancel_reason(&self) -> Option<String> {
                self.cancel_cause().map(|cause| cause.reason().to_string())
            }
        }

        #[expect(
            clippy::too_many_arguments,
            reason = "one input per producer the action reads, wired once in node.rs"
        )]
        pub async fn $fn_name(
            runner: Arc<NodeRunner>,
            fleet: FleetHold,
            arms: Limbs<Goal>,
            posture: PerArm<JointVec, ARMS>,
            arms_fresh: PerArm<Arc<AtomicBool>, ARMS>,
            grippers: Option<Limbs<GripperGoal>>,
            requests: mpsc::Sender<CoordinatorRequest>,
            robot_frame: &'static str,
        ) -> Result<()> {
            let grasp_points = |poses: &ArmPoses| -> Vec<$action::$grasp_point> {
                poses
                    .grasp_points
                    .iter()
                    .map(|&(position, orientation)| $action::$grasp_point {
                        position,
                        orientation,
                    })
                    .collect()
            };
            let mut handle = $action::ActionHandle::expose(&runner).await?;
            loop {
                let accepted_claims = Mutex::new(None);
                let accepted = handle
                    .handle_goal_next_request(|req| {
                        let admitted = admit_posture(
                            req.data.duration_s,
                            || fleet.confirmed(&runner),
                            &arms,
                            &arms_fresh,
                            grippers.as_ref(),
                            arms.leaders.clock.monotonic(),
                        );
                        Ok(match admitted {
                            Ok(claims) => {
                                *lock_ignoring_poison(&accepted_claims) = Some(claims);
                                $action::GoalDecision::accept()
                            }
                            Err(f) => $action::GoalDecision::refuse(f.kind.into(), f.message),
                        })
                    })
                    .await?;
                let Some(ctx) = accepted else { return Ok(()) };
                let claims = lock_ignoring_poison(&accepted_claims)
                    .take()
                    .expect("the decider keeps the claims of the goal it accepts");
                let duration = MoveSeconds::from_wire("duration_s", ctx.request().data.duration_s)
                    .expect("validated on accept")
                    .duration();

                let end = run_posture($name, &ctx, &arms, claims, &posture, duration).await;
                let ended = match end {
                    PostureEnd::Failed(failure) => {
                        ctx.fail(failure.kind.into(), failure.message).await
                    }
                    PostureEnd::Completed => match measured_arm_poses(&requests, $name).await {
                        Ok(poses) => {
                            let points = grasp_points(&poses);
                            ctx.complete(
                                robot_frame.to_owned(),
                                poses.timestamp,
                                poses.arm_names,
                                points,
                            )
                            .await
                        }
                        Err(failure) => ctx.fail(failure.kind.into(), failure.message).await,
                    },
                    PostureEnd::Cancelled(reason) => {
                        match measured_arm_poses(&requests, $name).await {
                            Ok(poses) => {
                                let points = grasp_points(&poses);
                                ctx.complete_cancelled(
                                    reason,
                                    robot_frame.to_owned(),
                                    poses.timestamp,
                                    poses.arm_names,
                                    points,
                                )
                                .await
                            }
                            Err(failure) => ctx.fail(failure.kind.into(), failure.message).await,
                        }
                    }
                };
                if let Err(e) = ended {
                    error!("{}: end: {e}", $name);
                }
            }
        }
    };
}

posture_runner!(
    run_move_to_ready,
    move_to_ready,
    MoveToReadyResultGraspPointsItem,
    "move_to_ready"
);
posture_runner!(
    run_move_to_home,
    move_to_home,
    MoveToHomeResultGraspPointsItem,
    "move_to_home"
);

#[cfg(test)]
#[expect(
    clippy::disallowed_methods,
    reason = "a test reads the machine's clock for the instant its values count from"
)]
mod tests {
    use super::*;

    use robot_description::states;
    use srs_model::nalgebra::{Isometry3, Vector3};

    use crate::gripper_move::{EffortCap, GripperReply};
    use crate::robot::LIMBS;
    use crate::streams::LeaderActivity;
    use crate::test_support::{LEFT, RIGHT, V2, postures};
    use peppygen::clock::PeppyClock;

    /// The limbs of one kind, each with no leader and a free move slot, and
    /// the queues that take their goals.
    fn limbs<G>() -> (Limbs<G>, PerArm<mpsc::Receiver<G>, ARMS>) {
        let (goal_txs, queues) = PerArm::from_fn(|_| mpsc::channel(1)).unzip();
        let limbs = Limbs {
            goal_txs,
            move_slots: PerArm::from_fn(|_| MoveSlot::default()),
            leaders: Leaders {
                activity: PerArm::from_fn(|_| LeaderActivity::default()),
                clock: PeppyClock::wall(),
            },
        };
        (limbs, queues)
    }

    /// The followers of both arms, each delivering fresh state.
    fn fresh_arms() -> PerArm<Arc<AtomicBool>, ARMS> {
        PerArm::from_fn(|_| Arc::new(AtomicBool::new(true)))
    }

    /// [`admit_posture`] at `now` on a robot whose arms deliver fresh state.
    fn admit_at<'g>(
        duration_s: f64,
        arms: &Limbs<Goal>,
        grippers: Option<&'g Limbs<GripperGoal>>,
        now: Instant,
    ) -> std::result::Result<PostureClaims<'g>, Failure> {
        admit_posture(
            duration_s,
            || HaltState::Clear,
            arms,
            &fresh_arms(),
            grippers,
            now,
        )
    }

    /// [`admit_at`] now.
    fn admit<'g>(
        duration_s: f64,
        arms: &Limbs<Goal>,
        grippers: Option<&'g Limbs<GripperGoal>>,
    ) -> std::result::Result<PostureClaims<'g>, Failure> {
        admit_at(duration_s, arms, grippers, Instant::now())
    }

    /// The claims of a goal [`admit`] admits.
    fn admitted<'g>(
        arms: &Limbs<Goal>,
        grippers: Option<&'g Limbs<GripperGoal>>,
    ) -> PostureClaims<'g> {
        admit(0.0, arms, grippers).expect("a posture goal on free limbs")
    }

    /// The limbs of one kind as [`limbs`] gives them, with no queue: for a
    /// goal that is admitted and not run.
    fn admitted_limbs<G>() -> Limbs<G> {
        limbs().0
    }

    /// Which move slots of `limbs` a goal holds.
    fn held<G>(limbs: &Limbs<G>) -> PerArm<bool, ARMS> {
        PerArm::from_fn(|arm| limbs.move_slots[arm].is_claimed())
    }

    fn refused(kind: FailureKind, message: &str) -> Option<Failure> {
        Some(Failure::new(kind, message))
    }

    const NONE_HELD: PerArm<bool, ARMS> = PerArm::new([false, false]);
    const BOTH_HELD: PerArm<bool, ARMS> = PerArm::new([true, true]);

    #[test]
    fn a_goal_that_closes_no_gripper_claims_both_arms_alone() {
        let arms = admitted_limbs();
        let claims = admitted(&arms, None);
        assert_eq!(held(&arms), BOTH_HELD);
        assert!(claims.closes.is_none());
        drop(claims);
        assert_eq!(held(&arms), NONE_HELD, "the claims free the arms");
    }

    #[test]
    fn a_goal_that_closes_the_grippers_claims_both_grippers_and_both_arms() {
        let (arms, grippers) = (admitted_limbs(), admitted_limbs());
        let claims = admitted(&arms, Some(&grippers));
        assert_eq!(held(&grippers), BOTH_HELD);
        assert_eq!(held(&arms), BOTH_HELD);
        assert!(
            claims
                .closes
                .as_ref()
                .is_some_and(|(closed, held)| std::ptr::eq(*closed, &grippers) && held.len() == 2),
            "the claims carry the grippers the goal closes with their releases"
        );
        drop(claims);
        assert_eq!(held(&grippers), NONE_HELD, "the claims free the grippers");
        assert_eq!(held(&arms), NONE_HELD, "the claims free the arms");
    }

    #[test]
    fn a_busy_arm_refuses_the_goal_by_name_and_no_refused_slot_stays_held() {
        for (busy, message) in [
            (LEFT, "left_arm: arm is already executing a motion"),
            (RIGHT, "right_arm: arm is already executing a motion"),
        ] {
            let (arms, grippers) = (admitted_limbs(), admitted_limbs());
            let _other = arms.move_slots[busy].claim().expect("a free arm");
            assert_eq!(
                admit(1.0, &arms, Some(&grippers)).err(),
                refused(FailureKind::PreconditionFailed, message)
            );
            let other_move = PerArm::from_fn(|arm| arm == busy);
            assert_eq!(held(&arms), other_move, "the other move keeps its arm");
            assert_eq!(held(&grippers), NONE_HELD);
        }
    }

    #[test]
    fn a_busy_gripper_refuses_the_goal_by_name_and_no_refused_slot_stays_held() {
        for (busy, message) in [
            (LEFT, "left_gripper: gripper is already executing a move"),
            (RIGHT, "right_gripper: gripper is already executing a move"),
        ] {
            let (arms, grippers) = (admitted_limbs(), admitted_limbs());
            let _other = grippers.move_slots[busy].claim().expect("a free gripper");
            assert_eq!(
                admit(1.0, &arms, Some(&grippers)).err(),
                refused(FailureKind::PreconditionFailed, message)
            );
            let other_move = PerArm::from_fn(|arm| arm == busy);
            assert_eq!(held(&grippers), other_move, "the other move keeps it");
            assert_eq!(held(&arms), NONE_HELD);
        }
    }

    /// A leader that streams a gripper refuses the goal that closes it, and
    /// not a goal that sends the grippers no command.
    #[test]
    fn a_leader_streaming_a_gripper_refuses_the_goal_that_closes_it() {
        let arms = admitted_limbs();
        let grippers = admitted_limbs::<GripperGoal>();
        let now = Instant::now();
        grippers.leaders.activity[RIGHT].note(now);
        assert_eq!(
            admit_at(1.0, &arms, Some(&grippers), now).err(),
            refused(FailureKind::LeaderStreaming, GRIPPER_WORDS.leader_streaming)
        );
        assert_eq!(held(&grippers), NONE_HELD);
        assert_eq!(held(&arms), NONE_HELD);
        assert!(admit_at(1.0, &arms, None, now).is_ok());
    }

    /// An arm whose follower delivers no fresh state refuses the goal, with
    /// or without a close of the grippers.
    #[test]
    fn an_arm_with_no_fresh_state_refuses_the_goal() {
        let arms_fresh = fresh_arms();
        arms_fresh[RIGHT].store(false, Ordering::Release);
        for grippers in [None, Some(admitted_limbs::<GripperGoal>())] {
            let arms = admitted_limbs();
            assert_eq!(
                admit_posture(
                    1.0,
                    || HaltState::Clear,
                    &arms,
                    &arms_fresh,
                    grippers.as_ref(),
                    Instant::now()
                )
                .err(),
                refused(FailureKind::ResourceUnavailable, ARM_WORDS.no_fresh_state)
            );
            assert_eq!(held(&arms), NONE_HELD);
            assert!(grippers.is_none_or(|grippers| held(&grippers) == NONE_HELD));
        }
    }

    /// The fleet hold refuses a goal after its duration and ahead of its
    /// limbs, with or without a close of the grippers, and the goal claims
    /// no limb; a duration the robot does not take is refused before the
    /// hold is asked for its state.
    #[test]
    fn the_fleet_hold_refuses_the_goal_after_its_duration_and_ahead_of_its_limbs() {
        let arms_fresh = fresh_arms();
        arms_fresh[RIGHT].store(false, Ordering::Release);
        for grippers in [None, Some(admitted_limbs::<GripperGoal>())] {
            let arms = admitted_limbs();
            assert_eq!(
                admit_posture(
                    1.0,
                    || HaltState::NoListing,
                    &arms,
                    &arms_fresh,
                    grippers.as_ref(),
                    Instant::now()
                )
                .err(),
                refused(
                    FailureKind::ResourceUnavailable,
                    control_core::halt::NO_LISTING_REASON
                )
            );
            assert_eq!(
                admit_posture(
                    -1.0,
                    || -> HaltState { panic!("a refused duration asks the hold nothing") },
                    &arms,
                    &arms_fresh,
                    grippers.as_ref(),
                    Instant::now()
                )
                .err()
                .map(|refusal| refusal.kind),
                Some(FailureKind::Rejected)
            );
            assert_eq!(held(&arms), NONE_HELD);
            assert!(grippers.is_none_or(|grippers| held(&grippers) == NONE_HELD));
        }
    }

    /// An arm refuses ahead of a gripper, so both postures refuse a robot
    /// whose arms cannot move in the same words: with a leader on an arm and
    /// on a gripper, and with an arm and a gripper that each execute a move.
    #[test]
    fn an_arm_refuses_the_goal_ahead_of_a_gripper() {
        let arms = admitted_limbs();
        let grippers = admitted_limbs::<GripperGoal>();
        let now = Instant::now();
        arms.leaders.activity[LEFT].note(now);
        grippers.leaders.activity[LEFT].note(now);
        assert_eq!(
            admit_at(1.0, &arms, Some(&grippers), now).err(),
            refused(FailureKind::LeaderStreaming, ARM_WORDS.leader_streaming)
        );

        let (arms, grippers) = (admitted_limbs(), admitted_limbs::<GripperGoal>());
        let _other_arm = arms.move_slots[LEFT].claim().expect("a free arm");
        let _other_gripper = grippers.move_slots[LEFT].claim().expect("a free gripper");
        let ready = admit(1.0, &arms, None).err();
        assert_eq!(
            ready,
            refused(
                FailureKind::PreconditionFailed,
                "left_arm: arm is already executing a motion"
            )
        );
        assert_eq!(admit(1.0, &arms, Some(&grippers)).err(), ready);
        let other_moves = PerArm::new([true, false]);
        assert_eq!(held(&arms), other_moves, "the other move keeps its arm");
        assert_eq!(held(&grippers), other_moves, "the other move keeps it");
    }

    // The run of an admitted goal. The test plays the coordinator and the
    // planners: it takes each share off its queue and reports how it ends.

    /// A posture goal that its caller does not cancel.
    struct Uncancelled;

    impl PostureGoal for Uncancelled {
        fn cancel_signal(&self) -> impl Future<Output = ()> {
            std::future::pending()
        }

        fn cancel_reason(&self) -> Option<String> {
            None
        }
    }

    /// A posture goal that its caller cancelled.
    struct CancelledByCaller;

    impl PostureGoal for CancelledByCaller {
        fn cancel_signal(&self) -> impl Future<Output = ()> {
            std::future::ready(())
        }

        fn cancel_reason(&self) -> Option<String> {
            Some(CALLER.to_string())
        }
    }

    /// The share of the gripper close that `queue` holds, and the arm it
    /// names. The close goes to a closed gripper and keeps its effort cap.
    async fn next_close(queue: &mut mpsc::Receiver<GripperGoal>) -> (ArmId, PostureShare) {
        let goal = queue.recv().await.expect("a gripper close");
        assert_eq!((goal.opening, goal.effort), (0.0, EffortCap::Kept));
        match goal.reply {
            GripperReply::Close { arm, share } => (arm, share),
            GripperReply::MoveGripper(_) => panic!("a move_gripper goal, not a close"),
        }
    }

    /// The share of the arm move that `queue` holds, and its target.
    async fn next_arm_move(queue: &mut mpsc::Receiver<Goal>) -> (JointVec, PostureShare) {
        match queue.recv().await.expect("an arm move") {
            Goal::Joint {
                target,
                reply: JointReply::Posture(share),
                ..
            } => (target, share),
            _ => panic!("not a posture share"),
        }
    }

    /// Whether no goal waits on either queue.
    fn both_empty<G>(queues: &mut PerArm<mpsc::Receiver<G>, ARMS>) -> bool {
        PerArm::<(), ARMS>::ids().all(|arm| {
            matches!(
                queues[arm].try_recv(),
                Err(mpsc::error::TryRecvError::Empty)
            )
        })
    }

    /// End the close of the gripper on each arm with `outcome_of` its arm,
    /// once both closes are queued.
    async fn end_closes(
        queues: &mut PerArm<mpsc::Receiver<GripperGoal>, ARMS>,
        outcome_of: impl Fn(ArmId) -> Outcome,
    ) {
        for expected in PerArm::<(), ARMS>::ids() {
            let (arm, share) = next_close(&mut queues[expected]).await;
            assert_eq!(arm, expected);
            share.report(LIMBS.gripper_name(arm), outcome_of(arm)).await;
        }
    }

    /// A goal that closes the grippers gives the arms their moves only once
    /// both closes completed, and completes once both arms did.
    #[tokio::test]
    async fn a_goal_that_closes_the_grippers_moves_the_arms_after_both_closes() {
        let (arms, mut arm_queues) = limbs();
        let (grippers, mut gripper_queues) = limbs();
        let claims = admitted(&arms, Some(&grippers));
        let home = postures(V2, states::HOME);
        let run = run_posture(
            "move_to_home",
            &Uncancelled,
            &arms,
            claims,
            &home,
            Duration::ZERO,
        );
        let robot = async {
            let (arm, left_close) = next_close(&mut gripper_queues[LEFT]).await;
            assert_eq!(arm, LEFT);
            let (arm, right_close) = next_close(&mut gripper_queues[RIGHT]).await;
            assert_eq!(arm, RIGHT);
            left_close.report("left_gripper", Outcome::Complete).await;
            tokio::task::yield_now().await;
            assert!(both_empty(&mut arm_queues), "an arm moved ahead of a close");
            right_close.report("right_gripper", Outcome::Complete).await;
            for arm in PerArm::<(), ARMS>::ids() {
                let (target, share) = next_arm_move(&mut arm_queues[arm]).await;
                assert_eq!(target, postures(V2, states::HOME)[arm]);
                share.report(LIMBS.arm_name(arm), Outcome::Complete).await;
            }
        };
        let (end, ()) = tokio::join!(run, robot);
        assert_eq!(end, PostureEnd::Completed);
    }

    /// A goal that closes no gripper gives the arms their moves at once.
    #[tokio::test]
    async fn a_goal_that_closes_no_gripper_moves_the_arms_at_once() {
        let (arms, mut arm_queues) = limbs();
        let claims = admitted(&arms, None);
        let ready = postures(V2, states::READY);
        let run = run_posture(
            "move_to_ready",
            &Uncancelled,
            &arms,
            claims,
            &ready,
            Duration::ZERO,
        );
        let robot = async {
            for arm in PerArm::<(), ARMS>::ids() {
                let (target, share) = next_arm_move(&mut arm_queues[arm]).await;
                assert_eq!(target, postures(V2, states::READY)[arm]);
                share.report(LIMBS.arm_name(arm), Outcome::Complete).await;
            }
        };
        let (end, ()) = tokio::join!(run, robot);
        assert_eq!(end, PostureEnd::Completed);
    }

    /// The end of a goal whose closes end with `outcome_of` their arm, for
    /// the cancel that `ctx` gives. The arms get no move, and the goal frees
    /// them.
    async fn end_of_a_close_that_ends(
        ctx: &impl PostureGoal,
        outcome_of: impl Fn(ArmId) -> Outcome,
    ) -> PostureEnd {
        let (arms, mut arm_queues) = limbs();
        let (grippers, mut gripper_queues) = limbs();
        let claims = admitted(&arms, Some(&grippers));
        let home = postures(V2, states::HOME);
        let run = run_posture("move_to_home", ctx, &arms, claims, &home, Duration::ZERO);
        let (end, ()) = tokio::join!(run, end_closes(&mut gripper_queues, outcome_of));
        assert!(both_empty(&mut arm_queues), "an arm moved");
        assert_eq!(held(&arms), NONE_HELD, "the goal keeps an arm");
        end
    }

    /// A close that fails ends the goal with its failure, which names the
    /// gripper.
    #[tokio::test]
    async fn a_close_that_fails_fails_the_goal_before_the_arms_move() {
        let stale = Failure::new(
            FailureKind::ResourceUnavailable,
            "the follower stopped reporting",
        );
        let outcome_of = |arm| {
            if arm == LEFT {
                Outcome::Complete
            } else {
                Outcome::Failed(stale.clone())
            }
        };
        assert_eq!(
            end_of_a_close_that_ends(&Uncancelled, outcome_of).await,
            PostureEnd::Failed(stale.clone().labelled("right_gripper"))
        );
    }

    /// The robot stop ended both closes. The goal ends cancelled for the
    /// stop's reason.
    #[tokio::test]
    async fn a_stop_during_the_close_cancels_the_goal_before_the_arms_move() {
        let stopped = |_| Outcome::Cancelled("stopped: operator".to_string());
        assert_eq!(
            end_of_a_close_that_ends(&Uncancelled, stopped).await,
            PostureEnd::Cancelled("stopped: operator".to_string())
        );
    }

    /// The caller cancelled the goal during the close. The goal ends
    /// cancelled for the caller's reason, whatever the closes report.
    #[tokio::test]
    async fn a_cancel_during_the_close_cancels_the_goal_before_the_arms_move() {
        for outcome in [
            Outcome::Complete,
            Outcome::Cancelled("its posture goal was cancelled".to_string()),
        ] {
            assert_eq!(
                end_of_a_close_that_ends(&CancelledByCaller, |_| outcome.clone()).await,
                PostureEnd::Cancelled(CALLER.to_string())
            );
        }
    }

    /// The cancel of the goal raises the flag that its closes poll.
    #[tokio::test]
    async fn the_cancel_of_the_goal_reaches_the_closes() {
        let (arms, _arm_queues) = limbs();
        let (grippers, mut gripper_queues) = limbs();
        let claims = admitted(&arms, Some(&grippers));
        let home = postures(V2, states::HOME);
        let run = run_posture(
            "move_to_home",
            &CancelledByCaller,
            &arms,
            claims,
            &home,
            Duration::ZERO,
        );
        let robot = async {
            for expected in PerArm::<(), ARMS>::ids() {
                let (arm, share) = next_close(&mut gripper_queues[expected]).await;
                while share.cancel_reason().is_none() {
                    tokio::task::yield_now().await;
                }
                let reason = share.cancel_reason().expect("the cancel reached the close");
                share
                    .report(LIMBS.gripper_name(arm), Outcome::Cancelled(reason))
                    .await;
            }
        };
        let (end, ()) = tokio::join!(run, robot);
        assert_eq!(end, PostureEnd::Cancelled(CALLER.to_string()));
    }

    /// A coordinator that takes no close fails the goal, and the goal frees
    /// every limb.
    #[tokio::test]
    async fn a_coordinator_that_takes_no_close_fails_the_goal() {
        let (arms, mut arm_queues) = limbs();
        let (grippers, gripper_queues) = limbs();
        drop(gripper_queues);
        let claims = admitted(&arms, Some(&grippers));
        let home = postures(V2, states::HOME);
        let end = run_posture(
            "move_to_home",
            &Uncancelled,
            &arms,
            claims,
            &home,
            Duration::ZERO,
        )
        .await;
        assert_eq!(
            end,
            PostureEnd::Failed(Failure::new(
                FailureKind::AttemptFailed,
                "the coordinator takes no gripper close"
            ))
        );
        assert!(both_empty(&mut arm_queues), "an arm moved");
        assert_eq!(held(&grippers), NONE_HELD);
        assert_eq!(held(&arms), NONE_HELD);
    }

    /// A grasp pose that tells the arms apart. y is 0.2 m on the left and
    /// -0.2 m on the right. Each turns about z by its own y in radians.
    fn grasp_of(arm: ArmId) -> Isometry3<f64> {
        let y = if arm == LEFT { 0.2 } else { -0.2 };
        Isometry3::new(Vector3::new(0.3, y, 0.25), Vector3::new(0.0, 0.0, y))
    }

    /// The time of the tests' check of the arms, 30 s after the epoch: apart
    /// from every joint time [`measured_grasp`] stamps.
    fn checked_at() -> SystemTime {
        SystemTime::UNIX_EPOCH + Duration::from_secs(30)
    }

    /// The measured grasp of `arm` at [`grasp_of`], its joints stamped
    /// `seconds` after the epoch.
    fn measured_grasp(arm: ArmId, seconds: u64) -> MeasuredGrasp {
        MeasuredGrasp {
            pose: grasp_of(arm),
            timestamp: SystemTime::UNIX_EPOCH + Duration::from_secs(seconds),
        }
    }

    /// The coordinator's answer with each arm measured at [`grasp_of`], the
    /// left arm's joints stamped at `left_s` and the right arm's at `right_s`
    /// seconds after the epoch.
    fn both_measured(left_s: u64, right_s: u64) -> GraspAnswer {
        Ok(PerArm::new([
            Ok(measured_grasp(LEFT, left_s)),
            Ok(measured_grasp(RIGHT, right_s)),
        ]))
    }

    /// An arm's share that failed with `kind` and `message`.
    fn failed(kind: FailureKind, message: &str) -> Outcome {
        Outcome::Failed(Failure::new(kind, message))
    }

    /// The shares of both arms, ended by the robot stop.
    fn stopped_outcomes() -> [Outcome; 2] {
        [
            Outcome::Cancelled("stopped: operator".to_string()),
            Outcome::Cancelled("stopped: operator".to_string()),
        ]
    }

    const CALLER: &str = "cancelled by its caller";

    /// How the shares of the arms end, `pending` of them dispatched and
    /// `outcomes` reported.
    fn arms_end(pending: usize, outcomes: &[Outcome], cancel: Option<String>) -> PostureEnd {
        let shares = Shares {
            pending,
            outcomes: outcomes.to_vec(),
        };
        summarize(&shares, cancel, &ARM_SHARES)
    }

    #[test]
    fn both_complete_shares_complete_the_goal() {
        let outcomes = [Outcome::Complete, Outcome::Complete];
        assert_eq!(arms_end(2, &outcomes, None), PostureEnd::Completed);
    }

    #[test]
    fn a_failed_arm_fails_the_goal_with_its_failure() {
        let stale = Failure::new(
            FailureKind::ResourceUnavailable,
            "right_arm: the follower stopped reporting",
        );
        let outcomes = [Outcome::Complete, Outcome::Failed(stale.clone())];
        assert_eq!(arms_end(2, &outcomes, None), PostureEnd::Failed(stale));
    }

    #[test]
    fn a_dropped_planner_reply_fails_with_attempt_failed() {
        let outcomes = [Outcome::Complete];
        assert_eq!(
            arms_end(2, &outcomes, None),
            PostureEnd::Failed(Failure::new(
                FailureKind::AttemptFailed,
                "a planner dropped the move"
            ))
        );
    }

    #[test]
    fn no_dispatched_goal_is_a_planner_failure() {
        let unavailable = PostureEnd::Failed(Failure::new(
            FailureKind::AttemptFailed,
            "an arm's planner is unavailable",
        ));
        assert_eq!(arms_end(0, &[], None), unavailable);
        assert_eq!(arms_end(1, &[Outcome::Complete], None), unavailable);
    }

    /// The shares of the grippers fail in the coordinator's words.
    #[test]
    fn a_close_that_did_not_start_or_report_fails_in_the_coordinators_words() {
        let closes_end = |pending, outcomes: &[Outcome]| {
            let shares = Shares {
                pending,
                outcomes: outcomes.to_vec(),
            };
            summarize(&shares, None, &GRIPPER_SHARES)
        };
        let failed =
            |message| PostureEnd::Failed(Failure::new(FailureKind::AttemptFailed, message));
        assert_eq!(
            closes_end(1, &[Outcome::Complete]),
            failed("the coordinator takes no gripper close")
        );
        assert_eq!(
            closes_end(2, &[Outcome::Complete]),
            failed("the coordinator dropped a gripper close")
        );
    }

    #[test]
    fn two_failures_report_the_first_received() {
        let outcomes = [
            failed(
                FailureKind::AttemptFailed,
                "left_arm: IK failed mid-trajectory",
            ),
            failed(
                FailureKind::ResourceUnavailable,
                "right_arm: the follower stopped reporting",
            ),
        ];
        assert_eq!(
            arms_end(2, &outcomes, None),
            PostureEnd::Failed(Failure::new(
                FailureKind::AttemptFailed,
                "left_arm: IK failed mid-trajectory"
            ))
        );
    }

    #[test]
    fn a_cancel_with_nothing_pending_still_ends_cancelled() {
        assert_eq!(
            arms_end(0, &[], Some(CALLER.to_string())),
            PostureEnd::Cancelled(CALLER.to_string())
        );
    }

    /// The robot stop ended both arms' shares. The goal ends cancelled
    /// for the stop's reason.
    #[test]
    fn a_stopped_arm_ends_the_goal_cancelled_for_the_stops_reason() {
        assert_eq!(
            arms_end(2, &stopped_outcomes(), None),
            PostureEnd::Cancelled("stopped: operator".to_string())
        );
    }

    /// The goal's own cancel wins over what its shares say: both completed,
    /// one failed, or the stop ended them.
    #[test]
    fn the_goals_own_cancel_wins_over_every_share() {
        let completed = [Outcome::Complete, Outcome::Complete];
        let one_failed = [
            Outcome::Complete,
            failed(
                FailureKind::AttemptFailed,
                "right_arm: IK failed mid-trajectory",
            ),
        ];
        for outcomes in [&completed[..], &one_failed[..], &stopped_outcomes()[..]] {
            assert_eq!(
                arms_end(2, outcomes, Some(CALLER.to_string())),
                PostureEnd::Cancelled(CALLER.to_string())
            );
        }
    }

    /// The result gives the arms in limb_state's order, each with its own
    /// pose, at the newest of the arms' joint-state times. Each orientation
    /// is `[x, y, z, w]`.
    #[test]
    fn the_posture_poses_come_in_arm_name_order() {
        for (left_s, right_s) in [(12, 15), (15, 12)] {
            let poses = arm_poses(
                both_measured(left_s, right_s),
                checked_at(),
                "move_to_ready",
            );
            assert_eq!(
                poses.timestamp,
                SystemTime::UNIX_EPOCH + Duration::from_secs(15),
                "the newest joint time of the arms stamped at {left_s} s and {right_s} s"
            );
        }
        let poses = arm_poses(both_measured(12, 15), checked_at(), "move_to_ready");
        assert_eq!(poses.arm_names, ["left_arm", "right_arm"]);
        let expected: Vec<_> = PerArm::<_, ARMS>::from_fn(grasp_of)
            .iter()
            .map(pose_arrays)
            .collect();
        assert_eq!(poses.grasp_points, expected);
        let (sin, cos) = 0.1f64.sin_cos();
        let orientations = [[0.0, 0.0, sin, cos], [0.0, 0.0, -sin, cos]];
        for (arm, ((_, got), want)) in poses.grasp_points.iter().zip(orientations).enumerate() {
            for (axis, (got, want)) in got.iter().zip(want).enumerate() {
                assert!(
                    (got - want).abs() < 1e-12,
                    "arm {arm} orientation[{axis}] = {got}, expected {want}"
                );
            }
        }
    }

    /// When an arm has no fresh measurement or the coordinator does not
    /// answer, the result gives no pose for any arm:
    /// - the seed wait is not over, so neither arm has a pose;
    /// - the follower of the right arm stopped reporting;
    /// - the coordinator is not running.
    #[test]
    fn an_arm_without_a_measured_pose_gives_no_pose_at_the_time_of_the_check() {
        let unmeasured = [
            (
                Ok(PerArm::new([
                    Err(Unmeasured::NotYet),
                    Err(Unmeasured::NotYet),
                ])),
                "the robot has not measured every limb yet",
            ),
            (
                Ok(PerArm::new([
                    Ok(measured_grasp(LEFT, 12)),
                    Err(Unmeasured::Stale),
                ])),
                "right_arm stopped reporting its joints",
            ),
            (
                Err("the coordinator is not running".to_string()),
                "the coordinator is not running",
            ),
        ];
        for (answer, reason) in unmeasured {
            assert_eq!(measured_poses(answer.clone()), Err(reason.to_string()));
            assert_no_poses(arm_poses(answer, checked_at(), "move_to_ready"));
        }
    }

    /// A result with no pose names no arm, gives no grasp point, and its
    /// timestamp is the time of the check, [`checked_at`].
    fn assert_no_poses(poses: ArmPoses) {
        assert!(poses.arm_names.is_empty(), "{:?}", poses.arm_names);
        assert!(poses.grasp_points.is_empty(), "{:?}", poses.grasp_points);
        assert_eq!(poses.timestamp, checked_at());
    }
}
