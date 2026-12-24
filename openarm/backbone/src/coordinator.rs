//! The bimanual coordination loop, which steps every control period on the
//! instance's clock (simulated time in a simulation). Every tick, one step, it
//! advances both arms' planners
//! and both grippers to candidate setpoints, governs the whole step
//! against the self-collision model in one call (arms and grippers are one
//! governed configuration), and publishes the governed per-arm setpoints and
//! per-gripper gripper fractions. One loop owns the governor (the single collision
//! model), both planners, and the backbone-executed gripper moves, so everything is
//! always governed together against a consistent configuration, and the
//! governed result is fed back so the next tick chases from where each DOF was
//! actually allowed to go.
//!
//! A limb whose follower has stopped delivering state is frozen at its held
//! setpoint and its wire goes silent, and the first delivery after the gap
//! re-anchors that setpoint on the measured pose, so a follower that restarts
//! is never handed a target that drifted while nobody could see the limb.
//!
//! While robot_stop's fleet hold holds the robot ([`crate::fleet`]), the loop
//! takes no goal and follows no leader: at the start of the hold every
//! planned move in flight that the loop took before it ends, each arm a
//! leader streams holds where it stands, and every other limb keeps its
//! command; at its end the streamed commands are wiped, and the loop
//! follows its leaders and takes goals again at once.
//!
//! At the start of a tick, and between ticks as they come, the loop also
//! answers the requests of the actions and services
//! ([`CoordinatorRequest`]):
//! - a stop ends every move in flight on both arms;
//! - a plan check asks one arm's planner whether a Cartesian goal has a plan
//!   from where it stands;
//! - the path of an execute_joint_path goal starts on every arm it moves at
//!   once, or fails before any arm moves, and is judged beside the loop
//!   ([`crate::path_checks`]), its arms held until the judgment comes;
//! - a posture goal that completes or ends cancelled asks for the grasp pose
//!   of each arm.
//!
//! Between ticks it also ends each goal its caller cancels as the cancel
//! comes ([`end_cancelled_goals`]), so a cancel and a stop are answered while
//! a simulation stands still, and starts over as the clock goes back
//! ([`start_over`]).

use std::future::poll_fn;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::task::Poll;
use std::time::{Duration, Instant, SystemTime};

use peppygen::NodeRunner;
use peppygen::clock::PeppyClock;
use peppylib::runtime::CancellationToken;
use srs_model::JointVec;
use srs_model::nalgebra::Isometry3;
use tokio::sync::{mpsc, oneshot, watch};
use tracing::{error, info, warn};

use control_core::chase::rate_limited;
use control_core::filters::LowPassFilter;
use control_core::halt::HoldEdge;
use control_core::move_slot::MoveSlot;
use control_core::positive_finite::PositiveFinite;
use control_core::robot_tree::RobotTree;
use control_core::stop_reason::stop_reason;
use control_core::stream_window::StreamWindow;
use robot_description::{ArmId, PerArm};
use srs_model::ARM_DOF;

use crate::failure::{Failure, FailureKind, clock_went_back_failure, stale_failure};
use crate::fleet::{HoldChange, HoldReader, take_goal};
use crate::goal_queue::{Cancellable, Cancelled, GoalQueue};
use crate::governor::{GovState, Governor, Guard, GuardAt, PathArms};
use crate::gripper_move::{
    CommandedOpening, GripperGoal, GripperMove, GripperTerminal, MeasuredOpening, end_gripper_move,
    service_gripper_move,
};
use crate::liveness::{Admission, Liveness};
use crate::path_checks::PathChecks;
use crate::planner::{
    self, ArmMoveRequest, Goal, Measurement, Outcome, PathGoal, PathJudgment, PlanCheck, Planner,
    Unmeasured, chase_together, commit_both, start_path,
};
use crate::publish::{LimbStateSnapshot, Publishers};
use crate::robot::{ARMS, LIMBS};
use crate::streams::{ArmState, GovernorConfig, GripperCommand, GripperState, LeaderActivity};
use crate::transforms::JointTransforms;
use crate::upstream::{Upstream, UpstreamMode};

/// How long [`seed_all`] waits for an arm's first measured state before warning that
/// the backbone is still blocked, so a silent arm is visible in the log instead of an
/// indefinite quiet stall.
const SEED_WAIT_WARN_PERIOD: Duration = Duration::from_secs(2);

/// One arm's inbound channels into the coordinator: the leading node's arm
/// command stream, its gripper opening command stream, the measured arm state,
/// the measured gripper opening, the accepted-goal queues, the move slots
/// (one for arm moves, one for gripper moves), and the gate of robot_stop's
/// fleet hold.
///
/// The two command streams are held as their `watch::Sender`, not a receiver: the
/// coordinator both reads the latest (`borrow`) and clears it (`send_replace`)
/// while a move runs on that arm, so a setpoint still in flight when the move was
/// fired cannot re-target the arm (or snap the grippers) when the move ends. The
/// stream listener holds a clone of the same sender and fills it.
pub struct ArmChannels {
    pub command: watch::Sender<Option<Upstream>>,
    pub gripper_command: watch::Sender<Option<GripperCommand>>,
    /// When the arm's and the gripper's leaders last streamed a well-formed
    /// command. A command is followed only while its leader is streaming.
    pub leader: LeaderActivity,
    pub gripper_leader: LeaderActivity,
    pub measured: watch::Receiver<Option<ArmState>>,
    pub gripper: watch::Receiver<Option<GripperState>>,
    pub goals: GoalQueue<Goal>,
    pub move_slot: MoveSlot,
    pub gripper_goals: GoalQueue<GripperGoal>,
    pub gripper_move_slot: MoveSlot,
    /// Whether the arm's and the gripper's followers deliver fresh state,
    /// written every tick for the goal handlers, which refuse a goal on a
    /// limb whose follower is stale or has not reported yet.
    pub fresh: Arc<AtomicBool>,
    pub gripper_fresh: Arc<AtomicBool>,
    /// The fleet hold as the loop reads it, which every arm's channels share:
    /// while it holds the robot, the loop takes no goal of the arm or its
    /// gripper and follows neither's leader.
    pub fleet_hold: HoldReader,
}

/// The coordinator's run parameters. A *leading node* that stops streaming is
/// held off by the leader window ([`crate::streams::LEADER_STREAMING_WINDOW`]):
/// its last command is dropped and the limb holds its governed setpoint. A
/// *follower* that stops delivering has its own window, `follower_window` (see
/// [`crate::liveness`]).
pub struct RunConfig {
    pub cycle_period: Duration,
    /// The window a follower's newest delivery keeps its limb live within.
    pub follower_window: StreamWindow<Duration>,
    /// Cutoff (Hz) for the low-pass on each published desired velocity. `dq` is a
    /// per-tick position difference scaled by `1/dt`, so it amplifies any setpoint noise
    /// by the control rate; filtering it keeps the arm's Kd term from buzzing on a noisy
    /// stream without touching the desired position.
    pub velocity_filter_cutoff_hz: f64,
    /// Which upstream kind this instance follows. Joints mode has no pose_link
    /// peer, so the upstream relay skips the per-tick FK and pose publish.
    pub upstream_mode: UpstreamMode,
}

/// The grasp pose of one arm in the robot frame, from the joints it
/// measured, at the time its follower stamped them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeasuredGrasp {
    pub pose: Isometry3<f64>,
    pub timestamp: SystemTime,
}

/// The [`MeasuredGrasp`] of one arm, or why it has no fresh measurement of
/// its joints.
pub type GraspMeasurement = Result<MeasuredGrasp, Unmeasured>;

/// The time of a report that holds every arm: the newest of their
/// joint-state times, as MoveIt's CurrentStateMonitor stamps the robot state
/// with its latest joint update.
pub fn newest_of(times: PerArm<SystemTime, ARMS>) -> SystemTime {
    times
        .into_array()
        .into_iter()
        .max()
        .expect("the robot has arms")
}

/// What the limb_motion services, the posture moves and execute_joint_path
/// ask of the loop, answered on the reply channel each carries as the loop
/// takes it ([`serve_request`]). A reply that the asker no longer waits for is
/// dropped.
pub enum CoordinatorRequest {
    /// End every planned move in flight on both arms, answering the names of
    /// the limbs whose move was ended.
    Stop {
        reason: String,
        reply: oneshot::Sender<Vec<String>>,
    },
    /// Whether a `move_arm` goal with these fields has a plan from where the
    /// arm stands, or the refusal the goal would get.
    CheckArmMove {
        request: ArmMoveRequest,
        reply: oneshot::Sender<Result<PlanCheck, Failure>>,
    },
    /// The grasp pose of each arm, measured when the loop serves the
    /// request: what a posture result gives when its goal completes or ends
    /// cancelled.
    MeasureGrasps {
        reply: oneshot::Sender<PerArm<GraspMeasurement, ARMS>>,
    },
    /// The start of the path of an execute_joint_path goal.
    StartPath(PathStart),
}

/// Start the path of an execute_joint_path goal on every arm it moves at
/// once, answering that the loop took it, or the failure it ended with
/// before any arm moved. Its shares report how they end, the failure of the
/// path's judgment among them, and a stop that comes before the path starts
/// ends each of them.
pub struct PathStart {
    pub goal: PathGoal,
    pub started: oneshot::Sender<Result<(), Failure>>,
}

/// Run the coordination loop on the steps of `clock`, the instance's clock.
/// Holds the governor and both planners. Runs until
/// the node's cancellation token fires; returns `Err` if a publisher cannot be
/// declared at bringup. Any return takes the node down (the supervisor in `node.rs`
/// treats it as fatal).
#[expect(
    clippy::too_many_arguments,
    reason = "one input per producer the loop reads, wired once in node.rs"
)]
pub async fn run(
    runner: Arc<NodeRunner>,
    mut governor: Governor,
    mut planners: PerArm<Planner, ARMS>,
    channels: PerArm<ArmChannels, ARMS>,
    mut requests: mpsc::Receiver<CoordinatorRequest>,
    mut path_checks: PathChecks,
    governor_config: watch::Receiver<GovernorConfig>,
    joint_transforms: JointTransforms,
    tree: Arc<RobotTree>,
    mut hold_changes: mpsc::UnboundedReceiver<HoldChange>,
    config: RunConfig,
    clock: PeppyClock,
    token: CancellationToken,
) -> peppygen::Result<()> {
    let RunConfig {
        cycle_period,
        follower_window,
        velocity_filter_cutoff_hz,
        upstream_mode,
    } = config;
    let publishers = Publishers::declare(&runner, joint_transforms, tree).await?;
    let mut ticks = clock.clone();
    let mut steps_back = clock.steps_back();

    // Hold each arm where it measures: wait for the clock's first time and
    // the first measured state from both arms, and seed the held setpoints
    // there before publishing.
    let seeding = seed_all(channels, &mut planners, &mut requests, || clock.started()).await;
    let Ok(mut channels) = seeding else {
        return Ok(());
    };
    info!("bimanual backbone: both arms reporting; governed streaming begins");
    // The loop reads the gate of the fleet hold from its first tick on, and
    // acts on the changes of the hold made from then: a change made before
    // it finds no move in flight and each arm held at its seed, and the
    // command a leader streams then is the one to follow.
    while hold_changes.try_recv().is_ok() {}

    // A gripper's latest measured gripper fraction. `seed_all` gated on each
    // arm's first reading and the watch never reverts to `None`, so the read
    // is infallible from here on.
    let gripper_fraction = |gripper: &watch::Receiver<Option<GripperState>>| {
        gripper
            .borrow()
            .map(|g| g.fraction)
            .expect("seed gated on the first gripper opening")
    };
    // Track the opening the governor published last per gripper, and whether
    // it changed the chase's step: the governed configuration's `prev`, and
    // what a gripper move reads its commanded travel from. Anchored on the
    // measured grippers (here and whenever a gripper idles) so governing always
    // ramps from where the fingers really are; the opening rate is read from
    // the governor, its single owner.
    let mut commanded_grippers =
        PerArm::from_fn(|arm| CommandedOpening::idle(gripper_fraction(&channels[arm].gripper)));
    // In-flight backbone-executed gripper moves, at most one per arm.
    let mut gripper_moves: PerArm<Option<GripperMove>, ARMS> = PerArm::from_fn(|_| None);
    // The effort cap of the last setpoint each gripper got, `None` for no
    // preference and before the first setpoint: what a move that keeps the
    // effort of its gripper relays.
    let mut sent_efforts: PerArm<Option<PositiveFinite>, ARMS> = PerArm::from_fn(|_| None);

    let dt = cycle_period.as_secs_f64();
    // One low-pass per joint per arm, smoothing the published desired velocity. `node`
    // validates `0 < cutoff < Nyquist` at bringup, a strict superset of what `from_cutoff`
    // rejects, so construction cannot fail: build one filter and copy it per joint.
    let filter = LowPassFilter::from_cutoff(velocity_filter_cutoff_hz, dt)
        .expect("velocity_filter_cutoff_hz is bringup-validated in (0, Nyquist)");
    let mut dq_filters: PerArm<_, ARMS> = PerArm::from_fn(|_| [filter; ARM_DOF]);
    // The proximity readout is for human eyes, so publish it at ~20 Hz rather than
    // the control rate: one extra distance query every `readout_every` ticks.
    let readout_every = (0.05 / dt).round().max(1.0) as u64;
    let mut tick: u64 = 0;
    let mut steps = clock.steps(cycle_period)?;
    // Both arms are seeded from their newest measurement above, which is the
    // anchor a recovery would re-establish, so they start live.
    let mut arm_liveness = PerArm::from_fn(|arm| {
        let measured = channels[arm].measured.borrow();
        let seeded = measured.expect("seed gated on the first state");
        Liveness::seeded(follower_window, seeded.received)
    });
    let mut gripper_liveness = PerArm::from_fn(|arm| {
        let measured = channels[arm].gripper.borrow();
        let seeded = measured.expect("seed gated on the first gripper opening");
        Liveness::seeded(follower_window, seeded.received)
    });
    // What a request and a cancel between steps are served on: the arms'
    // admissions of the last step, at its time.
    let seeded = clock.monotonic();
    let mut last_step = (
        PerArm::from_fn(|arm| arm_liveness[arm].admit(None, seeded)),
        seeded,
    );
    // The grippers chase their target at the gripper rate exactly as the planner
    // velocity-limits the arm candidates; an idle arm chases nowhere.
    // The chase lands on the target exactly, so a gripper move sees its
    // commanded travel end by equality.
    let chase_gripper = |prev_frac: f64, target: Option<GripperTarget>, rate: f64| -> f64 {
        let target_frac = target.map_or(prev_frac, |t| t.frac);
        if (target_frac - prev_frac).abs() <= rate * dt {
            return target_frac;
        }
        rate_limited(prev_frac, target_frac, rate, dt)
    };
    loop {
        let now = tokio::select! {
            biased;
            () = token.cancelled() => return Ok(()),
            () = clock_went_back(&mut ticks, &mut steps_back) => {
                let ended = start_over(
                    &mut channels,
                    &mut planners,
                    &mut gripper_moves,
                    &gripper_fraction,
                    &mut arm_liveness,
                    &mut gripper_liveness,
                )
                .await;
                warn!("the clock went back; the moves of {ended:?} end, and each limb holds until its follower reports");
                dq_filters = PerArm::from_fn(|_| [filter; ARM_DOF]);
                sent_efforts = PerArm::from_fn(|_| None);
                last_step = (PerArm::from_fn(|_| Admission::Stale), clock.monotonic());
                continue;
            }
            step = steps.next_step() => step.at,
            () = goal_cancelled(&mut channels, &planners, &gripper_moves) => {
                let (arm_admission, _) = last_step;
                end_cancelled_goals(
                    &mut channels,
                    &mut planners,
                    arm_admission,
                    &mut gripper_moves,
                    &gripper_fraction,
                )
                .await;
                continue;
            }
            Some(request) = requests.recv() => {
                let (arm_admission, at) = last_step;
                let judgment = serve_request(
                    request,
                    &mut channels,
                    &mut planners,
                    arm_admission,
                    &mut gripper_moves,
                    &gripper_fraction,
                    at,
                )
                .await;
                if let Some(judgment) = judgment {
                    let held = last_governed(&planners, &commanded_grippers);
                    path_checks.judge(judgment, governor.guard_at(held), at);
                }
                continue;
            }
        };
        wipe_streams(&channels, MoveSlot::is_claimed);
        apply_controls(&mut governor, &mut planners, *governor_config.borrow());
        // Re-read every tick: the operator retunes this live, and the chase and
        // the governor's own clamp agree on it within the tick.
        let gripper_rate = governor.max_gripper_rate_frac_s();

        let gripper_delivered =
            PerArm::from_fn(|arm| take_delivery(&mut channels[arm].gripper, |g| g.received));
        let gripper_admission = admit_grippers(
            &mut gripper_liveness,
            gripper_delivered,
            |arm| gripper_fraction(&channels[arm].gripper),
            &mut commanded_grippers,
            now,
        );
        let tick_state = TickState {
            arm_liveness: &mut arm_liveness,
            channels: &mut channels,
            planners: &mut planners,
            commanded_grippers: &commanded_grippers,
            hold_changes: &mut hold_changes,
            requests: &mut requests,
            gripper_moves: &mut gripper_moves,
            path_checks: &mut path_checks,
        };
        let arm_admission = admit_and_serve(
            tick_state,
            &gripper_fraction,
            |held| governor.guard_at(held),
            now,
        )
        .await;
        for arm in PerArm::<(), ARMS>::ids() {
            let channel = &channels[arm];
            let fresh = |admission: Admission| admission != Admission::Stale;
            channel
                .fresh
                .store(fresh(arm_admission[arm]), Ordering::Release);
            channel
                .gripper_fresh
                .store(fresh(gripper_admission[arm]), Ordering::Release);
        }
        let arm_ticks = advance_arms(&mut channels, &mut planners, arm_admission, now).await;
        let paths = paths_of(PerArm::from_fn(|arm| arm_ticks[arm].on_path));
        let holding: PerArm<_, ARMS> = PerArm::from_fn(|arm| arm_ticks[arm].holds);
        let (arm_candidate, hands) = arm_ticks
            .map(|_, tick| (tick.candidate, tick.streamed_hand))
            .unzip();
        let arm_candidate = chase_together(&planners, arm_candidate);
        let measured_grippers = PerArm::from_fn(|arm| gripper_fraction(&channels[arm].gripper));
        service_gripper_moves(
            &mut gripper_moves,
            &mut channels,
            commanded_grippers,
            PerArm::from_fn(|arm| MeasuredOpening {
                frac: measured_grippers[arm],
                fresh: gripper_delivered[arm].is_some(),
            }),
            gripper_admission,
            now,
        )
        .await;

        // Resolve each gripper's target for this tick: an in-flight move owns the
        // opening; otherwise the latest leader command drives it, while the
        // fleet hold lets it; otherwise the gripper idles (never commanded,
        // unpaired, stale, or under the fleet hold), silent on the wire with
        // the governed opening re-anchored on the measured grippers.
        let targets: PerArm<_, ARMS> = PerArm::from_fn(|arm| {
            gripper_target(
                &gripper_moves[arm],
                &channels[arm],
                gripper_admission[arm],
                sent_efforts[arm],
                now,
            )
        });
        for arm in PerArm::<(), ARMS>::ids() {
            if targets[arm].is_none() {
                commanded_grippers[arm] = CommandedOpening::idle(measured_grippers[arm]);
            }
        }

        // One governed configuration: the last published setpoints and grippers
        // as `prev`, the rate-limited chases as the candidate. The governor
        // throttles, holds, scans and monitors everything through one barrier.
        let prev = last_governed(&planners, &commanded_grippers);
        let cand = GovState::new(
            arm_candidate,
            PerArm::from_fn(|arm| chase_gripper(prev.grippers[arm], targets[arm], gripper_rate)),
        );
        let measured = measured_config(&channels, &prev, measured_grippers);
        let governed = governor.govern_along(&prev, &cand, &measured, &hands, &paths, dt);
        // Everything this step sends carries one send time. A step worked out
        // as the clock went back is of the old run: it sends nothing, and the
        // loop starts over.
        let sent_at = clock.now()?;
        if clock.steps_back() != steps_back {
            continue;
        }
        commanded_grippers = PerArm::from_fn(|arm| {
            CommandedOpening::published(
                governed.grippers[arm],
                prev.grippers[arm],
                cand.grippers[arm],
            )
        });

        // Every arm commits (identity for a stale one, whose candidate was
        // the frozen setpoint), and a stale arm stays silent, so its
        // follower holds its own last setpoint.
        commit_both(&mut planners, &governed.arms);
        // Publish one governed setpoint per arm on its pairing slot; the slot
        // scopes the stream to its paired arm, so the message names no arm.
        for arm in PerArm::<(), ARMS>::ids() {
            let governed_q = governed.arms[arm];
            // Desired velocity is the per-tick position delta; low-pass it per joint so a
            // noisy stream does not drive the arm's Kd term into buzz. The published
            // position (`governed_q`) is untouched, so tracking is unaffected.
            let dq = published_velocity(
                &mut dq_filters[arm],
                &governed_q,
                &prev.arms[arm],
                holding[arm],
                dt,
            );
            if arm_admission[arm] == Admission::Stale {
                continue;
            }
            // The contact check takes this arm's own send time: the send to
            // the arm before may have taken a while.
            let sending_at = clock.now()?;
            let published = publishers.arm_setpoints[arm]
                .send(sent_at, &governed_q, &dq)
                .await;
            if published {
                planners[arm].note_sent(sending_at);
            }
        }

        // Publish each active arm's governed opening fraction on its pairing
        // slot (the slot scopes the stream to its paired gripper, so the message
        // names no arm); an idle arm stays silent and its gripper holds its
        // opening.
        for arm in PerArm::<(), ARMS>::ids() {
            if let Some(target) = targets[arm] {
                publishers.gripper_setpoints[arm]
                    .send(sent_at, commanded_grippers[arm].frac, target.max_effort)
                    .await;
                sent_efforts[arm] = target.max_effort;
            }
        }

        relay_upstream(
            &publishers,
            &channels,
            &mut planners,
            arm_admission,
            gripper_admission,
            upstream_mode,
        )
        .await;

        // Operator readouts (rate-limited), sharing one cadence: the proximity
        // feed and the whole-robot state snapshot.
        if tick.is_multiple_of(readout_every) {
            // The nearest checked pair's signed distance and link names, live
            // regardless of the governor state, plus the governor's current
            // disposition of the commanded motion. Silent from a step back of
            // the clock until each arm's follower has delivered: until then
            // the setpoints are those of the old run.
            if arm_liveness.iter().all(Liveness::has_delivered)
                && let Some(p) = governor.proximity(&prev)
            {
                let guard = governor.guard();
                publishers
                    .send_status(
                        sent_at,
                        p.distance,
                        p.link_a,
                        p.link_b,
                        guard == Guard::Throttling,
                        guard == Guard::Stopped,
                    )
                    .await;
            }
            // Published only while every limb has a live measurement, so a
            // reader never sees a snapshot the backbone has stopped vouching
            // for; a silent stretch reads as staleness on the consumer's side.
            if let Some(snapshot) =
                limb_state_snapshot(&channels, &mut planners, arm_admission, gripper_admission)
            {
                publishers.send_limb_states(&snapshot).await;
            }
        }
        tick += 1;
        last_step = (arm_admission, now);
    }
}

/// The loop's state that the first half of a tick reads and writes
/// ([`admit_and_serve`]), borrowed for that half: each arm follower's
/// delivery watchdog, both arms' channels and planners, the
/// openings the last tick commanded, the changes of the fleet hold, the
/// requests queued for the loop, the gripper moves in flight, and the
/// judgments of joint paths.
struct TickState<'a> {
    arm_liveness: &'a mut PerArm<Liveness, ARMS>,
    channels: &'a mut PerArm<ArmChannels, ARMS>,
    planners: &'a mut PerArm<Planner, ARMS>,
    commanded_grippers: &'a PerArm<CommandedOpening, ARMS>,
    hold_changes: &'a mut mpsc::UnboundedReceiver<HoldChange>,
    requests: &'a mut mpsc::Receiver<CoordinatorRequest>,
    gripper_moves: &'a mut PerArm<Option<GripperMove>, ARMS>,
    path_checks: &'a mut PathChecks,
}

/// The first half of a tick at `now`, in its order, ahead of the arms'
/// advance, on the loop's `state`:
/// - admit each arm's follower against its window, which re-anchors an
///   arm whose follower recovered on its measured pose ([`admit_arms`]);
/// - act on each change of the fleet hold ([`follow_the_hold`]) ahead of the
///   advance, as on a stop;
/// - answer the queued requests ([`serve_queued`]), ahead of the advance, so a
///   stop ends every move before the planners step it once more, and a plan
///   check or a path that starts plans from where a recovered arm stands, as
///   a move_arm goal its planner takes this tick does;
/// - judge each path that starts against the guard `guard_at` gives for the
///   limbs where the last tick governed them, a recovered arm re-anchored
///   ([`PathChecks::judge`]);
/// - resume the shares of each path whose judgment came, a path judged again
///   from where its arms stand against the guard `guard_at` gives for the
///   limbs where the last tick governed them ([`PathChecks::resume_judged`]).
///
/// The arms' admissions this tick.
async fn admit_and_serve(
    state: TickState<'_>,
    gripper_fraction: &impl Fn(&watch::Receiver<Option<GripperState>>) -> f64,
    guard_at: impl Fn(GovState) -> GuardAt,
    now: Instant,
) -> PerArm<Admission, ARMS> {
    let TickState {
        arm_liveness,
        channels,
        planners,
        commanded_grippers,
        hold_changes,
        requests,
        gripper_moves,
        path_checks,
    } = state;
    let arm_admission = admit_arms(arm_liveness, channels, planners, now);
    let held = last_governed(planners, commanded_grippers);
    follow_the_hold(
        hold_changes,
        channels,
        planners,
        arm_admission,
        gripper_moves,
        gripper_fraction,
        now,
    )
    .await;
    let judgments = serve_queued(
        requests,
        channels,
        planners,
        arm_admission,
        gripper_moves,
        gripper_fraction,
        now,
    )
    .await;
    for judgment in judgments {
        path_checks.judge(judgment, guard_at(held), now);
    }
    let measured = PerArm::from_fn(|arm| seeded_measurement(&channels[arm], arm_admission[arm]));
    path_checks.resume_judged(planners, &measured, guard_at(held), now);
    arm_admission
}

/// Serve every request queued on `requests` in turn ([`serve_request`]),
/// giving the judgments of the paths that start and still wait for them, for
/// the loop to judge: a stop ends the paths started before it among these
/// requests before they are judged.
async fn serve_queued(
    requests: &mut mpsc::Receiver<CoordinatorRequest>,
    channels: &mut PerArm<ArmChannels, ARMS>,
    planners: &mut PerArm<Planner, ARMS>,
    arm_admission: PerArm<Admission, ARMS>,
    gripper_moves: &mut PerArm<Option<GripperMove>, ARMS>,
    gripper_fraction: &impl Fn(&watch::Receiver<Option<GripperState>>) -> f64,
    now: Instant,
) -> Vec<PathJudgment> {
    let mut judgments = Vec::new();
    while let Ok(request) = requests.try_recv() {
        let judgment = serve_request(
            request,
            channels,
            planners,
            arm_admission,
            gripper_moves,
            gripper_fraction,
            now,
        )
        .await;
        judgments.extend(judgment);
    }
    judgments.retain(|judgment| judgment.is_awaited(planners));
    judgments
}

/// Serve one request, at a step or between steps, on the loop's state as the
/// last admission of its arms, `arm_admission` at `now`, left it:
/// - A stop ends every move ([`stop_every_move`]) for a reason that names
///   the stop, and its answer names each limb whose move or goal it ended.
/// - A check asks the named arm's planner and moves nothing.
/// - A grasp request answers the grasp pose of each arm.
/// - A path starts ([`start_requested_path`]), and its judgment is what this
///   gives, for the loop to judge.
///
/// The results and the grasp poses come from each arm's
/// [`seeded_measurement`] under `arm_admission`.
async fn serve_request(
    request: CoordinatorRequest,
    channels: &mut PerArm<ArmChannels, ARMS>,
    planners: &mut PerArm<Planner, ARMS>,
    arm_admission: PerArm<Admission, ARMS>,
    gripper_moves: &mut PerArm<Option<GripperMove>, ARMS>,
    gripper_fraction: &impl Fn(&watch::Receiver<Option<GripperState>>) -> f64,
    now: Instant,
) -> Option<PathJudgment> {
    match request {
        CoordinatorRequest::Stop { reason, reply } => {
            let reason = stop_reason(&reason);
            info!("stop requested: {reason}");
            let stopped = stop_every_move(
                &reason,
                channels,
                planners,
                arm_admission,
                gripper_moves,
                gripper_fraction,
            )
            .await;
            let _ = reply.send(stopped);
            None
        }
        CoordinatorRequest::CheckArmMove { request, reply } => {
            let _ = reply.send(planners[request.arm].check_cartesian(&request, now));
            None
        }
        CoordinatorRequest::MeasureGrasps { reply } => {
            let _ = reply.send(measured_grasps(channels, planners, arm_admission));
            None
        }
        CoordinatorRequest::StartPath(path) => {
            start_requested_path(path, channels, planners, arm_admission)
        }
    }
}

/// Start the path of an execute_joint_path goal on every arm it moves, or
/// fail it before any arm moves ([`start_path`]): the path's judgment is what
/// this gives, for the loop to judge, and each of its arms keeps the count of
/// the fleet hold's changes made before the take ([`take_path`]). A path that
/// a stop came before, or that the loop takes while the fleet hold holds the
/// robot, ends before it starts ([`stop_unstarted_path`]), as the goals
/// admitted for a limb end. A path whose action no longer waits for it starts
/// nowhere, and its arms are freed. The measurement a path starts from is
/// each arm's [`seeded_measurement`] under `arm_admission`.
fn start_requested_path(
    path: PathStart,
    channels: &PerArm<ArmChannels, ARMS>,
    planners: &mut PerArm<Planner, ARMS>,
    arm_admission: PerArm<Admission, ARMS>,
) -> Option<PathJudgment> {
    let made = match take_path(&path.goal, channels) {
        Ok(made) => made,
        Err(reason) => {
            stop_unstarted_path(path, &reason, channels, planners, arm_admission);
            return None;
        }
    };
    let PathStart { goal, started } = path;
    if started.is_closed() {
        return None;
    }
    let path_arms = goal.path.arms.ids().to_vec();
    let measured = PerArm::from_fn(|arm| seeded_measurement(&channels[arm], arm_admission[arm]));
    match start_path(planners, goal, &measured) {
        Ok(judgment) => {
            if started.send(Ok(())).is_ok() {
                for &arm in &path_arms {
                    planners[arm].mark_taken(made);
                }
                return Some(judgment);
            }
            for arm in path_arms {
                planners[arm].drop_share();
            }
            None
        }
        Err(failure) => {
            let _ = started.send(Err(failure));
            None
        }
    }
}

/// Resolves once `clock` went back since `seen` counted its steps back, which
/// then counts them.
async fn clock_went_back(clock: &mut PeppyClock, seen: &mut u64) {
    while clock.steps_back() == *seen {
        clock.next_tick().await;
    }
    *seen = clock.steps_back();
}

/// Start over as the clock goes back, which a simulator that starts over
/// makes it do, its arms moved to where it starts them:
/// - every leader's arrival is forgotten and its command wiped
///   ([`wipe_streams`]), so a limb is free until a leader streams it again;
/// - every follower's state is forgotten ([`Liveness::forget`]): until a limb's
///   follower delivers another, the limb is stale, and the first one
///   re-anchors it;
/// - then every move in flight ([`end_moves_in_flight`]), and every goal that
///   waits for a step, fails with `resource_unavailable`. A command or a state
///   that comes while their callers get the failures counts.
///
/// The names of the limbs whose move in flight it ended.
async fn start_over(
    channels: &mut PerArm<ArmChannels, ARMS>,
    planners: &mut PerArm<Planner, ARMS>,
    gripper_moves: &mut PerArm<Option<GripperMove>, ARMS>,
    gripper_fraction: &impl Fn(&watch::Receiver<Option<GripperState>>) -> f64,
    arm_liveness: &mut PerArm<Liveness, ARMS>,
    gripper_liveness: &mut PerArm<Liveness, ARMS>,
) -> Vec<String> {
    for arm in PerArm::<(), ARMS>::ids() {
        let channel = &mut channels[arm];
        channel.leader.forget();
        channel.gripper_leader.forget();
        channel.measured.mark_unchanged();
        channel.gripper.mark_unchanged();
        channel.fresh.store(false, Ordering::Release);
        channel.gripper_fresh.store(false, Ordering::Release);
        arm_liveness[arm].forget();
        gripper_liveness[arm].forget();
    }
    wipe_streams(channels, |_| true);
    let ended = end_moves_in_flight(
        Ending::ClockWentBack,
        channels,
        planners,
        PerArm::from_fn(|_| Admission::Stale),
        gripper_moves,
        gripper_fraction,
    )
    .await;
    for arm in PerArm::<(), ARMS>::ids() {
        let channel = &mut channels[arm];
        while let Some(goal) = channel.goals.take() {
            goal.fail(clock_went_back_failure(), &planners[arm]).await;
        }
        while let Some(goal) = channel.gripper_goals.take() {
            goal.fail(clock_went_back_failure()).await;
        }
    }
    ended
}

/// Resolves once the caller of a goal the loop holds cancels it: of a move in
/// flight, or of a goal a limb's queue holds.
async fn goal_cancelled(
    channels: &mut PerArm<ArmChannels, ARMS>,
    planners: &PerArm<Planner, ARMS>,
    gripper_moves: &PerArm<Option<GripperMove>, ARMS>,
) {
    let arm_moves = planners.iter().filter_map(Planner::goal);
    let gripper_moves = gripper_moves.iter().flatten().map(GripperMove::goal);
    let mut taken: Vec<Cancelled> = arm_moves
        .chain(gripper_moves)
        .map(Cancellable::cancelled)
        .collect();
    poll_fn(|cx| {
        let of_taken = taken
            .iter_mut()
            .any(|goal| goal.as_mut().poll(cx).is_ready());
        let of_queued = PerArm::<(), ARMS>::ids().any(|arm| {
            let channel = &mut channels[arm];
            channel.goals.poll_cancelled(cx).is_ready()
                || channel.gripper_goals.poll_cancelled(cx).is_ready()
        });
        if of_taken || of_queued {
            return Poll::Ready(());
        }
        Poll::Pending
    })
    .await;
}

/// End each goal the loop holds that its caller cancelled ([`goal_cancelled`]),
/// for the reason of its cancel: each move in flight
/// ([`end_moves_in_flight`]), and each goal that waits for a step, unstarted.
async fn end_cancelled_goals(
    channels: &mut PerArm<ArmChannels, ARMS>,
    planners: &mut PerArm<Planner, ARMS>,
    arm_admission: PerArm<Admission, ARMS>,
    gripper_moves: &mut PerArm<Option<GripperMove>, ARMS>,
    gripper_fraction: &impl Fn(&watch::Receiver<Option<GripperState>>) -> f64,
) {
    end_moves_in_flight(
        Ending::OwnCancel,
        channels,
        planners,
        arm_admission,
        gripper_moves,
        gripper_fraction,
    )
    .await;
    for arm in PerArm::<(), ARMS>::ids() {
        let channel = &mut channels[arm];
        let measured = seeded_measurement(channel, arm_admission[arm]);
        if let Some((goal, reason)) = channel.goals.take_cancelled() {
            goal.stop(&reason, measured, &planners[arm]).await;
        }
        let measured_frac = gripper_fraction(&channel.gripper);
        if let Some((goal, reason)) = channel.gripper_goals.take_cancelled() {
            goal.stop(&reason, measured_frac).await;
        }
    }
}

/// End every planned move for `reason`, which names robot_stop's stop:
/// each move in flight ([`end_moves_in_flight`]), then each goal admitted and
/// not started, cancelled for `reason`. A goal queued for the loop ends now; a
/// goal that holds a limb and that the loop has not taken yet is marked on its
/// move slot
/// ([`MoveSlot::stop_unstarted`](control_core::move_slot::MoveSlot::stop_unstarted)),
/// and ends when the loop takes it.
///
/// The names of the limbs whose move in flight, queued goal or admitted goal
/// the loop has not taken it ended, once each, in ascending byte order.
async fn stop_every_move(
    reason: &str,
    channels: &mut PerArm<ArmChannels, ARMS>,
    planners: &mut PerArm<Planner, ARMS>,
    arm_admission: PerArm<Admission, ARMS>,
    gripper_moves: &mut PerArm<Option<GripperMove>, ARMS>,
    gripper_fraction: &impl Fn(&watch::Receiver<Option<GripperState>>) -> f64,
) -> Vec<String> {
    let mut stopped = end_moves_in_flight(
        Ending::Stop(reason),
        channels,
        planners,
        arm_admission,
        gripper_moves,
        gripper_fraction,
    )
    .await;
    for arm in PerArm::<(), ARMS>::ids() {
        let channel = &mut channels[arm];
        let measured = seeded_measurement(channel, arm_admission[arm]);
        while let Some(goal) = channel.goals.take() {
            goal.stop(reason, measured, &planners[arm]).await;
            stopped.push(LIMBS.arm_name(arm).to_string());
        }
        let measured_frac = gripper_fraction(&channel.gripper);
        while let Some(goal) = channel.gripper_goals.take() {
            goal.stop(reason, measured_frac).await;
            stopped.push(LIMBS.gripper_name(arm).to_string());
        }
        // Every goal the loop held is ended and its slot freed, so a
        // slot still claimed holds a goal the loop has not taken.
        if channel.move_slot.stop_unstarted(reason) {
            stopped.push(LIMBS.arm_name(arm).to_string());
        }
        if channel.gripper_move_slot.stop_unstarted(reason) {
            stopped.push(LIMBS.gripper_name(arm).to_string());
        }
    }
    stopped.sort_unstable();
    stopped.dedup();
    stopped
}

/// An end of the planned moves in flight, for its reason: the cancels of
/// their goals, which end each whose goal was cancelled; robot_stop's
/// stop, which cancels each; the start of its fleet hold, which cancels each
/// that the loop took before the hold's change of the count `made`; or the
/// clock going back, which fails each.
#[derive(Clone, Copy)]
enum Ending<'a> {
    OwnCancel,
    Stop(&'a str),
    Hold { reason: &'a str, made: u64 },
    ClockWentBack,
}

impl Ending<'_> {
    /// How the move in flight that `planner` runs ends, or `None` for one it
    /// leaves in flight.
    fn of_arm(&self, planner: &Planner) -> Option<Outcome> {
        match self {
            Self::OwnCancel => planner.goal()?.cancel_reason().map(Outcome::Cancelled),
            Self::Stop(reason) => Some(Outcome::Cancelled(reason.to_string())),
            Self::Hold { reason, made } => planner
                .runs_a_move_taken_before(*made)
                .then(|| Outcome::Cancelled(reason.to_string())),
            Self::ClockWentBack => Some(Outcome::Failed(clock_went_back_failure())),
        }
    }

    /// How the gripper move `m` ends, or `None` for one it leaves in flight.
    fn of_gripper(&self, m: &GripperMove) -> Option<GripperTerminal> {
        match self {
            Self::OwnCancel => m.goal().cancel_reason().map(GripperTerminal::Cancelled),
            Self::Stop(reason) => Some(GripperTerminal::Cancelled(reason.to_string())),
            Self::Hold { reason, made } => m
                .taken_before(*made)
                .then(|| GripperTerminal::Cancelled(reason.to_string())),
            Self::ClockWentBack => Some(GripperTerminal::ClockWentBack),
        }
    }
}

/// End the planned moves in flight on both arms and both grippers that
/// `ending` ends, each as it says. The planner ends an arm's
/// move; the gripper's terminal ends a gripper's move. Each arm whose move
/// had played holds where it stands: its command moves to the joints it
/// measures, its [`seeded_measurement`] under `arm_admission`. Every other
/// setpoint holds where it was last governed. The names of the limbs whose
/// move it ended, in the order of the arms.
async fn end_moves_in_flight(
    ending: Ending<'_>,
    channels: &PerArm<ArmChannels, ARMS>,
    planners: &mut PerArm<Planner, ARMS>,
    arm_admission: PerArm<Admission, ARMS>,
    gripper_moves: &mut PerArm<Option<GripperMove>, ARMS>,
    gripper_fraction: &impl Fn(&watch::Receiver<Option<GripperState>>) -> f64,
) -> Vec<String> {
    let mut ended = Vec::new();
    for arm in PerArm::<(), ARMS>::ids() {
        let measured = seeded_measurement(&channels[arm], arm_admission[arm]);
        if let Some(outcome) = ending.of_arm(&planners[arm])
            && planners[arm].end_active(outcome, measured).await
        {
            ended.push(LIMBS.arm_name(arm).to_string());
        }
        let terminal = gripper_moves[arm]
            .as_ref()
            .and_then(|m| ending.of_gripper(m));
        if let Some(terminal) = terminal
            && let Some(m) = gripper_moves[arm].take()
        {
            let measured_frac = gripper_fraction(&channels[arm].gripper);
            end_gripper_move(m, terminal, measured_frac).await;
            ended.push(LIMBS.gripper_name(arm).to_string());
        }
    }
    ended
}

/// Act on each change of robot_stop's fleet hold on `changes`, in order:
/// - At its start, each arm that a leader streams holds where it stands
///   ([`Planner::hold_streamed`]); every other arm keeps its command, as the
///   end of its last move left it. Every planned move in flight that the
///   loop took before the start ends for the hold's reason
///   ([`end_moves_in_flight`]). Each gripper stays where it is commanded:
///   the loop follows no leader while the hold lasts, so an idle gripper's
///   wire stays silent. A goal that the loop has not taken is judged as the
///   loop takes it ([`take_goal`]): it ends while the hold holds the robot,
///   and starts once the stack reads clear, as a goal does that its
///   admission let through after a clear later than this start; the start
///   ends no move taken after it.
/// - At its end, the streamed command of every arm and gripper is wiped
///   ([`wipe_streams`]), so the loop follows what each leader streams from
///   then on.
async fn follow_the_hold(
    changes: &mut mpsc::UnboundedReceiver<HoldChange>,
    channels: &PerArm<ArmChannels, ARMS>,
    planners: &mut PerArm<Planner, ARMS>,
    arm_admission: PerArm<Admission, ARMS>,
    gripper_moves: &mut PerArm<Option<GripperMove>, ARMS>,
    gripper_fraction: &impl Fn(&watch::Receiver<Option<GripperState>>) -> f64,
    now: Instant,
) {
    while let Ok(HoldChange { edge, made }) = changes.try_recv() {
        match edge {
            HoldEdge::Entered(state) => {
                let reason = state.hold_reason().expect("a hold that starts holds");
                for arm in PerArm::<(), ARMS>::ids() {
                    if channels[arm].leader.streaming(now) {
                        let measured = seeded_measurement(&channels[arm], arm_admission[arm]);
                        planners[arm].hold_streamed(&measured);
                    }
                }
                let ended = end_moves_in_flight(
                    Ending::Hold {
                        reason: &reason,
                        made,
                    },
                    channels,
                    planners,
                    arm_admission,
                    gripper_moves,
                    gripper_fraction,
                )
                .await;
                warn!("fleet hold: {reason}; the moves of {ended:?} end");
            }
            HoldEdge::Cleared => {
                info!("fleet hold ended: following the leaders and taking goals again");
                wipe_streams(channels, |_| true);
            }
        }
    }
}

/// The take of the path of an execute_joint_path goal by the loop, its
/// arms in order ([`take_goal`]): the count of the fleet hold's changes made
/// before it, or the reason that ends the path before it starts: the mark
/// that a stop after the goal's admission left on the move slot of an arm
/// of the path, or the fleet hold's, while it holds the robot.
fn take_path(goal: &PathGoal, channels: &PerArm<ArmChannels, ARMS>) -> Result<u64, String> {
    let takes = goal.path.arms.ids().iter().map(|&arm| {
        let channel = &channels[arm];
        take_goal(&channel.move_slot, &channel.fleet_hold)
    });
    let made = takes.collect::<Result<Vec<u64>, String>>()?;
    Ok(made.into_iter().min().expect("a path moves an arm"))
}

/// End the path of an execute_joint_path goal that a stop came before, for
/// `reason`: each of its arms reports the joints it measures, its
/// arms are freed, and its action learns that the loop took it. A goal whose
/// action no longer waits is dropped.
fn stop_unstarted_path(
    path: PathStart,
    reason: &str,
    channels: &PerArm<ArmChannels, ARMS>,
    planners: &PerArm<Planner, ARMS>,
    arm_admission: PerArm<Admission, ARMS>,
) {
    let PathStart { goal, started } = path;
    if started.is_closed() {
        return;
    }
    let measured = PerArm::from_fn(|arm| seeded_measurement(&channels[arm], arm_admission[arm]));
    goal.stop(reason, &measured, planners);
    let _ = started.send(Ok(()));
}

/// Wipe the streamed command of each arm and gripper whose move slot
/// `wiped` picks: every tick, of each limb running a discrete move
/// ([`MoveSlot::is_claimed`]), and at the end of robot_stop's fleet hold, of
/// every limb.
///
/// A setpoint still in flight when the move was fired (the leading node streams
/// at the control rate, so one is almost always queued) would otherwise survive in
/// the watch and re-target the arm, or snap the grippers, the moment the move ends
/// and Follow resumes. Streaming and discrete moves are mutually exclusive per
/// limb, so this never drops a command the operator still wants. A command
/// kept from before the end of the fleet hold leaves the watch the same way,
/// and the loop follows the leader's next one.
fn wipe_streams(channels: &PerArm<ArmChannels, ARMS>, wiped: impl Fn(&MoveSlot) -> bool) {
    for arm in PerArm::<(), ARMS>::ids() {
        let ch = &channels[arm];
        if wiped(&ch.move_slot) {
            ch.command.send_replace(None);
        }
        if wiped(&ch.gripper_move_slot) {
            ch.gripper_command.send_replace(None);
        }
    }
}

/// Apply the commander's latest runtime controls. Cheap no-ops when unchanged;
/// an invalid band or speed is rejected by the setter, keeping the last good
/// value, so a malformed control message cannot disarm the governor.
fn apply_controls(
    governor: &mut Governor,
    planners: &mut PerArm<Planner, ARMS>,
    cfg: GovernorConfig,
) {
    governor.set_enabled(cfg.enabled);
    governor.set_band(cfg.d_stop, cfg.d_safe);
    // The cap lives twice by design: the governor limits streamed hands with
    // it, and the planners step streamed poses with it.
    governor.set_stream_ee_cap(cfg.max_stream_ee_velocity_m_s);
    governor.set_gripper_rate(cfg.max_gripper_rate_frac_s);
    for arm in PerArm::<(), ARMS>::ids() {
        planners[arm].set_max_stream_ee_velocity(cfg.max_stream_ee_velocity_m_s);
    }
}

/// Judge each arm's follower before commanding it.
///
/// A follower that has stopped delivering cannot be vouched for: its limb
/// freezes at the held setpoint and its wire goes silent, so the follower holds
/// its own last setpoint instead of tracking one that keeps advancing on the
/// operator's stream while the real arm drifts. The first delivery back
/// re-anchors the held setpoint on the measured pose here, as the tick
/// admits the follower and before it serves its requests, so the limb never
/// steps by the drift it accumulated unseen, and a path that starts on that
/// tick is checked and runs from where the arm stands. The per-joint
/// velocity limit in the chase then walks the setpoint back to the
/// operator's command, a tick's step at a time.
///
/// Each delivery counts once, on the tick that judges it: the watch is
/// marked seen here, so a state that arrives later in this tick counts on
/// the next one.
fn admit_arms(
    liveness: &mut PerArm<Liveness, ARMS>,
    channels: &mut PerArm<ArmChannels, ARMS>,
    planners: &mut PerArm<Planner, ARMS>,
    now: Instant,
) -> PerArm<Admission, ARMS> {
    PerArm::from_fn(|arm| {
        let delivered = take_delivery(&mut channels[arm].measured, |state| state.received);
        let admission = liveness[arm].admit(delivered, now);
        if admission == Admission::Reanchor {
            warn!("arm follower stream recovered; re-anchoring on the measured pose");
            reanchor(&channels[arm].measured, &mut planners[arm]);
        }
        admission
    })
}

/// Re-anchor the held setpoint of `planner`'s arm on the pose its follower
/// measured last, `measured`.
fn reanchor(measured: &watch::Receiver<Option<ArmState>>, planner: &mut Planner) {
    let measured = measured.borrow().expect("seed gated on the first state");
    planner.seed_from_measured(measured.positions);
}

/// The configuration the last tick governed: each arm's setpoint and each
/// gripper's commanded opening.
fn last_governed(
    planners: &PerArm<Planner, ARMS>,
    grippers: &PerArm<CommandedOpening, ARMS>,
) -> GovState {
    GovState::new(
        PerArm::from_fn(|arm| planners[arm].setpoint()),
        PerArm::from_fn(|arm| grippers[arm].frac),
    )
}

/// When the state that the follower of `latest` delivered since the tick that
/// last judged it was received, as `received` reads it, and the mark that this
/// tick has judged it. Nothing else marks the watch; its other readers only
/// borrow.
fn take_delivery<T>(
    latest: &mut watch::Receiver<Option<T>>,
    received: impl Fn(&T) -> Instant,
) -> Option<Instant> {
    let latest = latest.borrow_and_update();
    if !latest.has_changed() {
        return None;
    }
    latest.as_ref().map(received)
}

/// Judge each gripper follower's delivery, the opening analog of
/// [`admit_arms`]: a stale gripper gets no setpoint, its gripper move ends and
/// its opening is not relayed upstream. The tick its follower recovers
/// re-anchors its `commanded` opening on the `measured` one, from where the
/// chase walks it to its target.
fn admit_grippers(
    liveness: &mut PerArm<Liveness, ARMS>,
    delivered: PerArm<Option<Instant>, ARMS>,
    measured: impl Fn(ArmId) -> f64,
    commanded: &mut PerArm<CommandedOpening, ARMS>,
    now: Instant,
) -> PerArm<Admission, ARMS> {
    PerArm::from_fn(|arm| {
        let admission = liveness[arm].admit(delivered[arm], now);
        if admission == Admission::Reanchor {
            warn!("gripper follower stream recovered; re-anchoring on the measured opening");
            commanded[arm] = CommandedOpening::idle(measured(arm));
        }
        admission
    })
}

/// The paths the arms step along this tick, from what each arm's tick
/// stepped along: one path of both arms when every arm steps along its share
/// of it, else each arm's own.
fn paths_of(on_path: PerArm<Option<PathArms>, ARMS>) -> Vec<PathArms> {
    if on_path.iter().all(|path| *path == Some(PathArms::Both)) {
        return vec![PathArms::Both];
    }
    PerArm::<(), ARMS>::ids()
        .filter(|&arm| on_path[arm].is_some())
        .map(PathArms::One)
        .collect()
}

/// Advance both planners to this tick's candidate setpoints and hand bases.
/// The share of a path of an arm whose follower is stale fails before either
/// arm advances, so it ends the other arm's share of a path of both arms on
/// the same tick; any other move of a stale arm fails as its arm ticks
/// ([`tick_arm`]).
async fn advance_arms(
    channels: &mut PerArm<ArmChannels, ARMS>,
    planners: &mut PerArm<Planner, ARMS>,
    admission: PerArm<Admission, ARMS>,
    now: Instant,
) -> PerArm<planner::Tick, ARMS> {
    for arm in PerArm::<(), ARMS>::ids() {
        if admission[arm] == Admission::Stale {
            planners[arm].fail_path_share(stale_failure());
        }
    }
    let mut ticks = PerArm::from_fn(|_| None);
    for arm in PerArm::<(), ARMS>::ids() {
        ticks[arm] =
            Some(tick_arm(&mut channels[arm], &mut planners[arm], admission[arm], now).await);
    }
    ticks.transpose().expect("every arm ticked")
}

/// Service both arms' backbone-executed gripper moves: admit a queued goal
/// into a free arm, and end an in-flight move once its jaws stand still or
/// its settle timeout passes, on cancellation, or on a follower gone stale.
/// `commanded` is the opening the governor published last tick and whether
/// the guard held it: what a move reads its commanded travel from.
async fn service_gripper_moves(
    moves: &mut PerArm<Option<GripperMove>, ARMS>,
    channels: &mut PerArm<ArmChannels, ARMS>,
    commanded: PerArm<CommandedOpening, ARMS>,
    measured: PerArm<MeasuredOpening, ARMS>,
    admission: PerArm<Admission, ARMS>,
    now: Instant,
) {
    for arm in PerArm::<(), ARMS>::ids() {
        let channel = &mut channels[arm];
        service_gripper_move(
            &mut moves[arm],
            &mut channel.gripper_goals,
            &channel.gripper_move_slot,
            commanded[arm],
            measured[arm],
            admission[arm],
            &channel.fleet_hold,
            now,
        )
        .await;
    }
}

/// The real configuration the governor's measured-state monitor judges against.
/// An arm falls back to its held setpoint if a measurement is momentarily
/// absent (only before the first state, which `seed_all` already gated on), so
/// a gap never reads as a breach.
fn measured_config(
    channels: &PerArm<ArmChannels, ARMS>,
    prev: &GovState,
    grippers: PerArm<f64, ARMS>,
) -> GovState {
    GovState::new(
        PerArm::from_fn(|arm| {
            channels[arm]
                .measured
                .borrow()
                .as_ref()
                .map_or(prev.arms[arm], |m| m.positions)
        }),
        grippers,
    )
}

/// A stale arm reads as nothing to report, whatever the measurement is.
fn live<T>(admission: Admission, read: impl FnOnce() -> Option<T>) -> Option<T> {
    (admission != Admission::Stale).then(read).flatten()
}

/// Every limb's live measurement, as [`live`] reads it: the joint state of
/// each arm and the gripper state of each gripper.
fn live_limbs(
    channels: &PerArm<ArmChannels, ARMS>,
    arm_admission: PerArm<Admission, ARMS>,
    gripper_admission: PerArm<Admission, ARMS>,
) -> (
    PerArm<Option<ArmState>, ARMS>,
    PerArm<Option<GripperState>, ARMS>,
) {
    (
        PerArm::from_fn(|arm| live(arm_admission[arm], || *channels[arm].measured.borrow())),
        PerArm::from_fn(|arm| live(gripper_admission[arm], || *channels[arm].gripper.borrow())),
    )
}

/// The joint state an arm's move results report after the seed: its latest
/// measurement, or [`Unmeasured::Stale`] for a stale arm, as [`live`]
/// reads it. The seed gated on every arm's first measurement, so a live
/// arm always holds one.
fn seeded_measurement(channels: &ArmChannels, admission: Admission) -> Measurement {
    if admission == Admission::Stale {
        return Err(Unmeasured::Stale);
    }
    Ok(channels
        .measured
        .borrow()
        .expect("seed gated on the first state"))
}

/// The grasp pose of each arm after the seed, at the joints of its
/// [`seeded_measurement`] under `arm_admission` and at their time, or why it
/// has none.
fn measured_grasps(
    channels: &PerArm<ArmChannels, ARMS>,
    planners: &mut PerArm<Planner, ARMS>,
    arm_admission: PerArm<Admission, ARMS>,
) -> PerArm<GraspMeasurement, ARMS> {
    PerArm::from_fn(|arm| {
        seeded_measurement(&channels[arm], arm_admission[arm]).map(|state| MeasuredGrasp {
            pose: planners[arm].root_ee_pose(&state.positions),
            timestamp: state.timestamp,
        })
    })
}

/// Gather one whole-robot snapshot for the limb_state readout: every limb's
/// live measurement, the arms' grasp-point poses FK'd from those joints, at
/// the newest of the arms' joint-state times ([`newest_of`]). Any stale or
/// missing limb yields `None`: a partial robot is not a snapshot.
fn limb_state_snapshot(
    channels: &PerArm<ArmChannels, ARMS>,
    planners: &mut PerArm<Planner, ARMS>,
    arm_admission: PerArm<Admission, ARMS>,
    gripper_admission: PerArm<Admission, ARMS>,
) -> Option<LimbStateSnapshot> {
    let (arms, grippers) = live_limbs(channels, arm_admission, gripper_admission);
    let (arms, grippers) = (arms.transpose()?, grippers.transpose()?);
    Some(LimbStateSnapshot {
        joints: arms.map(|_, arm| arm.positions),
        poses: arms.map(|arm, state| planners[arm].root_ee_pose(&state.positions)),
        openings: grippers.map(|_, gripper| gripper.fraction),
        measured_at: newest_of(arms.map(|_, arm| arm.timestamp)),
    })
}

/// Relay every limb's measured state up its leader pairing slot, so the
/// leading node sees the same back-channel a follower gives the backbone. A
/// stale arm's relay goes silent with its setpoint stream:
/// republishing a frozen measurement under a fresh timestamp would show
/// the leading node a live-looking limb the backbone has stopped vouching
/// for. Each watch is read out before its send, so no borrow guard is held
/// across an await.
async fn relay_upstream(
    publishers: &Publishers,
    channels: &PerArm<ArmChannels, ARMS>,
    planners: &mut PerArm<Planner, ARMS>,
    arm_admission: PerArm<Admission, ARMS>,
    gripper_admission: PerArm<Admission, ARMS>,
    upstream_mode: UpstreamMode,
) {
    let (arms, grippers) = live_limbs(channels, arm_admission, gripper_admission);
    // In pose mode the arm back-channel also carries the same measurement as
    // the end-effector pose, FK'd here; joints mode has no pose_link peer, so
    // that work is skipped.
    for arm in PerArm::<(), ARMS>::ids() {
        if let Some(m) = arms[arm] {
            publishers.arm_states[arm]
                .send(m.timestamp, &m.positions, &m.velocities)
                .await;
            if upstream_mode == UpstreamMode::Pose {
                let pose = planners[arm].root_ee_pose(&m.positions);
                publishers.arm_pose_states[arm]
                    .send(publishers.robot_frame(), m.timestamp, &pose)
                    .await;
            }
        }
    }
    for arm in PerArm::<(), ARMS>::ids() {
        if let Some(g) = grippers[arm] {
            publishers.gripper_states[arm].relay(&g).await;
        }
    }
}

/// All senders on the measured-state channel dropped (its only producer is the
/// state listener task), so no measurement will ever arrive: seeding is abandoned.
struct Shutdown;

/// The failure of every goal that reaches the coordinator before the clock's
/// first time and the followers' first states, and the refusal of a plan
/// check then.
fn seed_failure() -> Failure {
    Failure::new(
        FailureKind::ResourceUnavailable,
        "the follower has not reported its first state yet",
    )
}

/// Wait until the instance's clock has time to give (`started`), for every arm's
/// first measured state and for every gripper's first gripper fraction, then
/// seed each planner's held setpoint from its measured pose
/// (clamped into the joint limits), and give the channels back. One wait over
/// every goal queue: a goal accepted for ANY arm before its follower reports
/// fails with [`seed_failure`], its move slot released, so a silent arm cannot
/// strand another arm's goals. Warns periodically while a stream stays silent;
/// `Err(Shutdown)` if a channel closes first.
async fn seed_all<Started: Future<Output = ()>>(
    channels: PerArm<ArmChannels, ARMS>,
    planners: &mut PerArm<Planner, ARMS>,
    requests: &mut mpsc::Receiver<CoordinatorRequest>,
    started: impl Fn() -> Started,
) -> Result<PerArm<ArmChannels, ARMS>, Shutdown> {
    let [first_arm, second_arm] = PerArm::from_fn(|arm| arm).into_array();
    let [mut first, mut second] = channels.into_array();
    loop {
        tokio::select! {
            firsts = async {
                started().await;
                wait_for_first(&mut first.measured, first_arm, "arm measured state").await?;
                wait_for_first(&mut first.gripper, first_arm, "gripper opening").await?;
                wait_for_first(&mut second.measured, second_arm, "arm measured state").await?;
                wait_for_first(&mut second.gripper, second_arm, "gripper opening").await
            } => {
                firsts?;
                break;
            }
            Some(goal) = first.goals.recv() => {
                goal.fail(seed_failure(), &planners[first_arm]).await;
            }
            Some(goal) = second.goals.recv() => {
                goal.fail(seed_failure(), &planners[second_arm]).await;
            }
            Some(goal) = first.gripper_goals.recv() => {
                goal.fail(seed_failure()).await;
            }
            Some(goal) = second.gripper_goals.recv() => {
                goal.fail(seed_failure()).await;
            }
            // Nothing moves before the seed, so a stop stops nothing, and a
            // check or a joint path has no held pose to start from. The seed
            // judges no liveness, so no measurement is known to be fresh: a
            // grasp request gets no pose for either arm.
            Some(request) = requests.recv() => match request {
                CoordinatorRequest::Stop { reply, .. } => {
                    let _ = reply.send(Vec::new());
                }
                CoordinatorRequest::CheckArmMove { reply, .. } => {
                    let _ = reply.send(Err(seed_failure()));
                }
                CoordinatorRequest::MeasureGrasps { reply } => {
                    let unseeded = Err(Unmeasured::NotYet);
                    let _ = reply.send(PerArm::from_fn(|_| unseeded));
                }
                CoordinatorRequest::StartPath(PathStart { started, .. }) => {
                    let _ = started.send(Err(seed_failure()));
                }
            }
        }
    }
    let channels = PerArm::new([first, second]);
    for arm in PerArm::<(), ARMS>::ids() {
        let q0 = channels[arm]
            .measured
            .borrow()
            .expect("gated on first state")
            .positions;
        planners[arm].seed_from_measured(q0);
    }
    Ok(channels)
}

/// Block until `latest` holds its first value, warning every
/// [`SEED_WAIT_WARN_PERIOD`] while `what` stays silent; `Err(Shutdown)` if the
/// channel closes first (its listener task died).
async fn wait_for_first<T>(
    latest: &mut watch::Receiver<Option<T>>,
    arm: ArmId,
    what: &str,
) -> Result<(), Shutdown> {
    loop {
        match tokio::time::timeout(SEED_WAIT_WARN_PERIOD, latest.wait_for(Option::is_some)).await {
            Ok(Ok(_)) => return Ok(()),
            Ok(Err(_)) => {
                error!(
                    "{} {what} channel closed before its first value",
                    LIMBS.arm_name(arm)
                );
                return Err(Shutdown);
            }
            Err(_) => warn!(
                "{} {what} not reported yet; backbone waiting to stream",
                LIMBS.arm_name(arm)
            ),
        }
    }
}

/// Advance one arm's planner to its candidate setpoint for this tick: feed it
/// the measured pose and the latest leader command, and admit any pending move
/// goal. An arm whose follower recovered this tick was re-anchored as the tick
/// admitted it ([`admit_arms`]). Runs only after the seed, which gated on the
/// arm's first measurement.
async fn tick_arm(
    channels: &mut ArmChannels,
    planner: &mut Planner,
    admission: Admission,
    now: Instant,
) -> planner::Tick {
    // A stale limb holds exactly where it was last governed. Advancing the
    // planner would walk the setpoint away from an arm nobody can see, and a
    // held setpoint needs no hand basis: there is no streamed motion to cap.
    // A move in that darkness can neither progress nor be verified, so it and
    // any queued goal fail here with no result, freeing the claim each holds:
    // a posture share that kept its claim would wedge its posture action for
    // good.
    if admission == Admission::Stale {
        planner.fail_active(stale_failure()).await;
        while let Some(goal) = channels.goals.take() {
            goal.fail(stale_failure(), planner).await;
        }
        return planner::Tick {
            candidate: planner.setpoint(),
            holds: false,
            streamed_hand: None,
            on_path: None,
        };
    }
    // A borrow, not a borrow_and_update: only `admit_arms` marks a
    // delivery seen, so a state that arrived after it judged this arm still
    // counts on the next tick.
    let measured = channels
        .measured
        .borrow()
        .expect("seed gated on the first state");
    // Read out so no watch borrow guard is held across the await below. A
    // leader that has stopped streaming, or that the fleet hold ignores,
    // leaves nothing to follow: its last command is dropped and the limb
    // holds its setpoint.
    let command = follows_leader(&channels.leader, &channels.fleet_hold, now)
        .then(|| *channels.command.borrow())
        .flatten();
    planner
        .tick(
            measured,
            command,
            &mut channels.goals,
            &channels.move_slot,
            &channels.fleet_hold,
            now,
        )
        .await
}

/// Whether the loop follows the command of a limb's leader, `leader`, at
/// `now`: while the leader streams and robot_stop's fleet hold, `fleet_hold`,
/// does not hold the robot.
fn follows_leader(leader: &LeaderActivity, fleet_hold: &HoldReader, now: Instant) -> bool {
    leader.streaming(now) && !fleet_hold.holds()
}

/// One arm's resolved tick command: the opening fraction to chase and the
/// effort cap to relay on the pairing setpoint (`None` = no preference, sent
/// as the wire's 0, leaving the follower's configured ceiling in charge).
#[derive(Clone, Copy, Debug, PartialEq)]
struct GripperTarget {
    frac: f64,
    max_effort: Option<PositiveFinite>,
}

/// The arm's target for the tick at `now`: an in-flight backbone-executed
/// move owns it, through its chase and its settle alike, so a settling gripper
/// keeps being commanded to the move's target; otherwise the leading node's
/// streamed command drives it, as [`follows_leader`] lets it; otherwise
/// `None` (idle: before any command, on an unpaired gripper, or while the
/// fleet hold holds the robot). A stale gripper, by its `admission`, gets none.
/// `sent_effort` is the effort cap of the last setpoint the gripper got, which a
/// move that keeps the effort of its gripper relays.
fn gripper_target(
    mv: &Option<GripperMove>,
    channels: &ArmChannels,
    admission: Admission,
    sent_effort: Option<PositiveFinite>,
    now: Instant,
) -> Option<GripperTarget> {
    if admission == Admission::Stale {
        return None;
    }
    if let Some(m) = mv {
        return Some(GripperTarget {
            frac: m.target_frac(),
            max_effort: m.effort().relayed(sent_effort),
        });
    }
    follows_leader(&channels.gripper_leader, &channels.fleet_hold, now)
        .then(|| follow_gripper_target(&channels.gripper_command.borrow().clone()))
        .flatten()
}

/// Resolve the streamed target: the latest leader command with its opening
/// clamped into `[0, 1]`, or `None` when none has arrived. The stream is
/// paired to one producer, so there is nothing to arbitrate; the caller hands
/// a stopped producer's command in as `None`, which leaves the gripper holding
/// its setpoint.
fn follow_gripper_target(command: &Option<GripperCommand>) -> Option<GripperTarget> {
    command.as_ref().map(|c| GripperTarget {
        frac: c.opening.clamp(0.0, 1.0),
        max_effort: c.max_effort,
    })
}

/// The published desired velocity: per joint, the tick's position delta scaled to a rate
/// and low-passed. `filters` carries the per-joint state across ticks, so the smoothing is
/// over time, not within a tick. Only the velocity is shaped; the position (`governed_q`)
/// is published as-is.
fn filtered_velocity(
    filters: &mut [LowPassFilter; ARM_DOF],
    governed_q: &JointVec,
    prev_q: &JointVec,
    dt: f64,
) -> JointVec {
    std::array::from_fn(|j| filters[j].filter((governed_q[j] - prev_q[j]) / dt))
}

/// The velocity published with one arm's setpoint `governed_q`, which the
/// last tick governed to `prev_q`: the filtered rate of that step
/// ([`filtered_velocity`]). A step of a hold (`holds`) moves the command onto
/// an arm that stands still, so it asks the arm for the filtered rate of no
/// step.
fn published_velocity(
    filters: &mut [LowPassFilter; ARM_DOF],
    governed_q: &JointVec,
    prev_q: &JointVec,
    holds: bool,
    dt: f64,
) -> JointVec {
    let step_from = if holds { governed_q } else { prev_q };
    filtered_velocity(filters, governed_q, step_from, dt)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::goal_queue::goal_queue;
    use crate::test_support::{
        ARMS_WOULD_MEET, BOTH_HELD, HALTED_BY, OpenGuard, Refusing, clear_hold, counted_hold,
        distance_to_segment, listed_gate, listed_hold, measured_at, measured_at_setpoints,
        path_goal_through, planner_holding, share_reply, standing_at, test_guard, test_settle,
    };
    use crate::test_support::{LEFT, RIGHT};

    use std::sync::Mutex;

    use control_core::halt::HaltState;
    use control_core::move_slot::SlotRelease;
    use control_core::path_timing::RoundedPath;

    use crate::arm_order::ArmOrder;
    use crate::failure::PathFailure;
    use crate::gripper_move::service_gripper_move;
    use crate::planner::PostureShare;
    use crate::planner::{PathGuard, ShareReport};
    use crate::types::dual_joints;
    use srs_model::nalgebra::Vector3;

    fn cmd(opening: f64) -> Option<GripperCommand> {
        Some(GripperCommand {
            opening,
            max_effort: None,
        })
    }

    fn target(frac: f64) -> Option<GripperTarget> {
        Some(GripperTarget {
            frac,
            max_effort: None,
        })
    }

    const DT: f64 = 0.01;
    // The node default; well below the 50 Hz Nyquist so it actually attenuates.
    const CUTOFF_HZ: f64 = 15.0;

    fn dq_filters() -> [LowPassFilter; ARM_DOF] {
        std::array::from_fn(|_| LowPassFilter::from_cutoff(CUTOFF_HZ, DT).unwrap())
    }

    /// A step of a hold, however long, asks the arm for no velocity, and an
    /// ordinary step for its rate.
    #[test]
    fn a_step_of_a_hold_is_published_with_no_velocity() {
        let prev = [0.0; ARM_DOF];
        let q = [0.07; ARM_DOF];
        let held = published_velocity(&mut dq_filters(), &q, &prev, true, DT);
        assert_eq!(held, [0.0; ARM_DOF]);
        let moved = published_velocity(&mut dq_filters(), &q, &prev, false, DT);
        assert!(
            moved.iter().all(|v| (v - 7.0).abs() < 1e-9),
            "0.07 rad a tick at 100 Hz is 7 rad/s: {moved:?}"
        );
    }

    #[test]
    fn filtered_velocity_differentiates_position_into_a_rate() {
        // A steady position delta of 0.01 rad/tick at 100 Hz is a 1 rad/s velocity; the
        // first tick seeds on that value (no startup transient).
        let mut filters = dq_filters();
        let prev = [0.0; ARM_DOF];
        let q = [0.01; ARM_DOF];
        let dq = filtered_velocity(&mut filters, &q, &prev, DT);
        assert!(
            dq.iter().all(|v| (v - 1.0).abs() < 1e-12),
            "delta/dt is the rate"
        );
    }

    #[test]
    fn filtered_velocity_attenuates_a_noisy_stream() {
        // A jittering position (alternating +/-) makes the raw per-tick velocity swing
        // by +/- (2*amp/dt); the low-pass carries state across ticks and damps it.
        let mut filters = dq_filters();
        let amp = 0.001;
        let mut prev = [0.0; ARM_DOF];
        let mut worst_raw: f64 = 0.0;
        let mut worst_filtered: f64 = 0.0;
        for k in 0..200 {
            let q = [if k % 2 == 0 { amp } else { -amp }; ARM_DOF];
            let raw = (q[0] - prev[0]) / DT;
            let filtered = filtered_velocity(&mut filters, &q, &prev, DT)[0];
            if k > 1 {
                worst_raw = worst_raw.max(raw.abs());
                worst_filtered = worst_filtered.max(filtered.abs());
            }
            prev = q;
        }
        assert!(
            worst_filtered < worst_raw * 0.5,
            "the low-pass more than halves the jitter amplitude ({worst_filtered} vs {worst_raw})"
        );
    }

    #[test]
    fn follow_clamps_the_wire_fraction() {
        // In-range passes through; past-open and negative commands clamp into
        // [0, 1] at this boundary.
        assert_eq!(follow_gripper_target(&cmd(0.5)), target(0.5));
        assert_eq!(follow_gripper_target(&cmd(1.5)), target(1.0));
        assert_eq!(follow_gripper_target(&cmd(-0.5)), target(0.0));
    }

    #[test]
    fn follow_relays_the_effort_cap_unchanged() {
        let max_effort = Some(PositiveFinite::parse(1.5).expect("a positive cap"));
        let command = Some(GripperCommand {
            opening: 0.5,
            max_effort,
        });
        assert_eq!(
            follow_gripper_target(&command),
            Some(GripperTarget {
                frac: 0.5,
                max_effort,
            })
        );
    }

    #[test]
    fn follow_stays_idle_without_a_command() {
        assert_eq!(follow_gripper_target(&None), None);
    }

    #[test]
    fn a_consumed_command_holds_the_move_endpoint_until_a_newer_one() {
        // The gripper twin of the arm handoff: while a move_gripper goal holds
        // the arm's move slot, `wipe_streams` clears the
        // arm's command watch (`send_replace(None)`) every tick, so the
        // gripper follows nothing new and holds the move's endpoint until a
        // command that arrives after the clear. Locks that contract.
        let (tx, rx) = watch::channel(None);

        tx.send_replace(cmd(0.6));
        assert_eq!(
            follow_gripper_target(&rx.borrow()),
            target(0.6),
            "a live streamed opening is followed"
        );

        tx.send_replace(None);
        assert_eq!(
            follow_gripper_target(&rx.borrow()),
            None,
            "a consumed command leaves the gripper holding the move endpoint"
        );

        tx.send_replace(cmd(0.3));
        assert_eq!(
            follow_gripper_target(&rx.borrow()),
            target(0.3),
            "an opening after the move resumes following"
        );
    }

    /// One arm's channels, with its move slot free. The test drives them
    /// through the two senders it also gets: the measured state and the goal
    /// queue.
    fn arm_channels() -> (
        ArmChannels,
        watch::Sender<Option<ArmState>>,
        mpsc::Sender<Goal>,
    ) {
        let (command, _) = watch::channel(None);
        let (gripper_command, _) = watch::channel(None);
        let (measured_tx, measured) = watch::channel(None);
        let (_, gripper) = watch::channel(None);
        let (goal_tx, goals) = goal_queue(2);
        let (_, gripper_goals) = goal_queue(1);
        let channels = ArmChannels {
            command,
            gripper_command,
            leader: LeaderActivity::default(),
            gripper_leader: LeaderActivity::default(),
            measured,
            gripper,
            goals,
            move_slot: MoveSlot::default(),
            gripper_goals,
            gripper_move_slot: MoveSlot::default(),
            fresh: Arc::new(AtomicBool::new(false)),
            gripper_fresh: Arc::new(AtomicBool::new(false)),
            fleet_hold: clear_hold(),
        };
        (channels, measured_tx, goal_tx)
    }

    /// One arm's channels as [`arm_channels`] gives them, with its move slot
    /// claimed as at a goal's accept, and the release of the claim, which the
    /// goal carries.
    fn claimed_arm_channels() -> (
        ArmChannels,
        watch::Sender<Option<ArmState>>,
        mpsc::Sender<Goal>,
        SlotRelease,
    ) {
        let (channels, measured_tx, goal_tx) = arm_channels();
        let claim = channels.move_slot.claim().expect("a new slot is free");
        (channels, measured_tx, goal_tx, claim)
    }

    #[tokio::test]
    async fn a_stale_tick_fails_queued_goals_instead_of_parking_them() {
        let held = [0.0, -0.8, 0.0, 1.2, 0.0, 0.0, 0.0];
        let mut planner = planner_holding(LEFT, held);
        let (mut channels, _measured_tx, goal_tx, claim) = claimed_arm_channels();
        let (done_tx, mut done_rx) = mpsc::channel::<Outcome>(1);
        goal_tx
            .send(Goal::posture_share(held, done_tx, claim))
            .await
            .expect("queue the goal");

        let tick = tick_arm(
            &mut channels,
            &mut planner,
            Admission::Stale,
            Instant::now(),
        )
        .await;

        let outcome = done_rx.recv().await.expect("a failed goal must report");
        assert_eq!(
            outcome,
            Outcome::Failed(stale_failure().labelled(LIMBS.arm_name(LEFT)))
        );
        assert!(
            !channels.move_slot.is_claimed(),
            "the failure releases the claim"
        );
        assert_eq!(tick.candidate, planner.setpoint(), "a stale arm holds");
        assert!(tick.streamed_hand.is_none(), "a stale arm streams nothing");
    }

    /// A leader's command is followed only while the leader streams: once it
    /// stops, the arm holds its setpoint.
    #[tokio::test]
    async fn a_command_from_a_leader_that_stopped_streaming_is_held_not_followed() {
        let held = [0.0, -0.8, 0.0, 1.2, 0.0, 0.0, 0.0];
        let mut planner = planner_holding(LEFT, held);
        let (mut channels, measured_tx, _goal_tx, _claim) = claimed_arm_channels();
        measured_tx.send_replace(Some(standing_at(held)));
        let target = [0.3, -0.8, 0.0, 1.2, 0.0, 0.0, 0.0];
        channels
            .command
            .send_replace(Some(Upstream::Joints(target)));

        let now = Instant::now();
        let silent = tick_arm(&mut channels, &mut planner, Admission::Live, now).await;
        assert_eq!(silent.candidate, held, "no leader streaming: the arm holds");

        channels.leader.note(now);
        let streaming = tick_arm(&mut channels, &mut planner, Admission::Live, now).await;
        assert!(
            streaming.candidate[0] > held[0],
            "a streaming leader's command is chased: {:?}",
            streaming.candidate
        );
    }

    /// Each delivery counts once, on the tick that judges it: a state that
    /// arrives after the tick judged its arm, and before the tick commands
    /// that arm, counts on the next tick.
    #[tokio::test]
    async fn a_state_that_arrives_after_its_arm_was_judged_counts_on_the_next_tick() {
        let take = |channels: &mut ArmChannels| {
            take_delivery(&mut channels.measured, |state| state.received)
        };
        let held = [0.0, -0.8, 0.0, 1.2, 0.0, 0.0, 0.0];
        let mut planner = planner_holding(LEFT, held);
        let (mut channels, measured_tx, _goal_tx, _claim) = claimed_arm_channels();
        measured_tx.send_replace(Some(standing_at(held)));
        assert!(take(&mut channels).is_some(), "the first state");
        measured_tx.send_replace(Some(standing_at(held)));
        tick_arm(&mut channels, &mut planner, Admission::Live, Instant::now()).await;
        assert!(
            take(&mut channels).is_some(),
            "the next tick counts the state that came after the judge"
        );
        assert!(take(&mut channels).is_none(), "once only");
    }

    /// A posture share in flight when its follower goes stale fails at the
    /// first stale tick and frees its arm.
    #[tokio::test]
    async fn a_stale_tick_ends_the_posture_share_in_flight() {
        let held = [0.0, -0.8, 0.0, 1.2, 0.0, 0.0, 0.0];
        let mut planner = planner_holding(LEFT, held);
        let (mut channels, measured_tx, goal_tx, claim) = claimed_arm_channels();
        measured_tx.send_replace(Some(standing_at(held)));
        let (done_tx, mut done_rx) = mpsc::channel::<Outcome>(1);
        goal_tx
            .send(Goal::posture_share([0.3; ARM_DOF], done_tx, claim))
            .await
            .expect("queue the goal");

        let start = Instant::now();
        tick_arm(&mut channels, &mut planner, Admission::Live, start).await;
        assert!(done_rx.try_recv().is_err(), "the share is in flight");
        assert!(channels.move_slot.is_claimed());

        tick_arm(
            &mut channels,
            &mut planner,
            Admission::Stale,
            start + Duration::from_millis(100),
        )
        .await;
        let outcome = done_rx.try_recv().expect("the stale tick ends the share");
        assert_eq!(
            outcome,
            Outcome::Failed(stale_failure().labelled(LIMBS.arm_name(LEFT)))
        );
        assert!(
            !channels.move_slot.is_claimed(),
            "the failure releases the claim"
        );
    }

    /// A grasp request measures each arm when the loop serves it, not when
    /// the arm's posture share ended:
    /// - the left share settles at its posture, then the left follower goes
    ///   stale, so the left arm has no fresh measurement;
    /// - the right share fails on a stale follower, then the right follower
    ///   recovers, so the right arm has the grasp pose of its latest joints.
    #[tokio::test]
    async fn a_grasp_request_measures_each_arm_when_it_is_served() {
        let held = [0.0, -0.8, 0.0, 1.2, 0.0, 0.0, 0.0];
        let (left, left_measured, left_goals, left_claim) = claimed_arm_channels();
        let (right, right_measured, right_goals, right_claim) = claimed_arm_channels();
        let mut channels = PerArm::new([left, right]);
        let mut planners = PerArm::new([planner_holding(LEFT, held), planner_holding(RIGHT, held)]);
        let (done_tx, mut done_rx) = mpsc::channel::<Outcome>(2);
        for (measured, goals, claim) in [
            (&left_measured, &left_goals, left_claim),
            (&right_measured, &right_goals, right_claim),
        ] {
            measured.send_replace(Some(standing_at(held)));
            goals
                .send(Goal::posture_share([0.3; ARM_DOF], done_tx.clone(), claim))
                .await
                .expect("queue the share");
        }

        let start = Instant::now();
        for arm in PerArm::<(), ARMS>::ids() {
            let (arm, planner) = (&mut channels[arm], &mut planners[arm]);
            tick_arm(arm, planner, Admission::Live, start).await;
        }
        assert!(done_rx.try_recv().is_err(), "both shares are in flight");
        left_measured.send_replace(Some(standing_at([0.3; ARM_DOF])));
        let late = start + Duration::from_secs(3600);
        tick_arm(
            &mut channels[LEFT],
            &mut planners[LEFT],
            Admission::Live,
            late,
        )
        .await;
        tick_arm(
            &mut channels[RIGHT],
            &mut planners[RIGHT],
            Admission::Stale,
            late,
        )
        .await;
        let left_end = done_rx.try_recv().expect("the left share ends");
        assert_eq!(left_end, Outcome::Complete);
        let right_end = done_rx.try_recv().expect("the right share ends");
        assert_eq!(
            right_end,
            Outcome::Failed(stale_failure().labelled(LIMBS.arm_name(RIGHT)))
        );

        let recovered = [0.2, -0.6, 0.1, 1.0, 0.0, 0.0, 0.0];
        right_measured.send_replace(Some(standing_at(recovered)));
        let (reply, answer) = oneshot::channel();
        let _ = serve_request(
            CoordinatorRequest::MeasureGrasps { reply },
            &mut channels,
            &mut planners,
            PerArm::new([Admission::Stale, Admission::Reanchor]),
            &mut PerArm::new([None, None]),
            &|_: &watch::Receiver<Option<GripperState>>| 0.0,
            late,
        )
        .await;
        let grasps = answer.await.expect("the loop answers the request");
        assert_eq!(grasps[LEFT], Err(Unmeasured::Stale));
        assert_eq!(
            grasps[RIGHT],
            Ok(MeasuredGrasp {
                pose: planners[RIGHT].root_ee_pose(&recovered),
                timestamp: measured_at(),
            })
        );
    }

    /// A stop ends every move in flight, whoever started it, and every goal
    /// admitted but not started yet: each ends cancelled for a reason that
    /// names the stop and the reason of its request. The answer names the
    /// limbs it stopped, the left arm's posture share in flight and the right
    /// arm's queued one, in ascending byte order, and both arms are free
    /// again.
    #[tokio::test]
    async fn a_stop_ends_each_move_cancelled_for_the_stops_reason() {
        let held = [0.0, -0.8, 0.0, 1.2, 0.0, 0.0, 0.0];
        let (left, left_measured, left_goals, left_claim) = claimed_arm_channels();
        let (right, right_measured, right_goals, right_claim) = claimed_arm_channels();
        let mut channels = PerArm::new([left, right]);
        let mut planners = PerArm::new([planner_holding(LEFT, held), planner_holding(RIGHT, held)]);
        left_measured.send_replace(Some(standing_at(held)));
        right_measured.send_replace(Some(standing_at(held)));
        let (running_tx, mut running) = mpsc::channel::<Outcome>(1);
        left_goals
            .send(Goal::posture_share([0.3; ARM_DOF], running_tx, left_claim))
            .await
            .expect("queue the left share");
        let start = Instant::now();
        tick_arm(
            &mut channels[LEFT],
            &mut planners[LEFT],
            Admission::Live,
            start,
        )
        .await;
        assert!(running.try_recv().is_err(), "the left share is in flight");
        let (queued_tx, mut queued) = mpsc::channel::<Outcome>(1);
        right_goals
            .send(Goal::posture_share([0.3; ARM_DOF], queued_tx, right_claim))
            .await
            .expect("queue the right share");

        let (reply, answer) = oneshot::channel();
        let _ = serve_request(
            CoordinatorRequest::Stop {
                reason: "the operator asked".to_string(),
                reply,
            },
            &mut channels,
            &mut planners,
            PerArm::new([Admission::Live, Admission::Live]),
            &mut PerArm::new([None, None]),
            &|_: &watch::Receiver<Option<GripperState>>| 0.0,
            start,
        )
        .await;
        assert_eq!(
            answer.await.expect("the loop answers the stop"),
            ["left_arm", "right_arm"]
        );
        let stopped = Outcome::Cancelled("stopped: the operator asked".to_string());
        assert_eq!(
            running.try_recv().expect("the move in flight ends"),
            stopped
        );
        assert_eq!(queued.try_recv().expect("the queued goal ends"), stopped);
        assert!(!channels[LEFT].move_slot.is_claimed());
        assert!(!channels[RIGHT].move_slot.is_claimed());
    }

    /// During the seed wait, a grasp request gets no pose for either arm,
    /// also when both arms have measured their joints. Here the grippers
    /// stay silent, so the seed never ends.
    #[tokio::test]
    async fn a_grasp_request_during_the_seed_wait_gets_no_pose() {
        let held = [0.0, -0.8, 0.0, 1.2, 0.0, 0.0, 0.0];
        let (mut left, left_measured, _left_goals, _left_claim) = claimed_arm_channels();
        let (mut right, right_measured, _right_goals, _right_claim) = claimed_arm_channels();
        let (_left_gripper, silent) = watch::channel(None);
        left.gripper = silent;
        let (_right_gripper, silent) = watch::channel(None);
        right.gripper = silent;
        left_measured.send_replace(Some(standing_at(held)));
        right_measured.send_replace(Some(standing_at(held)));
        let channels = PerArm::new([left, right]);
        let mut planners = PerArm::new([planner_holding(LEFT, held), planner_holding(RIGHT, held)]);
        let (requests_tx, mut requests) = mpsc::channel(1);
        let (reply, answer) = oneshot::channel();
        requests_tx
            .send(CoordinatorRequest::MeasureGrasps { reply })
            .await
            .expect("queue the request");

        tokio::select! {
            _ = seed_all(channels, &mut planners, &mut requests, || std::future::ready(())) => {
                panic!("the seed ended while the grippers are silent");
            }
            grasps = answer => {
                let grasps = grasps.expect("the seed wait answers the request");
                assert_eq!(grasps[LEFT], Err(Unmeasured::NotYet));
                assert_eq!(grasps[RIGHT], Err(Unmeasured::NotYet));
            }
        }
    }

    /// After the seed, an arm's results report its latest measurement while
    /// it delivers, and no measurement once it is stale, whatever it last
    /// measured.
    #[test]
    fn a_stale_arm_reports_no_measurement_and_a_live_arm_its_latest() {
        let (channels, measured_tx, _goal_tx, _claim) = claimed_arm_channels();
        let latest = standing_at([0.1, -0.8, 0.0, 1.2, 0.0, 0.0, 0.0]);
        measured_tx.send_replace(Some(latest));
        assert_eq!(seeded_measurement(&channels, Admission::Live), Ok(latest));
        assert_eq!(
            seeded_measurement(&channels, Admission::Reanchor),
            Ok(latest)
        );
        assert_eq!(
            seeded_measurement(&channels, Admission::Stale),
            Err(Unmeasured::Stale)
        );
    }
    // --- execute_joint_path ------------------------------------------------

    /// Each arm measuring [`BOTH_HELD`].
    fn measuring_held() -> PerArm<Measurement, ARMS> {
        PerArm::from_fn(|arm| Ok(standing_at(BOTH_HELD[arm])))
    }

    const LIVE: PerArm<Admission, ARMS> = PerArm::new([Admission::Live, Admission::Live]);

    /// Both arms' channels, each arm measuring [`BOTH_HELD`] with its move slot
    /// free, the sender of each follower's measured state, and both planners
    /// holding [`BOTH_HELD`].
    fn followed_arms() -> (
        PerArm<ArmChannels, ARMS>,
        PerArm<Follower, ARMS>,
        PerArm<Planner, ARMS>,
    ) {
        let (channels, followers) = PerArm::from_fn(|arm| {
            let (channels, measured_tx, _goals) = arm_channels();
            measured_tx.send_replace(Some(standing_at(BOTH_HELD[arm])));
            (channels, measured_tx)
        })
        .unzip();
        let planners = PerArm::from_fn(|arm| planner_holding(arm, BOTH_HELD[arm]));
        (channels, followers, planners)
    }

    /// Where a follower's measured state comes from.
    type Follower = watch::Sender<Option<ArmState>>;

    /// Both arms' channels and planners as [`followed_arms`] gives them, the
    /// followers' senders dropped.
    fn both_arms() -> (PerArm<ArmChannels, ARMS>, PerArm<Planner, ARMS>) {
        let (channels, _followers, planners) = followed_arms();
        (channels, planners)
    }

    /// Both arms as [`both_arms`] gives them, the left planner holding 0.2
    /// rad off [`BOTH_HELD`], where the left arm measures, at joint 1 and 0.3 rad
    /// at joint 3.
    fn left_lagging() -> (PerArm<ArmChannels, ARMS>, PerArm<Planner, ARMS>) {
        let (channels, mut planners) = both_arms();
        let mut lagging = BOTH_HELD[LEFT];
        lagging[0] += 0.2;
        lagging[2] += 0.3;
        planners[LEFT] = planner_holding(LEFT, lagging);
        (channels, planners)
    }

    /// The goal of a path of the arms `arm_names` names, 0.3 rad out at their
    /// first joint over one second, claiming their slots as the action's
    /// admission does, its shares reporting on the receiver this gives.
    fn path_goal(
        channels: &PerArm<ArmChannels, ARMS>,
        arm_names: &[&str],
    ) -> (PathGoal, mpsc::Receiver<ShareReport>) {
        let arms = ArmOrder::parse(arm_names).expect("the arms of this robot");
        let to = BOTH_HELD.map(|_, mut q| {
            q[0] += 0.3;
            q
        });
        let claims = arms
            .ids()
            .iter()
            .map(|&arm| channels[arm].move_slot.claim().expect("the arm is free"))
            .collect();
        let (reply, done_rx) = share_reply(&CancellationToken::new());
        let goal = path_goal_through(
            &arms,
            &[to],
            Duration::from_secs(1),
            test_settle(&arms),
            reply,
            claims,
        );
        (goal, done_rx)
    }

    /// Serve every request queued on `requests` at `now`, the arms admitted
    /// as `admission`: the judgments of the paths that start.
    async fn serve_all(
        requests: &mut mpsc::Receiver<CoordinatorRequest>,
        channels: &mut PerArm<ArmChannels, ARMS>,
        planners: &mut PerArm<Planner, ARMS>,
        admission: PerArm<Admission, ARMS>,
        now: Instant,
    ) -> Vec<PathJudgment> {
        serve_queued(
            requests,
            channels,
            planners,
            admission,
            &mut PerArm::new([None, None]),
            &|_: &watch::Receiver<Option<GripperState>>| 0.0,
            now,
        )
        .await
    }

    /// Ask the loop to start the path of `goal` at `now`: the loop's answer,
    /// and the judgment of a path that starts.
    async fn start_path_of(
        goal: PathGoal,
        channels: &mut PerArm<ArmChannels, ARMS>,
        planners: &mut PerArm<Planner, ARMS>,
        admission: PerArm<Admission, ARMS>,
        now: Instant,
    ) -> (Result<(), Failure>, Option<PathJudgment>) {
        let (requests_tx, mut requests) = mpsc::channel(1);
        let (started, answer) = oneshot::channel();
        requests_tx
            .try_send(CoordinatorRequest::StartPath(PathStart { goal, started }))
            .expect("queue the start");
        let mut judgments = serve_all(&mut requests, channels, planners, admission, now).await;
        (answer.await.expect("the loop answers"), judgments.pop())
    }

    /// Ask the loop to stop for "the operator asked" at `now`, alone on its
    /// tick: the limbs whose move the stop ended.
    async fn stop_alone(
        channels: &mut PerArm<ArmChannels, ARMS>,
        planners: &mut PerArm<Planner, ARMS>,
        now: Instant,
    ) -> Vec<String> {
        let (requests_tx, mut requests) = mpsc::channel(1);
        let (reply, stopped) = oneshot::channel();
        requests_tx
            .try_send(CoordinatorRequest::Stop {
                reason: "the operator asked".to_string(),
                reply,
            })
            .expect("queue the stop");
        serve_all(&mut requests, channels, planners, LIVE, now).await;
        stopped.await.expect("the loop answers the stop")
    }

    /// A stop marks each goal that holds a limb and that the loop has not
    /// taken, on the move slot of the limb, and no free limb; it names each
    /// limb it marked, in ascending byte order.
    #[tokio::test]
    async fn a_stop_marks_the_goals_that_the_loop_has_not_taken() {
        let (mut channels, mut planners) = both_arms();
        let _arm_goal = channels[LEFT].move_slot.claim().expect("the arm is free");
        let _gripper_goal = channels[RIGHT]
            .gripper_move_slot
            .claim()
            .expect("the gripper is free");
        let stopped = stop_alone(&mut channels, &mut planners, Instant::now()).await;
        assert_eq!(stopped, ["left_arm", "right_gripper"]);

        let reason = Some("stopped: the operator asked".to_string());
        assert_eq!(channels[LEFT].move_slot.take_stop(), reason);
        assert_eq!(channels[RIGHT].gripper_move_slot.take_stop(), reason);
        assert_eq!(channels[RIGHT].move_slot.take_stop(), None);
        assert!(
            !channels[RIGHT].move_slot.is_claimed(),
            "a stop claims no limb"
        );
        assert!(!channels[LEFT].gripper_move_slot.is_claimed());
    }

    /// A stop that came on an earlier tick than the goal of an arm, after
    /// the admission of the goal, ends the goal when the arm's tick takes
    /// it: cancelled for the stop's reason, the arm held and freed.
    #[tokio::test]
    async fn a_stop_before_the_tick_that_takes_an_arm_goal_ends_the_goal() {
        let (mut channels, mut planners) = both_arms();
        let claim = channels[LEFT].move_slot.claim().expect("the arm is free");
        let now = Instant::now();
        stop_alone(&mut channels, &mut planners, now).await;

        let (goal_tx, goals) = goal_queue(1);
        channels[LEFT].goals = goals;
        let (done_tx, mut done_rx) = mpsc::channel(1);
        goal_tx
            .try_send(Goal::posture_share([0.5; ARM_DOF], done_tx, claim))
            .expect("queue the goal");
        let tick = tick_arm(
            &mut channels[LEFT],
            &mut planners[LEFT],
            Admission::Live,
            now + Duration::from_millis(10),
        )
        .await;
        assert_eq!(
            done_rx.try_recv().expect("the goal ends"),
            Outcome::Cancelled("stopped: the operator asked".to_string())
        );
        assert_eq!(tick.candidate, BOTH_HELD[LEFT], "the arm holds");
        assert!(!channels[LEFT].move_slot.is_claimed(), "the arm is freed");
    }

    /// A stop that came on an earlier tick than the start of a path, after
    /// the admission of its goal, ends the path before it starts, each arm
    /// cancelled for the stop's reason, and frees its arms; it names both
    /// arms, whose admitted goal it ended.
    #[tokio::test]
    async fn a_stop_before_the_tick_that_takes_a_path_ends_the_path() {
        let (mut channels, mut planners) = both_arms();
        let (goal, mut done_rx) = path_goal(&channels, &["left_arm", "right_arm"]);
        let now = Instant::now();
        let stopped = stop_alone(&mut channels, &mut planners, now).await;
        assert_eq!(stopped, ["left_arm", "right_arm"]);

        let later = now + Duration::from_millis(10);
        let (started, judgment) =
            start_path_of(goal, &mut channels, &mut planners, LIVE, later).await;
        assert_eq!(started, Ok(()));
        assert!(judgment.is_none(), "no path starts");
        for arm in PerArm::<(), ARMS>::ids() {
            let report = done_rx.try_recv().expect("each arm reports");
            assert_eq!(report.arm, arm);
            assert_eq!(
                report.outcome,
                Outcome::Cancelled("stopped: the operator asked".to_string())
            );
        }
        assert!(channels.iter().all(|arm| !arm.move_slot.is_claimed()));
    }

    // --- robot_stop's fleet hold -------------------------------------------

    /// The reason of the hold while [`HALTED_BY`] halted the stack.
    const HALT_REASON: &str = "the stack is halted by mcp_inst until peppy stack clear-halt";

    /// The start of the hold of the stack halted by [`HALTED_BY`], counted
    /// `made`.
    fn entered(made: u64) -> HoldChange {
        HoldChange {
            edge: HoldEdge::Entered(HaltState::Halted {
                by: HALTED_BY.to_string(),
            }),
            made,
        }
    }

    /// The end of the hold, counted `made`.
    fn cleared(made: u64) -> HoldChange {
        HoldChange {
            edge: HoldEdge::Cleared,
            made,
        }
    }

    /// Queue a goal of the posture share to `target` on `arm`'s channels,
    /// claiming its slot as its admission does: the receiver of how it ends.
    fn queue_share(
        channels: &mut PerArm<ArmChannels, ARMS>,
        arm: ArmId,
        target: JointVec,
    ) -> mpsc::Receiver<Outcome> {
        let claim = channels[arm].move_slot.claim().expect("the arm is free");
        let (goal_tx, goals) = goal_queue(1);
        channels[arm].goals = goals;
        let (done_tx, done_rx) = mpsc::channel(1);
        goal_tx
            .try_send(Goal::posture_share(target, done_tx, claim))
            .expect("queue the goal");
        done_rx
    }

    /// Halt the stack in the fleet hold that every arm of `channels` reads.
    fn halt(channels: &mut PerArm<ArmChannels, ARMS>) {
        let halted = listed_hold(Some(HALTED_BY));
        for arm in PerArm::<(), ARMS>::ids() {
            channels[arm].fleet_hold = halted.clone();
        }
    }

    /// Act on `changes` of the fleet hold at `now`, alone on its tick, both
    /// arms live.
    async fn follow_alone(
        changes: Vec<HoldChange>,
        channels: &mut PerArm<ArmChannels, ARMS>,
        planners: &mut PerArm<Planner, ARMS>,
        now: Instant,
    ) {
        let (sent, mut received) = mpsc::unbounded_channel();
        for change in changes {
            sent.send(change).expect("the loop's end is open");
        }
        follow_the_hold(
            &mut received,
            channels,
            planners,
            LIVE,
            &mut PerArm::new([None, None]),
            &|_: &watch::Receiver<Option<GripperState>>| 0.0,
            now,
        )
        .await;
    }

    /// The start of the hold ends a move in flight that the loop took before
    /// it, cancelled for the hold's reason, and frees its arm; an arm that a
    /// leader streams steps its command onto the joints it measures, where
    /// it holds, and an idle arm keeps its command.
    #[tokio::test]
    async fn the_start_of_the_hold_ends_the_moves_and_holds_a_streamed_arm_where_it_stands() {
        let (mut channels, mut planners) = left_lagging();
        let mut target = BOTH_HELD[RIGHT];
        target[0] += 0.3;
        let mut done_rx = queue_share(&mut channels, RIGHT, target);
        let now = Instant::now();
        tick_arm(
            &mut channels[RIGHT],
            &mut planners[RIGHT],
            Admission::Live,
            now,
        )
        .await;
        assert!(done_rx.try_recv().is_err(), "the move is in flight");

        channels[LEFT].leader.note(now);
        halt(&mut channels);
        follow_alone(vec![entered(1)], &mut channels, &mut planners, now).await;
        assert_eq!(
            done_rx.try_recv(),
            Ok(Outcome::Cancelled(HALT_REASON.to_string()))
        );
        assert!(!channels[RIGHT].move_slot.is_claimed(), "the arm is freed");

        let lagging = planners[LEFT].setpoint();
        let later = now + Duration::from_millis(10);
        let tick = tick_arm(
            &mut channels[LEFT],
            &mut planners[LEFT],
            Admission::Live,
            later,
        )
        .await;
        assert!(
            tick.holds,
            "the streamed arm's command steps onto where it stands"
        );
        let off = |q: &JointVec| (q[2] - BOTH_HELD[LEFT][2]).abs();
        assert!(
            off(&tick.candidate) < off(&lagging),
            "{:?} from {lagging:?} toward {:?}",
            tick.candidate,
            BOTH_HELD[LEFT]
        );

        let (mut channels, mut planners) = left_lagging();
        halt(&mut channels);
        follow_alone(vec![entered(1)], &mut channels, &mut planners, now).await;
        let tick = tick_arm(
            &mut channels[LEFT],
            &mut planners[LEFT],
            Admission::Live,
            later,
        )
        .await;
        assert!(!tick.holds, "an idle arm keeps its command");
        assert_eq!(tick.candidate, lagging);
    }

    /// The start of a hold ends each move that the loop took before it, an
    /// arm's and a gripper's, and no move taken after it: a move that the
    /// loop took once a later clear let it, before the loop acted on the
    /// start.
    #[tokio::test]
    async fn the_start_of_a_hold_ends_the_moves_taken_before_it_and_no_later_one() {
        for (made, ends) in [(6, true), (5, false)] {
            let (mut channels, mut planners) = both_arms();
            channels[LEFT].fleet_hold = counted_hold(listed_gate(None), 5);
            let mut target = BOTH_HELD[LEFT];
            target[0] += 0.3;
            let mut arm_done = queue_share(&mut channels, LEFT, target);
            let (gripper_done_tx, mut gripper_done) = mpsc::channel(1);
            let close = GripperGoal::close(
                LEFT,
                PostureShare {
                    done_tx: gripper_done_tx,
                    cancelled: CancellationToken::new(),
                },
                channels[LEFT]
                    .gripper_move_slot
                    .claim()
                    .expect("the gripper is free"),
            );
            let (close_tx, gripper_goals) = goal_queue(1);
            channels[LEFT].gripper_goals = gripper_goals;
            close_tx.try_send(close).expect("queue the close");
            let mut gripper_moves = PerArm::new([None, None]);
            let now = Instant::now();
            tick_arm(
                &mut channels[LEFT],
                &mut planners[LEFT],
                Admission::Live,
                now,
            )
            .await;
            let channel = &mut channels[LEFT];
            service_gripper_move(
                &mut gripper_moves[LEFT],
                &mut channel.gripper_goals,
                &channel.gripper_move_slot,
                CommandedOpening::idle(1.0),
                MeasuredOpening {
                    frac: 1.0,
                    fresh: true,
                },
                Admission::Live,
                &channel.fleet_hold,
                now,
            )
            .await;
            assert!(arm_done.try_recv().is_err(), "the arm's move is in flight");
            assert!(gripper_moves[LEFT].is_some(), "the close is in flight");

            let (sent, mut changes) = mpsc::unbounded_channel();
            sent.send(entered(made)).expect("the loop's end is open");
            follow_the_hold(
                &mut changes,
                &channels,
                &mut planners,
                LIVE,
                &mut gripper_moves,
                &|_: &watch::Receiver<Option<GripperState>>| 1.0,
                now,
            )
            .await;
            let cancelled = ends.then(|| Outcome::Cancelled(HALT_REASON.to_string()));
            let context = format!("the start counted {made}, the moves taken after 5 changes");
            assert_eq!(arm_done.try_recv().ok(), cancelled, "{context}");
            assert_eq!(gripper_done.try_recv().ok(), cancelled, "{context}");
            assert_eq!(gripper_moves[LEFT].is_none(), ends, "{context}");
        }
    }

    /// A path that the loop starts keeps the count of the hold's changes
    /// made before its take on each of its arms: the start of a hold counted
    /// after the take ends it, and one counted before does not.
    #[tokio::test]
    async fn a_path_keeps_the_count_of_its_take() {
        for (made, ends) in [(6, true), (5, false)] {
            let (mut channels, mut planners) = both_arms();
            for arm in PerArm::<(), ARMS>::ids() {
                channels[arm].fleet_hold = counted_hold(listed_gate(None), 5);
            }
            let (goal, mut done_rx) = path_goal(&channels, &["left_arm"]);
            let now = Instant::now();
            let (started, judgment) =
                start_path_of(goal, &mut channels, &mut planners, LIVE, now).await;
            assert_eq!(started, Ok(()));
            assert!(judgment.is_some(), "the path starts");
            follow_alone(vec![entered(made)], &mut channels, &mut planners, now).await;
            assert_eq!(
                done_rx.try_recv().ok().map(|report| report.outcome),
                ends.then(|| Outcome::Cancelled(HALT_REASON.to_string())),
                "the start counted {made}, the path taken after 5 changes"
            );
        }
    }

    /// The start of a hold ends no goal that the loop has not taken: the goal
    /// is judged as the loop takes it, so a goal that arrives before the loop
    /// acts on the start, once a later reading cleared the stack, starts.
    #[tokio::test]
    async fn a_goal_queued_at_the_start_of_a_hold_that_has_ended_starts() {
        let (mut channels, mut planners) = both_arms();
        let mut target = BOTH_HELD[LEFT];
        target[0] += 0.3;
        let mut done_rx = queue_share(&mut channels, LEFT, target);
        let now = Instant::now();
        follow_alone(
            vec![entered(1), cleared(2)],
            &mut channels,
            &mut planners,
            now,
        )
        .await;
        assert!(done_rx.try_recv().is_err(), "the goal waits for its take");

        tick_arm(
            &mut channels[LEFT],
            &mut planners[LEFT],
            Admission::Live,
            now + Duration::from_millis(10),
        )
        .await;
        assert!(done_rx.try_recv().is_err(), "the goal runs");
        assert!(
            channels[LEFT].move_slot.is_claimed(),
            "its move holds the arm"
        );
    }

    /// The end of the hold wipes the streamed command of every arm and
    /// gripper, so the loop follows what each leader streams from then on.
    #[tokio::test]
    async fn the_end_of_the_hold_wipes_every_streamed_command() {
        let (mut channels, mut planners) = both_arms();
        for arm in PerArm::<(), ARMS>::ids() {
            channels[arm]
                .command
                .send_replace(Some(Upstream::Joints(BOTH_HELD[arm])));
            channels[arm].gripper_command.send_replace(cmd(0.5));
        }
        let now = Instant::now();
        follow_alone(vec![cleared(1)], &mut channels, &mut planners, now).await;
        for arm in PerArm::<(), ARMS>::ids() {
            assert!(channels[arm].command.borrow().is_none(), "{arm:?}");
            assert!(channels[arm].gripper_command.borrow().is_none(), "{arm:?}");
        }
    }

    /// The first command of a leader and the first state of a follower that
    /// come while the node starts over, a goal's caller yet to take its
    /// failure, count in the new run.
    #[tokio::test]
    async fn a_command_and_a_state_that_come_while_the_node_starts_over_count() {
        let (mut channels, followers, mut planners) = followed_arms();
        let claim = channels[LEFT].move_slot.claim().expect("the arm is free");
        let (goal_tx, goals) = goal_queue(1);
        channels[LEFT].goals = goals;
        // The caller takes the goal's failure once it has read what fills its
        // channel.
        let (done_tx, mut done_rx) = mpsc::channel(1);
        let filler = Outcome::Cancelled("before the goal".to_string());
        done_tx.try_send(filler).expect("the channel is empty");
        goal_tx
            .try_send(Goal::posture_share(BOTH_HELD[LEFT], done_tx, claim))
            .expect("queue the goal");

        let now = Instant::now();
        let seeded =
            || PerArm::from_fn(|_| Liveness::seeded(StreamWindow::new(STALE_TIMEOUT), now));
        let (mut arm_liveness, mut gripper_liveness) = (seeded(), seeded());
        let mut gripper_moves = PerArm::from_fn(|_| None);
        let leader = channels[LEFT].leader.clone();
        let command = channels[LEFT].command.clone();
        {
            let mut starting_over = std::pin::pin!(start_over(
                &mut channels,
                &mut planners,
                &mut gripper_moves,
                &|_| 0.5,
                &mut arm_liveness,
                &mut gripper_liveness,
            ));
            tokio::select! {
                biased;
                _ = &mut starting_over => panic!("the goal's caller has yet to take its failure"),
                () = std::future::ready(()) => {}
            }
            command.send_replace(Some(Upstream::Joints(BOTH_HELD[LEFT])));
            leader.note(now);
            followers[LEFT].send_replace(Some(standing_at(BOTH_HELD[LEFT])));
            done_rx.recv().await.expect("what filled the channel");
            starting_over.await;
        }
        assert!(matches!(done_rx.try_recv(), Ok(Outcome::Failed(_))));
        assert!(leader.streaming(now), "the leader streams the arm");
        assert!(command.borrow().is_some(), "its command waits for the loop");
        assert!(
            channels[LEFT].measured.has_changed().expect("a follower"),
            "the follower's state waits for the loop"
        );
    }

    /// While the hold holds the robot, an arm and a gripper follow no
    /// leader, and the loop ends a goal it takes, cancelled for the hold's
    /// reason; once the stack reads clear, both follow their leader.
    #[tokio::test]
    async fn a_held_robot_follows_no_leader_and_takes_no_goal() {
        let (mut channels, mut planners) = both_arms();
        let mut streamed = BOTH_HELD[LEFT];
        streamed[0] += 0.3;
        let now = Instant::now();
        channels[LEFT].leader.note(now);
        channels[LEFT].gripper_leader.note(now);
        channels[LEFT]
            .command
            .send_replace(Some(Upstream::Joints(streamed)));
        channels[LEFT].gripper_command.send_replace(cmd(0.2));
        halt(&mut channels);
        let claim = channels[LEFT].move_slot.claim().expect("the arm is free");
        let (goal_tx, goals) = goal_queue(1);
        channels[LEFT].goals = goals;
        let (done_tx, mut done_rx) = mpsc::channel(1);
        goal_tx
            .try_send(Goal::posture_share(streamed, done_tx, claim))
            .expect("queue the goal");

        let held = tick_arm(
            &mut channels[LEFT],
            &mut planners[LEFT],
            Admission::Live,
            now,
        )
        .await;
        assert_eq!(
            done_rx.try_recv(),
            Ok(Outcome::Cancelled(HALT_REASON.to_string()))
        );
        assert_eq!(held.candidate, BOTH_HELD[LEFT], "the arm holds");
        assert_eq!(
            gripper_target(&None, &channels[LEFT], Admission::Live, None, now),
            None
        );

        channels[LEFT].fleet_hold = clear_hold();
        let later = now + Duration::from_millis(10);
        let followed = tick_arm(
            &mut channels[LEFT],
            &mut planners[LEFT],
            Admission::Live,
            later,
        )
        .await;
        assert!(
            followed.candidate[0] > BOTH_HELD[LEFT][0],
            "the arm follows its leader: {:?}",
            followed.candidate
        );
        assert_eq!(
            gripper_target(&None, &channels[LEFT], Admission::Live, None, later),
            target(0.2),
            "the gripper follows its leader"
        );
    }

    /// The hold ends the path of an execute_joint_path goal that the loop
    /// takes while it holds the robot: each arm cancelled for the hold's
    /// reason, no path starts, and its arms are freed.
    #[tokio::test]
    async fn a_path_taken_while_the_hold_holds_the_robot_ends_before_it_starts() {
        let (mut channels, mut planners) = both_arms();
        let (goal, mut done_rx) = path_goal(&channels, &["left_arm", "right_arm"]);
        halt(&mut channels);
        let (started, judgment) =
            start_path_of(goal, &mut channels, &mut planners, LIVE, Instant::now()).await;
        assert_eq!(started, Ok(()));
        assert!(judgment.is_none(), "no path starts");
        for arm in PerArm::<(), ARMS>::ids() {
            let report = done_rx.try_recv().expect("each arm reports");
            assert_eq!(report.arm, arm);
            assert_eq!(report.outcome, Outcome::Cancelled(HALT_REASON.to_string()));
        }
        assert!(channels.iter().all(|arm| !arm.move_slot.is_claimed()));
    }

    /// A path on an arm whose follower is stale fails before any arm moves,
    /// labelled with that arm, and frees the arms it claimed; with both arms
    /// live, its shares hold their arms until it is judged.
    #[tokio::test]
    async fn a_path_on_a_stale_arm_fails_before_any_arm_moves() {
        let (mut channels, mut planners) = both_arms();
        let both = ["left_arm", "right_arm"];
        let right_stale = PerArm::new([Admission::Live, Admission::Stale]);
        let now = Instant::now();
        let (goal, _done_rx) = path_goal(&channels, &both);
        let (failed, judgment) =
            start_path_of(goal, &mut channels, &mut planners, right_stale, now).await;
        assert_eq!(failed, Err(stale_failure().labelled(LIMBS.arm_name(RIGHT))));
        assert!(judgment.is_none());
        assert!(channels.iter().all(|arm| !arm.move_slot.is_claimed()));

        let (goal, mut done_rx) = path_goal(&channels, &both);
        let (started, judgment) =
            start_path_of(goal, &mut channels, &mut planners, LIVE, now).await;
        assert_eq!(started, Ok(()));
        assert!(judgment.is_some(), "the path waits for its judgment");
        assert!(done_rx.try_recv().is_err(), "both shares are in flight");
        assert!(channels.iter().all(|arm| arm.move_slot.is_claimed()));
    }

    /// A path whose action no longer waits for it starts on no arm, and its
    /// arms are freed.
    #[tokio::test]
    async fn a_path_whose_action_is_gone_starts_nowhere() {
        let (mut channels, mut planners) = both_arms();
        let (goal, _done_rx) = path_goal(&channels, &["left_arm"]);
        let (requests_tx, mut requests) = mpsc::channel(1);
        let (started, answer) = oneshot::channel();
        drop(answer);
        requests_tx
            .try_send(CoordinatorRequest::StartPath(PathStart { goal, started }))
            .expect("queue the start");
        let judgments = serve_all(
            &mut requests,
            &mut channels,
            &mut planners,
            LIVE,
            Instant::now(),
        )
        .await;
        assert!(judgments.is_empty());
        assert!(!channels[LEFT].move_slot.is_claimed(), "the arm is freed");
        let (goal, _done_rx) = path_goal(&channels, &["left_arm"]);
        let (started, _) =
            start_path_of(goal, &mut channels, &mut planners, LIVE, Instant::now()).await;
        assert_eq!(started, Ok(()), "the arm takes the next path");
    }

    /// A stop ends the path of every execute_joint_path goal queued behind
    /// it before the path starts, each arm cancelled for the stop's reason
    /// with the joints it measures, and frees its arms, and names both arms;
    /// a path queued after the stop's tick starts.
    #[tokio::test]
    async fn a_stop_ends_a_path_queued_behind_it_before_the_path_starts() {
        let (mut channels, mut planners) = both_arms();
        let (requests_tx, mut requests) = mpsc::channel(2);
        let (reply, stopped) = oneshot::channel();
        requests_tx
            .try_send(CoordinatorRequest::Stop {
                reason: "the operator asked".to_string(),
                reply,
            })
            .expect("queue the stop");
        let (goal, mut done_rx) = path_goal(&channels, &["right_arm", "left_arm"]);
        let (started, answer) = oneshot::channel();
        requests_tx
            .try_send(CoordinatorRequest::StartPath(PathStart { goal, started }))
            .expect("queue the start");
        let now = Instant::now();
        let judgments = serve_all(&mut requests, &mut channels, &mut planners, LIVE, now).await;
        assert!(judgments.is_empty(), "no path starts");
        assert_eq!(
            stopped.await.expect("the loop answers the stop"),
            ["left_arm", "right_arm"]
        );
        assert_eq!(answer.await.expect("the loop takes the path"), Ok(()));
        for arm in [RIGHT, LEFT] {
            let report = done_rx.try_recv().expect("each arm reports");
            assert_eq!(report.arm, arm);
            assert_eq!(
                report.outcome,
                Outcome::Cancelled("stopped: the operator asked".to_string())
            );
            assert_eq!(report.joints, BOTH_HELD[arm]);
            assert_eq!(report.elapsed_s, 0.0);
        }
        assert!(channels.iter().all(|arm| !arm.move_slot.is_claimed()));

        let (goal, _done_rx) = path_goal(&channels, &["left_arm"]);
        let (started, judgment) =
            start_path_of(goal, &mut channels, &mut planners, LIVE, now).await;
        assert_eq!(started, Ok(()));
        assert!(judgment.is_some(), "a later path starts");
    }

    /// When the follower of one arm of a path of both arms goes stale, the
    /// shares of both arms end on that tick, the stale arm's first with the
    /// stale failure, and the live arm holds where it stands, whichever arm
    /// goes stale.
    #[tokio::test]
    async fn a_stale_arm_ends_both_shares_of_a_path_on_the_same_tick() {
        for stale in PerArm::<(), ARMS>::ids() {
            let (mut channels, mut planners) = both_arms();
            let (goal, mut done_rx) = path_goal(&channels, &["left_arm", "right_arm"]);
            let start = Instant::now();
            let (started, judgment) =
                start_path_of(goal, &mut channels, &mut planners, LIVE, start).await;
            assert_eq!(started, Ok(()));
            let judgment = judgment.expect("the path waits for its judgment");
            let mut checks = PathChecks::new(Arc::new(Mutex::new(OpenGuard)));
            checks.judge(
                judgment,
                GuardAt::disabled(GovState::new(BOTH_HELD, PerArm::new([1.0, 1.0]))),
                start,
            );
            checks.resume_once_judged(&mut planners, start).await;
            let ticks = advance_arms(&mut channels, &mut planners, LIVE, start).await;
            commit_both(&mut planners, &ticks.map(|_, tick| tick.candidate));
            assert!(done_rx.try_recv().is_err(), "both shares are in flight");

            let live = if stale == LEFT { RIGHT } else { LEFT };
            let admission = PerArm::from_fn(|arm| {
                if arm == stale {
                    Admission::Stale
                } else {
                    Admission::Live
                }
            });
            let held = planners[live].setpoint();
            let ticks = advance_arms(
                &mut channels,
                &mut planners,
                admission,
                start + Duration::from_millis(20),
            )
            .await;
            assert_eq!(ticks[live].candidate, held, "the live arm holds");
            assert!(ticks[live].on_path.is_none());
            let first = done_rx.try_recv().expect("both shares end on this tick");
            assert_eq!(first.arm, stale, "the stale arm's share reports first");
            assert_eq!(
                first.outcome,
                Outcome::Failed(stale_failure().labelled(LIMBS.arm_name(stale)).into())
            );
            let second = done_rx.try_recv().expect("both shares end on this tick");
            assert_eq!(second.arm, live);
            assert!(matches!(second.outcome, Outcome::Failed(_)), "{second:?}");
        }
    }

    /// What the test hands a check of [`Gated`] at each of its probes.
    enum Gate {
        Shut,
        Open,
    }

    /// What a check of [`Gated`] did at a probe the test handed it.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Probed {
        /// The gate was shut: the check goes on to its next probe.
        Shut,
        /// The gate was open: the check lets the path through.
        Opened,
        /// The judgment's stop was raised: the check ended.
        Stopped,
    }

    /// The words of a check of [`Gated`] that ended with its test.
    const TEST_ENDED: &str = "the test ended";

    /// A checker the test steps probe by probe, as a long path keeps the
    /// checker busy until its check ends. At each probe it waits for the gate
    /// the test hands it, ends the check once its stop is raised, as the path
    /// checker does at its next measured probe, else lets the path through when
    /// the gate is open, and tells the test what it did.
    struct Gated {
        gates: std::sync::mpsc::Receiver<Gate>,
        probes: mpsc::UnboundedSender<Probed>,
    }

    impl PathGuard for Gated {
        fn check(
            &mut self,
            _arms: PathArms,
            _guard: &GuardAt,
            _path: &RoundedPath,
            stop: &AtomicBool,
        ) -> Result<(), String> {
            loop {
                let Ok(gate) = self.gates.recv() else {
                    return Err(TEST_ENDED.to_string());
                };
                let probed = match (stop.load(Ordering::Acquire), gate) {
                    (true, _) => Probed::Stopped,
                    (false, Gate::Open) => Probed::Opened,
                    (false, Gate::Shut) => Probed::Shut,
                };
                if self.probes.send(probed).is_err() {
                    return Err(TEST_ENDED.to_string());
                }
                match probed {
                    Probed::Shut => {}
                    Probed::Opened => return Ok(()),
                    Probed::Stopped => return Err("the check stopped".to_string()),
                }
            }
        }
    }

    /// The judgments of a [`Gated`] checker: where the test hands it a gate
    /// at each probe, and what it did there.
    fn gated_checks() -> (
        std::sync::mpsc::Sender<Gate>,
        mpsc::UnboundedReceiver<Probed>,
        PathChecks,
    ) {
        let (gates_tx, gates) = std::sync::mpsc::channel();
        let (probes_tx, probes) = mpsc::unbounded_channel();
        let checker = Gated {
            gates,
            probes: probes_tx,
        };
        (
            gates_tx,
            probes,
            PathChecks::new(Arc::new(Mutex::new(checker))),
        )
    }

    /// The first probe of the check of the first path being judged: a
    /// judgment that ends before its check probes fails the test. The check
    /// reports each probe before it ends, so a probe that came wins.
    async fn first_probe(
        probes: &mut mpsc::UnboundedReceiver<Probed>,
        path_checks: &mut PathChecks,
    ) -> Probed {
        tokio::select! {
            biased;
            probed = probes.recv() => probed.expect("the checker holds its probes"),
            verdict = path_checks.first_verdict() => {
                panic!("the judgment ended before its check probed: {verdict:?}")
            }
        }
    }

    /// The loop ticks on while the path of an execute_joint_path goal is
    /// judged. Serving the goal returns while the checker has not judged the
    /// path, and each tick until the judgment comes holds the path's arm
    /// where it stands while the other arm follows its leader. The first
    /// tick after the judgment starts the path. No tick waits on the checker:
    /// here the checker judges nothing until the test opens its gate, after
    /// a hundred ticks.
    #[tokio::test]
    async fn the_loop_ticks_on_while_a_path_is_judged() {
        let (mut channels, mut planners) = both_arms();
        let (gates, mut probes, mut path_checks) = gated_checks();
        let start = Instant::now();
        let (goal, mut done_rx) = path_goal(&channels, &["left_arm"]);
        let (started, judgment) =
            start_path_of(goal, &mut channels, &mut planners, LIVE, start).await;
        assert_eq!(started, Ok(()));
        let judgment = judgment.expect("the path waits for its judgment");
        let held = GovState::new(BOTH_HELD, PerArm::new([1.0, 1.0]));
        path_checks.judge(judgment, GuardAt::disabled(held), start);

        let mut reach = BOTH_HELD[RIGHT];
        reach[0] += 0.3;
        channels[RIGHT]
            .command
            .send_replace(Some(Upstream::Joints(reach)));
        let period = Duration::from_millis(10);
        let mut now = start;
        for _ in 0..100 {
            channels[RIGHT].leader.note(now);
            let held = measured_at_setpoints(&planners);
            path_checks.resume_judged_by_test_guard(&mut planners, &held, now);
            let ticks = advance_arms(&mut channels, &mut planners, LIVE, now).await;
            assert_eq!(
                ticks[LEFT].candidate, BOTH_HELD[LEFT],
                "the path's arm holds"
            );
            commit_both(&mut planners, &ticks.map(|_, tick| tick.candidate));
            now += period;
        }
        assert_eq!(
            planners[RIGHT].setpoint(),
            reach,
            "the other arm followed its leader all the way"
        );
        assert!(path_checks.is_judging(), "the path waits for its judgment");
        assert!(done_rx.try_recv().is_err(), "the share waits");
        assert!(channels[LEFT].move_slot.is_claimed(), "and holds its arm");

        gates
            .send(Gate::Open)
            .expect("the checker waits at the gate");
        path_checks.resume_once_judged(&mut planners, now).await;
        assert_eq!(probes.try_recv(), Ok(Probed::Opened));
        let ticks = advance_arms(&mut channels, &mut planners, LIVE, now + period).await;
        assert_eq!(ticks[LEFT].on_path, Some(PathArms::One(LEFT)));
        assert_ne!(
            ticks[LEFT].candidate, BOTH_HELD[LEFT],
            "the path's arm moves"
        );
    }

    /// The stop ends a path while its judgment runs, and the stop's own tick
    /// stops the judgment at its next measured probe, which frees the checker:
    /// the judgment of the next path runs, and that path starts. The test steps
    /// the checker probe by probe, its gate shut until the next path's check,
    /// so the first check ends on its stop alone.
    #[tokio::test]
    async fn a_stop_while_a_path_is_judged_stops_its_judgment() {
        let (mut channels, mut planners) = both_arms();
        let (gates, mut probes, mut path_checks) = gated_checks();
        let guard = GuardAt::disabled(GovState::new(BOTH_HELD, PerArm::new([1.0, 1.0])));
        let now = Instant::now();
        let (goal, mut done_rx) = path_goal(&channels, &["left_arm"]);
        let (started, judgment) =
            start_path_of(goal, &mut channels, &mut planners, LIVE, now).await;
        assert_eq!(started, Ok(()));
        path_checks.judge(
            judgment.expect("the path waits for its judgment"),
            guard,
            now,
        );
        gates
            .send(Gate::Shut)
            .expect("the checker waits at the gate");
        assert_eq!(
            first_probe(&mut probes, &mut path_checks).await,
            Probed::Shut,
            "the check runs on"
        );

        let (requests_tx, mut requests) = mpsc::channel(1);
        let (reply, stopped) = oneshot::channel();
        requests_tx
            .try_send(CoordinatorRequest::Stop {
                reason: "the operator asked".to_string(),
                reply,
            })
            .expect("queue the stop");
        serve_all(&mut requests, &mut channels, &mut planners, LIVE, now).await;
        stopped.await.expect("the loop answers the stop");
        let report = done_rx.try_recv().expect("the stop ends the path's share");
        assert_eq!(
            report.outcome,
            Outcome::Cancelled("stopped: the operator asked".to_string())
        );

        let held = measured_at_setpoints(&planners);
        path_checks.resume_judged_by_test_guard(&mut planners, &held, now);
        assert!(!path_checks.is_judging(), "no path waits for a judgment");
        gates
            .send(Gate::Shut)
            .expect("the checker waits at the gate");
        assert_eq!(
            probes.recv().await,
            Some(Probed::Stopped),
            "the next probe stops"
        );

        let (goal, _done_rx) = path_goal(&channels, &["left_arm"]);
        let (started, judgment) =
            start_path_of(goal, &mut channels, &mut planners, LIVE, now).await;
        assert_eq!(started, Ok(()));
        path_checks.judge(
            judgment.expect("the next path waits for its judgment"),
            guard,
            now,
        );
        gates
            .send(Gate::Open)
            .expect("the checker waits at the gate");
        path_checks.resume_once_judged(&mut planners, now).await;
        assert_eq!(probes.try_recv(), Ok(Probed::Opened));
        let ticks = advance_arms(
            &mut channels,
            &mut planners,
            LIVE,
            now + Duration::from_millis(10),
        )
        .await;
        assert_eq!(ticks[LEFT].on_path, Some(PathArms::One(LEFT)));
    }

    /// A path whose goal a stop served on the same tick ends is never judged:
    /// the stop ends the path's share, and the requests served give no
    /// judgment.
    #[tokio::test]
    async fn a_path_the_stop_ends_on_the_tick_it_starts_is_never_judged() {
        let (mut channels, mut planners) = both_arms();
        let (requests_tx, mut requests) = mpsc::channel(2);
        let (goal, mut done_rx) = path_goal(&channels, &["left_arm"]);
        let (started, answer) = oneshot::channel();
        requests_tx
            .try_send(CoordinatorRequest::StartPath(PathStart { goal, started }))
            .expect("queue the start");
        let (reply, stopped) = oneshot::channel();
        requests_tx
            .try_send(CoordinatorRequest::Stop {
                reason: "the operator asked".to_string(),
                reply,
            })
            .expect("queue the stop");
        let now = Instant::now();
        let judgments = serve_all(&mut requests, &mut channels, &mut planners, LIVE, now).await;
        assert!(judgments.is_empty(), "no path waits for a judgment");
        assert_eq!(answer.await.expect("the loop takes the path"), Ok(()));
        stopped.await.expect("the loop answers the stop");
        let report = done_rx.try_recv().expect("the stop ends the path's share");
        assert_eq!(
            report.outcome,
            Outcome::Cancelled("stopped: the operator asked".to_string())
        );
        assert!(!channels[LEFT].move_slot.is_claimed(), "the arm is freed");
    }

    /// Dropping the loop's judgments stops each judgment still running: its
    /// check, here past its first probe, ends at its next one.
    #[tokio::test]
    async fn dropping_the_judgments_stops_each_running_judgment() {
        let (mut channels, mut planners) = both_arms();
        let (gates, mut probes, mut path_checks) = gated_checks();
        let (goal, _done_rx) = path_goal(&channels, &["left_arm"]);
        let (started, judgment) =
            start_path_of(goal, &mut channels, &mut planners, LIVE, Instant::now()).await;
        assert_eq!(started, Ok(()));
        let guard = GuardAt::disabled(GovState::new(BOTH_HELD, PerArm::new([1.0, 1.0])));
        path_checks.judge(
            judgment.expect("the path waits for its judgment"),
            guard,
            Instant::now(),
        );
        gates
            .send(Gate::Shut)
            .expect("the checker waits at the gate");
        assert_eq!(
            first_probe(&mut probes, &mut path_checks).await,
            Probed::Shut,
            "the check runs"
        );
        drop(path_checks);
        gates
            .send(Gate::Shut)
            .expect("the checker waits at the gate");
        assert_eq!(probes.recv().await, Some(Probed::Stopped));
    }

    /// A path of an arm whose command lags where the arm measures holds the
    /// command where it stands while the path is judged, and starts on the
    /// judgment with the command moved onto the path's run start, where the
    /// arm measures: the path's first step runs from there.
    #[tokio::test]
    async fn a_path_starts_with_its_arms_command_moved_onto_where_the_arm_measures() {
        let (mut channels, mut planners) = left_lagging();
        let lagging = planners[LEFT].setpoint();
        let (gates, mut probes, mut path_checks) = gated_checks();
        let start = Instant::now();
        let (goal, mut done_rx) = path_goal(&channels, &["left_arm"]);
        let (started, judgment) =
            start_path_of(goal, &mut channels, &mut planners, LIVE, start).await;
        assert_eq!(started, Ok(()));
        path_checks.judge(
            judgment.expect("the path waits for its judgment"),
            GuardAt::disabled(GovState::new(BOTH_HELD, PerArm::new([1.0, 1.0]))),
            start,
        );
        let period = Duration::from_millis(10);
        let measured = measuring_held();
        let mut now = start;
        for _ in 0..10 {
            path_checks.resume_judged_by_test_guard(&mut planners, &measured, now);
            let ticks = advance_arms(&mut channels, &mut planners, LIVE, now).await;
            assert_eq!(
                ticks[LEFT].candidate, lagging,
                "the command holds while the path is judged"
            );
            commit_both(&mut planners, &ticks.map(|_, tick| tick.candidate));
            now += period;
        }

        gates
            .send(Gate::Open)
            .expect("the checker waits at the gate");
        path_checks
            .first_verdict()
            .await
            .expect("the check lets the path through");
        assert_eq!(probes.try_recv(), Ok(Probed::Opened));
        path_checks.resume_judged_by_test_guard(&mut planners, &measured, now);
        assert_eq!(
            planners[LEFT].setpoint(),
            BOTH_HELD[LEFT],
            "the command moves onto the path's run start"
        );
        let ticks = advance_arms(&mut channels, &mut planners, LIVE, now + period).await;
        assert_eq!(ticks[LEFT].on_path, Some(PathArms::One(LEFT)));
        let mut to = BOTH_HELD[LEFT];
        to[0] += 0.3;
        let off = distance_to_segment(&ticks[LEFT].candidate, &BOTH_HELD[LEFT], &to);
        assert!(off < 1e-12, "the first step runs {off} rad off the path");
        assert_ne!(
            ticks[LEFT].candidate, BOTH_HELD[LEFT],
            "the path's arm moves"
        );
        assert!(done_rx.try_recv().is_err(), "and nothing failed");
    }

    /// A path its judgment refuses fails with the judgment's failure, running
    /// none of the path, frees its arm and leaves the arm's command where it
    /// held, off where the arm measures.
    #[tokio::test]
    async fn a_refused_path_leaves_its_arms_command_where_it_held() {
        let (mut channels, mut planners) = left_lagging();
        let lagging = planners[LEFT].setpoint();
        let start = Instant::now();
        let (goal, mut done_rx) = path_goal(&channels, &["left_arm"]);
        let (started, judgment) =
            start_path_of(goal, &mut channels, &mut planners, LIVE, start).await;
        assert_eq!(started, Ok(()));
        let mut path_checks = PathChecks::new(Arc::new(Mutex::new(Refusing)));
        path_checks.judge(
            judgment.expect("the path waits for its judgment"),
            GuardAt::disabled(GovState::new(BOTH_HELD, PerArm::new([1.0, 1.0]))),
            start,
        );
        let refused = PathFailure::Unreachable(ARMS_WOULD_MEET.to_string());
        assert_eq!(path_checks.first_verdict().await, Err(refused.clone()));
        path_checks.resume_judged_by_test_guard(&mut planners, &measuring_held(), start);
        let report = done_rx.try_recv().expect("the path ends on this tick");
        assert_eq!(report.outcome, Outcome::Failed(refused));
        assert!(!channels[LEFT].move_slot.is_claimed(), "the arm is freed");
        assert!(!path_checks.is_judging(), "no path waits for a judgment");
        let ticks = advance_arms(&mut channels, &mut planners, LIVE, start).await;
        assert_eq!(
            ticks[LEFT].candidate, lagging,
            "the command holds where it held"
        );
    }

    /// A checker that panics.
    struct Panicking;

    impl PathGuard for Panicking {
        fn check(
            &mut self,
            _arms: PathArms,
            _guard: &GuardAt,
            _path: &RoundedPath,
            _stop: &AtomicBool,
        ) -> Result<(), String> {
            panic!("the test's checker panics");
        }
    }

    /// A path whose checker panics fails with `attempt_failed` once the loop
    /// finds the verdict its checker's thread dropped, and frees its arm.
    #[test]
    fn a_path_whose_checker_panics_fails_with_attempt_failed() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("a runtime");
        let (mut channels, mut planners) = both_arms();
        let (goal, mut done_rx) = path_goal(&channels, &["left_arm"]);
        let mut path_checks = PathChecks::new(Arc::new(Mutex::new(Panicking)));
        let now = Instant::now();
        runtime.block_on(async {
            let (started, judgment) =
                start_path_of(goal, &mut channels, &mut planners, LIVE, now).await;
            assert_eq!(started, Ok(()));
            path_checks.judge(
                judgment.expect("the path waits for its judgment"),
                GuardAt::disabled(GovState::new(BOTH_HELD, PerArm::new([1.0, 1.0]))),
                Instant::now(),
            );
        });
        // Dropping the runtime waits for its blocking threads: the checker's
        // thread has panicked and dropped the verdict.
        drop(runtime);
        path_checks.resume_judged_by_test_guard(&mut planners, &measuring_held(), now);
        let report = done_rx.try_recv().expect("the path ends");
        assert_eq!(
            report.outcome,
            Outcome::Failed(PathFailure::Failed(Failure::new(
                FailureKind::AttemptFailed,
                "the check of the path against the robot's body failed"
            )))
        );
        assert!(!channels[LEFT].move_slot.is_claimed(), "the arm is freed");
        assert!(!path_checks.is_judging(), "no path waits for a judgment");
    }

    /// The silence after which a test follower's arm freezes.
    const STALE_TIMEOUT: Duration = Duration::from_millis(100);

    /// Run the first half of the tick ([`admit_and_serve`]) on which the
    /// right arm's follower delivers again after a silence that froze its
    /// arm, the left one delivering throughout, each measuring its arm of
    /// `measuring`, with `requests` queued and each path that starts judged on
    /// `path_checks` against a disabled guard: that tick's admissions and its
    /// instant.
    async fn serve_as_right_recovers(
        channels: &mut PerArm<ArmChannels, ARMS>,
        followers: &PerArm<Follower, ARMS>,
        planners: &mut PerArm<Planner, ARMS>,
        measuring: PerArm<JointVec, ARMS>,
        requests: Vec<CoordinatorRequest>,
        path_checks: &mut PathChecks,
    ) -> (PerArm<Admission, ARMS>, Instant) {
        let start = Instant::now();
        let window = StreamWindow::new(STALE_TIMEOUT);
        let mut liveness = PerArm::from_fn(|_| Liveness::seeded(window, start));
        for arm in PerArm::<(), ARMS>::ids() {
            let _ = channels[arm].measured.borrow_and_update();
        }
        let received = |arm: ArmId, received: Instant| {
            Some(ArmState {
                received,
                ..standing_at(measuring[arm])
            })
        };
        let silent = start + 2 * STALE_TIMEOUT;
        followers[LEFT].send_replace(received(LEFT, silent));
        let frozen = admit_arms(&mut liveness, channels, planners, silent);
        assert_eq!(frozen, PerArm::new([Admission::Live, Admission::Stale]));
        let _ = channels[LEFT].measured.borrow_and_update();
        let back = silent + Duration::from_millis(10);
        for arm in PerArm::<(), ARMS>::ids() {
            followers[arm].send_replace(received(arm, back));
        }
        let (requests_tx, mut queued) = mpsc::channel(requests.len().max(1));
        for request in requests {
            requests_tx.try_send(request).expect("queue the request");
        }
        let state = TickState {
            arm_liveness: &mut liveness,
            channels,
            planners,
            commanded_grippers: &PerArm::from_fn(|_| CommandedOpening::idle(1.0)),
            hold_changes: &mut mpsc::unbounded_channel().1,
            requests: &mut queued,
            gripper_moves: &mut PerArm::new([None, None]),
            path_checks,
        };
        let admission = admit_and_serve(
            state,
            &|_: &watch::Receiver<Option<GripperState>>| 0.0,
            GuardAt::disabled,
            back,
        )
        .await;
        assert_eq!(
            admission,
            PerArm::new([Admission::Live, Admission::Reanchor])
        );
        (admission, back)
    }

    /// A plan check served on the tick the arm's follower recovers plans from
    /// the arm's measured pose, where the tick re-anchors it, as a move_arm
    /// goal the arm's planner takes on that tick does.
    #[tokio::test]
    async fn a_plan_check_as_the_follower_recovers_plans_from_where_the_arm_stands() {
        let (mut channels, followers, mut planners) = followed_arms();
        let mut recovered = BOTH_HELD[RIGHT];
        recovered[0] += 0.2;
        let pose = planner_holding(RIGHT, recovered).root_ee_pose(&recovered);
        let target = Isometry3::from_parts(
            (pose.translation.vector + Vector3::new(0.0, 0.0, 0.02)).into(),
            pose.rotation,
        );
        let request = ArmMoveRequest {
            arm: RIGHT,
            position: target.translation,
            orientation: Some(target.rotation),
            duration: Duration::ZERO,
        };
        let check_from =
            |held: JointVec| planner_holding(RIGHT, held).check_cartesian(&request, Instant::now());
        let (from_recovered, from_frozen) = (check_from(recovered), check_from(BOTH_HELD[RIGHT]));
        assert_ne!(from_recovered, from_frozen, "the two starts plan apart");
        let (reply, answer) = oneshot::channel();
        serve_as_right_recovers(
            &mut channels,
            &followers,
            &mut planners,
            PerArm::new([BOTH_HELD[LEFT], recovered]),
            vec![CoordinatorRequest::CheckArmMove { request, reply }],
            &mut PathChecks::new(Arc::new(Mutex::new(OpenGuard))),
        )
        .await;
        assert_eq!(answer.await.expect("the loop answers"), from_recovered);
    }

    /// A checker that lets every path through, recording the guard each
    /// path is checked against and where each path starts.
    #[derive(Default)]
    struct Recording(Vec<(GuardAt, Vec<f64>)>);

    impl PathGuard for Recording {
        fn check(
            &mut self,
            _arms: PathArms,
            guard: &GuardAt,
            path: &RoundedPath,
            _stop: &AtomicBool,
        ) -> Result<(), String> {
            self.0.push((*guard, path.at(0.0)));
            Ok(())
        }
    }

    /// A path whose arm measures elsewhere once its judgment comes, within
    /// its start tolerance, is checked again from where the arm stands,
    /// against the guard as the tick holds it, the command holding, and
    /// starts once that judgment comes, its command moved onto where the arm
    /// measures: the left shoulder moves 0.005 rad, and the right arm's
    /// command 0.2 rad between the two checks.
    #[tokio::test]
    async fn a_path_whose_arm_moved_while_judged_is_checked_again_from_where_it_stands() {
        let (mut channels, mut planners) = both_arms();
        let recording = Arc::new(Mutex::new(Recording::default()));
        let mut path_checks = PathChecks::new(recording.clone());
        let start = Instant::now();
        let (goal, _done_rx) = path_goal(&channels, &["left_arm"]);
        let (started, judgment) =
            start_path_of(goal, &mut channels, &mut planners, LIVE, start).await;
        assert_eq!(started, Ok(()));
        let judgment = judgment.expect("the path waits for its judgment");
        path_checks.judge(judgment, test_guard(&planners), start);
        path_checks
            .first_verdict()
            .await
            .expect("the check lets the path through");
        let mut moved = BOTH_HELD[LEFT];
        moved[0] += 0.005;
        let measured = PerArm::new([Ok(standing_at(moved)), Ok(standing_at(BOTH_HELD[RIGHT]))]);
        let mut right = BOTH_HELD[RIGHT];
        right[0] += 0.2;
        planners[RIGHT].seed_from_measured(right);
        path_checks.resume_judged_by_test_guard(&mut planners, &measured, start);
        assert!(
            path_checks.is_judging(),
            "the path waits for its next judgment"
        );
        assert_eq!(
            planners[LEFT].setpoint(),
            BOTH_HELD[LEFT],
            "the command holds"
        );
        path_checks
            .first_verdict()
            .await
            .expect("the check lets the path through again");
        path_checks.resume_judged_by_test_guard(&mut planners, &measured, start);
        assert!(!path_checks.is_judging(), "the path starts");
        assert_eq!(
            planners[LEFT].setpoint(),
            moved,
            "the command moves onto where the arm measures"
        );
        let recorded = recording.lock().expect("the checks ended");
        let starts: Vec<&[f64]> = recorded
            .0
            .iter()
            .map(|(_, path_start)| &path_start[..ARM_DOF])
            .collect();
        assert_eq!(starts, [&BOTH_HELD[LEFT][..], &moved[..]]);
        let guards: Vec<GuardAt> = recorded.0.iter().map(|(guard, _)| *guard).collect();
        let right_at = |right| {
            GuardAt::disabled(GovState::new(
                PerArm::new([BOTH_HELD[LEFT], right]),
                PerArm::new([1.0, 1.0]),
            ))
        };
        assert_eq!(guards, [right_at(BOTH_HELD[RIGHT]), right_at(right)]);
    }

    /// A path of the left arm that starts on the tick the right arm's
    /// follower recovers is checked with the right arm where it stands: the
    /// tick re-anchors the right arm on its measured pose as it admits the
    /// followers, before it serves the path's goal.
    #[tokio::test]
    async fn a_path_that_starts_as_the_other_follower_recovers_is_checked_where_that_arm_stands() {
        let (mut channels, followers, mut planners) = followed_arms();
        let mut recovered = BOTH_HELD[RIGHT];
        recovered[0] += 0.2;
        let recording = Arc::new(Mutex::new(Recording::default()));
        let mut path_checks = PathChecks::new(recording.clone());
        let (goal, _done_rx) = path_goal(&channels, &["left_arm"]);
        let (started, answer) = oneshot::channel();
        serve_as_right_recovers(
            &mut channels,
            &followers,
            &mut planners,
            PerArm::new([BOTH_HELD[LEFT], recovered]),
            vec![CoordinatorRequest::StartPath(PathStart { goal, started })],
            &mut path_checks,
        )
        .await;
        assert_eq!(answer.await.expect("the loop takes the path"), Ok(()));
        path_checks
            .first_verdict()
            .await
            .expect("the check lets the path through");
        let recorded = recording.lock().expect("the check ended");
        let [(guard, path_start)] = &recorded.0[..] else {
            panic!("the path is checked once: {:?}", recorded.0);
        };
        assert_eq!(
            *guard,
            GuardAt::disabled(GovState::new(
                PerArm::new([BOTH_HELD[LEFT], recovered]),
                PerArm::new([1.0, 1.0])
            ))
        );
        assert_eq!(
            path_start[ARM_DOF..],
            recovered,
            "the path holds the right arm there"
        );
    }

    /// A path of both arms that starts on the tick the right arm's follower
    /// recovers runs from where both arms measure: the recovery re-anchors
    /// the right arm's command on its measured pose, the left arm's command
    /// holds off its measured pose while the path is judged, and the path
    /// starts with both commands moved onto its run start. Every command
    /// from then on lies on the path from there.
    #[tokio::test]
    async fn a_path_of_both_arms_that_starts_as_a_follower_recovers_runs_from_where_both_measure() {
        let (mut channels, followers, mut planners) = followed_arms();
        let mut recovered = BOTH_HELD[RIGHT];
        recovered[0] += 0.2;
        let mut left = BOTH_HELD[LEFT];
        left[0] += 0.3;
        let start = PerArm::new([left, recovered]);
        let (gates, mut probes, mut path_checks) = gated_checks();
        let (goal, _done_rx) = path_goal(&channels, &["left_arm", "right_arm"]);
        let (started, answer) = oneshot::channel();
        let (admission, now) = serve_as_right_recovers(
            &mut channels,
            &followers,
            &mut planners,
            start,
            vec![CoordinatorRequest::StartPath(PathStart { goal, started })],
            &mut path_checks,
        )
        .await;
        assert_eq!(answer.await.expect("the loop takes the path"), Ok(()));
        assert_eq!(
            PerArm::from_fn(|arm| planners[arm].setpoint()),
            PerArm::new([BOTH_HELD[LEFT], recovered]),
            "the recovery re-anchors the right arm's command and the left one holds"
        );
        gates
            .send(Gate::Open)
            .expect("the checker waits at the gate");
        path_checks
            .first_verdict()
            .await
            .expect("the check lets the path through");
        assert_eq!(probes.try_recv(), Ok(Probed::Opened));

        let measured = start.map(|_, q| Ok(standing_at(q)));
        path_checks.resume_judged_by_test_guard(&mut planners, &measured, now);
        assert_eq!(
            PerArm::from_fn(|arm| planners[arm].setpoint()),
            start,
            "both commands move onto the path's run start"
        );
        let to = BOTH_HELD.map(|_, mut q| {
            q[0] += 0.3;
            q
        });
        let (from, to) = (dual_joints(&start), dual_joints(&to));
        let period = Duration::from_millis(10);
        let mut tick_admission = admission;
        for k in 0..10 {
            let at = now + period * k;
            let ticks = advance_arms(&mut channels, &mut planners, tick_admission, at).await;
            tick_admission = LIVE;
            let candidates = chase_together(&planners, ticks.map(|_, tick| tick.candidate));
            commit_both(&mut planners, &candidates);
            let commanded = dual_joints(&PerArm::from_fn(|arm| planners[arm].setpoint()));
            let off = distance_to_segment(&commanded, &from, &to);
            assert!(off < 1e-12, "tick {k} commands {off} rad off the path");
        }
        assert_ne!(
            PerArm::from_fn(|arm| planners[arm].setpoint()),
            start,
            "the path moves the arms"
        );
    }

    /// Both arms on their shares of one path of both arms step along that
    /// path; otherwise each arm on a path steps along its own.
    #[test]
    fn the_arms_step_along_one_path_only_when_both_follow_its_shares() {
        let both = Some(PathArms::Both);
        assert_eq!(paths_of(PerArm::new([both, both])), [PathArms::Both]);
        assert_eq!(paths_of(PerArm::new([both, None])), [PathArms::One(LEFT)]);
        assert_eq!(
            paths_of(PerArm::new([Some(PathArms::One(LEFT)), both])),
            [PathArms::One(LEFT), PathArms::One(RIGHT)]
        );
        assert!(paths_of(PerArm::new([None, None])).is_empty());
    }
}
