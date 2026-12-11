//! base_navigation's compute_path: a request is checked in the contract's
//! order up to the check of drive_states and the sensors
//! ([`Admission::compute_path`]), refused with the kind of the earliest check
//! it fails, or accepted and planned on a task of its own, beside the goal in
//! flight. One request runs and one waits, as Nav2's planner server holds the
//! goals of its action ([`ComputeQueue`]). The plan runs through the node's
//! [`Planner`], from the request's start, or with none from where the base
//! stood at the drive_states of the acceptance, through the request's poses,
//! on a copy of what the grid of the floor holds on the square centered on the
//! base there, and in map with the loaded map's zones. It moves nothing, and
//! it changes neither the goal in flight nor the grid.
//!
//! Before it answers, a request fails with `resource_unavailable` when the
//! base's odometry started over, and one in map with `not_localized` when the
//! base stopped being localized or the loaded map changed. A cancel ends it
//! cancelled at once, with a path of no pose, and a cancel of the running
//! request also ends its search at its next check of the cancel, once every
//! `planner.terminal_checking_interval` iterations, as Nav2's planner server
//! hands Smac the request's cancel checker (nav2_planner
//! src/planner_server.cpp:398-400).

use std::pin::pin;
use std::sync::{Arc, Mutex};

use control_core::planar_pose::PlanarPose;
use control_core::sync::lock_ignoring_poison;
use navigation_core::inflation::Inflation;
use peppygen::exposed_actions::base_navigation::compute_path;
use peppygen::{NodeRunner, Result};
use tokio::sync::oneshot;
use tracing::error;

use crate::actions::next_admitted;
use crate::admission::{Admission, ComputeGoal, PoseName, PoseNames, Shared};
use crate::clock;
use crate::control::{self, RunPlacement, position_and_orientation};
use crate::drive::RunFrame;
use crate::failure::{FailureKind, NavigationFailure, NavigationKind, of_navigation};
use crate::grid::waits_for_describe_base;
use crate::link::DriveState;
use crate::planning::{
    Outcome, PlanCancel, PlanEnds, PlanGrid, Planned, Planner, Sent, refusal_message,
};

/// The reason of a request that a newer one replaced in the pending slot.
const REPLACED_WHILE_WAITING: &str =
    "a newer compute_path replaced it while it waited for the request that runs";

/// The compute_path requests the node plans, as Nav2's planner server holds
/// the goals of its action (nav2_ros_common include/nav2_ros_common/
/// simple_action_server.hpp:221-257, :288-294): one request runs, and one
/// waits in the pending slot. A request that arrives while one runs takes the
/// slot; one that finds the slot taken replaces the request there, which Nav2
/// terminates (:229-234), aborting it with an empty result (:646), and which
/// ends here cancelled, with [`REPLACED_WHILE_WAITING`], as a goal of
/// base_navigation that a new goal replaces ends cancelled. The request in the
/// slot runs once the running request's plan has ended (:288-294).
#[derive(Clone, Default)]
struct ComputeQueue(Arc<Mutex<Slots>>);

/// Whether a request runs, the request in the pending slot, and the ticket of
/// the next request to wait.
#[derive(Default)]
struct Slots {
    running: bool,
    pending: Option<Waiting>,
    next_ticket: u64,
}

/// A request in the pending slot: its ticket, and where its turn goes.
struct Waiting {
    ticket: u64,
    turn: oneshot::Sender<Turn>,
}

/// What ends a request's wait in the pending slot.
#[derive(Debug, PartialEq)]
enum Turn {
    Run,
    Replaced,
}

/// Where a request that enters the queue stands: it runs, or it waits in the
/// pending slot under its ticket for its turn.
enum Entered {
    Runs,
    Waits {
        ticket: u64,
        turn: oneshot::Receiver<Turn>,
    },
}

impl ComputeQueue {
    /// A request enters: it runs when none runs, and otherwise takes the
    /// pending slot, the request there replaced.
    fn enter(&self) -> Entered {
        let mut slots = lock_ignoring_poison(&self.0);
        if !slots.running {
            slots.running = true;
            return Entered::Runs;
        }
        if let Some(replaced) = slots.pending.take() {
            let _ = replaced.turn.send(Turn::Replaced);
        }
        let ticket = slots.next_ticket;
        slots.next_ticket += 1;
        let (turn, receiver) = oneshot::channel();
        slots.pending = Some(Waiting { ticket, turn });
        Entered::Waits {
            ticket,
            turn: receiver,
        }
    }

    /// The running request's plan ended: the request in the pending slot
    /// runs, or none runs.
    fn release(&self) {
        let mut slots = lock_ignoring_poison(&self.0);
        let handed = slots
            .pending
            .take()
            .is_some_and(|waiting| waiting.turn.send(Turn::Run).is_ok());
        slots.running = handed;
    }

    /// The waiting request of `ticket` was cancelled: it leaves the pending
    /// slot, or, where the turn to run already came to it, the turn passes on
    /// to the next request.
    fn leave(&self, ticket: u64, turn: &mut oneshot::Receiver<Turn>) {
        let mut slots = lock_ignoring_poison(&self.0);
        if slots
            .pending
            .as_ref()
            .is_some_and(|waiting| waiting.ticket == ticket)
        {
            slots.pending = None;
            return;
        }
        drop(slots);
        if turn.try_recv() == Ok(Turn::Run) {
            self.release();
        }
    }
}

/// Expose compute_path: check each request with the admission, and plan an
/// accepted one on a task of its own.
pub async fn run_compute_path(
    runner: Arc<NodeRunner>,
    admission: Admission,
    planner: Planner,
) -> Result<()> {
    let mut handle = compute_path::ActionHandle::expose(&runner).await?;
    let queue = ComputeQueue::default();
    loop {
        let Some((ctx, goal)) = next_admitted!(handle, compute_path, admission, compute_path)
        else {
            return Ok(());
        };
        // The request enters the queue as it is accepted, so the requests
        // take their turns in the order of their acceptance.
        let entered = queue.enter();
        tokio::spawn(answer(
            ctx,
            goal,
            admission.shared.clone(),
            planner.clone(),
            queue.clone(),
            entered,
        ));
    }
}

/// What a compute_path answers: its path, or its failure.
#[derive(Debug, PartialEq)]
enum Ending {
    Path {
        poses: Vec<PlanarPose>,
        length_m: f64,
    },
    Failed(NavigationFailure),
}

fn failed(kind: impl Into<NavigationKind>, message: impl Into<String>) -> Ending {
    Ending::Failed(NavigationFailure::new(kind.into(), message))
}

/// The ending of a request whose plan found `planned`: the path, or the
/// failure in the caller's words, the plan's first leg starting at the pose
/// `start` names, or with none at the base, in `frame`, where the grid of the
/// floor reaches `half_side_m` from the base.
fn ending(planned: Planned, start: Option<PoseName>, frame: &str, half_side_m: f64) -> Ending {
    let refusal = match planned {
        Planned::Path(path) => {
            let length_m = path.length();
            return Ending::Path {
                poses: path.into_poses(),
                length_m,
            };
        }
        Planned::CouldNotRun(cause) => {
            return failed(FailureKind::AttemptFailed, cause.message(Sent::Request));
        }
        Planned::Refused(refusal) => refusal,
    };
    let message = refusal_message(
        &refusal,
        PoseNames::Poses,
        start,
        Sent::Request,
        frame,
        half_side_m,
    );
    failed(refusal.kind(), message)
}

/// What a plan of a request in `frame`, admitted at the drive_states `at`,
/// runs on, for a base of `inflation`: where the base stands in `frame`, and
/// the build of the plan's grid, run on the planner's thread, from a copy of
/// what the grid of the floor holds on the square centered on the base, in
/// map with the loaded map's layers and zones, their override decided from
/// where the newest drive_states of `at`'s odometry places the robot frame,
/// placed in `frame` by the placement taken at this call, as each plan
/// decides it. `not_localized` while `frame` does not place the base,
/// `attempt_failed` for a base its map cannot place and for a grid of the
/// floor that gives no view around the base, and `resource_unavailable` while
/// that grid waits for describe_base.
pub(crate) fn request_plan_grid(
    shared: &Shared,
    frame: &RunFrame,
    at: &DriveState,
    inflation: Inflation,
) -> std::result::Result<
    (
        PlanarPose,
        impl FnOnce() -> std::result::Result<PlanGrid, String> + Send + 'static,
    ),
    NavigationFailure,
> {
    let placement = control::placement(
        shared,
        frame.map_run(),
        at.odometry_start,
        clock::now_ns(&shared.clock),
    )?;
    let base_in_run = placement
        .base_pose(at.pose)
        .map_err(of_navigation)?
        .in_run();
    let seen = {
        let mut slot = lock_ignoring_poison(&shared.grid);
        let grid = slot.grid_mut().ok_or_else(|| {
            NavigationFailure::new(
                FailureKind::ResourceUnavailable.into(),
                waits_for_describe_base(Sent::Request),
            )
        })?;
        grid.seen_around([at.pose.x(), at.pose.y()]).map_err(|e| {
            NavigationFailure::new(
                FailureKind::AttemptFailed.into(),
                format!("the grid of the floor: {e}"),
            )
        })?
    };
    let in_map = match placement {
        RunPlacement::Odometry => None,
        RunPlacement::Map { run, placed } => Some((run.clone(), placed)),
    };
    let robot_in_odom = lock_ignoring_poison(&shared.link)
        .newest()
        .map(|newest| newest.state)
        .filter(|newest| newest.odometry_start == at.odometry_start)
        .map_or(at.pose, |newest| newest.pose);
    let keepout = shared.config.zones.keepout;
    let grid = move || {
        let placement = match &in_map {
            None => RunPlacement::Odometry,
            Some((run, placed)) => RunPlacement::Map {
                run,
                placed: placed.clone(),
            },
        };
        placement.plan_grid(&seen, &inflation, keepout, robot_in_odom)
    };
    Ok((base_in_run, grid))
}

/// The ending of `goal`, planned by `planner`, its search ended once `cancel`
/// is set: `not_localized` while the request's frame does not place the
/// base, `attempt_failed` for a base its map cannot place and for a grid of
/// the floor that gives no view around the base, and `resource_unavailable`
/// while that grid waits for describe_base; then its plan's ending, a path or
/// the plan's failure, a search that `cancel` ended among them, unless before
/// the plan finished the base's odometry started over, `resource_unavailable`,
/// or, for a request in map, the map no longer places the base,
/// `not_localized`.
async fn planned_ending(
    goal: &ComputeGoal,
    shared: &Shared,
    planner: &Planner,
    cancel: &PlanCancel,
) -> Ending {
    let at = &goal.at.state;
    let (base_in_run, grid) =
        match request_plan_grid(shared, &goal.frame, at, goal.base.inflation.clone()) {
            Ok(planned) => planned,
            Err(failure) => return Ending::Failed(failure),
        };
    let (start, start_name) = goal
        .start
        .map_or((base_in_run, None), |start| (start, Some(PoseName::Start)));
    let ends = PlanEnds {
        start,
        goals: goal.goals.clone(),
        first_place: 0,
    };
    let Outcome { planned, .. } = planner
        .start(
            grid,
            goal.base.padded_footprint.clone(),
            ends,
            shared.config.planner,
            cancel.clone(),
        )
        .await
        .unwrap_or_else(|_| Outcome::lost());
    let newest = lock_ignoring_poison(&shared.link)
        .newest()
        .expect("a request is admitted once drive_states arrived");
    if newest.state.odometry_start != at.odometry_start {
        return failed(
            FailureKind::ResourceUnavailable,
            "the base's odometry started over: send the request again",
        );
    }
    let still_placed = control::placement(
        shared,
        goal.frame.map_run(),
        at.odometry_start,
        clock::now_ns(&shared.clock),
    );
    if let Err(not_localized) = still_placed {
        return Ending::Failed(not_localized);
    }
    ending(
        planned,
        start_name,
        goal.frame.name(),
        shared.config.grid.half_side_m(),
    )
}

/// The reason of the cancel of the request of `ctx`.
fn cancel_reason(ctx: &compute_path::GoalContext) -> String {
    ctx.cancel_cause()
        .map(|cause| cause.reason().to_string())
        .unwrap_or_default()
}

/// Plan `goal`, which `entered` `queue`, in its turn and answer it on `ctx`:
/// its path, its failure, or, on a cancel or once a newer request replaced it
/// in the pending slot, a path of no pose. A cancel answers at once; the
/// running request's plan, its search ended at its next check of the cancel,
/// ends before the request in the pending slot runs.
async fn answer(
    ctx: compute_path::GoalContext,
    goal: ComputeGoal,
    shared: Shared,
    planner: Planner,
    queue: ComputeQueue,
    entered: Entered,
) {
    let frame = goal.frame.name().to_owned();
    let timestamp = goal.at.state.timestamp;
    if let Entered::Waits { ticket, mut turn } = entered {
        let left = tokio::select! {
            biased;
            () = ctx.cancel_signal() => {
                queue.leave(ticket, &mut turn);
                Some(cancel_reason(&ctx))
            }
            turned = &mut turn => match turned.expect("the queue hands each waiting request its turn") {
                Turn::Run => None,
                Turn::Replaced => Some(REPLACED_WHILE_WAITING.to_string()),
            },
        };
        if let Some(reason) = left {
            let answered = ctx
                .complete_cancelled(reason, frame, timestamp, Vec::new(), 0.0)
                .await;
            if let Err(e) = answered {
                error!("compute_path's answer: {e}");
            }
            return;
        }
    }
    let cancel = PlanCancel::default();
    let mut planning = pin!(planned_ending(&goal, &shared, &planner, &cancel));
    let ending = tokio::select! {
        biased;
        () = ctx.cancel_signal() => None,
        ending = &mut planning => Some(ending),
    };
    let answered = match ending {
        None => {
            cancel.set();
            let answered = ctx
                .complete_cancelled(cancel_reason(&ctx), frame, timestamp, Vec::new(), 0.0)
                .await;
            planning.await;
            answered
        }
        Some(Ending::Path { poses, length_m }) => {
            let poses = poses
                .into_iter()
                .map(|pose| {
                    let (position, orientation) = position_and_orientation(pose);
                    compute_path::ComputePathResultPosesItem {
                        position,
                        orientation,
                    }
                })
                .collect();
            ctx.complete(frame, timestamp, poses, length_m).await
        }
        Some(Ending::Failed(failure)) => ctx.fail(failure.kind.into(), failure.message).await,
    };
    queue.release();
    if let Err(e) = answered {
        error!("compute_path's answer: {e}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use control_core::positive_finite::PositiveFinite;
    use navigation_core::grid::{Cell, GridGeometry};
    use navigation_core::planner::PlanError;

    use crate::planning::{NoPlan, Path, Refusal};

    fn pose(x: f64, y: f64) -> PlanarPose {
        PlanarPose::new(x, y, 0.0).unwrap()
    }

    fn cell() -> Cell {
        GridGeometry::new(8, 8, PositiveFinite::parse(1.0).unwrap(), [0.0; 2])
            .unwrap()
            .cell_of([0.5, 0.5])
            .unwrap()
    }

    fn refused(error: PlanError, leg: usize) -> Planned {
        Planned::Refused(Refusal {
            error,
            leg,
            place: leg,
            from: pose(0.0, 0.0),
            to: pose(1.5, 2.0),
        })
    }

    fn kind_and_message(ending: Ending) -> (NavigationKind, String) {
        match ending {
            Ending::Failed(failure) => (failure.kind, failure.message),
            path => panic!("{path:?}"),
        }
    }

    // A path answers the request with its poses and its length.
    #[test]
    fn a_path_ends_a_compute_path_with_its_poses_and_its_length() {
        let poses = vec![pose(0.0, 0.0), pose(1.0, 0.0), pose(1.0, 0.5)];
        let path = Path::new(poses.clone()).expect("three poses");
        assert_eq!(
            ending(Planned::Path(path), None, "odom", 2.5),
            Ending::Path {
                poses,
                length_m: 1.5
            }
        );
    }

    // Each refusal of the planner fails the request with its kind, in words
    // that name the pose and say what to send in a request.
    #[test]
    fn each_refusal_of_a_plan_ends_a_compute_path_with_its_kind_naming_the_pose() {
        let (kind, message) = kind_and_message(ending(
            refused(PlanError::StartOccupied(cell()), 0),
            Some(PoseName::Start),
            "odom",
            2.5,
        ));
        assert_eq!(kind, NavigationKind::StartInCollision);
        assert!(
            message.starts_with("start, at x 0 m, y 0 m in odom"),
            "{message}"
        );
        let (kind, message) = kind_and_message(ending(
            refused(PlanError::StartOccupied(cell()), 0),
            None,
            "map",
            2.5,
        ));
        assert_eq!(kind, NavigationKind::StartInCollision);
        assert!(
            message.ends_with("then send the request again"),
            "{message}"
        );
        let (kind, message) = kind_and_message(ending(
            refused(PlanError::GoalOccupied(cell()), 1),
            None,
            "map",
            2.5,
        ));
        assert_eq!(kind, NavigationKind::Unreachable);
        assert!(
            message.starts_with("poses[1], at x 1.5 m, y 2 m in map"),
            "{message}"
        );
        let (kind, message) =
            kind_and_message(ending(refused(PlanError::NoPath, 1), None, "odom", 2.5));
        assert_eq!(kind, NavigationKind::NoPath);
        assert!(
            message.starts_with("no path joins poses[0] to poses[1]"),
            "{message}"
        );
        let (kind, message) = kind_and_message(ending(
            refused(PlanError::GoalOffGrid([1.5, 2.0]), 0),
            None,
            "odom",
            2.5,
        ));
        assert_eq!(kind, NavigationKind::Goal(FailureKind::AttemptFailed));
        assert!(
            message.ends_with("send poses within that reach of the base, or send them in map"),
            "{message}"
        );
    }

    // A plan that could not run fails the request with attempt_failed, in the
    // words of its cause: the grid's, or the lost task's.
    #[test]
    fn each_plan_that_cannot_run_ends_a_compute_path_attempt_failed_in_its_cause_words() {
        let cause = "the grid of the floor waits for describe_base".to_string();
        let not_built = Planned::CouldNotRun(NoPlan::Grid(cause.clone()));
        assert_eq!(
            kind_and_message(ending(not_built, None, "odom", 2.5)),
            (NavigationKind::Goal(FailureKind::AttemptFailed), cause)
        );
        let lost = "the planner's task ended with no plan: send the request again".to_string();
        assert_eq!(
            kind_and_message(ending(Outcome::lost().planned, None, "odom", 2.5)),
            (NavigationKind::Goal(FailureKind::AttemptFailed), lost)
        );
    }

    /// The turn the waiting request `entered` got, none while it waits.
    fn turn_of(entered: &mut Entered) -> Option<Turn> {
        match entered {
            Entered::Waits { turn, .. } => turn.try_recv().ok(),
            Entered::Runs => panic!("a waiting request"),
        }
    }

    // As Nav2's planner server holds the goals of its action: the first
    // request runs, the second waits, a third replaces the second, whose turn
    // ends it replaced, and once the running request's plan ends the third
    // runs; once that one ends too, the next request to enter runs.
    #[test]
    fn one_request_runs_one_waits_and_a_newer_one_replaces_the_waiting_one() {
        let queue = ComputeQueue::default();
        assert!(matches!(queue.enter(), Entered::Runs));
        let mut second = queue.enter();
        assert_eq!(turn_of(&mut second), None);
        let mut third = queue.enter();
        assert_eq!(turn_of(&mut second), Some(Turn::Replaced));
        assert_eq!(turn_of(&mut third), None);
        queue.release();
        assert_eq!(turn_of(&mut third), Some(Turn::Run));
        queue.release();
        assert!(matches!(queue.enter(), Entered::Runs));
    }

    // A waiting request that is cancelled leaves the pending slot, so the
    // running request's end runs none; one cancelled after its turn came hands
    // the turn on to the request that waits after it.
    #[test]
    fn a_cancelled_waiting_request_leaves_the_slot_or_hands_on_its_turn() {
        let queue = ComputeQueue::default();
        assert!(matches!(queue.enter(), Entered::Runs));
        let Entered::Waits { ticket, mut turn } = queue.enter() else {
            panic!("a request waits while one runs")
        };
        queue.leave(ticket, &mut turn);
        queue.release();
        assert!(matches!(queue.enter(), Entered::Runs));
        let Entered::Waits { ticket, mut turn } = queue.enter() else {
            panic!("a request waits while one runs")
        };
        queue.release();
        let mut next = queue.enter();
        queue.leave(ticket, &mut turn);
        assert_eq!(turn_of(&mut next), Some(Turn::Run));
    }
}
