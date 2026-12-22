//! The planner on a task of its own: a navigation asks for a plan from where
//! the base stands through its goals, in the frame it runs in, the plan runs
//! on a blocking thread on the grid as it stood at the ask, and the control
//! loop takes the outcome at the first step after it finished. A compute_path
//! runs its plan through the same [`Planner`] and awaits it. A plan in odom
//! runs on the grid of the floor's occupancy, a compute_path's on a copy of
//! what that grid holds on the square centered on the base ([`PlanSource`]). A
//! plan in map runs as Nav2's global cost map composes its layers: the loaded
//! map's newest grid as the static layer, padded with unknown cells out to the
//! extent its poses were admitted against, the grid of the floor's obstacles
//! projected onto it, and the inflation, composed on the blocking thread, then
//! the keepout filter of the loaded map's zones over it, as Nav2's layered cost
//! map runs its filters after its layers ([`crate::zones`]). A
//! plan still running delays no step of the controller and the stop, and a
//! step asks for no second plan while one runs.
//!
//! The [`Planner`] reports each plan asked of it and each plan's end to the
//! rig that steps the node ([`crate::lockstep`]).
//!
//! A plan the planner refuses fails a navigation and a compute_path with the
//! kind of its refusal ([`Refusal::kind`]). It, and a plan that could not run,
//! are told in the caller's words ([`refusal_message`], [`NoPlan::message`]):
//! the pose by the name its request gives it, and what to send next.
//!
//! The [`Planner`] runs each plan at once, or, [`Planner::gated`], once its
//! [`PlanGate`] lets it start, so a test holds a plan running across as many
//! steps as it likes.

use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use control_core::planar_pose::PlanarPose;
use navigation_core::PaddedFootprint;
use navigation_core::costmap::compose;
use navigation_core::filters::keepout::KeepoutParams;
use navigation_core::goals::Goals;
use navigation_core::grid::{CostGrid, GridGeometry};
use navigation_core::inflation::Inflation;
use navigation_core::obstacles::ObstacleLayer;
use navigation_core::path_geometry::calculate_path_length;
use navigation_core::planner::{LegError, PlanError, PlannerParams, plan_through};
use navigation_core::zones::Zone;
use tokio::sync::oneshot::error::TryRecvError;
use tokio::sync::{OwnedSemaphorePermit, Semaphore, oneshot, watch};

use crate::admission::{PoseName, PoseNames};
use crate::failure::{FailureKind, NavigationKind};
use crate::follow::MAP_FRAME;
use crate::lockstep::{Report, Reporter};
use crate::room_map::{MapGrid, PlanLattice};
use crate::zones::LatticeKeepout;

/// A path the planner found: its poses in the frame its navigation runs in,
/// from the base's cell to the goal, at least one.
#[derive(Clone, Debug, PartialEq)]
pub struct Path(Vec<PlanarPose>);

impl Path {
    /// The path of `poses`; none when they hold no pose.
    pub fn new(poses: Vec<PlanarPose>) -> Option<Self> {
        (!poses.is_empty()).then_some(Self(poses))
    }

    /// The path through `goals`, in their order.
    pub fn through(goals: Goals) -> Self {
        Self(goals.into_poses())
    }

    pub fn poses(&self) -> &[PlanarPose] {
        &self.0
    }

    pub fn into_poses(self) -> Vec<PlanarPose> {
        self.0
    }

    /// The length (m) of the whole path, as nav2_util's
    /// `calculate_path_length` adds it.
    pub fn length(&self) -> f64 {
        calculate_path_length(&self.0, 0)
    }

    /// The gap a follow steers in from the path's pose at `found`, the pose
    /// the path handler found nearest the base, which is never the last of
    /// two or more ([`navigation_core::controller_server::Follow::closest_index`]):
    /// from that pose to the next. It gives the place of the gap's second pose
    /// and the two poses' distance (m), and none past the path's last pose.
    pub fn gap_after(&self, found: usize) -> Option<(usize, f64)> {
        let second = found + 1;
        let next = *self.0.get(second)?;
        Some((second, self.0[found].distance_to(next)))
    }
}

/// The contract's noun for what a caller sent: a goal of an action that moves
/// the base, or a compute_path's request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sent {
    Goal,
    Request,
}

impl fmt::Display for Sent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Goal => "goal",
            Self::Request => "request",
        })
    }
}

/// Why a plan gave neither a path nor a refusal.
#[derive(Clone, Debug, PartialEq)]
pub enum NoPlan {
    /// The plan's grid was not built, for the cause its builder gives: the
    /// planner did not run.
    Grid(String),
    /// The planner's task ended with no outcome.
    Lost,
}

impl NoPlan {
    /// The failure's message for a caller that `sent` a goal or a request.
    pub fn message(&self, sent: Sent) -> String {
        match self {
            Self::Grid(why) => why.clone(),
            Self::Lost => format!("the planner's task ended with no plan: send the {sent} again"),
        }
    }
}

/// A plan the planner refused: its failure, the leg that failed among the
/// goals the plan was asked through, the place of that leg's goal among the
/// poses the caller sent, and the leg's start and goal in the frame the plan
/// ran in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Refusal {
    pub error: PlanError,
    pub leg: usize,
    pub place: usize,
    pub from: PlanarPose,
    pub to: PlanarPose,
}

impl Refusal {
    /// The kind the refused plan fails with: `start_in_collision` for the
    /// first leg's start in collision, `unreachable` for another pose in
    /// collision, `no_path` for a leg that finds no path, and
    /// `attempt_failed` for a pose off the grid the plan ran on and for a
    /// plan cancelled before its search ended.
    pub fn kind(&self) -> NavigationKind {
        match self.error {
            PlanError::StartOccupied(_) if self.leg == 0 => NavigationKind::StartInCollision,
            PlanError::StartOccupied(_) | PlanError::GoalOccupied(_) => NavigationKind::Unreachable,
            PlanError::NoPath => NavigationKind::NoPath,
            PlanError::StartOffGrid(_) | PlanError::GoalOffGrid(_) | PlanError::Cancelled => {
                FailureKind::AttemptFailed.into()
            }
        }
    }
}

/// The message of `refusal` in the caller's words: the pose by the name
/// `names` gives its place, the first leg's start by the name `start` gives
/// it, a compute_path's `start`, or with none the base, its place in meters in
/// `frame`, the frame the plan ran in, and what to send, to a caller that
/// `sent` a goal or a request. `half_side_m` is how far the grid of the floor
/// reaches from the base.
pub fn refusal_message(
    refusal: &Refusal,
    names: PoseNames,
    start: Option<PoseName>,
    sent: Sent,
    frame: &str,
    half_side_m: f64,
) -> String {
    let to = names.at(refusal.place).to_string();
    let from = match (refusal.leg, start) {
        (0, None) => "the base".to_string(),
        (0, Some(start)) => start.to_string(),
        _ => names.at(refusal.place - 1).to_string(),
    };
    let from_the_base = refusal.leg == 0 && start.is_none();
    let at = |pose: PlanarPose| format!("at x {} m, y {} m in {frame}", pose.x(), pose.y());
    let in_map = frame == MAP_FRAME;
    // A plan in map reads the loaded map's keepout zones too.
    let (with, clear_of, around) = if in_map {
        (
            "an obstacle or a keepout zone",
            "every obstacle and keepout zone",
            "the obstacles and the keepout zones",
        )
    } else {
        ("an obstacle", "every obstacle", "the obstacles")
    };
    match refusal.error {
        PlanError::GoalOccupied(_) => format!(
            "{to}, {}, stands in collision with {with}: send {to} clear of {clear_of}",
            at(refusal.to)
        ),
        PlanError::StartOccupied(_) if from_the_base => format!(
            "the base, {}, stands in collision with {with}: move the base clear of {clear_of}, \
             then send the {sent} again",
            at(refusal.from)
        ),
        PlanError::StartOccupied(_) if refusal.leg == 0 => format!(
            "start, {}, stands in collision with {with}: send a start clear of {clear_of}, or \
             leave start out to plan from the base",
            at(refusal.from)
        ),
        PlanError::StartOccupied(_) => format!(
            "{from}, {}, stands in collision with {with}: send {from} clear of {clear_of}",
            at(refusal.from)
        ),
        PlanError::NoPath if from_the_base => format!(
            "no path joins the base to {to} around {around}: send {to} where the base can reach \
             it"
        ),
        PlanError::NoPath => format!(
            "no path joins {from} to {to} around {around}: send {to} where the base can reach it \
             from {from}"
        ),
        PlanError::StartOffGrid(_) if from_the_base && in_map => format!(
            "the base, {}, lies outside the grid the plan ran on: move the base inside the loaded \
             map, then send the {sent} again",
            at(refusal.from)
        ),
        PlanError::StartOffGrid(_) if from_the_base => format!(
            "the base, {}, lies outside the grid the plan ran on: send the {sent} again",
            at(refusal.from)
        ),
        PlanError::StartOffGrid(_) => {
            off_grid(&from, at(refusal.from), names, sent, in_map, half_side_m)
        }
        PlanError::GoalOffGrid(_) => {
            off_grid(&to, at(refusal.to), names, sent, in_map, half_side_m)
        }
        PlanError::Cancelled => {
            format!("the plan was cancelled before its search ended: send the {sent} again")
        }
    }
}

/// The message of a pose `name` that lies off the grid its plan ran on, `at`
/// its place.
fn off_grid(
    name: &str,
    at: String,
    names: PoseNames,
    sent: Sent,
    in_map: bool,
    half_side_m: f64,
) -> String {
    if in_map {
        return format!(
            "{name}, {at}, lies outside the grid the plan ran on: send {name} inside the loaded map"
        );
    }
    let advice = match (sent, names) {
        (Sent::Request, _) => "send poses within that reach of the base, or send them in map",
        (Sent::Goal, PoseNames::Target) => {
            "send a target that stays within that reach of the base as it drives, or send it in map"
        }
        (Sent::Goal, PoseNames::Poses) => {
            "send poses that stay within that reach of the base as it drives, or send them in map"
        }
    };
    format!(
        "{name}, {at}, lies outside the grid of the floor, which reaches {half_side_m} m from the \
         base: {advice}"
    )
}

/// What a plan found.
#[derive(Clone, Debug, PartialEq)]
pub enum Planned {
    Path(Path),
    /// The planner found no path.
    Refused(Refusal),
    /// No plan ran to an outcome.
    CouldNotRun(NoPlan),
}

/// A navigation's ask for a plan: its number, the start and the goals left in
/// the frame the navigation runs in, and the place of the first of those
/// goals among the poses the caller sent.
#[derive(Clone, Debug, PartialEq)]
pub struct PlanRequest {
    pub id: u64,
    pub start: PlanarPose,
    pub goals: Goals,
    pub first_place: usize,
}

/// The layers of a plan of a navigation in map: the lattice that holds the
/// extent its goal was admitted against, the loaded map's newest grid as the
/// static layer, none while it has no cell, the grid of the floor's obstacles
/// projected onto the lattice, the inflation, and the loaded map's zones with
/// the keepout filter's override and where the robot frame's origin stands in
/// map, which decides it.
pub struct MapLayers {
    pub lattice: PlanLattice,
    pub map: Option<Arc<MapGrid>>,
    pub obstacles: ObstacleLayer,
    pub inflation: Inflation,
    pub zones: Arc<[Zone]>,
    pub keepout: KeepoutParams,
    pub robot_in_map: [f64; 2],
}

/// The costs of a plan: the grid the planner reads, and for a plan in map the
/// grid composed of its layers before the keepout filter ran over it.
pub(crate) struct PlanCosts {
    pub read: Arc<CostGrid>,
    pub composed_in_map: Option<Arc<CostGrid>>,
}

impl MapLayers {
    /// The cost grid of the layers, composed as Nav2's global cost map
    /// composes a static, an obstacle and an inflation layer, and that grid
    /// with the keepout filter of the zones run over it.
    fn composed(&self) -> Result<PlanCosts, String> {
        let saved = self
            .map
            .as_deref()
            .map(|map| self.lattice.static_layer(map))
            .transpose()
            .map_err(|e| format!("the loaded map's grid on the plan's grid: {e}"))?;
        let composed = compose(saved.as_ref(), &self.obstacles, Some(&self.inflation))
            .map(Arc::new)
            .map_err(|e| format!("the plan's grid: {e}"))?;
        let keepout = LatticeKeepout::of(
            self.keepout,
            self.lattice.geometry,
            &self.zones,
            self.robot_in_map,
        )?;
        let filtered = match keepout {
            Some(keepout) => Arc::new(keepout.filtered(&composed)),
            None => Arc::clone(&composed),
        };
        Ok(PlanCosts {
            read: filtered,
            composed_in_map: Some(composed),
        })
    }
}

/// What a plan reads of the grid of the floor: its occupancy in odom, for a
/// plan in odom, and its obstacles on a grid in map, for a plan in map.
pub trait PlanSource {
    /// The grid of the floor's occupancy, or why it gives none.
    fn floor(&self) -> Result<Arc<CostGrid>, String>;

    /// The obstacles the grid of the floor holds on a grid of `geometry` in
    /// map, odom placed in map at `map_from_odom`, or why it gives none.
    fn obstacles_on(
        &self,
        map_from_odom: PlanarPose,
        geometry: GridGeometry,
    ) -> Result<ObstacleLayer, String>;
}

/// The grid a plan runs on.
pub enum PlanGrid {
    /// The grid of the floor's occupancy in odom, for a navigation in odom.
    Floor(Arc<CostGrid>),
    /// The layers of a navigation in map, composed on the planner's thread.
    Map(Box<MapLayers>),
}

impl PlanGrid {
    /// The costs of the plan, or why it gives none.
    pub(crate) fn costs(self) -> Result<PlanCosts, String> {
        match self {
            Self::Floor(grid) => Ok(PlanCosts {
                read: grid,
                composed_in_map: None,
            }),
            Self::Map(layers) => layers.composed(),
        }
    }
}

/// A plan that finished: the number of its ask, what it found, and, for a
/// plan of a navigation in map, the grid in map it ran on, composed of its
/// layers before the keepout filter, which, with the newest zones filtered
/// over it, judges the poses of the path it found off the grid of the floor.
#[derive(Clone, Debug, PartialEq)]
pub struct PlanDone {
    pub id: u64,
    pub planned: Planned,
    pub map_grid: Option<Arc<CostGrid>>,
}

/// What a plan's task hands its caller: what the plan found, and the grid in
/// map it ran on for a plan in map.
pub(crate) struct Outcome {
    pub planned: Planned,
    pub map_grid: Option<Arc<CostGrid>>,
}

impl Outcome {
    /// The outcome of a plan whose grid was not built for `why`.
    fn grid_not_built(why: String) -> Self {
        Self {
            planned: Planned::CouldNotRun(NoPlan::Grid(why)),
            map_grid: None,
        }
    }

    /// The outcome of a plan whose task ended with no outcome.
    pub(crate) fn lost() -> Self {
        Self {
            planned: Planned::CouldNotRun(NoPlan::Lost),
            map_grid: None,
        }
    }
}

/// Where a plan runs from and through: its start, the goals it passes in
/// their order, and the place of the first of them among the poses the caller
/// sent.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PlanEnds {
    pub start: PlanarPose,
    pub goals: Goals,
    pub first_place: usize,
}

/// The cancel of one plan, which its search reads once every
/// `terminal_checking_interval` iterations, as Nav2's planner server hands
/// Smac its request's cancel checker (nav2_planner src/planner_server.cpp:
/// 398-400): once set, the search ends at its next check and the plan is
/// refused with [`PlanError::Cancelled`].
#[derive(Clone, Debug, Default)]
pub struct PlanCancel(Arc<AtomicBool>);

impl PlanCancel {
    /// Cancel the plan.
    pub fn set(&self) {
        self.0.store(true, Ordering::Relaxed);
    }

    /// Whether the plan is cancelled.
    pub fn is_set(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }
}

/// The plan from `start` through `goals` on `grid`, for a base of
/// `footprint`, its search ended once `cancel` is set: what it found, and for
/// a plan in map the grid it ran on. `first_place` is the place of the first
/// of `goals` among the poses the caller sent.
pub(crate) fn planned(
    grid: PlanGrid,
    footprint: &PaddedFootprint,
    start: PlanarPose,
    goals: &Goals,
    first_place: usize,
    params: &PlannerParams,
    cancel: &PlanCancel,
) -> Outcome {
    let PlanCosts {
        read: costs,
        composed_in_map: map_grid,
    } = match grid.costs() {
        Ok(costs) => costs,
        Err(why) => return Outcome::grid_not_built(why),
    };
    let planned = match plan_through(&costs, footprint, start, goals, params, &|| cancel.is_set()) {
        Ok(poses) => Planned::Path(Path::new(poses).expect("the planner's path holds a pose")),
        Err(LegError { leg, error }) => Planned::Refused(Refusal {
            error,
            leg,
            place: first_place + leg,
            from: leg
                .checked_sub(1)
                .map_or(start, |before| goals.poses()[before]),
            to: goals.poses()[leg],
        }),
    };
    Outcome { planned, map_grid }
}

/// The gate a gated planner waits at before each plan: each permit lets one
/// plan start. It counts the plans asked of the planner, and the plans that
/// ended at their cancel.
#[derive(Clone, Debug)]
pub struct PlanGate {
    permits: Arc<Semaphore>,
    asked: Arc<watch::Sender<usize>>,
    cancelled: Arc<watch::Sender<usize>>,
}

impl PlanGate {
    /// Let `plans` more plans start.
    pub fn release(&self, plans: usize) {
        self.permits.add_permits(plans);
    }

    /// How many plans were asked of the planner, each counted when its
    /// caller asks it.
    pub fn asked(&self) -> usize {
        *self.asked.borrow()
    }

    /// Waits until `count` plans were asked of the planner.
    pub async fn asked_reaches(&self, count: usize) {
        self.asked
            .subscribe()
            .wait_for(|&asked| asked >= count)
            .await
            .expect("the gate holds the count's sender");
    }

    /// How many plans ended at their cancel, refused with
    /// [`PlanError::Cancelled`], each counted before its outcome reaches its
    /// caller.
    pub fn cancelled(&self) -> usize {
        *self.cancelled.borrow()
    }

    fn count_asked(&self) {
        self.asked.send_modify(|asked| *asked += 1);
    }

    /// Counts the plan that found `planned` when its search ended at its
    /// cancel.
    fn count_ended(&self, planned: &Planned) {
        if let Planned::Refused(Refusal {
            error: PlanError::Cancelled,
            ..
        }) = planned
        {
            self.cancelled.send_modify(|cancelled| *cancelled += 1);
        }
    }
}

/// How the node runs its plans: at once, or each once its gate lets it. It
/// reports each plan asked of it, and each plan's end, to the rig that steps
/// the node.
#[derive(Clone, Debug, Default)]
pub struct Planner {
    gate: Option<PlanGate>,
    reporter: Reporter,
}

impl Planner {
    /// A planner whose plans wait at the gate it gives, which lets none start
    /// until it is released.
    pub fn gated() -> (Self, PlanGate) {
        let gate = PlanGate {
            permits: Arc::new(Semaphore::new(0)),
            asked: Arc::new(watch::Sender::new(0)),
            cancelled: Arc::new(watch::Sender::new(0)),
        };
        (
            Self {
                gate: Some(gate.clone()),
                reporter: Reporter::default(),
            },
            gate,
        )
    }

    /// This planner, reporting to `reporter`.
    pub(crate) fn reporting_to(self, reporter: Reporter) -> Self {
        Self { reporter, ..self }
    }

    /// Counts a plan asked: on the gate of a gated planner, and to the rig
    /// that steps the node.
    fn count_asked(&self) {
        if let Some(gate) = &self.gate {
            gate.count_asked();
        }
        self.reporter.report(|| Report::PlanAsked);
    }

    /// Start the plan through `ends` for a base of `footprint`, on the grid
    /// that `grid` builds, its search ended once `cancel` is set: counted as
    /// asked at once, then run on a task of its own, on a blocking thread once
    /// a gated planner's gate lets it start. The receiver gives what the plan
    /// found, and closes with nothing when the plan's task ended with no
    /// outcome. The plan's end is reported once its outcome is sent.
    pub(crate) fn start(
        &self,
        grid: impl FnOnce() -> Result<PlanGrid, String> + Send + 'static,
        footprint: PaddedFootprint,
        ends: PlanEnds,
        params: PlannerParams,
        cancel: PlanCancel,
    ) -> oneshot::Receiver<Outcome> {
        self.count_asked();
        let (sender, outcome) = oneshot::channel();
        let gate = self.gate.clone();
        let reporter = self.reporter.clone();
        tokio::spawn(async move {
            let let_start = match &gate {
                Some(gate) => Arc::clone(&gate.permits)
                    .acquire_owned()
                    .await
                    .map(OwnedSemaphorePermit::forget),
                None => Ok(()),
            };
            if let_start.is_ok() {
                let found = tokio::task::spawn_blocking(move || match grid() {
                    Ok(grid) => planned(
                        grid,
                        &footprint,
                        ends.start,
                        &ends.goals,
                        ends.first_place,
                        &params,
                        &cancel,
                    ),
                    Err(why) => Outcome::grid_not_built(why),
                })
                .await;
                if let Ok(found) = found {
                    if let Some(gate) = &gate {
                        gate.count_ended(&found.planned);
                    }
                    let _ = sender.send(found);
                }
            }
            reporter.report(|| Report::PlanEnded);
        });
        outcome
    }

    /// A plan asked and ended at once, its grid not built for `why`.
    fn refused(&self, why: String) -> oneshot::Receiver<Outcome> {
        self.count_asked();
        let (sender, outcome) = oneshot::channel();
        let _ = sender.send(Outcome::grid_not_built(why));
        self.reporter.report(|| Report::PlanEnded);
        outcome
    }
}

/// The plan of the navigation in flight while one runs, and its cancel.
struct Pending {
    id: u64,
    outcome: oneshot::Receiver<Outcome>,
    cancel: PlanCancel,
}

/// The control loop's planning: the planner, its settings, and the plan
/// running.
pub struct Planning {
    planner: Planner,
    params: PlannerParams,
    pending: Option<Pending>,
}

impl Planning {
    /// The planning of `planner` with `params`.
    pub fn new(planner: Planner, params: PlannerParams) -> Self {
        Self {
            planner,
            params,
            pending: None,
        }
    }

    /// Start the plan of `request` on `grid` for a base of `footprint`, in
    /// place of a plan that still runs, which is cancelled and whose outcome
    /// no step takes.
    pub fn start(&mut self, request: PlanRequest, grid: PlanGrid, footprint: PaddedFootprint) {
        self.forget();
        let cancel = PlanCancel::default();
        let ends = PlanEnds {
            start: request.start,
            goals: request.goals,
            first_place: request.first_place,
        };
        let outcome = self.planner.start(
            move || Ok(grid),
            footprint,
            ends,
            self.params,
            cancel.clone(),
        );
        self.pending = Some(Pending {
            id: request.id,
            outcome,
            cancel,
        });
    }

    /// Finish the plan of `request` at once, its grid not built for `why`, in
    /// place of a plan that still runs, which is cancelled and whose outcome
    /// no step takes.
    pub fn refuse(&mut self, request: PlanRequest, why: String) {
        self.forget();
        self.pending = Some(Pending {
            id: request.id,
            outcome: self.planner.refused(why),
            cancel: PlanCancel::default(),
        });
    }

    /// The plan that finished since the step before, if one did.
    pub fn finished(&mut self) -> Option<PlanDone> {
        let pending = self.pending.as_mut()?;
        let Outcome { planned, map_grid } = match pending.outcome.try_recv() {
            Err(TryRecvError::Empty) => return None,
            Err(TryRecvError::Closed) => Outcome::lost(),
            Ok(outcome) => outcome,
        };
        let id = pending.id;
        self.pending = None;
        Some(PlanDone {
            id,
            planned,
            map_grid,
        })
    }

    /// Forget the plan running: it is cancelled, and no step takes its
    /// outcome.
    pub fn forget(&mut self) {
        if let Some(pending) = self.pending.take() {
            pending.cancel.set();
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    use std::future::Future;
    use std::task::{Context, Waker};
    use std::time::{Duration, SystemTime};

    use control_core::positive_finite::PositiveFinite;
    use navigation_core::grid::{Cell, FREE, GridGeometry, LETHAL};
    use navigation_core::saved_grid::MapExtent;
    use peppygen::consumed_topics::room_map::map_grids;

    use crate::base::tests::base;
    use crate::config::tests::config;
    use crate::follow::MAP_FRAME;
    use crate::grid::tests::grid;
    use crate::lockstep::Lockstep;
    use crate::room_map::{LoadedGrid, MapLoad, MapRun};

    // A path holds at least one pose.
    #[test]
    fn a_path_holds_a_pose() {
        assert_eq!(Path::new(Vec::new()), None);
        let one = vec![PlanarPose::IDENTITY];
        assert_eq!(Path::new(one.clone()).map(Path::into_poses), Some(one));
    }

    fn request(id: u64) -> PlanRequest {
        PlanRequest {
            id,
            start: PlanarPose::IDENTITY,
            goals: Goals::one(PlanarPose::new(1.0, 0.0, 0.0).expect("a goal")),
            first_place: 0,
        }
    }

    /// The outcome of the plan running, once its task sends it.
    async fn outcome(planning: &mut Planning) -> Outcome {
        let pending = planning.pending.as_mut().expect("a plan runs");
        (&mut pending.outcome)
            .await
            .expect("the plan's task sends its outcome")
    }

    // A gated plan stays unfinished at every step until its gate lets
    // it start, and then finishes with the path of its ask; the gate counts
    // it asked, and a plan on the grid of the floor hands back no grid in map.
    // The plan is reported asked at once, and ended once its outcome is sent.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_gated_plan_finishes_only_once_released() {
        let (planner, gate) = Planner::gated();
        let (lockstep, mut rig) = Lockstep::paired();
        let planner = planner.reporting_to(lockstep.reporter.clone());
        let mut planning = Planning::new(planner, config().planner);
        let occupancy = grid().occupancy().expect("an occupancy");
        planning.start(
            request(7),
            PlanGrid::Floor(occupancy),
            base(1.0).padded_footprint,
        );
        assert_eq!(gate.asked(), 1);
        assert_eq!(rig.try_next_report(), Some(Report::PlanAsked));
        for _ in 0..10 {
            tokio::task::yield_now().await;
            assert_eq!(planning.finished(), None, "the gate holds the plan");
        }
        assert_eq!(rig.try_next_report(), None, "a held plan has not ended");
        gate.release(1);
        let ended = tokio::time::timeout(Duration::from_secs(30), rig.next_report())
            .await
            .expect("the released plan ends");
        assert_eq!(ended, Some(Report::PlanEnded));
        let Outcome { planned, map_grid } = planning
            .pending
            .as_mut()
            .expect("a plan runs")
            .outcome
            .try_recv()
            .expect("the outcome is sent before the plan's end is reported");
        assert!(map_grid.is_none());
        let Planned::Path(path) = planned else {
            panic!("a path on an empty grid");
        };
        assert!(
            path.poses()
                .last()
                .is_some_and(|end| (end.x() - 1.0).abs() < 0.05)
        );
    }

    // A plan started in place of another leaves the other's outcome untaken.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_new_plan_replaces_the_one_running() {
        let (planner, gate) = Planner::gated();
        let mut planning = Planning::new(planner, config().planner);
        let occupancy = grid().occupancy().expect("an occupancy");
        planning.start(
            request(1),
            PlanGrid::Floor(occupancy.clone()),
            base(1.0).padded_footprint,
        );
        planning.start(
            request(2),
            PlanGrid::Floor(occupancy),
            base(1.0).padded_footprint,
        );
        assert_eq!(planning.pending.as_ref().map(|pending| pending.id), Some(2));
        assert_eq!(gate.asked(), 2);
        gate.release(2);
        assert!(matches!(
            outcome(&mut planning).await.planned,
            Planned::Path(_)
        ));
    }

    /// The cancel of the plan running.
    fn running_cancel(planning: &Planning) -> PlanCancel {
        planning
            .pending
            .as_ref()
            .map(|pending| pending.cancel.clone())
            .expect("a plan runs")
    }

    // A plan that a newer one replaces, and a plan the planning forgets as its
    // navigation ends, are cancelled, so each search ends at its next check of
    // the cancel, as Nav2's tree halts ComputePathThroughPoses when its
    // navigation ends, which cancels the node's goal (nav2_behavior_tree
    // include/nav2_behavior_tree/bt_action_node.hpp:398-399); the newer plan
    // runs on uncancelled.
    #[tokio::test]
    async fn a_replaced_or_forgotten_plan_is_cancelled() {
        let (planner, _gate) = Planner::gated();
        let mut planning = Planning::new(planner, config().planner);
        let occupancy = grid().occupancy().expect("an occupancy");
        let footprint = base(1.0).padded_footprint;
        planning.start(
            request(1),
            PlanGrid::Floor(occupancy.clone()),
            footprint.clone(),
        );
        let first = running_cancel(&planning);
        planning.start(request(2), PlanGrid::Floor(occupancy), footprint);
        let second = running_cancel(&planning);
        assert!(first.is_set() && !second.is_set());
        planning.forget();
        assert!(second.is_set());
    }

    // A plan whose cancel is set before its search starts is refused
    // cancelled, at its first leg, with attempt_failed and words that say to
    // send the request again.
    #[test]
    fn a_cancelled_plan_is_refused_cancelled() {
        let cancel = PlanCancel::default();
        cancel.set();
        let goals = Goals::one(pose(3.5, 0.5));
        let refused = planned(
            PlanGrid::Floor(Arc::new(cells(&[]))),
            &base(1.0).padded_footprint,
            pose(0.5, 0.5),
            &goals,
            0,
            &config().planner,
            &cancel,
        )
        .planned;
        let Planned::Refused(refusal) = refused else {
            panic!("{refused:?}")
        };
        assert_eq!((refusal.error, refusal.leg), (PlanError::Cancelled, 0));
        assert_eq!(refusal.kind(), FailureKind::AttemptFailed.into());
        let message = refusal_message(&refusal, PoseNames::Poses, None, Sent::Request, "odom", 2.5);
        assert_eq!(
            message,
            "the plan was cancelled before its search ended: send the request again"
        );
    }

    /// A map 4 m by 3 m of 0.05 m cells from map's origin, a wall across it from
    /// x 1.9 m to 2.1 m up to y 1.8 m, and a doorway above.
    fn walled_map() -> Arc<MapGrid> {
        let cells = (0..60)
            .flat_map(|y| (0..80).map(move |x| (x, y)))
            .map(|(x, y)| {
                if (38..42).contains(&x) && y < 36 {
                    100
                } else {
                    0
                }
            })
            .collect();
        let message = map_grids::Message {
            frame: MAP_FRAME.to_string(),
            timestamp: SystemTime::UNIX_EPOCH,
            map_name: "lab".to_string(),
            map_load_timestamp: SystemTime::UNIX_EPOCH,
            cell_size_m: 0.05,
            extent: Some([0.0, 4.0, 0.0, 3.0]),
            columns: 80,
            rows: 60,
            cells,
            keepout_zones: Vec::new(),
            speed_zones: Vec::new(),
        };
        LoadedGrid::parse(message)
            .expect("a map's grid")
            .grid
            .expect("a grid of cells")
    }

    /// The layers of a plan in map on [`walled_map`] admitted against its
    /// extent, over the tests' grid of the floor placed at map's origin, with
    /// `zones`, the robot frame's origin at (0.5, 0.5) in map.
    pub(crate) fn walled_layers(zones: Vec<Zone>) -> MapLayers {
        let map = walled_map();
        let run = MapRun {
            admitted_after: 0,
            load: MapLoad {
                map_name: "lab".to_string(),
                loaded_at: SystemTime::UNIX_EPOCH,
            },
            extent: MapExtent::parse([0.0, 4.0, 0.0, 3.0]).unwrap(),
            cell_size_m: PositiveFinite::parse(0.05).unwrap(),
        };
        let lattice = run.plan_lattice(Some(&map)).expect("a lattice");
        let obstacles = grid()
            .obstacles_on(PlanarPose::IDENTITY, lattice.geometry)
            .expect("the obstacles");
        MapLayers {
            lattice,
            map: Some(map),
            obstacles,
            inflation: base(1.0).inflation,
            zones: zones.into(),
            keepout: config().zones.keepout,
            robot_in_map: [0.5, 0.5],
        }
    }

    // A plan of a navigation in map runs on the loaded map's grid, padded out to
    // the extent the goal was admitted against, over the grid of the floor's
    // obstacles: its path goes around the map's wall, through the doorway, and
    // it hands back that grid, on the plan's lattice.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_plan_in_map_goes_around_a_wall_the_map_holds() {
        let layers = walled_layers(Vec::new());
        let geometry = layers.lattice.geometry;
        let mut planning = Planning::new(Planner::default(), config().planner);
        let across = PlanRequest {
            id: 4,
            start: PlanarPose::new(0.5, 0.5, 0.0).unwrap(),
            goals: Goals::one(PlanarPose::new(3.5, 0.5, 0.0).unwrap()),
            first_place: 0,
        };
        planning.start(
            across,
            PlanGrid::Map(Box::new(layers)),
            base(1.0).padded_footprint,
        );
        let Outcome { planned, map_grid } = outcome(&mut planning).await;
        assert_eq!(
            map_grid.map(|grid| grid.geometry()),
            Some(geometry),
            "the plan hands back the grid in map it ran on"
        );
        let Planned::Path(path) = planned else {
            panic!("a path through the doorway");
        };
        let at_the_wall: Vec<&PlanarPose> = path
            .poses()
            .iter()
            .filter(|pose| (1.9..=2.1).contains(&pose.x()))
            .collect();
        assert!(
            !at_the_wall.is_empty() && at_the_wall.iter().all(|pose| pose.y() > 1.8),
            "{at_the_wall:?}"
        );
    }

    // A plan whose grid the control loop could not build finishes at once,
    // refused with the reason.
    #[test]
    fn a_plan_whose_grid_was_not_built_finishes_refused() {
        let (lockstep, mut rig) = Lockstep::paired();
        let planner = Planner::default().reporting_to(lockstep.reporter.clone());
        let mut planning = Planning::new(planner, config().planner);
        planning.refuse(request(3), "the extent spans too many cells".to_string());
        assert_eq!(rig.try_next_report(), Some(Report::PlanAsked));
        assert_eq!(rig.try_next_report(), Some(Report::PlanEnded));
        assert_eq!(
            planning.finished(),
            Some(PlanDone {
                id: 3,
                planned: Planned::CouldNotRun(NoPlan::Grid(
                    "the extent spans too many cells".to_string(),
                )),
                map_grid: None,
            })
        );
    }

    /// A free grid of 8 by 8 cells of 1 m from the origin, with `lethal` cells occupied.
    fn cells(lethal: &[[f64; 2]]) -> CostGrid {
        let geometry =
            GridGeometry::new(8, 8, PositiveFinite::parse(1.0).unwrap(), [0.0; 2]).unwrap();
        let occupied: Vec<Cell> = lethal
            .iter()
            .map(|&point| geometry.cell_of(point).expect("a point on the grid"))
            .collect();
        let costs = geometry
            .cells()
            .map(|cell| {
                if occupied.contains(&cell) {
                    LETHAL
                } else {
                    FREE
                }
            })
            .collect();
        CostGrid::from_costs(geometry, costs).expect("a cost a cell")
    }

    fn pose(x: f64, y: f64) -> PlanarPose {
        PlanarPose::new(x, y, 0.0).unwrap()
    }

    // The gap a follow steers in runs from the pose the path handler found to
    // the next; the path's last pose has no gap after it, and a path of one
    // pose none at all. A path is as long as its steps.
    #[test]
    fn the_gap_after_a_pose_runs_to_the_next() {
        let path = Path::new(vec![
            pose(0.0, 0.0),
            pose(1.0, 0.0),
            pose(2.5, 0.0),
            pose(3.0, 0.0),
        ])
        .expect("four poses");
        assert_eq!(path.gap_after(0), Some((1, 1.0)));
        assert_eq!(path.gap_after(1), Some((2, 1.5)));
        assert_eq!(path.gap_after(2), Some((3, 0.5)));
        assert_eq!(path.gap_after(3), None);
        assert_eq!(path.length(), 3.0);
        let one = Path::new(vec![pose(1.0, 0.0)]).expect("one pose");
        assert_eq!(one.gap_after(0), None);
    }

    // A plan through goals that the planner refuses gives the leg that failed,
    // the place of that leg's goal among the poses the caller sent, and the
    // leg's start and goal: the plan's start for the first leg, and the goal
    // before for a later one.
    #[test]
    fn a_refused_plan_gives_its_leg_its_place_and_its_poses() {
        let (start, first, second) = (pose(0.5, 0.5), pose(3.5, 0.5), pose(6.5, 6.5));
        let goals = Goals::new(vec![first, second]).expect("two goals");
        let through = |lethal: &[[f64; 2]]| {
            planned(
                PlanGrid::Floor(Arc::new(cells(lethal))),
                &base(1.0).padded_footprint,
                start,
                &goals,
                2,
                &config().planner,
                &PlanCancel::default(),
            )
            .planned
        };
        let cell = |point: [f64; 2]| cells(&[]).geometry().cell_of(point).unwrap();
        assert_eq!(
            through(&[[6.5, 6.5]]),
            Planned::Refused(Refusal {
                error: PlanError::GoalOccupied(cell([6.5, 6.5])),
                leg: 1,
                place: 3,
                from: first,
                to: second,
            })
        );
        assert_eq!(
            through(&[[0.5, 0.5]]),
            Planned::Refused(Refusal {
                error: PlanError::StartOccupied(cell([0.5, 0.5])),
                leg: 0,
                place: 2,
                from: start,
                to: first,
            })
        );
        assert!(matches!(through(&[]), Planned::Path(_)));
    }

    // A refused plan fails with start_in_collision for the first leg's start
    // in collision, unreachable for another pose in collision, no_path for a
    // leg that finds no path, and attempt_failed for a pose off the grid.
    #[test]
    fn a_refused_plan_fails_with_the_kind_of_its_refusal() {
        let cell = cells(&[]).geometry().cell_of([0.5, 0.5]).unwrap();
        let kind = |error, leg| {
            Refusal {
                error,
                leg,
                place: leg,
                from: pose(0.0, 0.0),
                to: pose(1.5, 2.0),
            }
            .kind()
        };
        let off_grid = NavigationKind::Goal(FailureKind::AttemptFailed);
        assert_eq!(
            kind(PlanError::StartOccupied(cell), 0),
            NavigationKind::StartInCollision
        );
        assert_eq!(
            kind(PlanError::StartOccupied(cell), 1),
            NavigationKind::Unreachable
        );
        for leg in [0, 1] {
            assert_eq!(
                kind(PlanError::GoalOccupied(cell), leg),
                NavigationKind::Unreachable
            );
            assert_eq!(kind(PlanError::NoPath, leg), NavigationKind::NoPath);
            assert_eq!(kind(PlanError::StartOffGrid([0.0, 0.0]), leg), off_grid);
            assert_eq!(kind(PlanError::GoalOffGrid([1.5, 2.0]), leg), off_grid);
        }
    }

    // Each failure of a plan reaches the caller in its own words: the pose by
    // its name, its place in meters in the frame the plan ran in, and what to
    // send.
    #[test]
    fn a_refusals_message_names_the_pose_its_place_and_what_to_send() {
        let cell = cells(&[]).geometry().cell_of([0.5, 0.5]).unwrap();
        let refusal = |error, leg, place| Refusal {
            error,
            leg,
            place,
            from: pose(0.0, 0.0),
            to: pose(1.5, 2.0),
        };
        let message = |refusal: Refusal, names, start, sent, frame| {
            refusal_message(&refusal, names, start, sent, frame, 2.5)
        };
        use PoseNames::{Poses, Target};
        use Sent::{Goal, Request};
        // The first leg starts at the base, or at a compute_path's start.
        const BASE: Option<PoseName> = None;
        const START: Option<PoseName> = Some(PoseName::Start);
        let occupied = refusal(PlanError::GoalOccupied(cell), 0, 2);
        assert_eq!(
            message(occupied, Poses, BASE, Goal, "map"),
            "poses[2], at x 1.5 m, y 2 m in map, stands in collision with an obstacle or a \
             keepout zone: send poses[2] clear of every obstacle and keepout zone"
        );
        assert_eq!(
            message(refusal(PlanError::NoPath, 1, 3), Poses, BASE, Goal, "map"),
            "no path joins poses[2] to poses[3] around the obstacles and the keepout zones: send \
             poses[3] where the base can reach it from poses[2]"
        );
        assert_eq!(
            message(occupied, Target, BASE, Goal, "odom"),
            "the target, at x 1.5 m, y 2 m in odom, stands in collision with an obstacle: send \
             the target clear of every obstacle"
        );
        let start_occupied = refusal(PlanError::StartOccupied(cell), 0, 0);
        assert_eq!(
            message(start_occupied, Target, BASE, Goal, "odom"),
            "the base, at x 0 m, y 0 m in odom, stands in collision with an obstacle: move the \
             base clear of every obstacle, then send the goal again"
        );
        assert_eq!(
            message(start_occupied, Poses, START, Request, "odom"),
            "start, at x 0 m, y 0 m in odom, stands in collision with an obstacle: send a start \
             clear of every obstacle, or leave start out to plan from the base"
        );
        // A later leg starts at the pose before its goal.
        assert_eq!(
            message(
                refusal(PlanError::StartOccupied(cell), 1, 3),
                Poses,
                BASE,
                Goal,
                "odom"
            ),
            "poses[2], at x 0 m, y 0 m in odom, stands in collision with an obstacle: send \
             poses[2] clear of every obstacle"
        );
        // The first leg of a plan asked after two poses were dropped starts at the base.
        assert_eq!(
            message(refusal(PlanError::NoPath, 0, 2), Poses, BASE, Goal, "odom"),
            "no path joins the base to poses[2] around the obstacles: send poses[2] where the \
             base can reach it"
        );
        assert_eq!(
            message(refusal(PlanError::NoPath, 1, 3), Poses, BASE, Goal, "odom"),
            "no path joins poses[2] to poses[3] around the obstacles: send poses[3] where the \
             base can reach it from poses[2]"
        );
        assert_eq!(
            message(
                refusal(PlanError::NoPath, 0, 0),
                Poses,
                START,
                Request,
                "odom"
            ),
            "no path joins start to poses[0] around the obstacles: send poses[0] where the base \
             can reach it from start"
        );
        let off_grid = refusal(PlanError::GoalOffGrid([1.5, 2.0]), 1, 1);
        assert_eq!(
            message(off_grid, Poses, BASE, Goal, "odom"),
            "poses[1], at x 1.5 m, y 2 m in odom, lies outside the grid of the floor, which \
             reaches 2.5 m from the base: send poses that stay within that reach of the base as \
             it drives, or send them in map"
        );
        assert_eq!(
            message(off_grid, Target, BASE, Goal, "odom"),
            "the target, at x 1.5 m, y 2 m in odom, lies outside the grid of the floor, which \
             reaches 2.5 m from the base: send a target that stays within that reach of the base \
             as it drives, or send it in map"
        );
        assert_eq!(
            message(off_grid, Poses, START, Request, "odom"),
            "poses[1], at x 1.5 m, y 2 m in odom, lies outside the grid of the floor, which \
             reaches 2.5 m from the base: send poses within that reach of the base, or send them \
             in map"
        );
        assert_eq!(
            message(off_grid, Poses, BASE, Goal, "map"),
            "poses[1], at x 1.5 m, y 2 m in map, lies outside the grid the plan ran on: send \
             poses[1] inside the loaded map"
        );
        let base_off_grid = refusal(PlanError::StartOffGrid([0.0, 0.0]), 0, 0);
        assert_eq!(
            message(base_off_grid, Poses, BASE, Request, "map"),
            "the base, at x 0 m, y 0 m in map, lies outside the grid the plan ran on: move the \
             base inside the loaded map, then send the request again"
        );
        assert_eq!(
            message(base_off_grid, Poses, BASE, Goal, "odom"),
            "the base, at x 0 m, y 0 m in odom, lies outside the grid the plan ran on: send the \
             goal again"
        );
    }

    // A plan that could not run gives its cause: the grid's own, or the lost
    // task's with what to send.
    #[test]
    fn a_plan_that_could_not_run_gives_its_cause() {
        assert_eq!(
            NoPlan::Lost.message(Sent::Goal),
            "the planner's task ended with no plan: send the goal again"
        );
        assert_eq!(
            NoPlan::Lost.message(Sent::Request),
            "the planner's task ended with no plan: send the request again"
        );
        let cause = "the grid of the floor waits for describe_base".to_string();
        assert_eq!(NoPlan::Grid(cause.clone()).message(Sent::Goal), cause);
    }

    // The gate's count of plans asked can be awaited: the wait for two plans
    // is pending after one, and ends at the second, with no plan let start.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_gates_count_of_plans_asked_can_be_awaited() {
        let (planner, gate) = Planner::gated();
        let mut planning = Planning::new(planner, config().planner);
        let occupancy = grid().occupancy().expect("an occupancy");
        let start = |planning: &mut Planning, id| {
            planning.start(
                request(id),
                PlanGrid::Floor(occupancy.clone()),
                base(1.0).padded_footprint,
            );
        };
        start(&mut planning, 1);
        let two_asked = gate.asked_reaches(2);
        tokio::pin!(two_asked);
        let mut context = Context::from_waker(Waker::noop());
        assert!(two_asked.as_mut().poll(&mut context).is_pending());
        start(&mut planning, 2);
        two_asked.await;
        assert_eq!(gate.asked(), 2);
        assert_eq!(planning.finished(), None, "the gate holds both plans");
    }
}
