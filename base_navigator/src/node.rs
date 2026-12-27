//! Node composition: parse every parameter, read the sensors of the three sensor
//! slots into one list, the cameras paired by name, start the robot's tree on
//! the node's clock, then spawn the control loop, the listeners of the write
//! access to the base and of drive_states,
//! describe_base's reader, the sensors' descriptions, each sensor's intake, the
//! depth listener and the scan listener, map_grids' and map_poses' listeners
//! while the room_map link is bound, the handlers of the six actions that move
//! the base, compute_path's and clear_grid's. Under a test rig's [`Lockstep`],
//! the listeners, the control loop and the planner report to the rig and the
//! action handlers hand each accepted goal to the control loop through its
//! start gate; the node [`setup`] assembles has no lockstep. Every behavior
//! lives in the sibling modules; this is only the assembly. The setup refuses
//! slots that bind no sensor, and waits for no base, no sensor and no map:
//! until they answer, a goal waits up to the source timeout and is refused,
//! naming what it waits for. With the room_map link vacant, no map is loaded.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use control_core::robot_tree::{Placer, RobotTree};
use peppygen::consumed_services::room_map::get_map_state;
use peppygen::emitted_topics::base::drive_setpoints;
use peppygen::write_access;
use peppygen::{NodeRunner, Parameters, Result};
use tokio::sync::{mpsc, watch};
use tokio::task::JoinSet;
use tracing::{error, info, warn};

use crate::access;
use crate::actions;
use crate::admission::{Admission, Clearance, Shared};
use crate::base::{self, BaseReads};
use crate::compute;
use crate::config::{ConfigError, NavigatorConfig};
use crate::control::{self, Navigator, Setpoints};
use crate::follow::{follow_tree, robot_frame};
use crate::grid::GridSlot;
use crate::intake::{self, Intake};
use crate::link::{self, Link};
use crate::lockstep::{Lockstep, Reporter};
use crate::planning::{Planner, Planning};
use crate::room_map::{self, RoomLink};
use crate::sensors::{SensorKind, read_slots, run_descriptions};
use crate::services;
use control_core::halt::{HaltGate, HoldEdge};

/// Everything this node refuses to run on, by name, or the runtime's own
/// failure, passed through unchanged. A refusal `setup` returns runs the
/// runtime's shutdown hooks.
#[derive(Debug, thiserror::Error)]
pub enum NodeError {
    #[error(transparent)]
    Config(#[from] ConfigError),

    #[error("the sensor slots: {0}")]
    Sensors(String),

    #[error(transparent)]
    Runtime(#[from] peppygen::Error),
}

impl From<NodeError> for peppygen::Error {
    /// A runtime error passes back unchanged; a refusal of this node travels
    /// as `Error::Node`, with its cause reachable through `Error::source`.
    fn from(e: NodeError) -> Self {
        match e {
            NodeError::Runtime(e) => e,
            other => peppygen::Error::Node(Box::new(other)),
        }
    }
}

/// Spawn a task meant to run for the life of the node into the supervised
/// set, so its end takes the node down like any other task's.
fn spawn_supervised<F>(set: &mut JoinSet<Result<()>>, task: F)
where
    F: Future<Output = ()> + Send + 'static,
{
    set.spawn(async move {
        task.await;
        Ok(())
    });
}

/// The node's whole runtime, in the shape `NodeBuilder::run` takes: a planner
/// that runs each plan at once, and no lockstep, so no listener reports and no
/// goal waits at a start gate.
pub async fn setup(params: Parameters, runner: Arc<NodeRunner>) -> Result<()> {
    assemble(params, runner, Planner::default(), None)
        .await
        .map_err(Into::into)
}

/// The node's whole runtime as a test rig boots it, in the shape the test
/// harness takes once `planner` and `lockstep` are bound: `planner` runs its
/// plans, and the node reports to the rig and passes each accepted goal
/// through the start gate of `lockstep`.
pub async fn setup_with(
    params: Parameters,
    runner: Arc<NodeRunner>,
    planner: Planner,
    lockstep: Lockstep,
) -> Result<()> {
    assemble(params, runner, planner, Some(lockstep))
        .await
        .map_err(Into::into)
}

/// Parse the parameters, start the robot's tree, and spawn every task, the
/// listeners and the control loop reporting to the rig of `lockstep` and the
/// action handlers passing its start gate, when a rig steps the node.
async fn assemble(
    params: Parameters,
    runner: Arc<NodeRunner>,
    planner: Planner,
    lockstep: Option<Lockstep>,
) -> std::result::Result<(), NodeError> {
    let (reporter, starts) = match lockstep {
        Some(Lockstep { reporter, starts }) => (reporter, Some(starts)),
        None => (Reporter::default(), None),
    };
    let instance_clock = peppygen::clock::init(&runner).await?;
    let config = Arc::new(NavigatorConfig::parse(&params)?);
    if let Some(warning) = config.approach_warning() {
        warn!("{warning}");
    }
    let sensors = Arc::new(read_slots(&runner).map_err(NodeError::Sensors)?);
    info!(
        "base navigator: its grid reads the sensors {:?}, on a grid of {} m and {} m voxels",
        sensors.names(),
        config.grid.side_m.get(),
        config.grid.voxel_m.get()
    );

    // Every time the node reads is this instance's bound clock, and the
    // robot's tree, filled from the start, waits on it.
    let clock = control_core::node_clock!(runner, instance_clock);
    let tree = Arc::new(
        RobotTree::new(config.cache_window, clock.clone())
            .expect("duration_parameter gives a window above 0"),
    );
    follow_tree(&runner, tree.clone()).await?;
    let placer = Arc::new(Placer::new(
        tree.clone(),
        robot_frame(),
        config.lookup_timeout,
    ));
    let link = Arc::new(Mutex::new(Link::default()));
    let grid = Arc::new(Mutex::new(GridSlot::default()));
    let (starts_tx, starts_rx) = watch::channel(None);
    let (reads_tx, reads_rx) = watch::channel(None);
    // One event waits for the control loop at a time: each source waits for
    // the loop to take its last event before it hands it the next.
    let (events_tx, events_rx) = mpsc::channel(1);
    let room = get_map_state::bound_producer(&runner).map(|producer| {
        Arc::new(RoomLink::new(
            runner.clone(),
            producer.clone(),
            config.stop.source_timeout_ns(),
            &clock,
        ))
    });
    if room.is_none() {
        info!("base navigator: its room_map link is vacant: no map is loaded");
    }
    let (clearances, fleet) = watch::channel(None);
    let mut generation = 0;
    let fleet_reporter = reporter.clone();
    let changes =
        control_core::follow_fleet_changes!(runner.clone(), HaltGate::default(), move |edge| {
            if let Some(edge) = edge {
                let clearance = match edge {
                    HoldEdge::Entered(_) => None,
                    HoldEdge::Cleared => {
                        generation += 1;
                        Some(Clearance(generation))
                    }
                };
                clearances.send_replace(clearance);
                fleet_reporter.report(|| crate::lockstep::Report::FleetHold(clearance.is_none()));
            }
            std::future::ready(())
        })?;
    let (access_tx, access) = watch::channel(false);
    let shared = Shared {
        fleet,
        access,
        config: config.clone(),
        clock: clock.clone(),
        link: link.clone(),
        grid: grid.clone(),
        sensors: sensors.clone(),
        room: room.clone(),
    };
    let planner = planner.reporting_to(reporter.clone());
    let navigator = Navigator::new(
        shared.clone(),
        Planning::new(planner.clone(), config.planner),
        reporter.clone(),
    );
    let setpoints = Setpoints {
        base: write_access::base::bound_producer(&runner).clone(),
        publisher: drive_setpoints::declare_publisher(&runner).await?,
    };
    let admission = Admission {
        shared,
        base_reads: BaseReads {
            reporter: reporter.clone(),
            starts: starts_rx.clone(),
            reads: reads_rx,
            clock: clock.clone(),
        },
        placer,
    };

    let token = runner.cancellation_token().clone();
    let mut set = JoinSet::new();
    if let Some(task) = crate::streams::start(&runner, &sensors, &clock) {
        spawn_supervised(&mut set, task);
    }
    spawn_supervised(&mut set, changes);
    set.spawn(access::run_listener(
        runner.clone(),
        access_tx,
        reporter.clone(),
    ));
    {
        let token = token.clone();
        spawn_supervised(&mut set, async move {
            control::run(navigator, setpoints, events_rx, token.cancelled()).await;
        });
    }
    if let Some(room) = room {
        spawn_supervised(
            &mut set,
            room_map::run_grid_listener(runner.clone(), room.map.clone(), reporter.clone()),
        );
        spawn_supervised(
            &mut set,
            room_map::run_pose_listener(
                runner.clone(),
                room.map.clone(),
                clock.clone(),
                reporter.clone(),
            ),
        );
    }
    spawn_supervised(
        &mut set,
        link::run_listener(
            runner.clone(),
            clock.clone(),
            link,
            grid.clone(),
            starts_tx,
            reporter.clone(),
        ),
    );
    spawn_supervised(
        &mut set,
        base::run_reader(
            runner.clone(),
            config.clone(),
            sensors.count(),
            starts_rx.clone(),
            reads_tx,
            grid.clone(),
        ),
    );
    // The descriptions end once every sensor is described or refused, so
    // they run outside the supervised set; they end with the node too.
    tokio::spawn(run_descriptions(runner.clone(), sensors.clone()));
    let mut frame_senders = BTreeMap::new();
    let mut scan_senders = BTreeMap::new();
    for (source, slot) in sensors.slots().iter().enumerate() {
        let intake = Intake {
            source,
            sensors: sensors.clone(),
            tree: tree.clone(),
            grid: grid.clone(),
            lookup_timeout: config.lookup_timeout,
            reporter: reporter.clone(),
        };
        match slot.kind {
            SensorKind::DepthCamera { .. } => {
                let (frames_tx, frames_rx) = watch::channel(None);
                frame_senders.insert(source, frames_tx);
                spawn_supervised(&mut set, intake.run_depth_frames(frames_rx));
            }
            SensorKind::Lidar => {
                let (scans_tx, scans_rx) = watch::channel(None);
                scan_senders.insert(source, scans_tx);
                spawn_supervised(&mut set, intake.run_scans(scans_rx));
            }
        }
    }
    spawn_supervised(
        &mut set,
        intake::run_depth_listener(
            runner.clone(),
            clock.clone(),
            sensors.clone(),
            starts_rx.clone(),
            frame_senders,
        ),
    );
    spawn_supervised(
        &mut set,
        intake::run_scan_listener(runner.clone(), clock, sensors, starts_rx, scan_senders),
    );
    set.spawn(actions::run_navigate_to_pose(
        runner.clone(),
        admission.clone(),
        events_tx.clone(),
        starts.clone(),
    ));
    set.spawn(actions::run_navigate_through_poses(
        runner.clone(),
        admission.clone(),
        events_tx.clone(),
        starts.clone(),
    ));
    set.spawn(actions::run_follow_path(
        runner.clone(),
        admission.clone(),
        events_tx.clone(),
        starts.clone(),
    ));
    set.spawn(compute::run_compute_path(
        runner.clone(),
        admission.clone(),
        planner,
    ));
    set.spawn(actions::run_spin(
        runner.clone(),
        admission.clone(),
        events_tx.clone(),
        starts.clone(),
    ));
    set.spawn(actions::run_drive_on_heading(
        runner.clone(),
        admission.clone(),
        events_tx.clone(),
        starts.clone(),
    ));
    set.spawn(actions::run_back_up(
        runner.clone(),
        admission.clone(),
        events_tx.clone(),
        starts,
    ));
    spawn_supervised(
        &mut set,
        services::serve_get_grid(runner.clone(), admission),
    );
    spawn_supervised(&mut set, services::serve_clear_grid(runner, events_tx));

    // The first task to end ends the node, and the daemon starts a clean
    // process with every task.
    tokio::spawn(async move {
        if let Some(joined) = set.join_next().await {
            match joined {
                Ok(Ok(())) => error!("navigator task exited; shutting node down"),
                Ok(Err(e)) => error!(error = %e, "navigator task failed; shutting node down"),
                Err(e) => error!(error = %e, "navigator task ended abnormally; shutting node down"),
            }
        }
        token.cancel();
        set.shutdown().await;
    });
    Ok(())
}
