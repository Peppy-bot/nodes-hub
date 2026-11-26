//! Node composition: parse every parameter up front and start the robot's tree; once
//! the robot's initializer names the robot's model on robot_identity and serves its
//! description, serve describe_base, and once it reports the robot ready on
//! robot_ready, spawn the base's control loop, its stream listeners, its action
//! handlers and the robot stop. All motion lives in the libraries; this is only the
//! assembly.

use std::sync::Arc;
use std::time::SystemTime;

use arm_control_core::config::{self as arm_config, ArmLaunch};
use arm_control_core::robot;
use base_control_core::config::{self as base_config, BaseConfig, BaseParameters};
use base_control_core::control::{self, Base, Publishers};
use base_control_core::model::ModelError as BaseModelError;
use base_control_core::status::BaseStatus;
use base_control_core::transforms::robot_frame;
use control_core::fault::Fault;
use control_core::footprint::{PartsWithinFootprint, StampedFlags};
use control_core::move_slot::MoveSlot;
use control_core::robot_tree::{Placer, RobotTree};
use control_core::supervision::{end_at_first_exit, spawn_supervised};
use peppygen::{NodeRunner, Parameters, Result};
use robot_description::OtherDescription;
use tokio::sync::mpsc;
use tokio::task::JoinSet;
use tracing::info;

use crate::base;
use crate::clock;
use crate::config::{arm_params, base_params};
use crate::follow::follow_tree;
use crate::identity::{self, Identified};
use crate::lift::LiftModelError;
use crate::services;
use crate::startup;
use crate::transforms;

/// Everything this node refuses to run on: a parameter, which `setup` refuses, or the
/// robot its initializer names, which ends the node with a [`Fault`] after `setup` has
/// returned; or the runtime's own failure, passed through unchanged. A refusal `setup`
/// returns runs the runtime's shutdown hooks.
#[derive(Debug, thiserror::Error)]
pub enum NodeError {
    #[error(transparent)]
    ArmConfig(#[from] arm_config::ConfigError),

    #[error(transparent)]
    BaseConfig(#[from] base_config::ConfigError),

    #[error("the model the robot's initializer serves")]
    Model(#[source] robot::ModelError),

    #[error("the base of the model the robot's initializer serves")]
    BaseModel(#[from] BaseModelError),

    #[error("the lift of the model the robot's initializer serves")]
    Lift(#[from] LiftModelError),

    #[error(transparent)]
    OtherDescription(#[from] OtherDescription),

    #[error(transparent)]
    Runtime(#[from] peppygen::Error),
}

/// This node's own results, distinct from `peppygen::Result`, which the runtime
/// takes at the boundary and which is what bare `Result` means in this crate.
type NodeResult<T = ()> = std::result::Result<T, NodeError>;

impl From<NodeError> for peppygen::Error {
    /// A runtime error passes back unchanged; a refusal of this node travels
    /// as `Error::Node`, with the error it came from reachable through
    /// `Error::source`.
    fn from(e: NodeError) -> Self {
        match e {
            NodeError::Runtime(e) => e,
            other => peppygen::Error::Node(Box::new(other)),
        }
    }
}

/// The parameters of both halves of the robot, parsed.
struct Launch {
    arms: ArmLaunch,
    base: BaseParameters,
}

/// The node's whole runtime, in the shape `NodeBuilder::run` and the test harness take
/// once `fault` is bound: parse the parameters, start the robot's tree, and, on a task
/// of its own, ask the robot's initializer for the model and run the robot for it. The
/// initializer may start after this node, so `setup` returns without its answer, and a
/// robot this node cannot run raises `fault`, as does the end of a simulation clock's
/// ticks.
pub async fn setup(params: Parameters, node_runner: Arc<NodeRunner>, fault: Fault) -> Result<()> {
    assemble(params, node_runner, fault)
        .await
        .map_err(Into::into)
}

async fn assemble(params: Parameters, runner: Arc<NodeRunner>, fault: Fault) -> NodeResult {
    let launch = Launch {
        arms: ArmLaunch::parse(&arm_params(&params))?,
        base: BaseParameters::parse(&base_params(&params))?,
    };
    // Every time the node reads, the stamps of its messages, the setpoints'
    // receipt and the steps of the base's limiter, is this instance's bound
    // clock.
    peppygen::clock::init(&runner).await?;
    let started = SystemTime::now();
    // The robot's tree, on the same clock, filled from the start, so a
    // placement finds every transform published since.
    let tree_clock = clock::node_clock(&runner, fault.clone()).await?;
    let tree = Arc::new(
        RobotTree::new(launch.base.cache_window, tree_clock)
            .expect("duration_from_secs gives a window above 0"),
    );
    follow_tree(&runner, tree.clone()).await?;
    let transforms = transforms::declare_publisher(&runner).await?;
    let base_publishers = base::port::publishers(&runner, tree.clone(), transforms).await?;
    let token = runner.cancellation_token().clone();
    let run = run_once_identified(
        runner,
        launch,
        tree,
        base_publishers,
        fault.clone(),
        started,
    );
    tokio::spawn(
        fault.raise_on_panic("the start for the robot's model", run, move || {
            token.cancel()
        }),
    );
    Ok(())
}

/// Asks the robot's initializer for the model until it answers, then runs the robot
/// for it. A model this node does not drive, or a description it cannot build from,
/// raises `fault`. The node `started` on the wall clock.
async fn run_once_identified(
    runner: Arc<NodeRunner>,
    launch: Launch,
    tree: Arc<RobotTree>,
    base_publishers: Publishers<base::port::Port>,
    fault: Fault,
    started: SystemTime,
) {
    let token = runner.cancellation_token().clone();
    let Some(identified) = identity::identify(&runner, &launch.base, started).await else {
        return;
    };
    let Identified { driven, base, lift } = match identified {
        Ok(identified) => identified,
        Err(refusal) => return fault.raise(refusal, || token.cancel()),
    };
    info!("driving {}", driven.model().id());
    let base = Arc::new(base);
    info!(
        "differential base: {:?}, steps every {} ns",
        base.wheels, base.step_ns
    );
    let model = lift.lift();
    info!(
        "lift {} on {}: {} to {} m, its step {} m",
        model.name,
        model.joint,
        model.lower,
        model.upper,
        lift.step_length()
    );
    let placer = Arc::new(Placer::new(
        tree.clone(),
        robot_frame(),
        launch.base.lookup_timeout,
    ));
    // What the base is, answered for the life of the node from its parameters and its
    // model alone, so ahead of the readiness gate.
    tokio::spawn(services::serve_describe_base(runner.clone(), base.clone()));
    // Whether the arms stand within the base's footprint, kept over the arms'
    // stale limit: read false while no readout of the arms records it.
    let parts = StampedFlags::new(launch.arms.stale_limit);
    if !startup::wait_until_ready(&runner).await {
        return;
    }
    run(runner, base, placer, base_publishers, parts).await;
}

/// The base's control loop, its stream listeners, its action handlers and the robot
/// stop of the base `config` gives, base_states reading whether the arms stand within
/// the footprint from `parts`, each meant to run for the life of the node: the first
/// to end ends the node.
async fn run(
    runner: Arc<NodeRunner>,
    config: Arc<BaseConfig>,
    placer: Arc<Placer>,
    publishers: Publishers<base::port::Port>,
    parts: StampedFlags,
) {
    let token = runner.cancellation_token().clone();
    let status = BaseStatus::default();
    let slot = MoveSlot::default();
    // One event waits for the base's control loop at a time: each source waits
    // for the loop to take its last event before it hands it the next.
    let (events_tx, events_rx) = mpsc::channel(1);
    let base = Base::new(
        config.clone(),
        status.clone(),
        slot.clone(),
        PartsWithinFootprint::Limbs(parts),
        publishers,
        clock::now_ns,
    );

    let mut set = JoinSet::new();
    {
        let token = token.clone();
        spawn_supervised(&mut set, async move {
            control::run(base, events_rx, token.cancelled()).await;
        });
    }
    spawn_supervised(
        &mut set,
        base::streams::run_wheel_listener(runner.clone(), events_tx.clone()),
    );
    spawn_supervised(
        &mut set,
        base::streams::run_setpoint_listener(runner.clone(), placer.clone(), events_tx.clone()),
    );
    set.spawn(base::actions::run_drive_base(
        runner.clone(),
        config.clone(),
        placer.clone(),
        status.clone(),
        slot.clone(),
        events_tx.clone(),
    ));
    set.spawn(base::actions::run_move_base(
        runner.clone(),
        config.clone(),
        placer,
        status,
        slot,
        events_tx.clone(),
    ));
    spawn_supervised(
        &mut set,
        services::run_robot_stop(
            runner.clone(),
            token.clone(),
            events_tx,
            config.stop_answer_timeout,
        ),
    );

    end_at_first_exit(set, "robot", || token.cancel()).await;
}
