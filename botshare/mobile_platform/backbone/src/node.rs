//! Node composition: parse every parameter up front, start the robot's tree and the follow
//! of the fleet into the halt gate, and serve describe_base; once the robot's initializer
//! names the robot's model on robot_identity and serves its description, the fleet has
//! given its first listing, and the initializer reports the robot ready on robot_ready,
//! spawn the control loop, the stream listeners, the action handlers and the robot stop
//! for that model's base. The shared base controller runs the motion loop.

use std::sync::Arc;
use std::time::SystemTime;

use base_control_core::config::{BaseConfig, BaseParameters, ConfigError};
use base_control_core::control::{self, Base};
use base_control_core::model::ModelError;
use base_control_core::transforms::robot_frame;
use control_core::fault::Fault;
use control_core::halt::{HaltGate, serve_once_listed};
use control_core::move_slot::MoveSlot;
use control_core::robot_tree::{Placer, RobotTree};
use peppygen::clock::PeppyClock;
use peppygen::{NodeRunner, Parameters, Result};
use robot_description::OtherDescription;
use tokio::sync::mpsc;
use tokio::task::JoinSet;
use tracing::{error, info};

use crate::actions;
use crate::fleet;
use crate::follow::follow_tree;
use crate::identity;
use crate::port::{BaseStatus, Publishers};
use crate::services;
use crate::startup;
use crate::streams;

/// Everything this node refuses to run on: a parameter, by name, or the
/// runtime's own failure, passed through unchanged. A refusal `setup`
/// returns runs the runtime's shutdown hooks.
#[derive(Debug, thiserror::Error)]
pub enum NodeError {
    #[error("cannot initialize the base motion epoch")]
    MotionEpoch(#[from] getrandom::Error),

    #[error(transparent)]
    Config(#[from] ConfigError),

    #[error("the model the robot's initializer serves")]
    Model(#[from] ModelError),

    #[error(transparent)]
    OtherDescription(#[from] OtherDescription),

    #[error(transparent)]
    Runtime(#[from] peppygen::Error),
}

impl From<NodeError> for peppygen::Error {
    /// A runtime error passes back unchanged; a refusal of this node travels
    /// as `Error::Node`, with the parameter error reachable through
    /// `Error::source`.
    fn from(e: NodeError) -> Self {
        match e {
            NodeError::Runtime(e) => e,
            other => peppygen::Error::Node(Box::new(other)),
        }
    }
}

/// Spawn a task meant to run for the life of the node into the supervised
/// set, so its exit takes the node down like any other task's.
fn spawn_supervised<F>(set: &mut JoinSet<Result<()>>, task: F)
where
    F: Future<Output = ()> + Send + 'static,
{
    set.spawn(async move {
        task.await;
        Ok(())
    });
}

/// The node's whole runtime, in the shape `NodeBuilder::run` and the test harness take
/// once `fault` is bound: parse the parameters, start the robot's tree and the follow of
/// the fleet, serve describe_base's design answer, and, on a task of its own, ask the
/// robot's initializer for the model and run the base for it. The initializer and the
/// daemon may answer after this node starts, so `setup` returns without their answers,
/// and a robot this node cannot run raises `fault`, as does a panic of the follow of the
/// fleet.
pub async fn setup(params: Parameters, node_runner: Arc<NodeRunner>, fault: Fault) -> Result<()> {
    assemble(params, node_runner, fault)
        .await
        .map_err(Into::into)
}

async fn assemble(
    params: Parameters,
    runner: Arc<NodeRunner>,
    fault: Fault,
) -> std::result::Result<(), NodeError> {
    // Every time the node reads, the setpoints' receipt and the steps of the
    // limiter, is this instance's bound clock.
    let instance_clock = peppygen::clock::init(&runner).await?;
    let started = SystemTime::now();
    let parameters = crate::config::parse(&params)?;
    // The robot's tree, on the same clock, filled from the start, so a goal's
    // placement finds every transform published since.
    let tree_clock = control_core::node_clock!(runner, instance_clock);
    let tree = Arc::new(
        RobotTree::new(parameters.cache_window, tree_clock)
            .expect("duration_from_secs gives a window above 0"),
    );
    follow_tree(&runner, tree.clone()).await?;
    let publishers = Publishers::declare(&runner, tree.clone()).await?;
    // The halt gate holds the base from the start until the follow of the
    // fleet gives its first listing.
    let status = BaseStatus::new(HaltGate::default(), getrandom::u64()?);
    let token = runner.cancellation_token().clone();
    tokio::spawn(fault.clone().raise_on_panic(
        "the follow of the fleet",
        fleet::follow(runner.clone(), status.clone())?,
        move || token.cancel(),
    ));
    let token = runner.cancellation_token().clone();
    let run = run_once_identified(
        runner,
        parameters,
        publishers,
        status,
        fault.clone(),
        started,
        instance_clock,
    );
    tokio::spawn(
        fault.raise_on_panic("the start for the robot's model", run, move || {
            token.cancel()
        }),
    );
    Ok(())
}

/// Asks the robot's initializer for the model until it answers, then runs the base for
/// it on the instance's `clock` once the fleet has given its first
/// listing and the robot is ready. A model whose URDF gives no differential base, or
/// another description of it, raises `fault`. The node `started` on the wall clock.
async fn run_once_identified(
    runner: Arc<NodeRunner>,
    parameters: BaseParameters,
    publishers: Publishers,
    status: BaseStatus,
    fault: Fault,
    started: SystemTime,
    clock: PeppyClock,
) {
    let token = runner.cancellation_token().clone();
    let Some(identified) = identity::identify(&runner, &parameters, started).await else {
        return;
    };
    let (config, footprint) = match identified {
        Ok((config, footprint)) => (Arc::new(config), footprint),
        Err(refusal) => return fault.raise(refusal, || token.cancel()),
    };
    info!(
        "differential base: {:?}, steps every {} ns",
        config.wheels, config.step_ns
    );
    let placer = Arc::new(Placer::new(
        publishers.tree().clone(),
        robot_frame(),
        parameters.lookup_timeout,
    ));
    // What the base is, answered for the life of the node from its parameters and its
    // model alone, so ahead of the readiness gate.
    tokio::spawn(services::serve_describe_base(
        runner.clone(),
        config.clone(),
        footprint,
    ));
    let listed = status.gate().clone();
    serve_once_listed(token.cancelled(), &listed, move || async move {
        if startup::wait_until_ready(&runner).await {
            run(runner, config, placer, publishers, status, clock).await;
        }
    })
    .await;
}

/// The control loop on the instance's `clock`, the stream listeners, the action handlers
/// and the robot stop of the base `config` gives, each meant to run for
/// the life of the node: the first to end ends the node.
async fn run(
    runner: Arc<NodeRunner>,
    config: Arc<BaseConfig>,
    placer: Arc<Placer>,
    publishers: Publishers,
    status: BaseStatus,
    clock: PeppyClock,
) {
    let token = runner.cancellation_token().clone();
    let slot = MoveSlot::default();
    // One event waits for the control loop at a time: each source waits for
    // the loop to take its last event before it hands it the next.
    let (events_tx, events_rx) = mpsc::channel(1);
    let base = Base::new(config.clone(), status.clone(), slot.clone(), publishers);

    let mut set = JoinSet::new();
    {
        let mut ticks = clock.clone();
        let count = clock.clone();
        let period = std::time::Duration::from_nanos(config.step_ns.unsigned_abs());
        let mut steps = clock
            .steps(period)
            .expect("the limiter steps every 1 to 50 ms");
        let token = token.clone();
        spawn_supervised(&mut set, async move {
            control::run(
                base,
                events_rx,
                async move || {
                    ticks.next_tick().await;
                },
                async move || {
                    steps.next_step().await;
                },
                move || count.steps_back(),
                token.cancelled(),
            )
            .await;
        });
    }
    spawn_supervised(
        &mut set,
        streams::run_wheel_listener(runner.clone(), clock, events_tx.clone()),
    );
    spawn_supervised(
        &mut set,
        streams::run_setpoint_listener(
            runner.clone(),
            placer.clone(),
            status.clone(),
            slot.clone(),
            events_tx.clone(),
        ),
    );
    set.spawn(actions::run_drive_base(
        runner.clone(),
        config.clone(),
        placer.clone(),
        status.clone(),
        slot.clone(),
        events_tx.clone(),
    ));
    set.spawn(actions::run_move_base(
        runner.clone(),
        config.clone(),
        placer,
        status,
        slot,
        events_tx.clone(),
    ));
    set.spawn(services::run_robot_stop(
        runner.clone(),
        token.clone(),
        events_tx,
        config.stop_answer_timeout,
    ));

    // The first task to finish ends the node: it cancels the node, every
    // other task stops and the process exits, the log naming the task.
    if let Some(joined) = set.join_next().await {
        match joined {
            Ok(Ok(())) => error!("base task exited; shutting node down"),
            Ok(Err(e)) => error!(error = %e, "base task failed; shutting node down"),
            Err(e) if e.is_panic() => {
                error!(error = %e, "base task panicked; shutting node down")
            }
            Err(e) => error!(error = %e, "base task join failed; shutting node down"),
        }
    }
    token.cancel();
    set.shutdown().await;
}
