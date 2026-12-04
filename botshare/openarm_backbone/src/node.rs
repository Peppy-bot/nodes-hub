//! Node composition: parse every parameter up front, start the robot's tree and serve
//! the limb names; once the robot's initializer names the robot's model on
//! robot_identity and serves its description, bring the arms up on arm_control_core's
//! bringup, the lift that carries them and the base, and serve describe_base; once it
//! reports the robot ready on robot_ready, spawn the base's control loop and the arms'
//! coordination loop, which runs the lift too, every stream listener, every action
//! handler and the robot stop. All motion lives in the libraries; this is only the
//! assembly.

use std::sync::Arc;
use std::time::SystemTime;

use arm_control_core::actions::lift::LiftAdmission;
use arm_control_core::actions::postures::Limbs;
use arm_control_core::bringup::{self, Bringup, BringupError, NodeEnds};
use arm_control_core::config::{self as arm_config, ArmLaunch};
use arm_control_core::coordinator::{self, PartsReadout};
use arm_control_core::lift::run::LiftRun;
use arm_control_core::lift::{Lift, LiftGoal, LiftState, LiftStatus};
use arm_control_core::robot::{self, ARMS, Posture};
use arm_control_core::types::limb_names;
use arm_control_core::upstream::UpstreamMode;
use base_control_core::config::{self as base_config, BaseConfig, BaseParameters};
use base_control_core::control::{self, Base, Publishers};
use base_control_core::model::ModelError as BaseModelError;
use base_control_core::status::BaseStatus;
use base_control_core::transforms::robot_frame as base_robot_frame;
use control_core::fault::Fault;
use control_core::footprint::{PartsWithinFootprint, StampedFlags};
use control_core::loop_time::LoopTime;
use control_core::move_slot::MoveSlot;
use control_core::node_clock::NodeClock;
use control_core::port::declared;
use control_core::robot_tree::{Placer, RobotTree};
use control_core::serving;
use control_core::supervision::{end_at_first_exit, spawn_supervised};
use peppygen::consumed_topics::collision_ctrl::governor_control;
use peppygen::exposed_services::limb_state::get_limb_names;
use peppygen::{NodeRunner, Parameters, Result};
use peppylib::TopicPublisher;
use robot_description::{Driven, OtherDescription, states};
use srs_model::ARM_DOF;
use tokio::sync::{mpsc, watch};
use tokio::task::JoinSet;
use tracing::info;

use crate::arms;
use crate::base;
use crate::clock;
use crate::config::{arm_params, base_params};
use crate::follow::follow_tree;
use crate::identity::{self, Identified};
use crate::lift::base::BaseUnderLift;
use crate::lift::{self, LiftModelError};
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
    Bringup(#[from] BringupError),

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

/// The time the arms' coordination loop runs on.
pub enum ArmsTime {
    /// The host's: tokio's timer paces the loop, and `Instant::now()` times the arms' and
    /// grippers' moves, settles, stale limits and leaders' windows. A step back of the node's
    /// runtime clock ends the moves admitted before it, as on the node's clock.
    Host,
    /// The node's clock: its ticks pace the loop, and the runtime clock's readings time the
    /// arms' and grippers' moves, settles, stale limits and leaders' windows.
    NodeClock,
}

impl ArmsTime {
    /// The loop's time on the node's runtime clock and `node_clock`, the node's clock.
    fn loop_time(self, node_clock: NodeClock) -> LoopTime {
        match self {
            Self::Host => LoopTime::host(clock::now_ns),
            Self::NodeClock => LoopTime::node(clock::now_ns, node_clock),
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
/// ticks. The arms' coordination loop runs on the host's time ([`ArmsTime::Host`]).
pub async fn setup(params: Parameters, node_runner: Arc<NodeRunner>, fault: Fault) -> Result<()> {
    setup_with(params, node_runner, fault, ArmsTime::Host).await
}

/// The node's whole runtime as [`setup`] gives it, with the arms' coordination loop on
/// `arms_time`.
pub async fn setup_with(
    params: Parameters,
    node_runner: Arc<NodeRunner>,
    fault: Fault,
    arms_time: ArmsTime,
) -> Result<()> {
    assemble(params, node_runner, fault, arms_time)
        .await
        .map_err(Into::into)
}

async fn assemble(
    params: Parameters,
    runner: Arc<NodeRunner>,
    fault: Fault,
    arms_time: ArmsTime,
) -> NodeResult {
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
    let loop_time = arms_time.loop_time(tree_clock.clone());
    let tree = Arc::new(
        RobotTree::new(launch.base.cache_window, tree_clock)
            .expect("duration_from_secs gives a window above 0"),
    );
    follow_tree(&runner, tree.clone()).await?;
    info!(
        "an arm silent for over {:?} is frozen (its followers report at {} Hz, the loop {} Hz)",
        launch.arms.stale_limit, launch.arms.follower_state_rate_hz, params.control_rate_hz
    );
    info!(
        "the arms follow upstream {} commands",
        launch.arms.upstream_mode
    );
    // Governor controls are optional and exclusive: zero producers leaves the
    // launch-time band standing.
    if governor_control::bound_producer(&runner).is_none() {
        info!("no governor_control producer bound; the launch-time band stands");
    }
    serve_limb_names(&runner);
    let transforms = declared("transforms", transforms::declare_publisher(&runner)).await?;
    let publishers = NodePublishers {
        base: base::port::publishers(&runner, tree.clone(), transforms.clone()).await?,
        lift: lift::port::publishers(&runner).await?,
        transforms,
    };
    let token = runner.cancellation_token().clone();
    let run = run_once_identified(
        runner,
        launch,
        loop_time,
        tree,
        publishers,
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

/// The limb name tables, answered for the life of the node and ahead of the robot's
/// identity and the readiness gate: this node's arms fix them, so a consumer learns
/// which limbs this robot has well before it can move one.
fn serve_limb_names(node_runner: &Arc<NodeRunner>) {
    let runner = node_runner.clone();
    let token = node_runner.cancellation_token().clone();
    tokio::spawn(async move {
        serving::serve("get_limb_names", token.cancelled(), || {
            get_limb_names::handle_requests(&runner, |_request| {
                let names = limb_names();
                Ok(get_limb_names::Response::new(
                    names.arm_names,
                    names.joints_per_arm,
                    names.gripper_names,
                ))
            })
        })
        .await;
    });
}

/// Asks the robot's initializer for the model until it answers, then runs the robot
/// for it, the arms' coordination loop on `loop_time`. A model this node does not drive,
/// or a description it cannot build from, raises `fault`. The node `started` on the wall
/// clock.
async fn run_once_identified(
    runner: Arc<NodeRunner>,
    launch: Launch,
    loop_time: LoopTime,
    tree: Arc<RobotTree>,
    publishers: NodePublishers,
    fault: Fault,
    started: SystemTime,
) {
    let token = runner.cancellation_token().clone();
    let Some(identified) = identity::identify(&runner, &launch.base, started).await else {
        return;
    };
    let ran = match identified {
        Ok(identified) => bring_up(&runner, launch, loop_time, tree, publishers, identified),
        Err(refusal) => Err(refusal),
    };
    match ran {
        Ok(robot) => {
            if startup::wait_until_ready(&runner).await {
                run(runner, robot).await;
            }
        }
        Err(refusal) => fault.raise(refusal, || token.cancel()),
    }
}

/// The publishers the node declares at setup: the base's port, the lift's,
/// and the one publisher of transforms, which the arms' port shares with the
/// base's.
struct NodePublishers {
    base: Publishers<base::port::Port>,
    lift: lift::port::Port,
    transforms: TopicPublisher,
}

/// What the readiness-gated half of the node runs: the robot brought up.
struct Robot {
    launch: Launch,
    tree: Arc<RobotTree>,
    base: Arc<BaseConfig>,
    placer: Arc<Placer>,
    base_publishers: Publishers<base::port::Port>,
    status: BaseStatus,
    base_slot: MoveSlot,
    parts: StampedFlags,
    arms: Bringup,
    robot_frame: &'static str,
    ready: Posture,
    home: Posture,
    lift: Lift<lift::port::Port>,
    lift_measured: watch::Sender<Option<LiftState>>,
    lift_admission: LiftAdmission<BaseUnderLift>,
    lift_goals: mpsc::Sender<LiftGoal>,
    arms_transforms: TopicPublisher,
}

/// Brings the robot of `identified` up: the arms on arm_control_core's bringup, their
/// coordination loop on `loop_time`, the lift that carries them, and the base, and serves
/// describe_base, which its parameters and its model answer for the life of the node, so
/// ahead of the readiness gate.
fn bring_up(
    runner: &Arc<NodeRunner>,
    launch: Launch,
    loop_time: LoopTime,
    tree: Arc<RobotTree>,
    publishers: NodePublishers,
    identified: Identified,
) -> NodeResult<Robot> {
    let Identified {
        driven,
        base,
        lift: lift_model,
    } = identified;
    let lift_model = Arc::new(lift_model);
    // The robot's description, held to the arms this node drives, for the life of
    // the process: the arm models, the self-collision model, the transforms and the
    // postures all read it, and name what they read by its names.
    let driven: &'static Driven<ARM_DOF, ARMS> = Box::leak(Box::new(driven));
    let description = driven.description();
    info!("driving {}", driven.model().id());
    let base = Arc::new(base);
    info!(
        "differential base: {:?}, steps every {} ns",
        base.wheels, base.step_ns
    );
    let model = lift_model.lift();
    info!(
        "lift {} on {}: {} to {} m, its step {} m",
        model.name,
        model.joint,
        model.lower,
        model.upper,
        lift_model.step_length()
    );
    let ready = robot::postures_of(driven, states::READY).map_err(NodeError::Model)?;
    let home = robot::postures_of(driven, states::HOME).map_err(NodeError::Model)?;
    // The robot frame, the root link of the description, which the base's model
    // holds to base_footprint: every goal, request and setpoint is placed in it.
    let robot_frame = description.root_link();
    let placer = Arc::new(Placer::new(
        tree.clone(),
        base_robot_frame(),
        launch.base.lookup_timeout,
    ));
    let mut arms = bringup::bringup(driven, &launch.arms, loop_time, SystemTime::now())?;
    // Whether the limbs stand within the base's footprint: the coordination
    // loop records it on each tick whose limbs are all live, kept over the
    // arms' stale limit, and each base_states reads it at its timestamp.
    let parts = StampedFlags::new(launch.arms.stale_limit);
    arms.run_config.parts = Some(PartsReadout {
        footprint: base.footprint.clone(),
        flags: parts.clone(),
    });
    let status = BaseStatus::default();
    let base_slot = MoveSlot::default();
    let under_lift = BaseUnderLift {
        status: status.clone(),
        slot: base_slot.clone(),
    };
    let (lift_measured, measured) = watch::channel(None);
    let (lift_goals_tx, lift_goals) = mpsc::channel(1);
    let lift_slot = MoveSlot::default();
    let lift_status = LiftStatus::default();
    let lift_admission = LiftAdmission {
        lift: model.clone(),
        measured: measured.clone(),
        lift_status: lift_status.clone(),
        lift_slot: lift_slot.clone(),
        arm_slots: arms.ends.move_slots.clone(),
        gripper_slots: arms.ends.gripper_move_slots.clone(),
        base: under_lift.clone(),
    };
    let lift = Lift::new(
        model,
        measured,
        lift_goals,
        lift_slot,
        lift_status,
        Box::new(LiftRun::new(
            model.max_velocity,
            launch.arms.cycle_period.as_secs_f64(),
            under_lift,
        )),
        publishers.lift,
    );
    // What the base and the lift are, answered for the life of the node from the
    // parameters and the model alone, so ahead of the readiness gate.
    tokio::spawn(services::serve_describe_base(runner.clone(), base.clone()));
    tokio::spawn(services::serve_describe_lift(
        runner.clone(),
        lift_model.clone(),
    ));
    Ok(Robot {
        launch,
        tree,
        base,
        placer,
        base_publishers: publishers.base,
        status,
        base_slot,
        parts,
        arms,
        robot_frame,
        ready,
        home,
        lift,
        lift_measured,
        lift_admission,
        lift_goals: lift_goals_tx,
        arms_transforms: publishers.transforms,
    })
}

/// The robot's loops, the base's control loop and the arms' coordination loop with the
/// lift, their stream listeners, their action handlers and the robot stop, each meant
/// to run for the life of the node: the first to end ends the node.
async fn run(runner: Arc<NodeRunner>, robot: Robot) {
    let Robot {
        launch,
        tree,
        base: config,
        placer,
        base_publishers,
        status,
        base_slot,
        parts,
        arms,
        robot_frame,
        ready,
        home,
        lift,
        lift_measured,
        lift_admission,
        lift_goals,
        arms_transforms,
    } = robot;
    let token = runner.cancellation_token().clone();
    let Bringup {
        governor,
        planners,
        channels,
        requests: request_rx,
        path_checks,
        governor_config: config_rx,
        run_config,
        stamping,
        limits,
        // The lift the bringup reads is the one the identity read and the
        // loop runs; the planners stand on the lift's frame each tick.
        lift: _,
        bases: _,
        meshes,
        ends,
    } = arms;
    // The collision model read the meshes at bringup.
    drop(meshes);
    let NodeEnds {
        commands: command_txs,
        gripper_commands: gripper_command_txs,
        measured: measured_txs,
        gripper_states: gripper_state_txs,
        arm_activity,
        gripper_activity,
        governor_config: config_tx,
        goals: goal_txs,
        gripper_goals: gripper_goal_txs,
        move_slots,
        gripper_move_slots,
        readiness,
        gripper_readiness,
        requests: request_tx,
    } = ends;

    // One event waits for the base's control loop at a time: each source waits
    // for the loop to take its last event before it hands it the next.
    let (events_tx, events_rx) = mpsc::channel(1);
    let base = Base::new(
        config.clone(),
        status.clone(),
        base_slot.clone(),
        PartsWithinFootprint::Limbs(parts),
        base_publishers,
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
        base_slot.clone(),
        events_tx.clone(),
    ));
    set.spawn(base::actions::run_move_base(
        runner.clone(),
        config.clone(),
        placer.clone(),
        status,
        base_slot,
        events_tx.clone(),
    ));

    // The coordination loop: the governor, both planners, the channels and the
    // lift; it streams governed setpoints once both arms, both grippers and
    // the lift report.
    {
        let coordinating = runner.clone();
        let stopping = token.clone();
        set.spawn(async move {
            let publishers =
                arms::port::publishers(&coordinating, stamping, tree, arms_transforms).await?;
            coordinator::run(
                publishers,
                governor,
                planners,
                channels,
                Some(lift),
                request_rx,
                path_checks,
                config_rx,
                run_config,
                async move { stopping.cancelled().await },
            )
            .await;
            Ok::<_, peppygen::Error>(())
        });
    }
    set.spawn(arms::actions::arm::run_move_arm_joints(
        runner.clone(),
        goal_txs.clone(),
        move_slots.clone(),
        readiness.clone(),
        arm_activity.clone(),
        limits,
    ));
    set.spawn(arms::actions::path::run_execute_joint_path(
        runner.clone(),
        move_slots.clone(),
        readiness.clone(),
        arm_activity.clone(),
        limits,
        request_tx.clone(),
    ));
    set.spawn(arms::actions::arm::run_move_arm(
        runner.clone(),
        placer.clone(),
        goal_txs.clone(),
        move_slots.clone(),
        readiness.clone(),
        arm_activity.clone(),
    ));
    // The limbs the posture moves claim and command: move_to_ready the arms
    // alone, and move_to_home the grippers, which it closes, then the arms.
    let posture_arms = Limbs {
        goal_txs,
        move_slots,
        activity: arm_activity.clone(),
    };
    let posture_grippers = Limbs {
        goal_txs: gripper_goal_txs.clone(),
        move_slots: gripper_move_slots.clone(),
        activity: gripper_activity.clone(),
    };
    set.spawn(arms::actions::postures::run_move_to_ready(
        runner.clone(),
        posture_arms.clone(),
        ready,
        readiness.clone(),
        None,
        request_tx.clone(),
        robot_frame,
    ));
    set.spawn(arms::actions::postures::run_move_to_home(
        runner.clone(),
        posture_arms,
        home,
        readiness.clone(),
        Some(posture_grippers),
        request_tx.clone(),
        robot_frame,
    ));
    set.spawn(lift::action::run_move_lift(
        runner.clone(),
        lift_admission,
        lift_goals,
    ));
    set.spawn(arms::actions::gripper::run_move_gripper(
        runner.clone(),
        gripper_goal_txs,
        gripper_move_slots,
        gripper_readiness,
        gripper_activity.clone(),
    ));
    spawn_supervised(
        &mut set,
        arms::actions::arm::run_check_arm_move(
            runner.clone(),
            token.clone(),
            placer.clone(),
            request_tx.clone(),
            readiness,
            arm_activity.clone(),
        ),
    );
    spawn_supervised(
        &mut set,
        services::run_robot_stop(
            runner.clone(),
            token.clone(),
            services::Loops {
                base: events_tx,
                coordinator: request_tx,
            },
            config.stop_answer_timeout,
        ),
    );

    // Exactly one upstream listener of the arms; the other slot kind is never
    // subscribed.
    match launch.arms.upstream_mode {
        UpstreamMode::Joints => spawn_supervised(
            &mut set,
            arms::streams::run_joint_command_listener(runner.clone(), command_txs, arm_activity),
        ),
        UpstreamMode::Pose => spawn_supervised(
            &mut set,
            arms::streams::run_pose_command_listener(
                runner.clone(),
                placer,
                command_txs,
                arm_activity,
            ),
        ),
    }
    spawn_supervised(
        &mut set,
        arms::streams::run_gripper_command_listener(
            runner.clone(),
            gripper_command_txs,
            gripper_activity,
        ),
    );
    spawn_supervised(
        &mut set,
        arms::streams::run_joint_state_listener(runner.clone(), measured_txs),
    );
    spawn_supervised(
        &mut set,
        arms::streams::run_gripper_state_listener(runner.clone(), gripper_state_txs),
    );
    spawn_supervised(
        &mut set,
        lift::streams::run_lift_state_listener(runner.clone(), lift_measured),
    );
    spawn_supervised(
        &mut set,
        arms::streams::run_governor_config_listener(runner.clone(), config_tx),
    );

    end_at_first_exit(set, "robot", || token.cancel()).await;
}
