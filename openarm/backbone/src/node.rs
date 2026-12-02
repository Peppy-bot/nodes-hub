//! Node composition: setup parses every parameter and serves the limb names, then,
//! once the robot's initializer names the model, the node brings the arms up on
//! arm_control_core's bringup (the arm models, the self-collision governor, the planners
//! and the channels) from its description, and spawns
//! the services answered from bringup (workspace) plus the
//! readiness-gated coordination loop, every action handler and every stream
//! listener. All motion logic lives in arm_control_core and all stream logic in the
//! sibling modules; this is only the assembly.

use std::sync::Arc;
use std::time::SystemTime;

use arm_control_core::bringup::{self, Bringup, BringupError, NodeEnds};
use arm_control_core::config::{ArmLaunch, ConfigError};
use arm_control_core::coordinator;
use arm_control_core::lift::{Lift, NoLift};
use arm_control_core::robot::{self, ARMS};
use arm_control_core::types::limb_names;
use arm_control_core::upstream::UpstreamMode;
use control_core::fault::Fault;
use control_core::loop_time::LoopTime;
use control_core::port::declared;
use control_core::robot_tree::{Placer, RobotTree};
use control_core::serving;
use control_core::supervision::{end_at_first_exit, spawn_supervised};
use frame_tree::{FrameName, FrameNameError};
use peppygen::consumed_topics::collision_ctrl::governor_control;
use peppygen::exposed_services::limb_state::get_limb_names;
use peppygen::{NodeRunner, Parameters, Result};
use robot_description::{Driven, OtherDescription, states};
use srs_model::ARM_DOF;
use tokio::task::JoinSet;
use tracing::info;

use workspace_core::surface_block::ArmBodies;

use crate::actions;
use crate::clock;
use crate::config::arm_params;
use crate::follow::follow_tree;
use crate::identity;
use crate::port;
use crate::startup;
use crate::streams;
use crate::transforms;
use crate::workspace::Workspace;
use crate::workspace_service;

/// Everything this node refuses to run on: a parameter, which `setup` refuses, or the
/// robot its initializer names, which ends the node with a [`Fault`] after `setup`
/// has returned.
///
/// Every variant either names what it rejected or carries the error it came from, so
/// this list is the one place to read what a launch can be rejected for and nothing
/// is flattened to a message on the way out. It exists because returning a refusal,
/// rather than panicking it, is what runs the runtime's shutdown hooks: a panic
/// unwinds straight past them.
#[derive(Debug, thiserror::Error)]
pub enum NodeError {
    #[error(transparent)]
    Config(#[from] ConfigError),

    #[error("the model the robot's initializer serves")]
    Model(#[source] robot::ModelError),

    #[error("the root link of the robot's description, the robot frame")]
    RobotFrame(#[source] FrameNameError),

    #[error(transparent)]
    OtherDescription(#[from] OtherDescription),

    #[error(transparent)]
    Bringup(#[from] BringupError),

    #[error("find the perception camera among the cameras the description carries")]
    PerceptionCamera(#[from] crate::workspace::PerceptionCameraError),

    #[error("build the arm bodies the workspace holds clear of a surface")]
    WorkspaceBodies(#[from] workspace_core::surface_block::ArmBodiesError),

    /// The runtime's own failures pass through unchanged rather than being
    /// re-wrapped, so a messaging or config error keeps the variant it was
    /// raised as.
    #[error(transparent)]
    Runtime(#[from] peppygen::Error),
}

/// This node's own results, distinct from `peppygen::Result`, which the runtime
/// takes at the boundary and which is what bare `Result` means in this crate.
type NodeResult<T = ()> = std::result::Result<T, NodeError>;

impl From<NodeError> for peppygen::Error {
    /// The one place this node's refusals meet the runtime's error type.
    ///
    /// A runtime error passes back unchanged; everything else is this node's own
    /// and travels as `Error::Node`, which keeps the wrapped error reachable
    /// through `Error::source` rather than flattening it to a message.
    fn from(e: NodeError) -> Self {
        match e {
            NodeError::Runtime(e) => e,
            other => peppygen::Error::Node(Box::new(other)),
        }
    }
}

/// The node's entry point, in the shape `NodeBuilder::run` (and the test harness) take
/// once `fault` is bound: parse every parameter, serve the limb names, follow the
/// robot's tree, and, on a task of its own, ask the robot's initializer for the model
/// and run the node for it. The initializer may start after this node, so `setup`
/// returns without its answer, and a robot this node cannot run raises `fault`, as
/// does the end of a simulation clock's ticks.
pub async fn setup(params: Parameters, node_runner: Arc<NodeRunner>, fault: Fault) -> Result<()> {
    let launch = ArmLaunch::parse(&arm_params(&params)).map_err(NodeError::Config)?;
    // Pairing timestamps read this instance's bound clock, so setpoint
    // consumers age samples on one timeline.
    peppygen::clock::init(&node_runner).await?;
    // The robot's tree, on the same clock, filled from the start, so a
    // command's placement finds every transform published since.
    let clock = clock::node_clock(&node_runner, fault.clone()).await?;
    let tree = Arc::new(
        RobotTree::new(launch.cache_window, clock)
            .expect("duration_from_secs gives a window above 0"),
    );
    follow_tree(&node_runner, tree.clone()).await?;
    info!(
        "a follower silent for over {:?} is frozen (followers report at {} Hz, control loop {} Hz)",
        launch.stale_limit, launch.follower_state_rate_hz, params.control_rate_hz
    );
    info!("following upstream {} commands", launch.upstream_mode);
    // Governor controls are optional and exclusive: zero producers leaves
    // the launch-time band standing, more than one is a mis-wired launch.
    // At most one producer is the slot's zero_or_one cardinality: an
    // over-bound launch is rejected at validation, never seen here.
    if governor_control::bound_producer(&node_runner).is_none() {
        info!("no governor_control producer bound; the launch-time band stands");
    }
    serve_limb_names(&node_runner);
    let token = node_runner.cancellation_token().clone();
    let run = run_once_identified(node_runner, launch, tree, fault.clone());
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

/// Asks the robot's initializer for the model until it answers, then runs the node for
/// it. A model this node does not drive, or a description it cannot build from,
/// raises `fault`.
async fn run_once_identified(
    node_runner: Arc<NodeRunner>,
    launch: ArmLaunch,
    tree: Arc<RobotTree>,
    fault: Fault,
) {
    let Some(identified) = identity::identify(&node_runner).await else {
        return;
    };
    let ran = match identified {
        Ok(driven) => run(&node_runner, launch, tree, driven),
        Err(refusal) => Err(refusal),
    };
    if let Err(refusal) = ran {
        let token = node_runner.cancellation_token().clone();
        fault.raise(refusal, || token.cancel());
    }
}

/// Brings the arms of `driven` up ([`bringup::bringup`]), and spawns the services answered
/// from bringup plus the readiness-gated coordination loop, every action handler and every
/// stream listener. Every command is placed by `tree` in the robot frame, the root link of
/// the description.
fn run(
    node_runner: &Arc<NodeRunner>,
    launch: ArmLaunch,
    tree: Arc<RobotTree>,
    driven: Driven<ARM_DOF, ARMS>,
) -> NodeResult {
    // The robot's description, held to the arms this node drives, for the life of the
    // process: the arm models, the self-collision model, the workspace, the transforms
    // and the postures all read it, and name what they read by its names.
    let driven: &'static Driven<ARM_DOF, ARMS> = Box::leak(Box::new(driven));
    let (model, description) = (driven.model(), driven.description());
    info!("driving {}", model.id());
    let ready = robot::postures_of(driven, states::READY).map_err(NodeError::Model)?;
    let home = robot::postures_of(driven, states::HOME).map_err(NodeError::Model)?;
    let robot_frame = description.root_link();
    let placer = Arc::new(Placer::new(
        tree.clone(),
        FrameName::parse(robot_frame).map_err(NodeError::RobotFrame)?,
        launch.lookup_timeout,
    ));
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
        bases,
        // An OpenArm stands on a fixed body, which carries no lift: the
        // robot's identity refuses a model of any other body.
        lift: _,
        meshes,
        ends,
    } = bringup::bringup(
        driven,
        &launch,
        LoopTime::host(clock::now_ns),
        SystemTime::now(),
    )?;

    // Where the robot can work, judged from its design on arm models of its
    // own (the planners own theirs), its ready posture and its perception
    // camera: a design with more than one candidate stops bringup here. The
    // arm bodies read the meshes on disk synchronously, so the meshes can
    // drop right after.
    let bodies = ArmBodies::new(description, meshes.path())?;
    drop(meshes);
    let workspace = Arc::new(Workspace::new(
        bringup::arm_models(description)?,
        &bases,
        &ready,
        bodies,
        description,
    )?);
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
    let upstream_mode = launch.upstream_mode;
    let stop_answer_timeout = launch.stop_answer_timeout;

    // Where the robot can work, answered for the life of the node from the
    // design alone, so ahead of the readiness gate.
    workspace_service::spawn(
        node_runner.clone(),
        node_runner.cancellation_token().clone(),
        workspace,
        placer.clone(),
    );

    // Gate exposing actions + streaming on the robot being ready, on a task of
    // its own.
    let runner = node_runner.clone();
    let token = node_runner.cancellation_token().clone();
    tokio::spawn(async move {
        if !startup::wait_until_ready(&runner).await {
            return;
        }

        // The coordination loop (owns the governor, both planners, the channels;
        // streams governed setpoints once both arms report) and the action
        // handlers are all meant to run for the life of the node.
        let mut set = JoinSet::new();
        let coordinating = runner.clone();
        let stopping = token.clone();
        set.spawn(async move {
            let transforms =
                declared("transforms", transforms::declare_publisher(&coordinating)).await?;
            let publishers = port::publishers(&coordinating, stamping, tree, transforms).await?;
            coordinator::run(
                publishers,
                governor,
                planners,
                channels,
                None::<Lift<NoLift>>,
                request_rx,
                path_checks,
                config_rx,
                run_config,
                async move { stopping.cancelled().await },
            )
            .await;
            Ok::<_, peppygen::Error>(())
        });
        set.spawn(actions::arm::run_move_arm_joints(
            runner.clone(),
            goal_txs.clone(),
            move_slots.clone(),
            readiness.clone(),
            arm_activity.clone(),
            limits,
        ));
        set.spawn(actions::path::run_execute_joint_path(
            runner.clone(),
            move_slots.clone(),
            readiness.clone(),
            arm_activity.clone(),
            limits,
            request_tx.clone(),
        ));
        set.spawn(actions::arm::run_move_arm(
            runner.clone(),
            placer.clone(),
            goal_txs.clone(),
            move_slots.clone(),
            readiness.clone(),
            arm_activity.clone(),
        ));
        // The limbs the posture moves claim and command: move_to_ready the
        // arms alone, and move_to_home the grippers, which it closes, then
        // the arms.
        let posture_arms = arm_control_core::actions::postures::Limbs {
            goal_txs,
            move_slots,
            activity: arm_activity.clone(),
        };
        let posture_grippers = arm_control_core::actions::postures::Limbs {
            goal_txs: gripper_goal_txs.clone(),
            move_slots: gripper_move_slots.clone(),
            activity: gripper_activity.clone(),
        };
        set.spawn(actions::postures::run_move_to_ready(
            runner.clone(),
            posture_arms.clone(),
            ready,
            readiness.clone(),
            None,
            request_tx.clone(),
            robot_frame,
        ));
        set.spawn(actions::postures::run_move_to_home(
            runner.clone(),
            posture_arms,
            home,
            readiness.clone(),
            Some(posture_grippers),
            request_tx.clone(),
            robot_frame,
        ));
        set.spawn(actions::gripper::run_move_gripper(
            runner.clone(),
            gripper_goal_txs,
            gripper_move_slots,
            gripper_readiness.clone(),
            gripper_activity.clone(),
        ));
        spawn_supervised(
            &mut set,
            actions::stop::run_robot_stop(
                runner.clone(),
                token.clone(),
                request_tx.clone(),
                stop_answer_timeout,
            ),
        );
        spawn_supervised(
            &mut set,
            actions::arm::run_check_arm_move(
                runner.clone(),
                token.clone(),
                placer.clone(),
                request_tx,
                readiness.clone(),
                arm_activity.clone(),
            ),
        );

        // Inbound listeners buffer the latest message into the watch slots. They
        // run under the same fatal-first-exit supervision as the rest of the backbone,
        // so a listener that dies takes the node down instead of leaving the
        // coordinator streaming on stale measured state or governor controls while
        // the node still reports healthy.
        // Exactly one upstream listener; the other slot kind is never
        // subscribed.
        match upstream_mode {
            UpstreamMode::Joints => spawn_supervised(
                &mut set,
                streams::run_joint_command_listener(runner.clone(), command_txs, arm_activity),
            ),
            UpstreamMode::Pose => spawn_supervised(
                &mut set,
                streams::run_pose_command_listener(
                    runner.clone(),
                    placer,
                    command_txs,
                    arm_activity,
                ),
            ),
        }
        spawn_supervised(
            &mut set,
            streams::run_gripper_command_listener(
                runner.clone(),
                gripper_command_txs,
                gripper_activity,
            ),
        );
        spawn_supervised(
            &mut set,
            streams::run_joint_state_listener(runner.clone(), measured_txs),
        );
        spawn_supervised(
            &mut set,
            streams::run_gripper_state_listener(runner.clone(), gripper_state_txs),
        );
        spawn_supervised(
            &mut set,
            streams::run_governor_config_listener(runner.clone(), config_tx),
        );

        end_at_first_exit(set, "backbone", || token.cancel()).await;
    });

    Ok(())
}
