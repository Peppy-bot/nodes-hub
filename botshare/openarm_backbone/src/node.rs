use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, SystemTime};

use control_core::fault::Fault;
use control_core::halt::serve_once_listed;
use control_core::move_slot::MoveSlot;
use control_core::positive_finite::{NotPositiveFinite, PositiveFinite};
use control_core::robot_tree::{Placer, RobotTree};
use control_core::serving;
use control_core::stream_window::StreamWindow;
use control_core::time::{
    RateOutOfRange, SecondsParameterError, duration_parameter, period_from_hz, wait_parameter,
};
use frame_tree::{FrameName, FrameNameError};
use peppygen::clock::PeppyClock;
use peppygen::consumed_topics::collision_ctrl::governor_control;
use peppygen::exposed_services::limb_state::get_limb_names;
use peppygen::{NodeRunner, Parameters, Result};
use robot_description::{Driven, OtherDescription, PerArm, states};
use srs_model::{ARM_DOF, JointVec};
use tokio::sync::{mpsc, watch};
use tokio::task::JoinSet;
use tracing::{error, info};

use crate::{
    base,
    fleet::Fleet,
    lift,
    motion::{LimbWriter, Limbs, Motion},
};
use base_control_core::config::BaseParameters;
use control_core::footprint::Footprint;
use lift_control_core::{LiftControl, LiftModel};
use self_collision_model::SelfCollisionModel;

use crate::actions;

use crate::follow::follow_tree;
use crate::identity;
use crate::startup;
use crate::streams;
use crate::upstream::UpstreamMode;

use arm_control_core::coordinator::{self, ArmChannels};
use arm_control_core::fleet::{FleetHold, HoldChange};
use arm_control_core::goal_queue::goal_queue;
use arm_control_core::governor;
use arm_control_core::liveness;
use arm_control_core::planner::{PlanConfig, Planner};
use arm_control_core::robot::{self, ARMS, LIMBS};
use arm_control_core::streams::Leaders;
use arm_control_core::transforms::JointTransforms;
use arm_control_core::types::limb_names;

const MAX_RATE_HZ: u32 = 1_000;

#[derive(Debug, thiserror::Error)]
pub enum NodeError {
    #[error("parameter control_rate_hz")]
    ControlRate(#[source] RateOutOfRange),

    #[error(transparent)]
    FollowerStaleTimeout(liveness::StaleTimeoutOutOfRange),

    #[error("parameter max_stream_ee_velocity_m_s")]
    EeVelocity(#[source] NotPositiveFinite),

    #[error("parameter start_tolerance_rad")]
    StartTolerance(#[source] NotPositiveFinite),

    #[error(transparent)]
    Seconds(#[from] SecondsParameterError),

    #[error("parameter max_joint_velocity_rad_s_{joint}")]
    JointVelocityCap {
        joint: usize,
        #[source]
        source: NotPositiveFinite,
    },

    #[error("parameter max_joint_acceleration_rad_s2_{joint}")]
    JointAccelerationCap {
        joint: usize,
        #[source]
        source: NotPositiveFinite,
    },

    #[error(
        "velocity_filter_cutoff_hz ({cutoff_hz}) must be in \
         (0, Nyquist = control_rate_hz/2 = {nyquist_hz})"
    )]
    FilterCutoff { cutoff_hz: f64, nyquist_hz: f64 },

    #[error("the model the robot's initializer serves")]
    Model(#[source] robot::ModelError),

    #[error("the root link of the robot's description, the robot frame")]
    RobotFrame(#[source] FrameNameError),

    #[error(transparent)]
    OtherDescription(#[from] OtherDescription),

    #[error(transparent)]
    UpstreamMode(#[from] crate::upstream::UnknownUpstreamMode),

    #[error("build the model of {arm}")]
    ArmModel {
        arm: &'static str,
        source: srs_model::SrsError,
    },

    #[error("create a scratch dir for the collision meshes")]
    MeshesScratchDir(#[source] std::io::Error),

    #[error("write the collision meshes to {dir:?}")]
    MeshesWrite {
        dir: std::path::PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("meshes dir path is not valid UTF-8: {0:?}")]
    MeshesPathNotUtf8(std::path::PathBuf),

    #[error("the self-collision governor's settings")]
    GovernorSettings(#[source] governor::GovernorError),

    #[error("build the self-collision governor")]
    Governor(#[source] governor::GovernorError),

    #[error(transparent)]
    BaseParameters(#[from] base_control_core::config::ConfigError),
    #[error(transparent)]
    BaseModel(#[from] base_control_core::model::ModelError),
    #[error(transparent)]
    Outline(#[from] robot_description::NoOutline),
    #[error(transparent)]
    Footprint(#[from] control_core::footprint::FootprintError),
    #[error(transparent)]
    Lift(#[from] robot_description::LiftError),
    #[error("select botshare_openarm_v2 with a lift")]
    MissingLift,
    #[error(transparent)]
    LiftModel(#[from] lift_control_core::LiftModelError),
    #[error(transparent)]
    Collision(#[from] self_collision_model::CollisionError),
    #[error("cannot initialize the base motion epoch")]
    Epoch(#[from] getrandom::Error),

    #[error("joint position limits must be finite and well-ordered (lo <= hi)")]
    JointLimits,

    #[error(transparent)]
    Runtime(#[from] peppygen::Error),
}

type NodeResult<T = ()> = std::result::Result<T, NodeError>;

impl From<NodeError> for peppygen::Error {
    fn from(e: NodeError) -> Self {
        match e {
            NodeError::Runtime(e) => e,
            other => peppygen::Error::Node(Box::new(other)),
        }
    }
}

pub(crate) fn spawn_supervised<F>(set: &mut JoinSet<Result<()>>, task: F)
where
    F: std::future::Future<Output = ()> + Send + 'static,
{
    set.spawn(async move {
        task.await;
        Ok(())
    });
}

async fn with_the_reports_read_first(
    joint_states: impl Future<Output = ()>,
    gripper_states: impl Future<Output = ()>,
    control: impl Future<Output = Result<()>>,
) -> Result<()> {
    tokio::select! {
        biased;
        () = joint_states => Ok(()),
        () = gripper_states => Ok(()),
        ended = control => ended,
    }
}

fn joint_caps(
    caps: JointVec,
    refuse: impl Fn(usize, NotPositiveFinite) -> NodeError,
) -> std::result::Result<JointVec, NodeError> {
    for (joint, cap) in caps.iter().enumerate() {
        PositiveFinite::parse(*cap).map_err(|source| refuse(joint + 1, source))?;
    }
    Ok(caps)
}

struct Launch {
    base: BaseParameters,
    cycle_period: Duration,
    follower_window: StreamWindow<Duration>,
    max_joint_velocity_rad_s: JointVec,
    max_joint_acceleration_rad_s2: JointVec,
    max_stream_ee_velocity: PositiveFinite,
    start_tolerance: PositiveFinite,
    stop_answer_timeout: Duration,
    velocity_filter_cutoff_hz: f64,
    upstream_mode: UpstreamMode,
    governor: governor::Settings,
    cache_window: Duration,
    lookup_timeout: Duration,
}

impl Launch {
    fn parse(params: &Parameters) -> NodeResult<Self> {
        let cycle_period =
            period_from_hz(params.control_rate_hz, MAX_RATE_HZ).map_err(NodeError::ControlRate)?;
        let follower_window = liveness::follower_window(
            params.follower_stale_timeout_s,
            params.control_rate_hz,
            cycle_period,
        )
        .map_err(NodeError::FollowerStaleTimeout)?;
        let max_joint_velocity_rad_s = joint_caps(
            [
                params.max_joint_velocity_rad_s_1,
                params.max_joint_velocity_rad_s_2,
                params.max_joint_velocity_rad_s_3,
                params.max_joint_velocity_rad_s_4,
                params.max_joint_velocity_rad_s_5,
                params.max_joint_velocity_rad_s_6,
                params.max_joint_velocity_rad_s_7,
            ],
            |joint, source| NodeError::JointVelocityCap { joint, source },
        )?;
        let max_joint_acceleration_rad_s2 = joint_caps(
            [
                params.max_joint_acceleration_rad_s2_1,
                params.max_joint_acceleration_rad_s2_2,
                params.max_joint_acceleration_rad_s2_3,
                params.max_joint_acceleration_rad_s2_4,
                params.max_joint_acceleration_rad_s2_5,
                params.max_joint_acceleration_rad_s2_6,
                params.max_joint_acceleration_rad_s2_7,
            ],
            |joint, source| NodeError::JointAccelerationCap { joint, source },
        )?;
        let max_stream_ee_velocity = PositiveFinite::parse(params.max_stream_ee_velocity_m_s)
            .map_err(NodeError::EeVelocity)?;
        let start_tolerance =
            PositiveFinite::parse(params.start_tolerance_rad).map_err(NodeError::StartTolerance)?;
        let cache_window = duration_parameter("cache_window_s", params.cache_window_s)?;
        let lookup_timeout = wait_parameter("lookup_timeout_s", params.lookup_timeout_s)?;
        let stop_answer_timeout =
            duration_parameter("stop_answer_timeout_s", params.stop_answer_timeout_s)?;
        let nyquist_hz = params.control_rate_hz as f64 / 2.0;
        if !(params.velocity_filter_cutoff_hz.is_finite()
            && params.velocity_filter_cutoff_hz > 0.0
            && params.velocity_filter_cutoff_hz < nyquist_hz)
        {
            return Err(NodeError::FilterCutoff {
                cutoff_hz: params.velocity_filter_cutoff_hz,
                nyquist_hz,
            });
        }
        let governor = governor::Settings::parse(
            params.d_stop_m,
            params.d_safe_m,
            max_joint_velocity_rad_s
                .iter()
                .copied()
                .fold(0.0_f64, f64::max),
            max_stream_ee_velocity,
            params.max_gripper_rate_frac_s,
            params.collision_governor_enabled,
        )
        .map_err(NodeError::GovernorSettings)?;
        Ok(Self {
            base: base::config::parse(params)?,
            cycle_period,
            follower_window,
            max_joint_velocity_rad_s,
            max_joint_acceleration_rad_s2,
            max_stream_ee_velocity,
            start_tolerance,
            stop_answer_timeout,
            velocity_filter_cutoff_hz: params.velocity_filter_cutoff_hz,
            upstream_mode: params.upstream_mode.parse::<UpstreamMode>()?,
            governor,
            cache_window,
            lookup_timeout,
        })
    }
}

pub async fn setup(params: Parameters, node_runner: Arc<NodeRunner>, fault: Fault) -> Result<()> {
    let launch = Launch::parse(&params)?;
    launch.upstream_mode.admit_arm_writers(&node_runner)?;
    let clock = peppygen::clock::init(&node_runner).await?;
    let tree_clock = control_core::node_clock!(node_runner, clock);
    let tree = Arc::new(
        RobotTree::new(launch.cache_window, tree_clock)
            .expect("duration_from_secs gives a window above 0"),
    );
    follow_tree(&node_runner, tree.clone()).await?;
    info!(
        "a follower silent for over {} s is frozen (control loop {} Hz)",
        params.follower_stale_timeout_s, params.control_rate_hz
    );
    info!("following upstream {} commands", launch.upstream_mode);
    if governor_control::bound_producer(&node_runner).is_none() {
        info!("no governor_control producer bound; the launch-time band stands");
    }
    serve_limb_names(&node_runner);
    let (fleet_hold, hold_changes) = FleetHold::new();
    let token = node_runner.cancellation_token().clone();
    let fleet_hold = Fleet {
        base: base::port::BaseStatus::new(
            fleet_hold.gate().clone(),
            getrandom::u64().map_err(NodeError::Epoch)?,
        ),
        arms: fleet_hold,
        interruptions: watch::channel(String::new()).0,
    };
    let following = fleet_hold.clone().follow(node_runner.clone())?;
    tokio::spawn(
        fault
            .clone()
            .raise_on_panic("the follow of the fleet", following, move || token.cancel()),
    );
    let token = node_runner.cancellation_token().clone();
    let run = run_once_identified(
        node_runner,
        launch,
        clock,
        tree,
        fleet_hold,
        hold_changes,
        fault.clone(),
    );
    tokio::spawn(
        fault.raise_on_panic("the start for the robot's model", run, move || {
            token.cancel()
        }),
    );
    Ok(())
}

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

async fn run_once_identified(
    node_runner: Arc<NodeRunner>,
    launch: Launch,
    clock: PeppyClock,
    tree: Arc<RobotTree>,
    fleet_hold: Fleet,
    hold_changes: mpsc::UnboundedReceiver<HoldChange>,
    fault: Fault,
) {
    let Some(identified) = identity::identify(&node_runner).await else {
        return;
    };
    let ran = match identified {
        Ok(driven) => run(
            &node_runner,
            launch,
            clock,
            tree,
            fleet_hold,
            hold_changes,
            driven,
        ),
        Err(refusal) => Err(refusal),
    };
    if let Err(refusal) = ran {
        let token = node_runner.cancellation_token().clone();
        fault.raise(refusal, || token.cancel());
    }
}

fn run(
    node_runner: &Arc<NodeRunner>,
    launch: Launch,
    clock: PeppyClock,
    tree: Arc<RobotTree>,
    fleet_hold: Fleet,
    hold_changes: mpsc::UnboundedReceiver<HoldChange>,
    driven: Driven<ARM_DOF, ARMS>,
) -> NodeResult {
    let Launch {
        base,
        cycle_period,
        follower_window,
        max_joint_velocity_rad_s,
        max_joint_acceleration_rad_s2,
        max_stream_ee_velocity,
        start_tolerance,
        stop_answer_timeout,
        velocity_filter_cutoff_hz,
        upstream_mode,
        governor: governor_settings,
        cache_window: _,
        lookup_timeout,
    } = launch;
    let driven: &'static Driven<ARM_DOF, ARMS> = Box::leak(Box::new(driven));
    let (model, description) = (driven.model(), driven.description());
    info!("driving {}", model.id());
    let ready = robot::postures_of(driven, states::READY).map_err(NodeError::Model)?;
    let home = robot::postures_of(driven, states::HOME).map_err(NodeError::Model)?;
    let robot_frame = description.root_link();
    let placer = Arc::new(Placer::new(
        tree.clone(),
        FrameName::parse(robot_frame).map_err(NodeError::RobotFrame)?,
        lookup_timeout,
    ));

    let build_arms = || {
        PerArm::from_fn(|arm| {
            srs_model::Arm::from_description(description, &description.arms()[arm.place()]).map_err(
                |source| NodeError::ArmModel {
                    arm: LIMBS.arm_name(arm),
                    source,
                },
            )
        })
        .transpose()
    };
    let models = build_arms()?;
    info!("arm models loaded");

    let meshes_tmp = tempfile::tempdir().map_err(NodeError::MeshesScratchDir)?;
    model
        .write_meshes_to(meshes_tmp.path())
        .map_err(|source| NodeError::MeshesWrite {
            dir: meshes_tmp.path().to_path_buf(),
            source,
        })?;
    let meshes_dir = meshes_tmp
        .path()
        .to_str()
        .ok_or_else(|| NodeError::MeshesPathNotUtf8(meshes_tmp.path().to_path_buf()))?;

    let launch_config = governor_settings.launch_config();
    let governor = governor::Governor::build(description, meshes_dir, governor_settings)
        .map_err(NodeError::Governor)?;
    info!(
        "self-collision governor ready (d_stop_m={} d_safe_m={} default {})",
        launch_config.d_stop,
        launch_config.d_safe,
        if launch_config.enabled {
            "ENABLED"
        } else {
            "DISABLED"
        },
    );

    let started = SystemTime::now();
    let base = Arc::new(base.configure(model.id(), started)?);
    let mut geometry = SelfCollisionModel::from_description(description, meshes_dir)?;
    let outline = robot_description::Outline::from_projected_vertices(
        geometry
            .fixed_pieces_in_root()
            .iter()
            .flat_map(|(_, pieces)| pieces)
            .flat_map(|piece| {
                piece
                    .vertices()
                    .map(|p| ([p.x, p.y], piece.hull().inflation()))
            }),
    )?;
    let footprint = Footprint::parse(&outline.corners())?;
    let lift = LiftModel::of(
        description.lift()?.ok_or(NodeError::MissingLift)?,
        lift::SLOT,
    )?;
    tokio::spawn(base::services::serve_describe_base(
        node_runner.clone(),
        base.clone(),
        footprint,
    ));
    tokio::spawn(lift::describe(node_runner.clone(), lift.clone()));

    let joint_transforms = JointTransforms::new(description, started);

    let limits = PerArm::from_fn(|arm| models[arm].limits());
    if !limits
        .iter()
        .flatten()
        .all(|l| l.lo.is_finite() && l.hi.is_finite() && l.lo <= l.hi)
    {
        return Err(NodeError::JointLimits);
    }
    let readings = crate::clock::readings(clock.clone());
    let plan_cfg = |limits| PlanConfig {
        cycle_period,
        max_joint_velocity_rad_s,
        max_joint_acceleration_rad_s2,
        stream_ee_velocity_m_s: max_stream_ee_velocity.get(),
        limits,
        start_tolerance_rad: start_tolerance.get(),
        robot_frame,
        clock: readings.clone(),
    };
    let planners = models.map(|arm, model| Planner::new(arm, model, plan_cfg(limits[arm])));

    let command_txs = PerArm::from_fn(|_| watch::channel(None).0);
    let gripper_command_txs = PerArm::from_fn(|_| watch::channel(None).0);
    let measured_txs = PerArm::from_fn(|_| watch::channel(None).0);
    let gripper_state_txs = PerArm::from_fn(|_| watch::channel(None).0);
    let (request_tx, request_rx) = mpsc::channel(8);
    let move_slots = PerArm::from_fn(|_| MoveSlot::default());
    let gripper_move_slots = PerArm::from_fn(|_| MoveSlot::default());
    let fresh = PerArm::from_fn(|_| Arc::new(AtomicBool::new(false)));
    let gripper_fresh = PerArm::from_fn(|_| Arc::new(AtomicBool::new(false)));
    let (config_tx, config_rx) = watch::channel(launch_config);

    let arm_activity = PerArm::from_fn(|_| LimbWriter::default());
    let gripper_activity = PerArm::from_fn(|_| LimbWriter::default());
    let (goal_txs, channels) = PerArm::from_fn(|arm| {
        let (goal_tx, goals) = goal_queue(1);
        let (gripper_goal_tx, gripper_goals) = goal_queue(1);
        let channels = ArmChannels {
            command: command_txs[arm].clone(),
            gripper_command: gripper_command_txs[arm].clone(),
            leader: arm_activity[arm].followed.clone(),
            gripper_leader: gripper_activity[arm].followed.clone(),
            measured: measured_txs[arm].subscribe(),
            gripper: gripper_state_txs[arm].subscribe(),
            goals,
            move_slot: move_slots[arm].clone(),
            gripper_goals,
            gripper_move_slot: gripper_move_slots[arm].clone(),
            fresh: fresh[arm].clone(),
            gripper_fresh: gripper_fresh[arm].clone(),
            fleet_hold: fleet_hold.arms.reader(),
        };
        ((goal_tx, gripper_goal_tx), channels)
    })
    .unzip();
    let (goal_txs, gripper_goal_txs) = goal_txs.unzip();

    let limbs = Limbs {
        arms: PerArm::from_fn(|i| measured_txs[i].subscribe()),
        grippers: PerArm::from_fn(|i| gripper_state_txs[i].subscribe()),
        arm_slots: move_slots.clone(),
        gripper_slots: gripper_move_slots.clone(),
        arm_activity: arm_activity.clone(),
        gripper_activity: gripper_activity.clone(),
        home,
        window: follower_window,
    };
    let motion = Motion::new(
        fleet_hold.clone(),
        clock.clone(),
        limbs,
        LiftControl::new(lift),
        geometry,
        outline,
    );
    let runner = node_runner.clone();
    let token = node_runner.cancellation_token().clone();
    let gate = fleet_hold.arms.gate().clone();
    tokio::spawn(async move {
        if !startup::wait_until_ready(&runner).await {
            return;
        }
        let stopping = token.clone();
        serve_once_listed(stopping.cancelled(), &gate, move || async move {
            let mut set = JoinSet::new();
            let base_publishers = match base::port::Publishers::declare(
                &runner,
                tree.clone(),
                motion.clone(),
            )
            .await
            {
                Ok(publishers) => publishers,
                Err(error) => {
                    error!("base publishers: {error}");
                    token.cancel();
                    return;
                }
            };
            let base_events = base::start(
                &mut set,
                runner.clone(),
                clock.clone(),
                base,
                placer.clone(),
                base_publishers,
                motion.clone(),
            );
            let (lift_tx, lift_rx) = mpsc::channel(1);
            set.spawn(lift::run(
                runner.clone(),
                motion.clone(),
                lift_rx,
                lift::Transforms {
                    description,
                    started,
                    tree: tree.clone(),
                },
                cycle_period,
            ));
            set.spawn(lift::goals(runner.clone(), motion.clone(), lift_tx.clone()));
            let joint_states = streams::run_joint_state_listener(
                runner.clone(),
                clock.clone(),
                follower_window,
                measured_txs,
            );
            let gripper_states = streams::run_gripper_state_listener(
                runner.clone(),
                clock.clone(),
                follower_window,
                gripper_state_txs,
            );
            let control_runner = runner.clone();
            let loop_clock = readings.clone();
            let mount = motion.clone();
            let control = async move {
                let publishers =
                    crate::publish::Publishers::declare(&control_runner, joint_transforms, tree)
                        .await?;
                coordinator::run(
                    publishers,
                    governor,
                    planners,
                    channels,
                    request_rx,
                    config_rx,
                    Some(Box::new(move || mount.arm_mount_height())),
                    hold_changes,
                    coordinator::RunConfig {
                        cycle_period,
                        follower_window,
                        velocity_filter_cutoff_hz,
                    },
                    loop_clock,
                    crate::clock::Instance(clock),
                    control_runner.cancellation_token().cancelled(),
                )
                .await
                .map_err(|reason| peppygen::Error::Node(reason.into()))
            };
            set.spawn(with_the_reports_read_first(
                joint_states,
                gripper_states,
                control,
            ));
            let arm_leaders = Leaders {
                activity: arm_activity.clone().map(|_, writer| writer.arrived),
                clock: readings.clone(),
            };
            let gripper_leaders = Leaders {
                activity: gripper_activity.clone().map(|_, writer| writer.arrived),
                clock: readings,
            };
            set.spawn(actions::arm::run_move_arm_joints(
                runner.clone(),
                motion.clone(),
                goal_txs.clone(),
                move_slots.clone(),
                fresh.clone(),
                arm_leaders.clone(),
                limits,
            ));
            set.spawn(actions::path::run_execute_joint_path(
                runner.clone(),
                motion.clone(),
                move_slots.clone(),
                fresh.clone(),
                arm_leaders.clone(),
                limits,
                request_tx.clone(),
            ));
            set.spawn(actions::arm::run_move_arm(
                runner.clone(),
                motion.clone(),
                placer.clone(),
                goal_txs.clone(),
                move_slots.clone(),
                fresh.clone(),
                arm_leaders.clone(),
            ));
            let posture_arms = arm_control_core::actions::postures::Limbs {
                goal_txs,
                move_slots,
                leaders: arm_leaders.clone(),
            };
            let posture_grippers = arm_control_core::actions::postures::Limbs {
                goal_txs: gripper_goal_txs.clone(),
                move_slots: gripper_move_slots.clone(),
                leaders: gripper_leaders.clone(),
            };
            set.spawn(actions::postures::run_move_to_ready(
                runner.clone(),
                motion.clone(),
                posture_arms.clone(),
                ready,
                fresh.clone(),
                None,
                request_tx.clone(),
                robot_frame,
            ));
            set.spawn(actions::postures::run_move_to_home(
                runner.clone(),
                motion.clone(),
                posture_arms,
                home,
                fresh.clone(),
                Some(posture_grippers),
                request_tx.clone(),
                robot_frame,
            ));
            set.spawn(actions::gripper::run_move_gripper(
                runner.clone(),
                motion.clone(),
                gripper_goal_txs,
                gripper_move_slots,
                gripper_fresh.clone(),
                gripper_leaders,
            ));
            set.spawn(actions::stop::run_robot_stop(
                runner.clone(),
                token.clone(),
                request_tx.clone(),
                stop_answer_timeout,
                base_events,
                lift_tx,
                motion.clone(),
            ));
            spawn_supervised(
                &mut set,
                actions::arm::run_check_arm_move(
                    runner.clone(),
                    token.clone(),
                    motion.clone(),
                    placer.clone(),
                    request_tx,
                    fresh.clone(),
                    arm_leaders,
                ),
            );

            match upstream_mode {
                UpstreamMode::Joints => spawn_supervised(
                    &mut set,
                    streams::run_joint_command_listener(
                        runner.clone(),
                        command_txs,
                        arm_activity,
                        motion.clone(),
                    ),
                ),
                UpstreamMode::Pose => spawn_supervised(
                    &mut set,
                    streams::run_pose_command_listener(
                        runner.clone(),
                        placer,
                        command_txs,
                        arm_activity,
                        motion.clone(),
                    ),
                ),
            }
            spawn_supervised(
                &mut set,
                streams::run_gripper_command_listener(
                    runner.clone(),
                    gripper_command_txs,
                    gripper_activity,
                    motion,
                ),
            );
            spawn_supervised(
                &mut set,
                streams::run_governor_config_listener(runner.clone(), config_tx),
            );

            if let Some(joined) = set.join_next().await {
                match joined {
                    Ok(Ok(())) => error!("backbone task exited; shutting node down"),
                    Ok(Err(e)) => error!(error = %e, "backbone task failed; shutting node down"),
                    Err(e) if e.is_panic() => {
                        error!(error = %e, "backbone task panicked; shutting node down")
                    }
                    Err(e) => error!(error = %e, "backbone task join failed; shutting node down"),
                }
            }
            token.cancel();
            set.shutdown().await;
        })
        .await;
    });

    Ok(())
}
