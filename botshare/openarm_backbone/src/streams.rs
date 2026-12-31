use std::fmt::Display;
use std::future::{Future, ready};
use std::ops::ControlFlow;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use control_core::geometry::{Pose, Stamped};
use control_core::positive_finite::PositiveFinite;
use control_core::receiving::{Tagged, receive, tagged};
use control_core::robot_tree::Placer;
use control_core::stream_window::StreamWindow;
use control_core::throttle::{LOG_WINDOW, Throttle};
use peppygen::clock::PeppyClock;
use peppygen::consumed_topics::collision_ctrl::governor_control as collision_ctrl_governor_control;
use peppygen::consumed_topics::{
    leader_left_arm, leader_left_arm_pose, leader_left_gripper, leader_right_arm,
    leader_right_arm_pose, leader_right_gripper, left_arm, left_gripper, right_arm, right_gripper,
};
use peppygen::{NodeRunner, ProducerRef, Turn, write_access};
use peppylib::runtime::CancellationToken;
use peppylib::write_access::EndpointWriter;
use robot_description::{ArmId, PerArm};
use srs_model::JointVec;
use tokio::sync::watch;
use tracing::{error, warn};

use arm_control_core::robot::{ARMS, LIMBS};
use arm_control_core::streams::{ArmState, GovernorConfig, GripperCommand, GripperState, Leaders};
use arm_control_core::upstream::Upstream;

struct Report<T> {
    timestamp: SystemTime,
    arrival: Instant,
    payload: T,
}

struct FollowerReports<T> {
    epoch: u64,
    newest: PerArm<Option<SystemTime>, ARMS>,
    early: PerArm<Option<Report<T>>, ARMS>,
    incoming: Option<(ArmId, Report<T>)>,
}

impl<T> FollowerReports<T> {
    fn new(epoch: u64) -> Self {
        Self {
            epoch,
            newest: PerArm::from_fn(|_| None),
            early: PerArm::from_fn(|_| None),
            incoming: None,
        }
    }

    fn observe_epoch(&mut self, epoch: u64) {
        if self.epoch != epoch {
            *self = Self::new(epoch);
        }
    }

    fn next(
        &mut self,
        epoch: u64,
        now: Instant,
        time: Option<SystemTime>,
        simulated: bool,
        window: StreamWindow<Duration>,
    ) -> Option<(ArmId, Report<T>)> {
        self.observe_epoch(epoch);
        for arm in slot_arms() {
            let Some(report) = &self.early[arm] else {
                continue;
            };
            if !window.streams(Some(report.arrival), now) {
                self.early[arm] = None;
            } else if time.is_some_and(|at| at >= report.timestamp) {
                return Some((arm, self.early[arm].take().expect("a pending report")));
            }
        }
        let (arm, report) = self.incoming.take()?;
        if self.newest[arm].is_some_and(|stamp| report.timestamp <= stamp) {
            return None;
        }
        if time.is_some_and(|at| report.timestamp <= at) {
            return Some((arm, report));
        }
        if simulated
            && time.is_none_or(|at| {
                window.streams(
                    Some(Duration::ZERO),
                    report
                        .timestamp
                        .duration_since(at)
                        .expect("an early report"),
                )
            })
            && self.early[arm]
                .as_ref()
                .is_none_or(|prior| report.timestamp < prior.timestamp)
        {
            self.early[arm] = Some(report);
        }
        None
    }
}

async fn follow_states<Raw, Parsed>(
    what: &'static str,
    runner: Arc<NodeRunner>,
    mut clock: PeppyClock,
    window: StreamWindow<Duration>,
    mut next_message: impl AsyncFnMut() -> Received<(SystemTime, Raw)>,
    parse: impl Fn(Instant, SystemTime, Raw) -> Result<Parsed, &'static str>,
    latest: PerArm<watch::Sender<Option<Parsed>>, ARMS>,
) {
    let mut reports = FollowerReports::new(clock.steps_back());
    let simulated = clock.origin().is_some();
    let next_state = async move || loop {
        let epoch = clock.steps_back();
        let now = clock.monotonic();
        let time = clock.now().ok();
        if let Some((arm, report)) = reports.next(epoch, now, time, simulated, window) {
            let age = time.and_then(|at| at.duration_since(report.timestamp).ok());
            let Some(measured) = age.and_then(|age| now.checked_sub(age)) else {
                continue;
            };
            let since = measured.min(report.arrival);
            if !window.streams(Some(since), now) || epoch != clock.steps_back() {
                continue;
            }
            let result = parse(since, report.timestamp, report.payload).map_err(str::to_owned);
            if result.is_ok() {
                reports.newest[arm] = Some(report.timestamp);
            }
            return Ok(Some((arm, result)));
        }
        let message = tokio::select! {
            _ = clock.next_tick(), if reports.early.iter().any(Option::is_some) => continue,
            next = next_message() => next?,
        };
        let Some((arm, (timestamp, payload))) = message else {
            return Ok(None);
        };
        reports.observe_epoch(clock.steps_back());
        reports.incoming = Some((
            arm,
            Report {
                timestamp,
                arrival: clock.monotonic(),
                payload,
            },
        ));
    };
    follow_both(
        what,
        runner.cancellation_token().cancelled(),
        next_state,
        ready,
        move |arm, state| {
            latest[arm].send_replace(Some(state));
        },
    )
    .await;
}

async fn follower_links(
    what: &'static str,
    runner: &NodeRunner,
    devices: [(&str, Option<&ProducerRef>); ARMS],
) -> Option<PerArm<Option<EndpointWriter>, ARMS>> {
    let mut links = PerArm::from_fn(|_| None);
    for (arm, (slot, device)) in slot_arms().into_iter().zip(devices) {
        let Some(device) = device else {
            continue;
        };
        let link = match runner.endpoint_writer(slot, device).await {
            Ok(link) => link,
            Err(e) => {
                error!("{what}: the write access to {slot}: {e}");
                return None;
            }
        };
        if !link.wait_linked().await {
            return None;
        }
        links[arm] = Some(link);
    }
    Some(links)
}

async fn next_linked<Raw>(
    links: &PerArm<Option<EndpointWriter>, ARMS>,
    next_message: &mut impl AsyncFnMut() -> Received<Raw>,
) -> Received<Raw> {
    loop {
        let message = next_message().await?;
        let linked = message.as_ref().is_none_or(|(arm, _)| {
            let link = links[*arm].as_ref();
            link.and_then(EndpointWriter::linked_turn).is_some()
        });
        if linked {
            return Ok(message);
        }
    }
}

fn parse_joint_state(
    received: Instant,
    timestamp: SystemTime,
    positions: Vec<f64>,
    velocities: Vec<f64>,
) -> Result<ArmState, &'static str> {
    let finite = positions
        .iter()
        .chain(velocities.iter())
        .all(|v| v.is_finite());
    let Ok(positions) = JointVec::try_from(positions) else {
        return Err("a non-arm joint count");
    };
    let Ok(velocities) = JointVec::try_from(velocities) else {
        return Err("a velocity count that does not match its joints");
    };
    if !finite {
        return Err("non-finite values");
    }
    Ok(ArmState {
        positions,
        velocities,
        timestamp,
        received,
    })
}

fn parse_joint_command(positions: Vec<f64>) -> Result<Upstream, &'static str> {
    let finite = positions.iter().all(|v| v.is_finite());
    let Ok(positions) = JointVec::try_from(positions) else {
        return Err("a non-arm joint count");
    };
    if !finite {
        return Err("non-finite values");
    }
    Ok(Upstream::Joints(positions))
}

struct PoseSetpoint {
    frame: Option<String>,
    timestamp: Option<SystemTime>,
    position: [f64; 3],
    orientation: [f64; 4],
}

async fn place_pose_command(
    placer: Arc<Placer>,
    setpoint: PoseSetpoint,
) -> Result<Upstream, String> {
    let stamped = Pose::parse(setpoint.position, setpoint.orientation)
        .and_then(|pose| {
            let frame = placer.frame_of(setpoint.frame.as_deref());
            Stamped::parse(frame, setpoint.timestamp, pose)
        })
        .map_err(|e| format!("a pose no contract takes: {e}"))?;
    let placed = placer
        .place(&stamped)
        .await
        .map_err(|e| format!("a pose the robot's tree cannot place: {e}"))?;
    Ok(Upstream::Pose(placed.value.into()))
}

fn parse_gripper_command(opening: f64, max_effort: f64) -> Result<GripperCommand, &'static str> {
    if !opening.is_finite() || !max_effort.is_finite() {
        return Err("non-finite values");
    }
    if max_effort < 0.0 {
        return Err("a negative max_effort");
    }
    Ok(GripperCommand {
        opening,
        max_effort: PositiveFinite::parse(max_effort).ok(),
    })
}

fn parse_gripper_state(
    received: Instant,
    timestamp: SystemTime,
    opening: f64,
    effort: f64,
    max_effort: f64,
) -> Result<GripperState, &'static str> {
    if !opening.is_finite() || !effort.is_finite() || !max_effort.is_finite() {
        return Err("non-finite values");
    }
    if max_effort < 0.0 {
        return Err("a negative effort ceiling");
    }
    Ok(GripperState {
        fraction: opening.clamp(0.0, 1.0),
        effort,
        max_effort,
        timestamp,
        received,
    })
}

fn slot_arms() -> [ArmId; ARMS] {
    PerArm::from_fn(|arm| arm).into_array()
}

async fn subscribe_both<L, R>(
    what: &'static str,
    left: impl Future<Output = peppygen::Result<L>>,
    right: impl Future<Output = peppygen::Result<R>>,
) -> Option<(L, R)> {
    match tokio::join!(left, right) {
        (Ok(l), Ok(r)) => Some((l, r)),
        (l, r) => {
            error!("{what} subscribe: left {:?}, right {:?}", l.err(), r.err());
            None
        }
    }
}

type Received<Raw> = Result<Option<(ArmId, Raw)>, Tagged<ArmId, peppygen::Error>>;

async fn follow_both<Raw, Parsed, Reason: Display, Parsing>(
    what: &'static str,
    cancelled: impl Future<Output = ()>,
    mut next_message: impl AsyncFnMut() -> Received<Raw>,
    parse: impl Fn(Raw) -> Parsing,
    take: impl Fn(ArmId, Parsed),
) where
    Parsing: Future<Output = Result<Parsed, Reason>>,
{
    let mut reject_warn = Throttle::new(LOG_WINDOW);
    let stream = what.to_owned();
    let named_errors = async move || {
        next_message()
            .await
            .map_err(|Tagged { tag, error }| Tagged {
                tag: LIMBS.arm_name(tag),
                error,
            })
    };
    receive(what, cancelled, named_errors, async move |(arm, raw)| {
        match parse(raw).await {
            Ok(parsed) => take(arm, parsed),
            Err(reason) => {
                if reject_warn.admit() {
                    warn!(
                        "{stream}: dropping {} message with {reason}",
                        LIMBS.arm_name(arm)
                    );
                }
            }
        }
        ControlFlow::Continue(())
    })
    .await;
}

async fn follow_leaders<Raw, Command, Reason: Display, Parsing>(
    what: &'static str,
    cancelled: impl Future<Output = ()>,
    next_command: impl AsyncFnMut() -> Received<(Turn, Raw)>,
    parse: impl Fn(Raw) -> Parsing,
    latest: PerArm<watch::Sender<Option<Command>>, ARMS>,
    leaders: Leaders,
    motion: crate::motion::Motion,
) where
    Parsing: Future<Output = Result<Command, Reason>>,
{
    let incoming = motion.clone();
    follow_both(
        what,
        cancelled,
        next_command,
        move |(turn, raw)| {
            let epoch = incoming.stream_epoch();
            let parsing = parse(raw);
            async move { parsing.await.map(|command| (epoch, turn, command)) }
        },
        move |arm, (epoch, turn, command)| {
            let Some(_permit) = turn.try_apply() else {
                return;
            };
            motion.stream(epoch, || {
                latest[arm].send_replace(Some(command));
                leaders.activity[arm].note(leaders.clock.monotonic(), active(turn.clone()));
            });
        },
    )
    .await;
}

fn active(turn: Turn) -> impl Fn() -> bool {
    move || turn.is_active()
}

const POSE_STREAM: &str = "upstream pose_setpoints";
pub async fn run_pose_command_listener(
    runner: Arc<NodeRunner>,
    placer: Arc<Placer>,
    latest: PerArm<watch::Sender<Option<Upstream>>, ARMS>,
    leaders: Leaders,
    motion: crate::motion::Motion,
) {
    let [left_arm, right_arm] = slot_arms();
    let Some((mut left, mut right)) = subscribe_both(
        POSE_STREAM,
        leader_left_arm_pose::pose_setpoints::subscribe(&runner),
        leader_right_arm_pose::pose_setpoints::subscribe(&runner),
    )
    .await
    else {
        return;
    };
    follow_pose_setpoints(
        runner.cancellation_token(),
        async move || {
            tagged(
                left_arm,
                left.next().await.map(|m| {
                    m.map(|(turn, msg)| {
                        let setpoint = PoseSetpoint {
                            frame: msg.frame,
                            timestamp: msg.timestamp,
                            position: msg.position,
                            orientation: msg.orientation,
                        };
                        (turn, setpoint)
                    })
                }),
            )
        },
        async move || {
            tagged(
                right_arm,
                right.next().await.map(|m| {
                    m.map(|(turn, msg)| {
                        let setpoint = PoseSetpoint {
                            frame: msg.frame,
                            timestamp: msg.timestamp,
                            position: msg.position,
                            orientation: msg.orientation,
                        };
                        (turn, setpoint)
                    })
                }),
            )
        },
        placer,
        latest,
        leaders,
        motion,
    )
    .await;
}

async fn follow_pose_setpoints(
    stopped: &CancellationToken,
    next_left: impl AsyncFnMut() -> Received<(Turn, PoseSetpoint)>,
    next_right: impl AsyncFnMut() -> Received<(Turn, PoseSetpoint)>,
    placer: Arc<Placer>,
    latest: PerArm<watch::Sender<Option<Upstream>>, ARMS>,
    leaders: Leaders,
    motion: crate::motion::Motion,
) {
    let left_placer = placer.clone();
    tokio::select! {
        () = follow_leaders(
            POSE_STREAM,
            stopped.cancelled(),
            next_left,
            move |setpoint| place_pose_command(left_placer.clone(), setpoint),
            latest.clone(),
            leaders.clone(), motion.clone(),
        ) => {}
        () = follow_leaders(
            POSE_STREAM,
            stopped.cancelled(),
            next_right,
            move |setpoint| place_pose_command(placer.clone(), setpoint),
            latest,
            leaders, motion,
        ) => {}
    }
}

pub async fn run_joint_command_listener(
    runner: Arc<NodeRunner>,
    latest: PerArm<watch::Sender<Option<Upstream>>, ARMS>,
    leaders: Leaders,
    motion: crate::motion::Motion,
) {
    const WHAT: &str = "upstream joint_setpoints";
    let [left_arm, right_arm] = slot_arms();
    let Some((mut left, mut right)) = subscribe_both(
        WHAT,
        leader_left_arm::joint_setpoints::subscribe(&runner),
        leader_right_arm::joint_setpoints::subscribe(&runner),
    )
    .await
    else {
        return;
    };
    follow_leaders(
        WHAT,
        runner.cancellation_token().cancelled(),
        async move || {
            tokio::select! {
                r = left.next() => tagged(left_arm, r.map(|m| m.map(|(turn, msg)| (turn, msg.positions)))),
                r = right.next() => tagged(right_arm, r.map(|m| m.map(|(turn, msg)| (turn, msg.positions)))),
            }
        },
        |positions| ready(parse_joint_command(positions)),
        latest,
        leaders, motion,
    )
    .await;
}

pub async fn run_gripper_command_listener(
    runner: Arc<NodeRunner>,
    latest: PerArm<watch::Sender<Option<GripperCommand>>, ARMS>,
    leaders: Leaders,
    motion: crate::motion::Motion,
) {
    const WHAT: &str = "upstream gripper_setpoints";
    let [left_arm, right_arm] = slot_arms();
    let Some((mut left, mut right)) = subscribe_both(
        WHAT,
        leader_left_gripper::gripper_setpoints::subscribe(&runner),
        leader_right_gripper::gripper_setpoints::subscribe(&runner),
    )
    .await
    else {
        return;
    };
    follow_leaders(
        WHAT,
        runner.cancellation_token().cancelled(),
        async move || tokio::select! {
            r = left.next() => tagged(left_arm, r.map(|m| m.map(|(turn, msg)| (turn, (msg.opening, msg.max_effort))))),
            r = right.next() => tagged(right_arm, r.map(|m| m.map(|(turn, msg)| (turn, (msg.opening, msg.max_effort))))),
        },
        |(opening, max_effort)| ready(parse_gripper_command(opening, max_effort)),
        latest,
        leaders, motion,
    )
    .await;
}

pub async fn run_joint_state_listener(
    runner: Arc<NodeRunner>,
    clock: PeppyClock,
    window: StreamWindow<Duration>,
    latest: PerArm<watch::Sender<Option<ArmState>>, ARMS>,
) {
    const WHAT: &str = "joint_states";
    let [left_arm, right_arm] = slot_arms();
    let followers = [
        ("left_arm", write_access::left_arm::bound_producer(&runner)),
        (
            "right_arm",
            write_access::right_arm::bound_producer(&runner),
        ),
    ];
    let Some(links) = follower_links(WHAT, &runner, followers).await else {
        return;
    };
    let Some((mut left, mut right)) = subscribe_both(
        WHAT,
        left_arm::joint_states::subscribe(&runner),
        right_arm::joint_states::subscribe(&runner),
    )
    .await
    else {
        return;
    };
    let mut next_state = async move || {
        tokio::select! {
            r = left.next() => tagged(left_arm, r.map(|m| m.map(|(_, msg)| (msg.timestamp, (msg.positions, msg.velocities))))),
            r = right.next() => tagged(right_arm, r.map(|m| m.map(|(_, msg)| (msg.timestamp, (msg.positions, msg.velocities))))),
        }
    };
    follow_states(
        WHAT,
        runner,
        clock,
        window,
        async move || next_linked(&links, &mut next_state).await,
        |since, stamp, (positions, velocities)| {
            parse_joint_state(since, stamp, positions, velocities)
        },
        latest,
    )
    .await;
}

pub async fn run_gripper_state_listener(
    runner: Arc<NodeRunner>,
    clock: PeppyClock,
    window: StreamWindow<Duration>,
    latest: PerArm<watch::Sender<Option<GripperState>>, ARMS>,
) {
    const WHAT: &str = "gripper_states";
    let [left_arm, right_arm] = slot_arms();
    let followers = [
        (
            "left_gripper",
            write_access::left_gripper::bound_producer(&runner),
        ),
        (
            "right_gripper",
            write_access::right_gripper::bound_producer(&runner),
        ),
    ];
    let Some(links) = follower_links(WHAT, &runner, followers).await else {
        return;
    };
    let Some((mut left, mut right)) = subscribe_both(
        WHAT,
        left_gripper::gripper_states::subscribe(&runner),
        right_gripper::gripper_states::subscribe(&runner),
    )
    .await
    else {
        return;
    };
    let mut next_state = async move || {
        tokio::select! {
            r = left.next() => tagged(left_arm, r.map(|m| m.map(|(_, msg)| (msg.timestamp, (msg.opening, msg.effort, msg.max_effort))))),
            r = right.next() => tagged(right_arm, r.map(|m| m.map(|(_, msg)| (msg.timestamp, (msg.opening, msg.effort, msg.max_effort))))),
        }
    };
    follow_states(
        WHAT,
        runner,
        clock,
        window,
        async move || next_linked(&links, &mut next_state).await,
        |since, stamp, (opening, effort, max_effort)| {
            parse_gripper_state(since, stamp, opening, effort, max_effort)
        },
        latest,
    )
    .await;
}

pub async fn run_governor_config_listener(
    runner: Arc<NodeRunner>,
    config: watch::Sender<GovernorConfig>,
) {
    let mut subscription = match collision_ctrl_governor_control::subscribe(&runner).await {
        Ok(s) => s,
        Err(e) => return error!("governor_control subscribe: {e}"),
    };
    receive(
        "governor_control",
        runner.cancellation_token().cancelled(),
        async move || subscription.next().await,
        async move |(_, msg)| {
            config.send_replace(GovernorConfig {
                enabled: msg.collision_governor_enabled,
                d_stop: msg.d_stop,
                d_safe: msg.d_safe,
                max_stream_ee_velocity_m_s: msg.max_stream_ee_velocity_m_s,
                max_gripper_rate_frac_s: msg.max_gripper_rate_frac_s,
            });
            ControlFlow::Continue(())
        },
    )
    .await;
}
