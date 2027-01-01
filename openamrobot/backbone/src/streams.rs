use std::collections::VecDeque;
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

use crate::motion::LimbWriter;
use arm_control_core::robot::{ARMS, LIMBS};
use arm_control_core::streams::{ArmState, GovernorConfig, GripperCommand, GripperState};
use arm_control_core::upstream::Upstream;

// Bound each limb's queue even when simulation time stands still.
const MAX_PENDING: usize = 256;

struct Report<T> {
    timestamp: SystemTime,
    received: Instant,
    payload: T,
}

struct FollowerReports<T> {
    epoch: u64,
    newest: PerArm<Option<SystemTime>, ARMS>,
    pending: PerArm<VecDeque<Report<T>>, ARMS>,
    incoming: Option<(ArmId, Report<T>)>,
}

impl<T> FollowerReports<T> {
    fn new(epoch: u64) -> Self {
        Self {
            epoch,
            newest: PerArm::from_fn(|_| None),
            pending: PerArm::from_fn(|_| VecDeque::new()),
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
        expire: impl Fn(ArmId, Instant),
    ) -> Option<(ArmId, Report<T>)> {
        self.observe_epoch(epoch);
        if let Some((arm, report)) = self.incoming.take()
            && self.newest[arm].is_none_or(|stamp| report.timestamp > stamp)
            && (simulated || time.is_some_and(|at| report.timestamp <= at))
            && let Err(index) =
                self.pending[arm].binary_search_by_key(&report.timestamp, |r| r.timestamp)
        {
            self.pending[arm].insert(index, report);
        }

        for arm in slot_arms() {
            let pending = &mut self.pending[arm];
            let due = pending.partition_point(|r| time.is_some_and(|at| r.timestamp <= at));
            let newest = pending.drain(..due).next_back();
            pending.retain(|r| {
                window.streams(Some(r.received), now)
                    && time.is_none_or(|at| {
                        window.streams(
                            Some(Duration::ZERO),
                            r.timestamp.duration_since(at).expect("a future reading"),
                        )
                    })
            });
            if pending.len() > MAX_PENDING {
                pending.pop_front();
            }
            let Some(mut report) = newest else {
                continue;
            };
            self.newest[arm] = Some(report.timestamp);
            let age = time.and_then(|at| at.duration_since(report.timestamp).ok());
            let Some(measured) = age.and_then(|age| now.checked_sub(age)) else {
                continue;
            };
            report.received = report.received.min(measured);
            if window.streams(Some(report.received), now) {
                return Some((arm, report));
            }
            expire(arm, report.received);
        }
        None
    }
}

struct Followers<T> {
    latest: PerArm<watch::Sender<Option<T>>, ARMS>,
    received: fn(&mut T) -> &mut Instant,
}

impl<T> Followers<T> {
    fn expire(&self, arm: ArmId, at: Instant) {
        // The arm coordinator keeps the measured pose after seeding. Its
        // watchdog and the motion gates both read the freshness timestamp.
        self.latest[arm].send_if_modified(|state| {
            let Some(previous) = state else { return false };
            *(self.received)(previous) = at;
            true
        });
    }
}

async fn follow_states<Raw, Parsed>(
    what: &'static str,
    runner: Arc<NodeRunner>,
    mut clock: PeppyClock,
    window: StreamWindow<Duration>,
    mut next_message: impl AsyncFnMut() -> Received<(SystemTime, Raw)>,
    parse: impl Fn(Instant, SystemTime, Raw) -> Result<Parsed, &'static str>,
    followers: Followers<Parsed>,
) {
    let latest = followers.latest.clone();
    let mut reports = FollowerReports::<Parsed>::new(clock.steps_back());
    let simulated = clock.origin().is_some();
    let next_state = async move || loop {
        let epoch = clock.steps_back();
        let now = clock.monotonic();
        let time = clock.now().ok();
        if let Some((arm, report)) = reports.next(epoch, now, time, simulated, window, |arm, at| {
            followers.expire(arm, at)
        }) {
            if epoch != clock.steps_back() {
                continue;
            }
            let mut state = report.payload;
            *(followers.received)(&mut state) = report.received;
            return Ok(Some((arm, Ok(state))));
        }
        let message = tokio::select! {
            _ = clock.next_tick(), if reports.pending.iter().any(|queue| !queue.is_empty()) => continue,
            next = next_message() => next?,
        };
        let Some((arm, (timestamp, payload))) = message else {
            return Ok(None);
        };
        reports.observe_epoch(clock.steps_back());
        let received = clock.monotonic();
        let payload = match parse(received, timestamp, payload) {
            Ok(reading) => reading,
            Err(reason) => return Ok(Some((arm, Err(reason.to_owned())))),
        };
        reports.incoming = Some((
            arm,
            Report {
                timestamp,
                received,
                payload,
            },
        ));
    };
    follow_both(
        what,
        runner.cancellation_token().cancelled(),
        next_state,
        |_, state| ready(state),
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
    parse: impl Fn(ArmId, Raw) -> Parsing,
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
        match parse(arm, raw).await {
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
    leaders: PerArm<LimbWriter, ARMS>,
    motion: crate::motion::Motion,
) where
    Parsing: Future<Output = Result<Command, Reason>>,
{
    let incoming = motion.clone();
    let writers = leaders.clone();
    follow_both(
        what,
        cancelled,
        next_command,
        move |arm, (turn, raw)| {
            let arrival = incoming.arrival(&writers[arm]);
            let parsing = parse(raw);
            async move { parsing.await.map(|command| (arrival, turn, command)) }
        },
        move |arm, (arrival, turn, command)| {
            motion.stream(arrival, &leaders[arm], &turn, || {
                latest[arm].send_replace(Some(command));
            });
        },
    )
    .await;
}

const POSE_STREAM: &str = "upstream pose_setpoints";
pub async fn run_pose_command_listener(
    runner: Arc<NodeRunner>,
    placer: Arc<Placer>,
    latest: PerArm<watch::Sender<Option<Upstream>>, ARMS>,
    leaders: PerArm<LimbWriter, ARMS>,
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
    leaders: PerArm<LimbWriter, ARMS>,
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
    leaders: PerArm<LimbWriter, ARMS>,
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
    leaders: PerArm<LimbWriter, ARMS>,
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
        Followers {
            latest,
            received: |s| &mut s.received,
        },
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
        Followers {
            latest,
            received: |s| &mut s.received,
        },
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

#[cfg(test)]
mod tests {
    use super::*;

    const WINDOW: StreamWindow<Duration> = StreamWindow::new(Duration::from_millis(100));

    fn stamp(ms: u64) -> SystemTime {
        SystemTime::UNIX_EPOCH + Duration::from_millis(ms)
    }

    fn reading(arm: ArmId, received: Instant, ms: u64) -> (ArmId, Report<u64>) {
        (
            arm,
            Report {
                timestamp: stamp(ms),
                received,
                payload: ms,
            },
        )
    }

    fn tick(reports: &mut FollowerReports<u64>, start: Instant, ms: u64) -> Option<(ArmId, u64)> {
        let now = start + Duration::from_millis(ms);
        reports
            .next(0, now, Some(stamp(ms)), true, WINDOW, |_, _| {})
            .map(|(arm, report)| (arm, report.payload))
    }

    #[test]
    fn each_limb_publishes_its_newest_due_report_once() {
        let [left, right] = slot_arms();
        let start = Instant::now();
        let mut reports = FollowerReports::new(0);
        for (arm, ms) in [(left, 10), (left, 30), (left, 20), (right, 15)] {
            reports.incoming = Some(reading(arm, start, ms));
            assert_eq!(tick(&mut reports, start, 0), None);
        }
        assert_eq!(tick(&mut reports, start, 20), Some((left, 20)));
        assert_eq!(tick(&mut reports, start, 20), Some((right, 15)));
        reports.incoming = Some(reading(left, start, 19));
        assert_eq!(tick(&mut reports, start, 20), None);
        reports.incoming = Some(reading(left, start, 40));
        assert_eq!(tick(&mut reports, start, 40), Some((left, 40)));
        assert_eq!(tick(&mut reports, start, 40), None);
    }

    #[test]
    fn a_clock_jump_discards_expired_and_previous_epoch_measurements() {
        let [left, _] = slot_arms();
        let start = Instant::now();
        let mut reports = FollowerReports::new(0);
        reports.incoming = Some(reading(left, start, 10));
        assert_eq!(tick(&mut reports, start, 0), None);
        let now = start + Duration::from_millis(105);
        reports.incoming = Some(reading(left, now, 1));
        assert_eq!(tick(&mut reports, start, 105), None);
        reports.incoming = Some(reading(left, now, 110));
        assert_eq!(tick(&mut reports, start, 105), None);
        assert!(
            reports
                .next(1, now, Some(stamp(110)), true, WINDOW, |_, _| {})
                .is_none()
        );
    }

    #[test]
    fn an_expired_newest_report_excludes_late_older_readings() {
        let [left, _] = slot_arms();
        let start = Instant::now();
        let mut reports = FollowerReports::new(0);
        reports.incoming = Some(reading(left, start, 90));
        assert_eq!(tick(&mut reports, start, 0), None);
        reports.incoming = Some(reading(left, start + Duration::from_millis(70), 85));
        assert_eq!(tick(&mut reports, start, 70), None);
        assert_eq!(tick(&mut reports, start, 105), None);
        reports.incoming = Some(reading(left, start + Duration::from_millis(105), 89));
        assert_eq!(tick(&mut reports, start, 105), None);
    }

    #[test]
    fn an_expired_newest_report_ages_the_published_pose_without_reseeding() {
        let [left, _] = slot_arms();
        let start = Instant::now();
        let mut reports = FollowerReports::new(0);
        let followers = Followers::<Report<u64>> {
            latest: PerArm::from_fn(|_| watch::channel(None).0),
            received: |state| &mut state.received,
        };
        let measured = followers.latest[left].subscribe();
        for (ms, sample) in [(0, Some(90)), (70, Some(70)), (105, None)] {
            let now = start + Duration::from_millis(ms);
            reports.incoming = sample.map(|stamp| reading(left, now, stamp));
            if let Some((_, report)) =
                reports.next(0, now, Some(stamp(ms)), true, WINDOW, |arm, at| {
                    followers.expire(arm, at)
                })
            {
                followers.latest[left].send_replace(Some(report));
            }
        }
        let state = measured.borrow();
        let previous = state.as_ref().expect("a seeded pose");
        assert_eq!(previous.payload, 70);
        assert!(!WINDOW.streams(Some(previous.received), start + Duration::from_millis(105)));
    }

    #[test]
    fn a_paused_clock_bounds_each_queue_and_keeps_the_newest_reading() {
        let [left, right] = slot_arms();
        let start = Instant::now();
        let mut reports = FollowerReports::new(0);
        reports.incoming = Some(reading(right, start, 101));
        assert_eq!(tick(&mut reports, start, 0), None);
        assert!(reports.pending[right].is_empty());
        for ns in 1..=MAX_PENDING as u64 + 1 {
            let (arm, mut report) = reading(left, start, ns);
            report.timestamp = stamp(0) + Duration::from_nanos(ns);
            reports.incoming = Some((arm, report));
            assert_eq!(tick(&mut reports, start, 0), None);
        }
        assert_eq!(reports.pending[left].len(), MAX_PENDING);
        assert_eq!(
            tick(&mut reports, start, 1),
            Some((left, MAX_PENDING as u64 + 1))
        );
    }
}
