//! The rig the harness tests drive: waldo_commander with one surface of the
//! hands and one of the drive controls, one robot, alpha, whose backbone
//! pairs into its left arm, left gripper and base slots and serves its robot
//! stop, a fleet that a test scripts on the fleet
//! mock of the harness, and alpha's stop on its robot_stop mock. The
//! generated harness binds each robot_stop mock outside any copy, so alpha
//! is the backbone's instance id, as a robot launched outside any copy is
//! named, and the fleet lists it under that name.

#![allow(dead_code)]

use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

use control_core::fault::Fault;
use peppygen::consumed_actions::fleet::changes::{
    FeedbackMessage as ChangesFeedback, RobotLeasesChangesActionFeedbackMessageListing as Listing,
    RobotLeasesChangesActionFeedbackMessageListingLeasesItem as ListedLease,
    RobotLeasesChangesActionFeedbackMessageListingRobotsItem as ListedRobot,
};
use peppygen::consumed_services::fleet::check_move;
use peppygen::fixtures::emitted_topics::robots::robots::Message as Robots;
use peppygen::fixtures::harness::{Config, DepMocks, Harness, Mocks, PairingMocks, PeerMemberSpec};
use peppygen::mock::deps::hand_targets::targets::Message as Target;
use peppygen::mock::deps::{drive_targets, fleet, hand_targets, robot_stop};
use peppygen::mock::pairings::left_arm::pose_setpoints::{
    Message as PoseSetpoint, Subscription as PoseSetpoints,
};
use peppygen::mock::pairings::left_arm::pose_states::{
    Message as PoseState, Publisher as PoseStates,
};
use peppygen::mock::pairings::{base, left_arm, left_gripper};
use peppylib::testing::HarnessClock;
use tokio::sync::{mpsc, oneshot, watch};
use tokio::time::timeout;

/// How long a test waits for anything the node sends.
pub const BUDGET: Duration = Duration::from_secs(20);
/// How long a mock waits for the next request of the node.
const IDLE: Duration = Duration::from_secs(3600);
/// How often the mocks stream, the surface its targets and the arm its
/// measured poses: at 100 Hz, as the node ticks.
const PERIOD: Duration = Duration::from_millis(10);

/// The robot, as the node names a backbone outside any copy.
pub const ALPHA: &str = "alpha";
/// The name of the leases of the hands and the stick, and the reason of
/// their stops.
pub const LEASE_NAME: &str = "driven by an operator";
/// The measured position of alpha's grasp point, which a release burst
/// streams.
pub const MEASURED: [f64; 3] = [0.25, 0.1, 0.2];
pub const UPRIGHT: [f64; 4] = [0.0, 0.0, 0.0, 1.0];
/// Where the surface puts the left hand's target.
pub const TARGET_AT: [f64; 3] = [0.3, 0.1, 0.2];
/// Where the surface puts the left hand's target of a later stream.
pub const ELSEWHERE: [f64; 3] = [0.2, 0.1, 0.2];
/// What the node asks of the operator once a stream of the left hand
/// counts for nothing.
pub const TAKE_THE_LEFT_HAND_OUT: &str = "take the left hand out of view, then bring it back";

/// The node with its surfaces, alpha's arm, gripper and base pairs, the
/// scripted fleet and alpha's stop.
pub struct Rig {
    pub harness: Harness,
    pub surface: Arc<hand_targets::Mock>,
    pub drive_surface: drive_targets::Mock,
    pub arm: left_arm::Mock,
    pub gripper: left_gripper::Mock,
    pub base: base::Mock,
    pub fleet: ScriptedFleet,
    pub stops: ScriptedStops,
}

fn alpha() -> Vec<PeerMemberSpec> {
    vec![PeerMemberSpec {
        instance_id: ALPHA.into(),
        copy: None,
    }]
}

/// The node on `clock` with its two surfaces and alpha, against a fleet that
/// lists alpha with `leases` and alpha's stop, which fails its first
/// `failing` stops.
pub async fn start(
    clock: HarnessClock,
    failing: usize,
    leases: Vec<Lease>,
) -> peppygen::Result<Rig> {
    let (harness, mocks) = Harness::start_with(
        Config {
            clock,
            hand_targets_instances: 1,
            drive_targets_instances: 1,
            robot_stop_instance_ids: vec![ALPHA.into()],
            left_arm_members: alpha(),
            left_gripper_members: alpha(),
            base_members: alpha(),
            ..Config::default()
        },
        |params, runner| waldo_commander::setup(params, runner, Fault::default()),
    )
    .await?;
    let Mocks {
        deps:
            DepMocks {
                mut hand_targets,
                mut drive_targets,
                mut robot_stop,
                fleet,
            },
        pairings:
            PairingMocks {
                mut left_arm,
                mut left_gripper,
                mut base,
                ..
            },
        ..
    } = mocks;
    let core_node = harness
        .node_runner()
        .processor()
        .bound_core_node()
        .to_owned();
    let fleet = ScriptedFleet::serve(
        fleet,
        &core_node,
        harness.instance_id(),
        vec![ALPHA.into()],
        leases,
    );
    let stops = ScriptedStops::serve(robot_stop.remove(0), failing);
    let surface = Arc::new(hand_targets.remove(0));
    assert!(surface.targets.wait_for_subscriber(BUDGET).await?);
    let drive_surface = drive_targets.remove(0);
    assert!(drive_surface.targets.wait_for_subscriber(BUDGET).await?);
    let base = base.remove(0);
    assert!(base.drive_states.wait_for_subscriber(BUDGET).await?);
    Ok(Rig {
        harness,
        surface,
        drive_surface,
        arm: left_arm.remove(0),
        gripper: left_gripper.remove(0),
        base,
        fleet,
        stops,
    })
}

/// A lease of alpha held by the director under `run 7`, open for a
/// take-over when `open`.
pub fn directors_lease(open: bool) -> Lease {
    Lease {
        robot: ALPHA.into(),
        holder: "director_inst".into(),
        name: "run 7".into(),
        open,
    }
}

/// The node's take of alpha's lease, as the fleet keeps it.
pub fn take_of_alpha() -> String {
    format!("take {ALPHA} {LEASE_NAME}")
}

/// The robots the node publishes, read until one message gives alpha with
/// `reason` (none while the hands can drive it): each robot by name with its
/// hands and reason.
pub async fn offered_with(harness: &mut Harness, reason: Option<&str>) -> peppygen::Result<Robots> {
    timeout(BUDGET, async {
        loop {
            let robots = harness
                .emitted
                .robots_robots
                .next()
                .await?
                .expect("the robots subscription is open");
            if robots
                .robots
                .iter()
                .any(|robot| robot.name == ALPHA && robot.reason.as_deref() == reason)
            {
                return peppygen::Result::Ok(robots);
            }
        }
    })
    .await
    .unwrap_or_else(|_| panic!("the node offers alpha with the reason {reason:?}"))
}

type Sending = Pin<Box<dyn Future<Output = ()> + Send>>;

/// Runs `send` every [`PERIOD`] until the returned sender fires or drops.
fn every_period(send: impl Fn() -> Sending + Send + 'static) -> oneshot::Sender<()> {
    let (stop, mut stopped) = oneshot::channel::<()>();
    tokio::spawn(async move {
        let mut ticks = tokio::time::interval(PERIOD);
        loop {
            tokio::select! {
                _ = &mut stopped => return,
                _ = ticks.tick() => send().await,
            }
        }
    });
    stop
}

/// The surface streams the left hand's target of alpha at `position` until
/// the returned sender fires or drops.
pub fn stream_targets(surface: Arc<hand_targets::Mock>, position: [f64; 3]) -> oneshot::Sender<()> {
    let target = Target {
        robot: ALPHA.into(),
        hand: "left".into(),
        position,
        orientation: UPRIGHT,
        opening: 0.0,
    };
    every_period(move || {
        let (surface, target) = (surface.clone(), target.clone());
        Box::pin(async move {
            surface
                .targets
                .publish(&target)
                .await
                .expect("a target goes out");
        })
    })
}

/// Alpha's arm streams its measured pose at [`MEASURED`] on `states` until
/// the returned sender fires or drops.
pub fn stream_measured(states: PoseStates) -> oneshot::Sender<()> {
    let states = Arc::new(states);
    every_period(move || {
        let states = states.clone();
        Box::pin(async move {
            let state = PoseState {
                frame: "base_link".into(),
                timestamp: SystemTime::now(),
                position: MEASURED,
                orientation: UPRIGHT,
            };
            states
                .publish(&state)
                .await
                .expect("a measured pose goes out");
        })
    })
}

/// The next setpoint alpha's arm gets on `setpoints`.
pub async fn next_pose(setpoints: &mut PoseSetpoints) -> peppygen::Result<PoseSetpoint> {
    let next = timeout(BUDGET, setpoints.next())
        .await
        .expect("a setpoint reaches alpha's arm")?;
    Ok(next.expect("the arm's subscription is open"))
}

/// The position of each setpoint alpha's arm gets on `setpoints`, up to the
/// first at `position`, which it leaves out.
pub async fn positions_until(
    setpoints: &mut PoseSetpoints,
    position: [f64; 3],
) -> peppygen::Result<Vec<[f64; 3]>> {
    let mut positions = Vec::new();
    loop {
        let next = next_pose(setpoints).await?.position;
        if next == position {
            return Ok(positions);
        }
        positions.push(next);
    }
}

/// Asserts that after the arm's last setpoint at `driven` in `positions` it
/// got the measured pose alone, at least once: the release burst, and
/// nothing else.
pub fn assert_burst_after(positions: &[[f64; 3]], driven: [f64; 3]) {
    let last_driven = positions.iter().rposition(|position| *position == driven);
    let burst = &positions[last_driven.map_or(0, |last| last + 1)..];
    assert!(
        !burst.is_empty() && burst.iter().all(|position| *position == MEASURED),
        "the burst of the measured pose follows the last target, and nothing else: {positions:?}"
    );
}

/// The cause of the end of each lease at a halt.
const HALTED: &str = "the stack is halted";

/// A lease of the listing, held by `holder` under `name`, which the holder
/// opened for a take-over when `open`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Lease {
    pub robot: String,
    pub holder: String,
    pub name: String,
    pub open: bool,
}

/// How the scripted fleet stands: the robots it lists, their leases, who
/// halted the stack while it is halted, and its revision, which each change
/// moves on.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FleetState {
    pub robots: Vec<String>,
    pub leases: Vec<Lease>,
    pub halted_by: Option<String>,
    pub revision: u64,
}

impl FleetState {
    /// The lease of `robot`, if one is held.
    fn lease_of(&self, robot: &str) -> Option<&Lease> {
        self.leases.iter().find(|lease| lease.robot == robot)
    }
}

/// Changes `state` by `change`, at its next revision.
fn change(state: &watch::Sender<FleetState>, change: impl FnOnce(&mut FleetState)) {
    state.send_modify(|state| {
        change(state);
        state.revision += 1;
    });
}

/// The fleet of the test, on the fleet mock of the harness, by the rules of
/// robot_leases.v1: it accepts the node's `changes` and `lease` goals, sends
/// its state as the listing at the start and at each change, answers each
/// take, release and move check from its state, gives each end of a lease
/// of the node on the `lease` goal, and keeps each call as
/// `<member> <robot>` in order. A take during a halt is refused `halted`,
/// and one of a robot that another client leases `leased`.
pub struct ScriptedFleet {
    state: watch::Sender<FleetState>,
    calls: Arc<Mutex<Vec<String>>>,
    lease_ends: mpsc::UnboundedSender<fleet::lease::FeedbackMessage>,
    hands: String,
}

impl ScriptedFleet {
    /// Serves `mock` for a stack on `core_node`, whose node is `hands`, its
    /// listing at the first revision holding `robots` and `leases`.
    pub fn serve(
        mock: fleet::Mock,
        core_node: &str,
        hands: &str,
        robots: Vec<String>,
        leases: Vec<Lease>,
    ) -> ScriptedFleet {
        let (state, _) = watch::channel(FleetState {
            robots,
            leases,
            halted_by: None,
            revision: 1,
        });
        let calls = Arc::new(Mutex::new(Vec::new()));
        let fleet::Mock {
            take,
            release,
            check_move,
            mut changes,
            mut lease,
            ..
        } = mock;
        {
            let (state, calls, hands) = (state.clone(), calls.clone(), hands.to_owned());
            tokio::spawn(async move {
                while let Ok((request, responder)) = take.next_request(IDLE).await {
                    calls
                        .lock()
                        .unwrap()
                        .push(format!("take {} {}", request.robot, request.name));
                    let refusal = take_refusal(&state.borrow(), &request.robot, &hands);
                    if let Some((kind, message)) = refusal {
                        let _ = responder.respond_failure(kind, message).await;
                        continue;
                    }
                    change(&state, |state| {
                        state.leases.retain(|lease| lease.robot != request.robot);
                        state.leases.push(Lease {
                            robot: request.robot.clone(),
                            holder: hands.clone(),
                            name: request.name.clone(),
                            open: false,
                        });
                    });
                    let _ = responder.respond().await;
                }
            });
        }
        {
            let (state, calls, hands) = (state.clone(), calls.clone(), hands.to_owned());
            tokio::spawn(async move {
                while let Ok((request, responder)) = release.next_request(IDLE).await {
                    calls
                        .lock()
                        .unwrap()
                        .push(format!("release {}", request.robot));
                    change(&state, |state| {
                        state
                            .leases
                            .retain(|lease| lease.robot != request.robot || lease.holder != hands)
                    });
                    let _ = responder.respond().await;
                }
            });
        }
        {
            let (state, calls, hands) = (state.clone(), calls.clone(), hands.to_owned());
            tokio::spawn(async move {
                while let Ok((request, responder)) = check_move.next_request(IDLE).await {
                    let robot = request.robot.unwrap_or_default();
                    calls.lock().unwrap().push(format!("check_move {robot}"));
                    let answer = move_check(&state.borrow(), &robot, &hands);
                    let _ = responder.respond(answer).await;
                }
            });
        }
        {
            let mut watched = state.subscribe();
            let core = core_node.to_owned();
            tokio::spawn(async move {
                let Ok(goal) = changes.next_goal(IDLE).await else {
                    return;
                };
                let Ok(goal) = goal.accept().await else {
                    return;
                };
                loop {
                    let feedback = {
                        let now = watched.borrow_and_update();
                        ChangesFeedback {
                            change: "listing".to_owned(),
                            robot: String::new(),
                            revision: now.revision,
                            listing: listing(&core, &now),
                        }
                    };
                    if goal.publish_feedback(&feedback).await.is_err()
                        || watched.changed().await.is_err()
                    {
                        return;
                    }
                }
            });
        }
        let (lease_ends, mut to_give) = mpsc::unbounded_channel();
        tokio::spawn(async move {
            let Ok(goal) = lease.next_goal(IDLE).await else {
                return;
            };
            let Ok(goal) = goal.accept().await else {
                return;
            };
            loop {
                tokio::select! {
                    () = goal.cancel_signal() => return,
                    Some(end) = to_give.recv() => {
                        if goal.publish_feedback(&end).await.is_err() {
                            return;
                        }
                    }
                }
            }
        });
        ScriptedFleet {
            state,
            calls,
            lease_ends,
            hands: hands.to_owned(),
        }
    }

    /// Changes the fleet by `change`, at its next revision.
    pub fn change(&self, change: impl FnOnce(&mut FleetState)) {
        self::change(&self.state, change);
    }

    /// A watch on how the fleet stands.
    pub fn watch(&self) -> watch::Receiver<FleetState> {
        self.state.subscribe()
    }

    /// Halts the stack for `by`: every lease ends, and the `lease` goal
    /// gives the end of each lease of the node.
    pub fn halt(&self, by: &str) {
        let mut ended = Vec::new();
        self.change(|state| {
            state.halted_by = Some(by.to_owned());
            ended = state
                .leases
                .drain(..)
                .filter(|lease| lease.holder == self.hands)
                .map(|lease| lease.robot)
                .collect();
        });
        for robot in ended {
            self.give_lease_end(&robot, HALTED);
        }
    }

    /// Ends the halt.
    pub fn clear_halt(&self) {
        self.change(|state| state.halted_by = None);
    }

    /// Ends the node's lease of `robot` for `cause`, as a stack reset does,
    /// and the `lease` goal gives its end.
    pub fn end_lease_of_the_hands(&self, robot: &str, cause: &str) {
        self.change(|state| {
            state
                .leases
                .retain(|lease| lease.robot != robot || lease.holder != self.hands)
        });
        self.give_lease_end(robot, cause);
    }

    /// The `lease` goal gives the end of the node's lease of `robot` for
    /// `cause`.
    fn give_lease_end(&self, robot: &str, cause: &str) {
        let end = fleet::lease::FeedbackMessage {
            event: "lease_end".to_owned(),
            robot: robot.to_owned(),
            giver: String::new(),
            giver_core_node: String::new(),
            cause: cause.to_owned(),
        };
        self.lease_ends
            .send(end)
            .expect("the lease goal of the fleet runs");
    }

    /// The node's calls of the fleet so far, in order.
    pub fn calls(&self) -> Vec<String> {
        self.calls.lock().unwrap().clone()
    }
}

/// Why the daemon refuses a take of `robot` by the node `hands` in `state`:
/// a halt, or the lease of another client.
fn take_refusal(
    state: &FleetState,
    robot: &str,
    hands: &str,
) -> Option<(fleet::take::FailureKind, String)> {
    if state.halted_by.is_some() {
        return Some((fleet::take::FailureKind::Halted, HALTED.to_owned()));
    }
    let lease = state
        .lease_of(robot)
        .filter(|lease| lease.holder != hands)?;
    Some((
        fleet::take::FailureKind::Leased,
        format!(
            "`{robot}` is leased by {} under `{}`",
            lease.holder, lease.name
        ),
    ))
}

/// The answer to the node `hands`, a lease holder, of whether it may move
/// `robot` in `state`: never during a halt; on a robot whose lease is open,
/// or that it leases; and on no other robot, leased by another client or
/// with no lease.
fn move_check(state: &FleetState, robot: &str, hands: &str) -> fleet::check_move::ResponseData {
    let refusal = |failure_kind: &str, message: String| {
        Some(check_move::ResponseDataRefusal {
            failure_kind: failure_kind.to_owned(),
            message,
        })
    };
    let refused = match (&state.halted_by, state.lease_of(robot)) {
        (Some(by), _) => refusal("halted", format!("the stack is halted by {by}")),
        (None, Some(lease)) if lease.open || lease.holder == hands => None,
        (None, Some(lease)) => refusal(
            "leased",
            format!(
                "`{robot}` is leased by {} under `{}`",
                lease.holder, lease.name
            ),
        ),
        (None, None) => refusal(
            "not_leased",
            format!("{hands} holds no lease of `{robot}`; take it first"),
        ),
    };
    fleet::check_move::ResponseData::new(refused, state.revision)
}

/// The listing of `state` on `core_node`: each robot simulated on wall time,
/// running, with no instance and no contract, each lease, and the halt.
fn listing(core_node: &str, state: &FleetState) -> Listing {
    Listing {
        version: "unknown".to_owned(),
        core_node: core_node.to_owned(),
        launcher: "tests".to_owned(),
        halted: state.halted_by.is_some(),
        halted_by: state.halted_by.clone().unwrap_or_default(),
        robots: state
            .robots
            .iter()
            .map(|name| ListedRobot {
                name: name.clone(),
                option: "openarm_sim".to_owned(),
                core_node: core_node.to_owned(),
                kind: "simulated".to_owned(),
                clock: "wall".to_owned(),
                software: "running".to_owned(),
                robot_commander: String::new(),
                instances: Vec::new(),
                contracts: Vec::new(),
            })
            .collect(),
        leases: state
            .leases
            .iter()
            .map(|lease| ListedLease {
                robot: lease.robot.clone(),
                holder: lease.holder.clone(),
                holder_core_node: core_node.to_owned(),
                name: lease.name.clone(),
                open: lease.open,
                giver: String::new(),
                giver_core_node: String::new(),
                receiver: String::new(),
                receiver_core_node: String::new(),
            })
            .collect(),
        options: Vec::new(),
        documents: Vec::new(),
        nodes: Vec::new(),
    }
}

/// The robot stop of one robot, on its robot_stop mock: it keeps each stop's
/// reason, fails the first `failing` stops with "the arm is busy", and
/// answers each later one.
pub struct ScriptedStops {
    reasons: Arc<Mutex<Vec<String>>>,
}

impl ScriptedStops {
    pub fn serve(mock: robot_stop::Mock, failing: usize) -> ScriptedStops {
        let reasons = Arc::new(Mutex::new(Vec::new()));
        let kept = reasons.clone();
        tokio::spawn(async move {
            let mut answered = 0;
            while let Ok((request, responder)) = mock.robot_stop_stop.next_request(IDLE).await {
                kept.lock().unwrap().push(request.reason);
                answered += 1;
                let _ = match answered <= failing {
                    true => {
                        responder
                            .respond_failure(
                                robot_stop::robot_stop_stop::FailureKind::AttemptFailed,
                                "the arm is busy",
                            )
                            .await
                    }
                    false => {
                        responder
                            .respond(robot_stop::robot_stop_stop::ResponseData::new(vec![
                                "left_arm".to_owned(),
                            ]))
                            .await
                    }
                };
            }
        });
        ScriptedStops { reasons }
    }

    /// The reason of each stop so far, in order.
    pub fn reasons(&self) -> Vec<String> {
        self.reasons.lock().unwrap().clone()
    }
}
