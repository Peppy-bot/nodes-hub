//! Every subscription the backbone holds. (Peppy vocabulary throughout: a
//! pairing *slot* delivers one direction of its pairing's two one-way *streams*
//! from its one *peer*; a *subscription* receives a stream, live and never
//! replayed, and delivers nothing while the slot is unpaired.)
//!
//! The streams: the leading node's per-limb setpoints (the upstream pairings'
//! command direction), both paired arms' measured joint state, both paired
//! grippers' measured aperture, and the runtime governor controls. Each
//! listener holds one subscription and keeps the latest well-formed message in
//! a watch channel the coordinator reads every tick, each message parsed and
//! followed by arm_control_core's streams. One held subscription per
//! stream means no re-subscribe gap, so a message is never dropped between
//! receives.

use std::future::{Future, ready};
use std::ops::ControlFlow;
use std::sync::Arc;

use arm_control_core::robot::ARMS;
use arm_control_core::streams::{
    ArmState, GovernorConfig, GripperCommand, GripperState, LeaderActivity, PoseSetpoint,
    follow_pair, parse_gripper_command, parse_gripper_state, parse_joint_command,
    parse_joint_state, place_pose_command,
};
use arm_control_core::upstream::Upstream;
use control_core::receiving::{Tagged, receive, tagged};
use control_core::robot_tree::Placer;
use peppygen::NodeRunner;
use peppygen::consumed_topics::collision_ctrl::governor_control as collision_ctrl_governor_control;
use peppygen::paired_topics::{
    leader_left_arm, leader_left_arm_pose, leader_left_gripper, leader_right_arm,
    leader_right_arm_pose, leader_right_gripper, left_arm, left_gripper, right_arm, right_gripper,
};
use peppylib::runtime::CancellationToken;
use robot_description::{ArmId, PerArm};
use tokio::sync::watch;
use tracing::error;

/// The arms the `left_*` and the `right_*` pairing slots serve, in that order:
/// the first and the second arm, as the robot's limb names place `left_arm`
/// and `right_arm`.
fn slot_arms() -> [ArmId; ARMS] {
    PerArm::from_fn(|arm| arm).into_array()
}

/// Subscribe both of a pairing's slots, naming the stream if either fails.
/// `None` ends the listener: a stream that cannot be subscribed never delivers.
async fn subscribe_pair<L, R>(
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

/// Receive both arms' upstream pose streams forever, keeping the latest
/// well-formed pose per arm, placed in the robot frame by `placer`. The
/// Cartesian mirror of [`run_joint_command_listener`]; `upstream_mode` spawns
/// exactly one of the two.
pub async fn run_pose_command_listener(
    runner: Arc<NodeRunner>,
    placer: Arc<Placer>,
    latest: PerArm<watch::Sender<Option<Upstream>>, ARMS>,
    activity: PerArm<LeaderActivity, ARMS>,
) {
    const WHAT: &str = "upstream pose_setpoints";
    let [left_arm, right_arm] = slot_arms();
    let Some((mut left, mut right)) = subscribe_pair(
        WHAT,
        leader_left_arm_pose::pose_setpoints::subscribe(&runner),
        leader_right_arm_pose::pose_setpoints::subscribe(&runner),
    )
    .await
    else {
        return;
    };
    follow_pose_setpoints(
        WHAT,
        runner.cancellation_token(),
        async move || {
            tagged(
                left_arm,
                left.next().await.map(|m| {
                    m.map(|(_, msg)| PoseSetpoint {
                        frame: msg.frame,
                        timestamp: msg.timestamp,
                        position: msg.position,
                        orientation: msg.orientation,
                    })
                }),
            )
        },
        async move || {
            tagged(
                right_arm,
                right.next().await.map(|m| {
                    m.map(|(_, msg)| PoseSetpoint {
                        frame: msg.frame,
                        timestamp: msg.timestamp,
                        position: msg.position,
                        orientation: msg.orientation,
                    })
                }),
            )
        },
        placer,
        latest,
        activity,
    )
    .await;
}

/// Follow both arms' pose setpoints as [`follow_pair`] follows a stream, each
/// arm's on a loop of its own, until `stopped` cancels or either arm's
/// subscription closes: `next_left` and `next_right` receive the next
/// setpoint of each arm, and `placer` places it, waiting up to its lookup
/// timeout for the tree, which holds back only the setpoints of that arm.
async fn follow_pose_setpoints(
    what: &'static str,
    stopped: &CancellationToken,
    next_left: impl AsyncFnMut()
        -> Result<Option<(ArmId, PoseSetpoint)>, Tagged<ArmId, peppygen::Error>>,
    next_right: impl AsyncFnMut()
        -> Result<Option<(ArmId, PoseSetpoint)>, Tagged<ArmId, peppygen::Error>>,
    placer: Arc<Placer>,
    latest: PerArm<watch::Sender<Option<Upstream>>, ARMS>,
    activity: PerArm<LeaderActivity, ARMS>,
) {
    let left_placer = placer.clone();
    tokio::select! {
        () = follow_pair(
            what,
            stopped.cancelled(),
            next_left,
            move |setpoint| place_pose_command(left_placer.clone(), setpoint),
            latest.clone(),
            Some(activity.clone()),
        ) => {}
        () = follow_pair(
            what,
            stopped.cancelled(),
            next_right,
            move |setpoint| place_pose_command(placer.clone(), setpoint),
            latest,
            Some(activity),
        ) => {}
    }
}

/// Receive both upstream arm setpoint streams forever (the leading node's
/// joint_link command direction), keeping the latest well-formed message per
/// arm. The slot IS the arm (a pairing delivers only its one peer), so there
/// is no id demux. Whichever slot delivers next wins the select; the other
/// stays queued in its own subscription, so neither arm can starve the other.
pub async fn run_joint_command_listener(
    runner: Arc<NodeRunner>,
    latest: PerArm<watch::Sender<Option<Upstream>>, ARMS>,
    activity: PerArm<LeaderActivity, ARMS>,
) {
    const WHAT: &str = "upstream joint_setpoints";
    let [left_arm, right_arm] = slot_arms();
    let Some((mut left, mut right)) = subscribe_pair(
        WHAT,
        leader_left_arm::joint_setpoints::subscribe(&runner),
        leader_right_arm::joint_setpoints::subscribe(&runner),
    )
    .await
    else {
        return;
    };
    follow_pair(
        WHAT,
        runner.cancellation_token().cancelled(),
        async move || {
            tokio::select! {
                r = left.next() => tagged(left_arm, r.map(|m| m.map(|(_, msg)| msg.positions))),
                r = right.next() => tagged(right_arm, r.map(|m| m.map(|(_, msg)| msg.positions))),
            }
        },
        |positions| ready(parse_joint_command(positions)),
        latest,
        Some(activity),
    )
    .await;
}

/// Receive both upstream gripper setpoint streams forever, keeping the latest
/// well-formed command per arm. The 1-DOF mirror of
/// [`run_joint_command_listener`].
pub async fn run_gripper_command_listener(
    runner: Arc<NodeRunner>,
    latest: PerArm<watch::Sender<Option<GripperCommand>>, ARMS>,
    activity: PerArm<LeaderActivity, ARMS>,
) {
    const WHAT: &str = "upstream gripper_setpoints";
    let [left_arm, right_arm] = slot_arms();
    let Some((mut left, mut right)) = subscribe_pair(
        WHAT,
        leader_left_gripper::gripper_setpoints::subscribe(&runner),
        leader_right_gripper::gripper_setpoints::subscribe(&runner),
    )
    .await
    else {
        return;
    };
    follow_pair(
        WHAT,
        runner.cancellation_token().cancelled(),
        async move || tokio::select! {
            r = left.next() => tagged(left_arm, r.map(|m| m.map(|(_, msg)| (msg.opening, msg.max_effort)))),
            r = right.next() => tagged(right_arm, r.map(|m| m.map(|(_, msg)| (msg.opening, msg.max_effort)))),
        },
        |(opening, max_effort)| ready(parse_gripper_command(opening, max_effort)),
        latest,
        Some(activity),
    )
    .await;
}

/// Receive both paired arms' measured state forever (the joint_link
/// back-channel), keeping the latest per arm. The governor anchors only on its
/// exclusive command-loop peers: a stray broadcast producer cannot pose as an
/// arm. Non-finite states are dropped so the coordinator never anchors a
/// trajectory or a governor query on a bad measurement.
pub async fn run_joint_state_listener(
    runner: Arc<NodeRunner>,
    latest: PerArm<watch::Sender<Option<ArmState>>, ARMS>,
) {
    const WHAT: &str = "joint_states";
    let [left_arm, right_arm] = slot_arms();
    let Some((mut left, mut right)) = subscribe_pair(
        WHAT,
        left_arm::joint_states::subscribe(&runner),
        right_arm::joint_states::subscribe(&runner),
    )
    .await
    else {
        return;
    };
    follow_pair(
        WHAT,
        runner.cancellation_token().cancelled(),
        async move || tokio::select! {
            r = left.next() => tagged(left_arm, r.map(|m| m.map(|(_, msg)| (msg.timestamp, msg.positions, msg.velocities)))),
            r = right.next() => tagged(right_arm, r.map(|m| m.map(|(_, msg)| (msg.timestamp, msg.positions, msg.velocities)))),
        },
        |(timestamp, positions, velocities)| ready(parse_joint_state(timestamp, positions, velocities)),
        latest,
        None,
    )
    .await;
}

/// Receive both paired grippers' measured aperture forever (the gripper_link
/// back-channel), keeping the latest opening fraction per arm. The collision
/// model reads finger positions only from these exclusive command-loop peers,
/// so a stray broadcast producer cannot spoof the modeled fingers.
pub async fn run_gripper_state_listener(
    runner: Arc<NodeRunner>,
    latest: PerArm<watch::Sender<Option<GripperState>>, ARMS>,
) {
    const WHAT: &str = "gripper_states";
    let [left_arm, right_arm] = slot_arms();
    let Some((mut left, mut right)) = subscribe_pair(
        WHAT,
        left_gripper::gripper_states::subscribe(&runner),
        right_gripper::gripper_states::subscribe(&runner),
    )
    .await
    else {
        return;
    };
    follow_pair(
        WHAT,
        runner.cancellation_token().cancelled(),
        async move || tokio::select! {
            r = left.next() => tagged(left_arm, r.map(|m| m.map(|(_, msg)| (msg.opening, msg.effort, msg.max_effort)))),
            r = right.next() => tagged(right_arm, r.map(|m| m.map(|(_, msg)| (msg.opening, msg.effort, msg.max_effort)))),
        },
        |(opening, effort, max_effort)| ready(parse_gripper_state(opening, effort, max_effort)),
        latest,
        None,
    )
    .await;
}

/// Receive the `governor_control` stream forever, mirroring the latest governor
/// config into `config`. The producer re-publishes periodically, so the lossy QoS
/// cannot strand the backbone in a stale state.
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

    use std::time::Duration;

    use arm_control_core::test_support::{LEFT, RIGHT, placer_waiting, pose_setpoint};

    // A setpoint that waits for the tree holds back only its own arm: the
    // other arm's setpoint, which comes after it, is placed while it waits.
    // Tokio's clock is paused and moves only while every task waits, so the
    // left arm's wait and the bound on the right arm's placement end on it
    // alone, the bound first.
    #[tokio::test(start_paused = true)]
    async fn a_setpoint_that_waits_for_the_tree_holds_back_only_its_own_arm() {
        type Received = Result<Option<(ArmId, PoseSetpoint)>, Tagged<ArmId, peppygen::Error>>;
        let identity = [0.0, 0.0, 0.0, 1.0];
        let placer = Arc::new(placer_waiting(Duration::from_secs(3600)));
        let latest = PerArm::from_fn(|_| watch::Sender::new(None));
        let mut right_latest = latest[RIGHT].subscribe();
        let left_taken = tokio::sync::Notify::new();
        let mut left_sent = false;
        let next_left = async || -> Received {
            if left_sent {
                return std::future::pending().await;
            }
            left_sent = true;
            left_taken.notify_one();
            Ok(Some((
                LEFT,
                pose_setpoint("nowhere", None, [0.0; 3], identity),
            )))
        };
        let mut right_sent = false;
        let next_right = async || -> Received {
            if right_sent {
                return std::future::pending().await;
            }
            left_taken.notified().await;
            right_sent = true;
            Ok(Some((
                RIGHT,
                pose_setpoint("base_link", None, [0.4, -0.1, 0.3], identity),
            )))
        };
        let stopped = CancellationToken::new();
        let following = follow_pose_setpoints(
            "pose_setpoints",
            &stopped,
            next_left,
            next_right,
            placer,
            latest.clone(),
            PerArm::from_fn(|_| LeaderActivity::default()),
        );
        tokio::select! {
            () = following => panic!("the setpoints stopped being followed"),
            changed = tokio::time::timeout(Duration::from_secs(10), right_latest.changed()) => {
                changed
                    .expect("the right arm's setpoint is placed while the left arm's waits")
                    .expect("the right arm's latest is open");
            }
        }
        assert!(matches!(*right_latest.borrow(), Some(Upstream::Pose(_))));
        assert_eq!(*latest[LEFT].borrow(), None);
    }
}
