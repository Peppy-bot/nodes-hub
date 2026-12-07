//! The world the rig steps: its time, the wheels, the lift, the arms and the
//! grippers, each played on the mock of its pairing slot
//! ([`Follower`](super::followers::Follower)), the leaders of drive_link, of
//! the left arm's joint_link and of its pose_link, and what the node sent
//! that the rig read ([`Seen`]).
//!
//! One step ([`World::step`]) moves the time on by [`STEP_NS`], one period of
//! the node's coordination loop, publishes the state of each follower that
//! reports and the setpoint of each leader that leads, each stamped with that
//! time but the pose leader's, which carries no stamp and so asks its pose at
//! the latest time, ticks the node's clock to it, and waits for what the node
//! sends on it:
//! - of the base's control loop, its transforms of the wheels' measurement
//!   before the tick, so its step of that time runs on that measurement, and
//!   its base_states and drive_states of that measurement after the tick;
//! - of the coordination loop, which runs one tick on each time of the clock,
//!   the setpoint stamped with that time of the lift and of each arm the loop
//!   streams to ([`Follower::streamed_to`](super::followers::Follower::streamed_to)).
//!
//! No step waits for the other topics: the setpoints of the wheels, of the
//! grippers and of a part the loop does not stream to, and what [`Seen`]
//! keeps. A step reads those that have arrived, and a wait with the clock
//! standing reads each as it arrives ([`World::take_next`]).
//!
//! Each follower stands at the newest setpoint it took. The first step
//! publishes the wheels' state alone: the base's states of that step prove
//! that the node's clock reads a time, and the coordination loop starts on
//! the first state of each other part, once its listener delivers it.

use std::collections::HashMap;

use control_core::node_clock::wire_from_ns;
use node_test_support::parameters::arms::CONTROL_RATE_HZ;
use node_test_support::{ns, within};
use peppygen::fixtures::emitted_topics::base_state::base_states;
use peppygen::fixtures::emitted_topics::collision_status::collision_status;
use peppygen::fixtures::emitted_topics::lift_state::lift_states;
use peppygen::fixtures::emitted_topics::limb_state::limb_states;
use peppygen::fixtures::emitted_topics::transforms::transforms;
use peppygen::fixtures::harness::{Emitted, PairingMocks};
use peppygen::mock::pairings::{
    base, leader_base, leader_left_arm, leader_left_arm_pose, left_arm, left_gripper, lift,
    right_arm, right_gripper,
};
use peppylib::testing::MockClock;

use super::followers::{Follower, Setpoint};
use super::{MODEL, home, ready_now};

/// One step of the rig's clock (ns): one period of the loop that runs the
/// arms and the lift, which runs one tick a step.
pub const STEP_NS: i64 = 1_000_000_000 / CONTROL_RATE_HZ as i64;

/// The time of the rig's first step (ns): a whole number of steps.
const START_NS: i64 = 1_000_000_000;
const _: () = assert!(START_NS % STEP_NS == 0);

/// Where each gripper's follower stands until its first setpoint: half open.
const GRIPPER_START: f64 = 0.5;

/// `seconds` of the rig's clock in whole nanoseconds.
fn whole_ns(seconds: f64) -> u64 {
    (seconds * 1e9).round() as u64
}

/// The distance (m) between the points `a` and `b`.
pub fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>()
        .sqrt()
}

/// The steps that cover `seconds` of the rig's clock, counted in whole
/// nanoseconds.
pub fn steps_in(seconds: f64) -> u32 {
    u32::try_from(whole_ns(seconds).div_ceil(STEP_NS.unsigned_abs())).expect("a count of steps")
}

/// The steps from the time of a step to the first time of a step more than
/// `seconds` after it, counted in whole nanoseconds: the first step on which
/// a judgment that holds through `seconds` turns.
pub fn steps_past(seconds: f64) -> u32 {
    u32::try_from(whole_ns(seconds) / STEP_NS.unsigned_abs() + 1).expect("a count of steps")
}

/// The time (ns) `steps` steps of the rig's clock take.
pub fn steps_ns(steps: u32) -> i64 {
    i64::from(steps) * STEP_NS
}

/// The message a topic's subscription gave.
fn received<T>(next: peppygen::Result<Option<T>>) -> T {
    next.expect("the topic receives")
        .expect("the topic is open")
}

/// Every message that has arrived on `$subscription`, in order, read with
/// no wait. Written once here because the generated subscriptions carry
/// distinct types with an identical surface.
macro_rules! arrived {
    ($subscription:expr) => {{
        let mut arrived = Vec::new();
        while let Some(next) = ready_now($subscription.next()).await {
            arrived.push(received(next));
        }
        arrived
    }};
}

/// The first message on `$subscription` stamped `$now_ns`, the rig's time,
/// which `$what` names: the node sends none stamped after it.
macro_rules! stamped_now {
    ($what:literal, $subscription:expr, $now_ns:expr) => {
        loop {
            let message = within($what, $subscription.next())
                .await
                .expect(concat!($what, " receive"))
                .expect(concat!($what, " open"));
            let at_ns = ns(message.timestamp);
            assert!(
                at_ns <= $now_ns,
                concat!($what, " stamped {} ns, after the rig's time, {} ns"),
                at_ns,
                $now_ns
            );
            if at_ns == $now_ns {
                break message;
            }
        }
    };
}

/// What a joint_link leader of an arm streams: the straight joint path from
/// `from` to `to` over `steps` steps of the rig, then `to`.
struct JointPath {
    from: [f64; 7],
    to: [f64; 7],
    steps: u32,
    /// How many setpoints of the path the leader sent.
    sent: u32,
}

impl JointPath {
    /// The joints of the leader's next setpoint.
    fn next(&mut self) -> Vec<f64> {
        let along = (f64::from(self.sent) / f64::from(self.steps)).min(1.0);
        self.sent += 1;
        self.from
            .iter()
            .zip(self.to)
            .map(|(from, to)| from + (to - from) * along)
            .collect()
    }
}

/// What the node sent that the rig read as it stepped, in the order of each
/// topic.
#[derive(Default)]
pub struct Seen {
    pub lift_states: Vec<lift_states::Message>,
    pub limb_states: Vec<limb_states::Message>,
    pub transforms: Vec<transforms::Message>,
    pub collision_status: Vec<collision_status::Message>,
    /// The pose_states of the left arm's pose_link leader.
    pub left_pose_states: Vec<leader_left_arm_pose::pose_states::Message>,
}

/// The world the node runs in.
pub struct World {
    pub wheels: Follower<base::Mock>,
    pub lift: Follower<lift::Mock>,
    pub left_arm: Follower<left_arm::Mock>,
    pub right_arm: Follower<right_arm::Mock>,
    pub left_gripper: Follower<left_gripper::Mock>,
    pub right_gripper: Follower<right_gripper::Mock>,
    pub seen: Seen,
    /// The time the rig's clock reads (ns); a step before [`START_NS`] until
    /// the first step.
    now_ns: i64,
    /// The leader of drive_link, and the forward speed (m/s) its setpoint
    /// asks each step while it leads.
    base_leader: leader_base::Mock,
    driving: Option<f64>,
    /// The leader of the left arm's joint_link, and the path it streams.
    left_arm_leader: leader_left_arm::Mock,
    left_arm_path: Option<JointPath>,
    /// The leader of the left arm's pose_link, and the grasp pose it
    /// streams: a position (m) and an orientation in the robot frame.
    left_pose_leader: leader_left_arm_pose::Mock,
    left_grasp_pose: Option<([f64; 3], [f64; 4])>,
    /// The child links of the wheel joints, as the transforms of a wheel
    /// measurement name them, and the wheels' radius (m), as the platform's
    /// URDF gives them.
    wheel_links: Vec<String>,
    wheel_radius_m: f64,
    /// The node's base_states and drive_states of the newest step whose
    /// states of the base the rig read.
    base: Option<base_states::Message>,
    drive: Option<leader_base::drive_states::Message>,
}

impl World {
    /// The world before its first step, on the mocks `pairings`: the wheels
    /// at 0, each arm at Home, each gripper half open and the lift at
    /// `lift_at` (m), each follower reporting and no leader leading.
    pub(super) fn new(pairings: PairingMocks, lift_at: f64) -> Self {
        let PairingMocks {
            base,
            lift,
            left_arm,
            right_arm,
            left_gripper,
            right_gripper,
            leader_base,
            leader_left_arm,
            leader_left_arm_pose,
            ..
        } = pairings;
        let (wheel_links, wheel_radius_m) = wheels_of_the_platform();
        Self {
            wheels: Follower::new(base, vec![0.0; 2]),
            lift: Follower::new(lift, vec![lift_at]),
            left_arm: Follower::new(left_arm, home("left_arm")),
            right_arm: Follower::new(right_arm, home("right_arm")),
            left_gripper: Follower::new(left_gripper, vec![GRIPPER_START]),
            right_gripper: Follower::new(right_gripper, vec![GRIPPER_START]),
            seen: Seen::default(),
            now_ns: START_NS - STEP_NS,
            base_leader: leader_base,
            driving: None,
            left_arm_leader: leader_left_arm,
            left_arm_path: None,
            left_pose_leader: leader_left_arm_pose,
            left_grasp_pose: None,
            wheel_links,
            wheel_radius_m,
            base: None,
            drive: None,
        }
    }

    /// The time the rig's clock reads (ns).
    pub fn now_ns(&self) -> i64 {
        self.now_ns
    }

    /// The steps from the rig's time to `at_ns`, the time of a step at or
    /// after it.
    pub fn steps_to(&self, at_ns: i64) -> u32 {
        let ahead_ns = at_ns - self.now_ns;
        assert!(
            ahead_ns >= 0 && ahead_ns % STEP_NS == 0,
            "{at_ns} ns is the time of a step at or after the rig's time, {} ns",
            self.now_ns
        );
        u32::try_from(ahead_ns / STEP_NS).expect("a count of steps")
    }

    /// The node's base_states of the newest step whose states of the base
    /// the rig read.
    pub fn base(&self) -> &base_states::Message {
        self.base
            .as_ref()
            .expect("a step on which the wheels reported")
    }

    /// The node's drive_states of the newest step whose states of the base
    /// the rig read.
    pub fn drive(&self) -> &leader_base::drive_states::Message {
        self.drive
            .as_ref()
            .expect("a step on which the wheels reported")
    }

    /// The forward speed (m/s) of the wheel rates of `setpoint`, a setpoint
    /// of the wheels.
    pub fn forward_speed(&self, setpoint: &Setpoint) -> f64 {
        (setpoint.velocities[0] + setpoint.velocities[1]) * self.wheel_radius_m / 2.0
    }

    /// Lead the base from the next step on: a setpoint of `linear_x` (m/s)
    /// ahead each step, stamped with the rig's time, and none for `None`.
    pub fn lead_the_base(&mut self, linear_x: Option<f64>) {
        self.driving = linear_x;
    }

    /// Lead the left arm on its joint_link from the next step on: a setpoint
    /// each step, stamped with the rig's time, along the straight joint path
    /// from `from` to `to` over `steps` steps, then at `to`.
    pub fn lead_the_left_arm(&mut self, from: [f64; 7], to: [f64; 7], steps: u32) {
        self.left_arm_path = Some(JointPath {
            from,
            to,
            steps,
            sent: 0,
        });
    }

    /// Lead the left arm on its pose_link from the next step on: a setpoint
    /// each step of the grasp pose at `position` (m) and `orientation` in
    /// the robot frame at the latest time.
    pub fn lead_the_left_grasp_point(&mut self, position: [f64; 3], orientation: [f64; 4]) {
        self.left_grasp_pose = Some((position, orientation));
    }

    /// Whether the coordination loop streams to the lift and to each arm.
    pub fn loop_streams(&self) -> bool {
        self.lift.streamed_to() && self.left_arm.streamed_to() && self.right_arm.streamed_to()
    }

    /// One step of the world and of the node's clock `clock`. With the
    /// node's emissions `emitted`, the step waits for the base's control
    /// loop and keeps what the node emitted; with none, as while a request
    /// holds the harness, the step waits for the coordination loop alone,
    /// and the next step that has them reads what the node emitted since.
    pub(super) async fn step(&mut self, clock: &MockClock, mut emitted: Option<&mut Emitted>) {
        let first = self.now_ns < START_NS;
        self.now_ns += STEP_NS;
        self.publish(first).await;
        if let Some(emitted) = emitted.as_deref_mut() {
            self.take_the_wheels_transforms(emitted).await;
        }
        clock
            .tick(u64::try_from(self.now_ns).expect("a time after the clock's origin"))
            .await
            .expect("the clock ticks");
        if let Some(emitted) = emitted.as_deref_mut() {
            self.take_the_bases_states(emitted).await;
        }
        self.take_the_loops_tick().await;
        match emitted {
            Some(emitted) => self.read_arrived(emitted).await,
            None => self.take_arrived().await,
        }
    }

    /// Publish the state of each follower that reports and the setpoint of
    /// each leader that leads, each stamped with the rig's time; on the
    /// `first` step, the wheels' state alone.
    async fn publish(&mut self, first: bool) {
        let now_ns = self.now_ns;
        self.wheels.publish_state(now_ns).await;
        if first {
            return;
        }
        self.lift.publish_state(now_ns).await;
        self.left_arm.publish_state(now_ns).await;
        self.right_arm.publish_state(now_ns).await;
        self.left_gripper.publish_state(now_ns).await;
        self.right_gripper.publish_state(now_ns).await;
        let timestamp = wire_from_ns(now_ns);
        if let Some(linear_x) = self.driving {
            self.base_leader
                .drive_setpoints
                .publish(&leader_base::drive_setpoints::Message {
                    frame: None,
                    timestamp: Some(timestamp),
                    linear_velocity: [linear_x, 0.0, 0.0],
                    angular_velocity: [0.0; 3],
                })
                .await
                .expect("the base's leader publishes");
        }
        if let Some(path) = &mut self.left_arm_path {
            self.left_arm_leader
                .joint_setpoints
                .publish(&leader_left_arm::joint_setpoints::Message {
                    timestamp,
                    positions: path.next(),
                    velocities: Vec::new(),
                    efforts: Vec::new(),
                })
                .await
                .expect("the left arm's leader publishes");
        }
        if let Some((position, orientation)) = self.left_grasp_pose {
            self.left_pose_leader
                .pose_setpoints
                .publish(&leader_left_arm_pose::pose_setpoints::Message {
                    frame: None,
                    timestamp: None,
                    position,
                    orientation,
                })
                .await
                .expect("the left arm's pose leader publishes");
        }
    }

    /// While the wheels report, read the node's transforms until those of
    /// the wheels' measurement of the rig's time: the base's control loop
    /// took it.
    async fn take_the_wheels_transforms(&mut self, emitted: &mut Emitted) {
        if !self.wheels.reports() {
            return;
        }
        loop {
            let message = within(
                "the transforms of the wheels' measurement",
                emitted.transforms_transforms.next(),
            )
            .await
            .expect("transforms receive")
            .expect("transforms open");
            let of_the_measurement = ns(message.timestamp) == self.now_ns
                && message
                    .transforms
                    .iter()
                    .map(|transform| transform.child_frame.as_str())
                    .eq(self.wheel_links.iter().map(String::as_str));
            self.seen.transforms.push(message);
            if of_the_measurement {
                return;
            }
        }
    }

    /// While the wheels report, read the node's base_states and drive_states
    /// until those of the wheels' measurement of the rig's time: the base's
    /// control loop ran every step due by that time.
    async fn take_the_bases_states(&mut self, emitted: &mut Emitted) {
        if !self.wheels.reports() {
            return;
        }
        let now_ns = self.now_ns;
        self.base = Some(stamped_now!(
            "base_states",
            emitted.base_state_base_states,
            now_ns
        ));
        self.drive = Some(stamped_now!(
            "drive_states",
            self.base_leader.drive_states,
            now_ns
        ));
    }

    /// Take the setpoint of the coordination loop's tick of the rig's time
    /// of the lift and of each arm that the loop streams to.
    async fn take_the_loops_tick(&mut self) {
        let now_ns = self.now_ns;
        self.lift.take_the_setpoint_of(now_ns).await;
        self.left_arm.take_the_setpoint_of(now_ns).await;
        self.right_arm.take_the_setpoint_of(now_ns).await;
    }

    /// Take every setpoint that has arrived, each follower standing at its
    /// newest, and keep the pose_states of the left arm's pose leader that
    /// have.
    async fn take_arrived(&mut self) {
        self.wheels.take_arrived().await;
        self.lift.take_arrived().await;
        self.left_arm.take_arrived().await;
        self.right_arm.take_arrived().await;
        self.left_gripper.take_arrived().await;
        self.right_gripper.take_arrived().await;
        self.seen
            .left_pose_states
            .extend(arrived!(self.left_pose_leader.pose_states));
    }

    /// Read what has arrived of the topics no step waits for: each follower
    /// takes its setpoints, and [`Seen`] keeps the rest.
    pub(super) async fn read_arrived(&mut self, emitted: &mut Emitted) {
        self.take_arrived().await;
        self.seen
            .lift_states
            .extend(arrived!(emitted.lift_state_lift_states));
        self.seen
            .limb_states
            .extend(arrived!(emitted.limb_state_limb_states));
        self.seen
            .transforms
            .extend(arrived!(emitted.transforms_transforms));
        self.seen
            .collision_status
            .extend(arrived!(emitted.collision_status_collision_status));
    }

    /// Wait for the next message of a topic no step waits for, and read it as
    /// [`World::read_arrived`] does.
    pub(super) async fn take_next(&mut self, emitted: &mut Emitted) {
        let Self {
            wheels,
            lift,
            left_arm,
            right_arm,
            left_gripper,
            right_gripper,
            seen,
            left_pose_leader,
            ..
        } = self;
        tokio::select! {
            () = wheels.take_next() => {}
            () = lift.take_next() => {}
            () = left_arm.take_next() => {}
            () = right_arm.take_next() => {}
            () = left_gripper.take_next() => {}
            () = right_gripper.take_next() => {}
            next = left_pose_leader.pose_states.next() => {
                seen.left_pose_states.push(received(next));
            }
            next = emitted.lift_state_lift_states.next() => {
                seen.lift_states.push(received(next));
            }
            next = emitted.limb_state_limb_states.next() => {
                seen.limb_states.push(received(next));
            }
            next = emitted.transforms_transforms.next() => {
                seen.transforms.push(received(next));
            }
            next = emitted.collision_status_collision_status.next() => {
                seen.collision_status.push(received(next));
            }
        }
    }
}

/// The child links of the platform's wheel joints, in the URDF's order of
/// joints, as the base's transforms of a wheel measurement name them, and
/// the wheels' radius (m).
fn wheels_of_the_platform() -> (Vec<String>, f64) {
    let description = robot_description::model(MODEL)
        .expect("the bundled platform")
        .description();
    let wheels = description
        .differential_base()
        .expect("the platform's wheels");
    let at_rest = HashMap::from([
        (wheels.left.joint.as_str(), 0.0),
        (wheels.right.joint.as_str(), 0.0),
    ]);
    let links = description
        .transforms_at(&at_rest)
        .iter()
        .map(|transform| transform.child.to_owned())
        .collect();
    (links, wheels.left.radius_m)
}
