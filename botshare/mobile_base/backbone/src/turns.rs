//! A setpoint that waits inside the base while its writer loses the turn: the
//! wait for the transform of its frame is the pause, the turns are mocked ones,
//! and the control loop is the node's own, stepped by hand on the harness's
//! clock.

use std::pin::Pin;
use std::sync::Arc;
use std::task::Poll;
use std::time::SystemTime;

use base_control_core::control::{self, WheelState};
use base_control_core::failure::FailureKind;
use base_control_core::streams::setpoint_event;
use base_control_core::test_support::clear_gate;
use base_control_core::transforms::robot_frame;
use control_core::move_slot::MoveSlot;
use control_core::node_clock::wire_from_ns;
use control_core::robot_tree::{Placer, RobotTree};
use frame_tree::{Publisher as TreePublisher, StaticMessage, TransformRecord};
use peppygen::consumed_topics::drive_link::drive_setpoints;
use peppygen::fixtures::harness::{Config, Harness, Mocks};
use peppygen::{NodeRunner, Result, Turn};
use peppylib::testing::{HarnessClock, MockTurns};
use tokio::sync::oneshot;

use crate::parameters::params;
use crate::port::{BaseStatus, Event, Publishers, Writer};
use crate::streams::velocity;

type Base = control::Base<Publishers>;

const STEP_NS: i64 = 50_000_000;
const START_NS: i64 = 1_000_000_000;

/// A frame of the robot that no publisher placed yet.
const LATE_FRAME: &str = "late_frame";

type Accepted = Pin<Box<dyn Future<Output = Event>>>;

struct Loop {
    base: Base,
    placer: Arc<Placer>,
    status: BaseStatus,
    slot: MoveSlot,
    tree: Arc<RobotTree>,
    harness: Harness,
    _mocks: Mocks,
    now_ns: i64,
}

impl Loop {
    /// The control loop of a base that stands still, its wheels reporting.
    async fn start() -> Self {
        let (parts, built) = oneshot::channel();
        let parts = Arc::new(std::sync::Mutex::new(Some(parts)));
        let (harness, mocks) = Harness::start_with(
            Config {
                parameters: Some(params()),
                clock: HarnessClock::Consumer,
                ..Config::default()
            },
            move |params, runner| {
                let parts = parts.clone();
                async move {
                    let built = build(params, runner).await?;
                    let parts = parts.lock().expect("one setup").take();
                    let _ = parts.expect("one setup").send(built);
                    Ok(())
                }
            },
        )
        .await
        .expect("the harness starts the loop");
        let (base, placer, status, slot, tree) = built.await.expect("the loop is built");
        let mut this = Self {
            base,
            placer,
            status,
            slot,
            tree,
            harness,
            _mocks: mocks,
            now_ns: START_NS - STEP_NS,
        };
        this.step().await;
        this
    }

    /// Step the loop once, the wheels reporting where they stand.
    async fn step(&mut self) {
        self.now_ns += STEP_NS;
        self.harness
            .clock
            .tick(self.now_ns as u64)
            .await
            .expect("the clock ticks");
        let wheels = WheelState::parse([0.0; 2], wire_from_ns(self.now_ns), Some(self.now_ns), 0)
            .expect("a finite measurement");
        self.base.handle(Event::Wheels(wheels)).await;
        self.base.advance(self.now_ns, 0).await;
    }

    async fn steps(&mut self, count: usize) {
        for _ in 0..count {
            self.step().await;
        }
    }

    /// The setpoint of `forward` (m/s) in `frame`, stamped now.
    fn setpoint(&self, frame: Option<&str>, forward: f64) -> drive_setpoints::Message {
        let (_, motion_epoch) = self.base.drive_state(self.now_ns);
        drive_setpoints::Message {
            frame: frame.map(str::to_owned),
            timestamp: Some(wire_from_ns(self.now_ns)),
            linear_velocity: [forward, 0.0, 0.0],
            angular_velocity: [0.0; 3],
            motion_epoch,
        }
    }

    /// What the loop gets for `setpoint` in `turn`, once its frame is placed.
    fn accept(&self, turn: &Turn, setpoint: drive_setpoints::Message) -> Accepted {
        let (placer, status, slot) = (self.placer.clone(), self.status.clone(), self.slot.clone());
        let turn = turn.clone();
        Box::pin(async move {
            setpoint_event::<Publishers>(
                &placer,
                &status,
                &slot,
                Writer(turn),
                setpoint.motion_epoch,
                velocity(setpoint),
            )
            .await
            .expect("a velocity that the tree places")
            .expect("a setpoint of the base's epoch")
        })
    }

    /// The writer of `turn` asks for `forward` (m/s), and the loop takes it.
    async fn write(&mut self, turn: &Turn, forward: f64) {
        let event = self.accept(turn, self.setpoint(None, forward)).await;
        self.base.handle(event).await;
    }

    /// The writer of `turn` asks for `forward` (m/s) in a frame with no
    /// transform yet: the setpoint is accepted, and waits.
    async fn accept_and_wait(&self, turn: &Turn, forward: f64) -> Accepted {
        let mut accepted = self.accept(turn, self.setpoint(Some(LATE_FRAME), forward));
        let polled = std::future::poll_fn(|cx| Poll::Ready(accepted.as_mut().poll(cx))).await;
        assert!(polled.is_pending(), "the setpoint waits for its frame");
        accepted
    }

    /// Place the frame that `accepted` waits for, and hand the setpoint to the
    /// loop.
    async fn resume(&mut self, accepted: Accepted) {
        let publisher = TreePublisher {
            core_node: "core".to_owned(),
            instance_id: "initializer".to_owned(),
        };
        let late = TransformRecord::new(
            robot_frame().as_str(),
            LATE_FRAME,
            [0.0; 3],
            [0.0, 0.0, 0.0, 1.0],
        );
        self.tree
            .take_static(
                &publisher,
                &StaticMessage {
                    transforms: vec![late],
                },
            )
            .expect("the tree takes the frame");
        let event = accepted.await;
        self.base.handle(event).await;
    }

    fn speed(&self) -> f64 {
        self.base.velocity().linear_x()
    }

    /// The kind of the refusal of a goal now, if one is refused.
    fn goal_refusal(&self) -> Option<FailureKind> {
        self.status
            .admit(Some(self.now_ns), self.status.odometry_start(), &self.slot)
            .err()
            .map(|failure| failure.kind)
    }

    async fn end(self) {
        self.harness.shutdown().await.expect("a clean end");
    }
}

type Parts = (Base, Arc<Placer>, BaseStatus, MoveSlot, Arc<RobotTree>);

async fn build(params: peppygen::Parameters, runner: Arc<NodeRunner>) -> Result<Parts> {
    let instance_clock = peppygen::clock::init(&runner).await?;
    let parameters = crate::config::parse(&params).expect("the rig's parameters");
    let config = parameters
        .configure("botshare_base", SystemTime::UNIX_EPOCH)
        .expect("the bundled base");
    let clock = control_core::node_clock!(runner, instance_clock);
    let tree = Arc::new(RobotTree::new(parameters.cache_window, clock).expect("a window above 0"));
    let status = BaseStatus::new(clear_gate(), 1);
    let slot = MoveSlot::default();
    let publishers = Publishers::declare(&runner, tree.clone()).await?;
    let placer = Arc::new(Placer::new(
        tree.clone(),
        robot_frame(),
        parameters.lookup_timeout,
    ));
    let base = Base::new(Arc::new(config), status.clone(), slot.clone(), publishers);
    Ok((base, placer, status, slot, tree))
}

fn assert_speed(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() < 1e-9,
        "{actual} is not {expected}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_setpoint_that_waits_across_the_end_of_its_turn_moves_and_blocks_nothing() {
    let mut rig = Loop::start().await;
    let turns = MockTurns::default();
    let first = turns.start("first").await;
    rig.write(&first, 0.2).await;
    rig.steps(4).await;
    assert_speed(rig.speed(), 0.2);
    assert_eq!(rig.goal_refusal(), Some(FailureKind::LeaderStreaming));

    let accepted = rig.accept_and_wait(&first, 0.5).await;
    turns.start("second").await;
    rig.resume(accepted).await;

    assert_eq!(rig.goal_refusal(), None);
    for slower in [0.1, 0.0, 0.0] {
        rig.step().await;
        assert_speed(rig.speed(), slower);
    }
    rig.end().await;
}

// The 0.5 s of the stream count from the setpoint of the second writer: the
// zero that the first one left behind arrives in the loop 0.2 s after it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_zero_that_waits_across_a_handover_neither_stops_nor_extends_the_next_stream() {
    let mut rig = Loop::start().await;
    let turns = MockTurns::default();
    let first = turns.start("first").await;
    rig.write(&first, 0.2).await;
    rig.steps(4).await;

    let accepted = rig.accept_and_wait(&first, 0.0).await;
    let second = turns.start("second").await;
    rig.write(&second, 0.2).await;
    rig.steps(4).await;
    rig.resume(accepted).await;

    rig.steps(6).await;
    assert_speed(rig.speed(), 0.2);
    assert_eq!(rig.goal_refusal(), Some(FailureKind::LeaderStreaming));
    rig.step().await;
    assert_eq!(rig.goal_refusal(), None);
    rig.end().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_end_of_a_turn_brings_the_base_to_rest_with_no_last_zero() {
    let mut rig = Loop::start().await;
    let turns = MockTurns::default();
    let writer = turns.start("writer").await;
    rig.write(&writer, 0.2).await;
    rig.steps(4).await;

    turns.end().await;
    for slower in [0.1, 0.0, 0.0] {
        rig.step().await;
        assert_speed(rig.speed(), slower);
    }
    rig.end().await;
}
