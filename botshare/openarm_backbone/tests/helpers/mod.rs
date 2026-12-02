//! What the harness tests drive: the node in-process on the harness's
//! simulated clock, which reads no time until a test steps it, the arms'
//! coordination loop on that clock too, its robot's initializer played by
//! mocks ([`Node`]); and the rig, which names the robot's model,
//! robot_description's botshare_openarm_v2, reports the robot ready, and
//! steps the node's clock and the world the node runs in ([`rig`],
//! [`world`]), each follower of the robot played on the mock of its pairing
//! slot ([`followers`]), with the goals the tests send ([`goals`]).
//!
//! Each integration test is its own crate, so items unused by one suite are
//! expected; the allow keeps clippy's -D warnings gate meaningful for the rest.
#![allow(dead_code)]

pub mod followers;
pub mod goals;
pub mod params;
pub mod rig;
pub mod world;

use std::future::Future;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use botshare_openarm_backbone::ArmsTime;
use control_core::fault::Fault;
use control_core::test_support::{ANSWER_BUDGET, within};
use peppygen::fixtures::harness::{Config, Harness, Mocks, PairingMocks};
use peppygen::mock::deps::robot_identity;
use peppylib::testing::HarnessClock;

pub use goals::*;
pub use params::*;
pub use rig::*;
pub use world::*;

/// The value of `ready` when it is ready now, read with no wait.
pub async fn ready_now<T>(ready: impl Future<Output = T>) -> Option<T> {
    tokio::select! {
        biased;
        value = ready => Some(value),
        () = std::future::ready(()) => None,
    }
}

/// The longest (s) a goal of the node's actions runs for, as the duration of
/// a move or the hold of a drive, 60 s (contracts-hub
/// robot/lift_motion.json5:29): a goal that long runs through two waits at
/// the host's pace, each of which steps through less than [`ANSWER_BUDGET`]
/// of the rig's clock.
pub const OUTLASTS_THE_TEST_S: f64 = 60.0;
const _: () = assert!(OUTLASTS_THE_TEST_S >= 2.0 * ANSWER_BUDGET.as_secs_f64());

/// How long (s) at most the node goes between two lift_states, each sent
/// after the limb_states and the transforms of its timestamp, while the lift
/// and every limb report (contracts-hub robot/lift_state.json5:10).
pub const STATES_S: f64 = 0.1;

/// The node booted over the harness, with the robot's initializer played by
/// mocks.
pub struct Node {
    pub harness: Harness,
    /// The robot's initializer, as the node asks it for the robot.
    pub identity: robot_identity::Mock,
    /// The node's fault, which a robot it cannot run raises.
    pub fault: Fault,
    /// What the robot's initializer answers to the node's polls of its
    /// readiness.
    pub ready: Arc<AtomicBool>,
}

impl Node {
    /// The node, its parameters the rig's, before the robot's initializer
    /// names the robot's model, and the mocks of its pairing slots. The
    /// initializer answers every readiness poll with [`Node::ready`].
    pub async fn boot() -> (Self, PairingMocks) {
        Self::boot_with(params()).await
    }

    /// [`Node::boot`], the node's parameters `parameters`.
    pub async fn boot_with(parameters: peppygen::Parameters) -> (Self, PairingMocks) {
        let fault = Fault::default();
        let raised = fault.clone();
        let (harness, mocks) = Harness::start_with(
            Config {
                parameters: Some(parameters),
                clock: HarnessClock::Consumer,
                collision_ctrl_vacant: true,
                ..Config::default()
            },
            move |params, runner| {
                botshare_openarm_backbone::setup_with(
                    params,
                    runner,
                    raised.clone(),
                    ArmsTime::NodeClock,
                )
            },
        )
        .await
        .expect("the harness starts the node");
        let Mocks { deps, pairings, .. } = mocks;
        let ready = Arc::new(AtomicBool::new(false));
        answer_readiness(deps.robot_init.is_ready, ready.clone());
        let node = Self {
            harness,
            identity: deps.robot_identity,
            fault,
            ready,
        };
        (node, pairings)
    }

    /// Answer the node's ask of robot_identity's `get_identity` as the
    /// initializer of a robot of `model` does.
    async fn name_model(&self, model: &str) -> peppygen::Result<()> {
        use robot_identity::get_identity::ResponseData;
        self.identity
            .get_identity
            .next_request(ANSWER_BUDGET)
            .await?
            .respond(ResponseData {
                robot: "platform".to_owned(),
                model: model.to_owned(),
                core_node: "core".to_owned(),
            })
            .await
    }

    /// Answer the node's ask of robot_identity's `get_description` as the
    /// initializer of a robot of `model` built with this node's libraries
    /// does.
    async fn serve_description(&self, model: &str) -> peppygen::Result<()> {
        use robot_identity::get_description::ResponseData;
        let bundled = robot_description::model(model).expect("a bundled model");
        self.identity
            .get_description
            .next_request(ANSWER_BUDGET)
            .await?
            .respond(ResponseData {
                urdf: bundled.urdf().to_owned(),
                srdf: bundled.srdf().to_owned(),
                meshes: Vec::new(),
                digest: bundled.digest().to_owned(),
            })
            .await
    }

    /// Answer the node's asks of robot_identity as the initializer of a
    /// robot of `model` does.
    pub async fn identify_as(&self, model: &str) {
        self.name_model(model)
            .await
            .expect("the node asks for the robot's model");
        self.serve_description(model)
            .await
            .expect("the node asks for the robot's description");
    }

    /// The fault that ended the node, once it ended it, with each error it
    /// comes from, as the node logs it.
    pub async fn ended_by(&self) -> String {
        within(
            "a fault to end the node",
            self.harness.node_runner().cancellation_token().cancelled(),
        )
        .await;
        let reason = self.fault.take().expect("the node raised its fault");
        std::iter::successors(Some(reason.as_ref() as &dyn std::error::Error), |&error| {
            error.source()
        })
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(": ")
    }

    pub async fn shutdown(self) {
        self.harness
            .shutdown()
            .await
            .expect("the node shuts down cleanly");
    }
}

/// Answers each robot_init `is_ready` poll of the node with the value of
/// `ready` at the poll, as the robot's initializer does, until the mock's
/// session closes or [`ANSWER_BUDGET`] passes with no poll.
fn answer_readiness(
    service: peppygen::mock::deps::robot_init::is_ready::Service,
    ready: Arc<AtomicBool>,
) {
    use peppygen::mock::deps::robot_init::is_ready::ResponseData;
    tokio::spawn(async move {
        while let Ok(responder) = service.next_request(ANSWER_BUDGET).await {
            let ready = ready.load(Ordering::SeqCst);
            if responder.respond(ResponseData { ready }).await.is_err() {
                break;
            }
        }
    });
}
