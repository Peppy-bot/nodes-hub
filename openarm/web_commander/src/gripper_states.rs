//! Live gripper opening and effort ceiling for the UI. Reads each gripper's
//! measured opening and its reported effort ceiling from the node that measures
//! them, a driver or a simulation, and reports them to the owner. The slot fixes
//! the arm, so there is no id demux. Mirrors joint_states.rs for the arm: it
//! runs continuously, so the panel shows live aperture whether or not a move is
//! in flight.

use std::sync::Arc;

use peppygen::NodeRunner;
use peppygen::consumed_topics::observed_left_gripper::gripper_states as observed_left_gripper_gripper_states;
use peppygen::consumed_topics::observed_right_gripper::gripper_states as observed_right_gripper_gripper_states;
use peppylib::runtime::CancellationToken;
use robot_description::PerArm;
use tokio::sync::mpsc;
use tracing::error;

use crate::consumer;
use crate::owner::Feedback;
use crate::robot::ARMS;

/// Each gripper's observed slot, in its arm's place order.
const SLOTS: PerArm<&str, ARMS> = PerArm::new(["observed_left_gripper", "observed_right_gripper"]);

const CLOSED: &str = "gripper_states subscription closed; live gripper readouts stopped";

/// Report each gripper's measured opening and effort ceiling to the owner until
/// `token` cancels, a subscription closes, or the owner is gone.
pub async fn run(
    runner: Arc<NodeRunner>,
    feedback: mpsc::Sender<Feedback>,
    token: CancellationToken,
) {
    let mut left_subscription = match observed_left_gripper_gripper_states::subscribe(&runner).await
    {
        Ok(subscription) => subscription,
        Err(e) => {
            error!(error = %e, "observed_left_gripper gripper_states subscribe");
            return;
        }
    };
    let mut right_subscription =
        match observed_right_gripper_gripper_states::subscribe(&runner).await {
            Ok(subscription) => subscription,
            Err(e) => {
                error!(error = %e, "observed_right_gripper gripper_states subscribe");
                return;
            }
        };
    let [left, right] = consumer::observed_slots(SLOTS).into_array();
    consumer::forward_observed(
        "gripper_states",
        token,
        feedback,
        async move || {
            tokio::select! {
                received = left_subscription.next() => consumer::observed(
                    left,
                    CLOSED,
                    received.map(|sent| sent.map(|(_producer, msg)| (msg.opening, msg.max_effort))),
                ),
                received = right_subscription.next() => consumer::observed(
                    right,
                    CLOSED,
                    received.map(|sent| sent.map(|(_producer, msg)| (msg.opening, msg.max_effort))),
                ),
            }
        },
        |slot, (opening, max_effort)| {
            Some(Feedback::GripperMeasured {
                arm: slot.arm,
                opening,
                max_effort,
            })
        },
    )
    .await;
}
