//! The services the backbone answers: what the base is (describe_base), from
//! the parameters and the robot's model, what the lift is (describe_lift),
//! from the robot's model, and the robot stop of robot_stop,
//! which the base's control loop and the arms' coordination loop, which runs
//! the lift too, carry out together.

use std::sync::Arc;
use std::time::Duration;

use arm_control_core::actions::COORDINATOR;
use arm_control_core::coordinator::CoordinatorRequest;
use arm_control_core::lift::LiftModel;
use base_control_core::config::{BaseConfig, MotionLimits};
use base_control_core::control::{Event, EventSender};
use control_core::asking::ask_loop;
use control_core::robot_tree::MOBILE_ROBOT_FRAME;
use control_core::serving;
use control_core::sync::wait_for;
use peppygen::NodeRunner;
use peppygen::exposed_services::base_state::describe_base;
use peppygen::exposed_services::lift_state::describe_lift;
use peppygen::exposed_services::robot_stop::stop;
use peppygen::paired_topics::base::joint_setpoints;
use peppylib::runtime::CancellationToken;
use tokio::sync::{mpsc, oneshot};
use tracing::error;

use crate::base::port::Port;

/// The base's part name: the link id of its wheels' pairing slot, the name
/// describe_base answers and the name a robot stop answers when it stopped
/// the base.
const BASE_NAME: &str = joint_setpoints::LINK_ID;

/// What describe_base answers: the base's name, its measured odometry, its
/// limits ([`BaseConfig::motion_limits`]), and its outline in the robot
/// frame, which holds at every time.
fn base_description(config: &BaseConfig) -> describe_base::Response {
    let MotionLimits { linear, angular } = config.motion_limits();
    describe_base::Response::new(
        BASE_NAME.to_string(),
        "measured".to_string(),
        describe_base::ResponseLinearLimits {
            min_velocity: linear.min_velocity,
            max_velocity: linear.max_velocity,
            max_acceleration: linear.max_acceleration,
            max_deceleration: linear.max_deceleration,
            deadband: linear.deadband,
            rest_velocity: linear.rest_velocity,
        },
        describe_base::ResponseAngularLimits {
            min_rate: angular.min_rate,
            max_rate: angular.max_rate,
            max_acceleration: angular.max_acceleration,
            max_deceleration: angular.max_deceleration,
            deadband: angular.deadband,
            rest_rate: angular.rest_rate,
        },
        describe_base::ResponseFootprint {
            frame: MOBILE_ROBOT_FRAME.to_owned(),
            timestamp: None,
            points: config
                .footprint
                .points()
                .iter()
                .map(|&[x, y]| describe_base::ResponseFootprintPointsItem {
                    position: [x, y, 0.0],
                })
                .collect(),
        },
    )
}

/// Serve describe_base until the node cancels.
pub async fn serve_describe_base(runner: Arc<NodeRunner>, config: Arc<BaseConfig>) {
    let token = runner.cancellation_token().clone();
    serving::serve("describe_base", token.cancelled(), || {
        describe_base::handle_requests(&runner, |_request| Ok(base_description(&config)))
    })
    .await;
}

/// What describe_lift answers: the lift's name, its joint, its limits and its
/// named states, from the robot's model, and its step, the least spacing
/// between adjacent named states.
fn lift_description(lift: &LiftModel) -> describe_lift::Response {
    let model = lift.lift();
    describe_lift::Response::new(
        model.name.clone(),
        model.joint.clone(),
        model.lower,
        model.upper,
        model.max_velocity,
        model.max_effort,
        model
            .named_states
            .as_slice()
            .iter()
            .map(|state| describe_lift::ResponseNamedStatesItem {
                name: state.name.clone(),
                joint_position: state.joint_position,
            })
            .collect(),
        lift.step_length(),
    )
}

/// Serve describe_lift until the node cancels.
pub async fn serve_describe_lift(runner: Arc<NodeRunner>, lift: Arc<LiftModel>) {
    let token = runner.cancellation_token().clone();
    serving::serve("describe_lift", token.cancelled(), || {
        describe_lift::handle_requests(&runner, |_request| Ok(lift_description(&lift)))
    })
    .await;
}

/// The name an ask of the base's control loop gives it in its errors
/// ([`ask_loop`]).
const BASE_LOOP: &str = "base's control loop";

/// The parts a robot stop answers it stopped: the limbs and the lift the
/// coordination loop names, `arms`, and the base, when its loop stopped it,
/// sorted, each once.
fn parts_stopped(arms: Vec<String>, stopped_base: bool) -> Vec<String> {
    let mut stopped = arms;
    if stopped_base {
        stopped.push(BASE_NAME.to_string());
    }
    stopped.sort_unstable();
    stopped.dedup();
    stopped
}

/// The loops a robot stop asks: the base's control loop and the arms'
/// coordination loop, which runs the lift too.
pub struct Loops {
    pub base: EventSender<Port>,
    pub coordinator: mpsc::Sender<CoordinatorRequest>,
}

/// Hand the robot stop to both loops at once and return the parts they
/// stopped, or why one could not, each loop taken and answered within
/// `timeout` ([`ask_loop`]): a loop that does not answer gives its error,
/// both errors when neither answers, and a stop a loop took still runs.
fn stop_moves(loops: &Loops, reason: String, timeout: Duration) -> Result<Vec<String>, String> {
    let (base_reply, base_answer) = oneshot::channel();
    let (arms_reply, arms_answer) = oneshot::channel();
    let base_stop = Event::Stop {
        reason: reason.clone(),
        reply: base_reply,
    };
    let arms_stop = CoordinatorRequest::Stop {
        reason,
        reply: arms_reply,
    };
    let (base, arms) = wait_for(async {
        tokio::join!(
            ask_loop(BASE_LOOP, &loops.base, base_stop, base_answer, timeout),
            ask_loop(
                COORDINATOR,
                &loops.coordinator,
                arms_stop,
                arms_answer,
                timeout
            ),
        )
    });
    match (arms, base) {
        (Ok(arms), Ok(base)) => Ok(parts_stopped(arms, base)),
        (Ok(_), Err(failed)) | (Err(failed), Ok(_)) => Err(failed),
        (Err(arms), Err(base)) => Err(format!("{arms}; {base}")),
    }
    .inspect_err(|reason| error!("stop: {reason}"))
}

/// Serve robot_stop's `stop` until `token` cancels: [`stop_moves`] within
/// `answer_timeout`, answered with the parts it stopped, or an error reply
/// with `attempt_failed`.
pub async fn run_robot_stop(
    runner: Arc<NodeRunner>,
    token: CancellationToken,
    loops: Loops,
    answer_timeout: Duration,
) {
    serving::serve("robot_stop", token.cancelled(), || {
        stop::handle_requests(&runner, |request| {
            stop_moves(&loops, request.data.reason, answer_timeout)
                .map(stop::Response::new)
                .map_err(|reason| stop::Failure::new(stop::FailureKind::AttemptFailed, reason))
        })
    })
    .await;
}

#[cfg(test)]
mod tests {
    use super::*;

    // A stop that one loop takes and answers and the other never reads fails
    // within its answer time, naming the loop that did not answer, and the
    // loop that answered runs its stop.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_stop_that_one_loop_does_not_answer_fails_naming_it() {
        let (base, mut base_events) = mpsc::channel(1);
        let (coordinator, _unread) = mpsc::channel(1);
        let answering = tokio::spawn(async move {
            let Some(Event::Stop { reason, reply }) = base_events.recv().await else {
                panic!("the base's loop takes the stop");
            };
            let _ = reply.send(true);
            reason
        });
        let answer_timeout = Duration::from_secs(1);
        let loops = Loops { base, coordinator };
        assert_eq!(
            stop_moves(&loops, "the operator asked".to_string(), answer_timeout),
            Err(format!(
                "the {COORDINATOR} did not answer within {answer_timeout:?}: call again, and \
                 check the node's log for what holds up the {COORDINATOR}"
            ))
        );
        assert_eq!(
            answering.await.expect("the base's loop runs"),
            "the operator asked"
        );
    }

    // A stop that neither loop is running to take fails naming both, the
    // coordination loop first.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_stop_that_neither_loop_takes_fails_naming_both() {
        let (base, _) = mpsc::channel(1);
        let (coordinator, _) = mpsc::channel(1);
        let loops = Loops { base, coordinator };
        assert_eq!(
            stop_moves(
                &loops,
                "the operator asked".to_string(),
                Duration::from_secs(1)
            ),
            Err(format!(
                "the {COORDINATOR} is not running; the {BASE_LOOP} is not running"
            ))
        );
    }

    // A stop that the coordination loop takes and answers and the base's loop is
    // not running to take fails naming the base's loop, and the coordination
    // loop runs its stop.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_stop_that_the_bases_loop_does_not_take_fails_naming_it() {
        let (base, _) = mpsc::channel(1);
        let (coordinator, mut requests) = mpsc::channel(1);
        let answering = tokio::spawn(async move {
            let Some(CoordinatorRequest::Stop { reason, reply }) = requests.recv().await else {
                panic!("the coordination loop takes the stop");
            };
            let _ = reply.send(vec!["lift".to_string()]);
            reason
        });
        let loops = Loops { base, coordinator };
        assert_eq!(
            stop_moves(
                &loops,
                "the operator asked".to_string(),
                Duration::from_secs(1)
            ),
            Err(format!("the {BASE_LOOP} is not running"))
        );
        assert_eq!(
            answering.await.expect("the coordination loop runs"),
            "the operator asked"
        );
    }

    // The parts both loops stopped, the base among them, sorted and each
    // once.
    #[test]
    fn the_parts_both_loops_stopped_are_sorted_each_once() {
        let arms = vec!["right_arm".to_string(), "lift".to_string()];
        assert_eq!(
            parts_stopped(arms.clone(), true),
            ["base", "lift", "right_arm"]
        );
        assert_eq!(parts_stopped(arms, false), ["lift", "right_arm"]);
        assert_eq!(parts_stopped(Vec::new(), false), Vec::<String>::new());
    }
}
