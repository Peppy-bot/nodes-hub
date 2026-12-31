//! The streams the base receives: the wheels' measured angles on the `base`
//! link, and the writer's velocity setpoints on `drive_link`, each with the
//! turn it came in, handed to the control loop in arrival order. A measurement
//! that arrives while the base has no write access to the wheels, or with a
//! value that is not finite, is dropped. A nonzero setpoint needs a
//! current timestamp. The robot's tree places the setpoint at its timestamp, or
//! at the latest time for an unstamped zero. The follower drops a setpoint when
//! a value is not finite, the tree cannot place it, or its placed
//! linear_velocity's z or angular_velocity's x or y lies farther than 1e-9 from
//! 0. A setpoint's y reaches the limiter, whose range along y on a differential
//! base is 0 alone. Each stream logs at most one dropped message per
//! [`LOG_WINDOW`] ([`warn_dropped`]).

use std::fmt::Display;
use std::ops::ControlFlow;
use std::sync::Arc;
use std::time::Instant;

use base_control_core::control::{BASE_NAME, WheelState};
use base_control_core::goal::Velocity;
use base_control_core::streams::setpoint_event;
use control_core::move_slot::MoveSlot;
use control_core::receiving::receive;
use control_core::robot_tree::Placer;
use control_core::throttle::{LOG_WINDOW, Throttle};
use peppygen::consumed_topics::base::joint_states;
use peppygen::consumed_topics::drive_link::drive_setpoints;
use peppygen::{NodeRunner, ProducerRef, Turn, write_access};
use tokio::sync::mpsc;
use tracing::{error, warn};

use crate::clock;
use crate::port::{BaseStatus, Event, Publishers, Writer};

/// Receive the wheels' measured angles until the node cancels. The wheels report
/// to every reader, so a measurement counts only while this base has the write
/// access to them: wheels it cannot command are silent, and its goals fail. The
/// listener takes the link before it subscribes, so the first measurement that
/// reaches it finds the link.
pub async fn run_wheel_listener(
    runner: Arc<NodeRunner>,
    clock: peppygen::clock::PeppyClock,
    events: mpsc::Sender<Event>,
) {
    let wheels = write_access::base::bound_producer(&runner);
    let link = match runner.endpoint_writer(BASE_NAME, wheels).await {
        Ok(link) => link,
        Err(e) => return error!("the write access to the wheels: {e}"),
    };
    if !link.wait_linked().await {
        return;
    }
    let mut subscription = match joint_states::subscribe(&runner).await {
        Ok(subscription) => subscription,
        Err(e) => return error!("wheel joint_states subscribe: {e}"),
    };
    let mut drop_log = Throttle::new(LOG_WINDOW);
    receive(
        "wheel joint_states",
        runner.cancellation_token().cancelled(),
        async move || subscription.next().await,
        async move |(_, message): (ProducerRef, joint_states::Message)| {
            if link.linked_turn().is_none() {
                return ControlFlow::Continue(());
            }
            let steps_back = clock.steps_back();
            let received_ns = clock::now_ns();
            if clock.steps_back() != steps_back {
                return ControlFlow::Continue(());
            }
            let Some(state) = WheelState::parse(
                message.positions,
                message.timestamp,
                received_ns,
                steps_back,
            ) else {
                warn_dropped(
                    &mut drop_log,
                    Instant::now(),
                    "wheel joint_states: dropping a measurement that is not finite",
                );
                return ControlFlow::Continue(());
            };
            match events.send(Event::Wheels(state)).await {
                Ok(()) => ControlFlow::Continue(()),
                Err(_) => ControlFlow::Break(()),
            }
        },
    )
    .await;
}

/// Receive the writer's setpoints until the node cancels, each stamped with
/// its arrival on the node's clock, then placed in the robot frame by
/// `placer`.
pub async fn run_setpoint_listener(
    runner: Arc<NodeRunner>,
    placer: Arc<Placer>,
    status: BaseStatus,
    slot: MoveSlot,
    events: mpsc::Sender<Event>,
) {
    let mut subscription = match drive_setpoints::subscribe(&runner).await {
        Ok(subscription) => subscription,
        Err(e) => return error!("drive_setpoints subscribe: {e}"),
    };
    let mut drop_log = Throttle::new(LOG_WINDOW);
    receive(
        "drive_setpoints",
        runner.cancellation_token().cancelled(),
        async move || subscription.next().await,
        async move |(turn, message): (Turn, drive_setpoints::Message)| {
            let event = match setpoint_event::<Publishers>(
                &placer,
                &status,
                &slot,
                Writer(turn),
                message.motion_epoch,
                velocity(message),
            )
            .await
            {
                Ok(Some(event)) => event,
                Ok(None) => return ControlFlow::Continue(()),
                Err(reason) => {
                    warn_dropped(
                        &mut drop_log,
                        Instant::now(),
                        format_args!("drive_setpoints: dropping a setpoint: {reason}"),
                    );
                    return ControlFlow::Continue(());
                }
            };
            match events.send(event).await {
                Ok(()) => ControlFlow::Continue(()),
                Err(_) => ControlFlow::Break(()),
            }
        },
    )
    .await;
}

pub fn velocity(message: drive_setpoints::Message) -> Velocity {
    Velocity {
        frame: message.frame,
        timestamp: message.timestamp,
        linear_velocity: message.linear_velocity,
        angular_velocity: message.angular_velocity,
    }
}

/// Log `dropped`, why a stream dropped a message at `now`, at most once per
/// [`LOG_WINDOW`] of the stream's `drop_log`.
fn warn_dropped(drop_log: &mut Throttle, now: Instant, dropped: impl Display) {
    if drop_log.admit_at(now) {
        warn!("{dropped}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use tracing_subscriber::Layer;
    use tracing_subscriber::layer::{Context, SubscriberExt};

    /// Counts the events logged under it.
    struct Counted(Arc<AtomicUsize>);

    impl<S: tracing::Subscriber> Layer<S> for Counted {
        fn on_event(&self, _event: &tracing::Event<'_>, _context: Context<'_, S>) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    // A stream logs one dropped message per LOG_WINDOW: a second drop inside
    // the window logs nothing, and the first at its end logs again. The drops
    // run on this thread under this test's own subscriber, the one test of
    // this binary that reaches the log site.
    #[test]
    fn a_stream_logs_one_dropped_message_per_log_window() {
        let logged = Arc::new(AtomicUsize::new(0));
        let subscriber = tracing_subscriber::registry().with(Counted(logged.clone()));
        let start = Instant::now();
        let mut drop_log = Throttle::new(LOG_WINDOW);
        let counts: Vec<usize> = tracing::subscriber::with_default(subscriber, || {
            [Duration::ZERO, LOG_WINDOW / 2, LOG_WINDOW]
                .into_iter()
                .map(|after| {
                    warn_dropped(&mut drop_log, start + after, "a dropped message");
                    logged.load(Ordering::SeqCst)
                })
                .collect()
        });
        assert_eq!(counts, [1, 1, 2]);
    }
}
