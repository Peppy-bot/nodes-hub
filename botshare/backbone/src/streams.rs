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

use control_core::drive_link;
use control_core::geometry::{Stamped, Twist};
use control_core::move_slot::MoveSlot;
use control_core::receiving::receive;
use control_core::robot_tree::Placer;
use control_core::throttle::{LOG_WINDOW, Throttle};
use control_core::twist::PlanarTwist;
use peppygen::consumed_topics::base::joint_states;
use peppygen::consumed_topics::drive_link::drive_setpoints;
use peppygen::{NodeRunner, ProducerRef, Turn, write_access};
use tokio::sync::mpsc;
use tracing::{error, warn};

use crate::clock;
use crate::control::{BASE_NAME, Event, WheelState};
use crate::goal::velocity_off_the_floor;
use crate::status::BaseStatus;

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
            let finite = message.positions.iter().all(|angle| angle.is_finite());
            let Some(timestamp_ns) = clock::ns_from_wire(message.timestamp).filter(|_| finite)
            else {
                warn_dropped(
                    &mut drop_log,
                    Instant::now(),
                    "wheel joint_states: dropping a measurement that is not finite",
                );
                return ControlFlow::Continue(());
            };
            let steps_back = clock.steps_back();
            let received_ns = clock::now_ns();
            if clock.steps_back() != steps_back {
                return ControlFlow::Continue(());
            }
            let state = WheelState {
                positions: message.positions,
                timestamp_ns,
                received_ns,
                steps_back,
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
            let event = match setpoint_event(&placer, &status, &slot, turn, message).await {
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

/// What the control loop gets for `message`, a setpoint that arrived in `turn`
/// now: `None` while the clock reads no time or on another motion epoch than
/// the base's, and the reason to drop it when it gives no velocity.
pub async fn setpoint_event(
    placer: &Placer,
    status: &BaseStatus,
    slot: &MoveSlot,
    turn: Turn,
    message: drive_setpoints::Message,
) -> Result<Option<Event>, String> {
    let Some(received_ns) = clock::now_ns() else {
        return Ok(None);
    };
    let Some(permit) = status.setpoint_permit(slot, message.motion_epoch) else {
        return Ok(None);
    };
    let (velocity, stamp_ns) = placed_setpoint(placer, message, received_ns).await?;
    Ok(Some(Event::Setpoint {
        velocity,
        stamp_ns,
        received_ns,
        permit,
        turn,
    }))
}

/// Log `dropped`, why a stream dropped a message at `now`, at most once per
/// [`LOG_WINDOW`] of the stream's `drop_log`.
fn warn_dropped(drop_log: &mut Throttle, now: Instant, dropped: impl Display) {
    if drop_log.admit_at(now) {
        warn!("{dropped}");
    }
}

/// A zero brings the base to rest even when its writer has lost feedback.
fn command_stamp(
    message: &drive_setpoints::Message,
    received_ns: i64,
) -> Result<i64, &'static str> {
    if message.linear_velocity == [0.0; 3] && message.angular_velocity == [0.0; 3] {
        return Ok(received_ns);
    }
    let stamp_ns = message
        .timestamp
        .and_then(clock::ns_from_wire)
        .ok_or("send a timestamp on the base's clock with a nonzero velocity")?;
    if stamp_ns > received_ns || !drive_link::LEADER_STREAM.streams(Some(stamp_ns), received_ns) {
        return Err("send a timestamp from the last 0.5 s on the base's clock");
    }
    Ok(stamp_ns)
}

/// The velocity in the robot frame and the start of the limiter's timeout.
async fn placed_setpoint(
    placer: &Placer,
    message: drive_setpoints::Message,
    received_ns: i64,
) -> Result<(PlanarTwist, i64), String> {
    let stamp_ns = command_stamp(&message, received_ns)?;
    let stamped = Twist::parse(message.linear_velocity, message.angular_velocity)
        .and_then(|twist| {
            Stamped::parse(
                placer.frame_of(message.frame.as_deref()),
                message.timestamp,
                twist,
            )
        })
        .map_err(|e| e.to_string())?;
    let placed = placer
        .place_velocity(&stamped)
        .await
        .map_err(|e| format!("the robot's tree cannot place it: {e}"))?;
    let velocity = placed
        .planar()
        .map_err(|refusal| velocity_off_the_floor(&refusal))?;
    Ok((velocity, stamp_ns))
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use tracing_subscriber::Layer;
    use tracing_subscriber::layer::{Context, SubscriberExt};

    #[test]
    fn motion_needs_a_current_stamp_and_zero_can_always_stop_it() {
        use control_core::node_clock::wire_from_ns;
        let now = 2 * drive_link::WINDOW_NS;
        let oldest = now - drive_link::WINDOW_NS;
        let mut message = drive_setpoints::Message {
            frame: None,
            timestamp: None,
            linear_velocity: [0.0; 3],
            angular_velocity: [0.0; 3],
            motion_epoch: 1,
        };
        for stamp in [None, Some(oldest - 1), Some(now + 1)] {
            message.timestamp = stamp.map(wire_from_ns);
            assert_eq!(command_stamp(&message, now), Ok(now));
            message.angular_velocity[2] = 0.5;
            assert!(command_stamp(&message, now).is_err());
            message.angular_velocity[2] = 0.0;
            message.linear_velocity[0] = -0.2;
            assert!(command_stamp(&message, now).is_err());
            message.linear_velocity[0] = 0.0;
        }
        message.linear_velocity[0] = 0.2;
        for stamp in [oldest, now] {
            message.timestamp = Some(wire_from_ns(stamp));
            assert_eq!(command_stamp(&message, now), Ok(stamp));
        }
    }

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
