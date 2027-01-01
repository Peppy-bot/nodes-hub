use std::fmt::Display;
use std::ops::ControlFlow;
use std::sync::Arc;
use std::time::Instant;

use crate::motion::Motion;
use base_control_core::control::{BASE_NAME, WheelState};
use base_control_core::goal::Velocity;
use base_control_core::streams::setpoint_event;
use control_core::receiving::receive;
use control_core::robot_tree::Placer;
use control_core::throttle::{LOG_WINDOW, Throttle};
use peppygen::consumed_topics::base::joint_states;
use peppygen::consumed_topics::drive_link::drive_setpoints;
use peppygen::{NodeRunner, ProducerRef, Turn, write_access};
use tokio::sync::mpsc;
use tracing::{error, warn};

use super::port::{Event, Publishers, Writer};
use crate::clock;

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

pub async fn run_setpoint_listener(
    runner: Arc<NodeRunner>,
    placer: Arc<Placer>,
    motion: Motion,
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
            motion.refresh_drive();
            let event = match setpoint_event::<Publishers>(
                &placer,
                &motion.fleet.base,
                &motion.base_slot,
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

fn warn_dropped(drop_log: &mut Throttle, now: Instant, dropped: impl Display) {
    if drop_log.admit_at(now) {
        warn!("{dropped}");
    }
}
