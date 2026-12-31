mod actions;
pub mod config;
mod failure;
pub mod port;
pub mod services;
mod streams;

use crate::{motion::Motion, node::spawn_supervised};
use base_control_core::{
    config::BaseConfig,
    control::{self, Base},
};
use control_core::robot_tree::Placer;
use peppygen::{NodeRunner, Result, clock::PeppyClock};
use port::{Event, Publishers};
use std::sync::Arc;
use tokio::{sync::mpsc, task::JoinSet};

pub fn start(
    set: &mut JoinSet<Result<()>>,
    runner: Arc<NodeRunner>,
    clock: PeppyClock,
    config: Arc<BaseConfig>,
    placer: Arc<Placer>,
    publishers: Publishers,
    motion: Motion,
) -> mpsc::Sender<Event> {
    let token = runner.cancellation_token().clone();
    let (events_tx, events_rx) = mpsc::channel(1);
    let base = Base::new(
        config.clone(),
        motion.fleet.base.clone(),
        motion.base_slot.clone(),
        publishers,
    );

    {
        let guard = motion.clone();
        let mut ticks = clock.clone();
        let count = clock.clone();
        let period = std::time::Duration::from_nanos(config.step_ns.unsigned_abs());
        let mut steps = clock
            .steps(period)
            .expect("the limiter steps every 1 to 50 ms");
        let token = token.clone();
        spawn_supervised(set, async move {
            control::run(
                base,
                events_rx,
                async move || {
                    ticks.next_tick().await;
                },
                async move || {
                    steps.next_step().await;
                    guard.refresh_drive();
                },
                move || count.steps_back(),
                token.cancelled(),
            )
            .await;
        });
    }
    spawn_supervised(
        set,
        streams::run_wheel_listener(runner.clone(), clock, events_tx.clone()),
    );
    spawn_supervised(
        set,
        streams::run_setpoint_listener(
            runner.clone(),
            placer.clone(),
            motion.clone(),
            events_tx.clone(),
        ),
    );
    set.spawn(actions::run_drive_base(
        runner.clone(),
        config.clone(),
        placer.clone(),
        motion.clone(),
        events_tx.clone(),
    ));
    set.spawn(actions::run_move_base(
        runner.clone(),
        config.clone(),
        placer,
        motion,
        events_tx.clone(),
    ));
    events_tx
}
