//! The simulation holds a depth camera at its live rate while the navigator runs.
//! Simulation time can pause. The hold runs on elapsed wall time in Waldo.
use std::sync::Arc;
use std::time::{Duration, Instant};

use control_core::node_clock::NodeClock;
use control_core::sync::lock_ignoring_poison;
use peppygen::NodeRunner;
use peppygen::consumed_services::sensor_mounts::describe_sensors;
use peppygen::consumed_services::sensor_streams::{hold, release};
use tokio::time::sleep_until;

use crate::clock;
use crate::sensors::{SensorKind, Sensors};

const POLL: Duration = Duration::from_millis(300);
pub const WAITING: &str = "waiting for live simulation depth frames";

#[derive(Default)]
pub struct CameraHold {
    interval: Option<Interval>,
    waiting: Vec<bool>,
}

struct Interval {
    since: Instant,
    until: Instant,
    after_ns: i64,
}

impl CameraHold {
    fn renew(&mut self, sensors: &Sensors, now: Instant, deadline: Instant, stamp: i64) {
        if let Some(active) = &mut self.interval
            && now < active.until
            && stamp >= active.after_ns
        {
            active.until = deadline;
            return;
        }
        self.waiting = sensors
            .slots()
            .iter()
            .map(|s| matches!(s.kind, SensorKind::DepthCamera { .. }))
            .collect();
        self.interval = Some(Interval {
            since: now,
            until: deadline,
            after_ns: stamp,
        });
    }

    pub fn observed(&mut self, source: usize, stamp: i64) {
        if self
            .interval
            .as_ref()
            .is_some_and(|active| stamp > active.after_ns)
        {
            self.waiting[source] = false;
        }
    }

    fn ready(&self, since: Instant, now: Instant) -> bool {
        self.interval
            .as_ref()
            .is_some_and(|active| active.since <= since && now < active.until)
            && !self.waiting.contains(&true)
    }
}

impl Sensors {
    pub fn cameras_live_since(&self, since: Instant) -> bool {
        lock_ignoring_poison(&self.hold)
            .as_ref()
            .is_none_or(|h| h.ready(since, Instant::now()))
    }
}

pub fn start(
    runner: &Arc<NodeRunner>,
    sensors: &Arc<Sensors>,
    clock: &NodeClock,
) -> Option<impl Future<Output = ()> + Send + 'static + use<>> {
    hold::bound_producer(runner)?;
    let names: Vec<_> = sensors
        .slots()
        .iter()
        .filter(|s| matches!(s.kind, SensorKind::DepthCamera { .. }))
        .map(|s| s.name.clone())
        .collect();
    if names.is_empty() {
        return None;
    }
    *lock_ignoring_poison(&sensors.hold) = Some(CameraHold::default());
    let robot = runner
        .copy()
        .unwrap_or(&describe_sensors::bound_producer(runner).instance_id)
        .to_owned();
    let holder = runner.processor().bound_instance_id().to_owned();
    let request = release::Request::new(robot.clone(), holder.clone());
    let node = Arc::downgrade(runner);
    // Wait for the last hold poll to return or be dropped before releasing.
    let (stopped, exiting) = tokio::sync::oneshot::channel::<()>();
    runner.on_shutdown(async move {
        let _ = exiting.await;
        if let Some(node) = node.upgrade()
            && let Some(target) = release::bound_producer(&node)
            && let Err(e) = release::poll(&node, target, POLL, request).await
        {
            tracing::warn!("releasing the simulated cameras: {e}");
        }
    });
    let (runner, sensors, clock) = (runner.clone(), sensors.clone(), clock.clone());
    Some(async move {
        let _stopped = stopped;
        let target = hold::bound_producer(&runner).expect("sensor_streams is bound");
        while !runner.cancellation_token().is_cancelled() {
            let sent = Instant::now();
            let request = hold::Request::new(robot.clone(), holder.clone(), Some(names.clone()));
            let next = match hold::poll(&runner, target, POLL, request).await {
                Ok(answer)
                    if names.iter().all(|name| {
                        answer.data.sensors.iter().any(|row| {
                            row.name == *name
                                && row.robot == robot
                                && row.mode == "live"
                                && row.holders.contains(&holder)
                        })
                    }) && answer.data.hold_ms > 0 =>
                {
                    let duration = Duration::from_millis(u64::from(answer.data.hold_ms));
                    lock_ignoring_poison(&sensors.hold).as_mut().unwrap().renew(
                        &sensors,
                        Instant::now(),
                        sent + duration,
                        clock::now_ns(&clock),
                    );
                    sent + duration / 3
                }
                Ok(_) => {
                    *lock_ignoring_poison(&sensors.hold) = Some(CameraHold::default());
                    sent + POLL
                }
                Err(e) => {
                    tracing::warn!("holding simulated depth cameras: {e}");
                    Instant::now() + POLL
                }
            };
            tokio::select! {
                () = runner.cancellation_token().cancelled() => break,
                () = sleep_until(next.into()) => {}
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sensors::tests::{camera_slot, lidar_slot, sensors_of};
    #[test]
    fn the_first_hold_and_every_gap_each_need_a_new_frame_per_depth_camera() {
        let sensors = sensors_of(vec![
            camera_slot("front"),
            camera_slot("rear"),
            lidar_slot("roof"),
        ]);
        let t = Instant::now();
        let end = t + Duration::from_secs(1);
        let mut hold = CameraHold::default();
        assert!(!hold.ready(t, t));
        hold.renew(&sensors, t, end, 100);
        hold.observed(0, 101);
        hold.observed(1, 100);
        assert!(!hold.ready(t, t));
        hold.observed(1, 102);
        assert!(hold.ready(t, t));
        let later = end + Duration::from_secs(1);
        hold.renew(&sensors, t + Duration::from_millis(500), later, 200);
        assert!(hold.ready(t, end));
        assert!(!hold.ready(later, later));
        hold.renew(&sensors, later, later + Duration::from_secs(1), 400);
        hold.observed(0, 399);
        hold.observed(1, 401);
        assert!(!hold.ready(later, later));
        hold.observed(0, 401);
        assert!(hold.ready(later, later));
        assert!(
            !hold.ready(t, later),
            "a renewed hold cannot resume the earlier goal"
        );
        hold.renew(&sensors, later, later + Duration::from_secs(1), 1);
        assert!(!hold.ready(later, later));
        hold.observed(0, 2);
        hold.observed(1, 2);
        assert!(hold.ready(later, later));
    }
}
