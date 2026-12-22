//! The node's clock: the wall clock, or the simulation clock the launcher binds the
//! node to, fed the ticks of its domain. Every time the node reads is this clock: the
//! steps of the control loop, the arrivals of drive_states and of each sensor's
//! readings, the waits of the placements by the robot's tree and of the admission, in
//! integer nanoseconds as navigation_core's checks compare times. Each setpoint the node
//! streams carries its step's time on this clock.

use control_core::node_clock::NodeClock;
use frame_tree::Stamp;

/// The reading expires when either its measurement or its arrival times out.
pub fn freshness_start_ns(arrived_ns: i64, measured: Stamp) -> i64 {
    let measured_ns = i64::try_from(measured.as_nanos()).unwrap_or(i64::MAX);
    arrived_ns.min(measured_ns)
}

/// `clock` now, in nanoseconds as the node compares times.
pub fn now_ns(clock: &NodeClock) -> i64 {
    i64::try_from(clock.now_ns()).unwrap_or(i64::MAX)
}

/// The control loop steps on the next deadline or a simulation reset.
pub async fn until_step(clock: &NodeClock, start_ns: u64, due_ns: u64) {
    let Some(mut ticks) = clock.ticks() else {
        return clock.until(due_ns).await;
    };
    if ticks
        .wait_for(|&now| now < start_ns || now >= due_ns)
        .await
        .is_err()
    {
        std::future::pending::<()>().await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_simulation_clock_reads_its_newest_tick() {
        let (clock, feed) = NodeClock::simulation();
        assert_eq!(now_ns(&clock), 0, "before its first tick");
        feed.tick(5_000);
        assert_eq!(now_ns(&clock), 5_000);
    }
}
