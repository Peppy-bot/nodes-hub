//! The node's clock: the wall clock, or the simulation clock the launcher binds the
//! node to, fed the ticks of its domain, which the limiter's steps and the wait of each
//! placement by the robot's tree read, in integer nanoseconds as control_core's limiter
//! compares times.

use std::time::SystemTime;

use frame_tree::Stamp;

/// The node's clock now, in nanoseconds, or `None` while it reads no time:
/// on a simulated domain before its first tick.
pub fn now_ns() -> Option<i64> {
    peppygen::clock::now_ns()
        .ok()
        .and_then(|now| i64::try_from(now).ok())
}

/// A wire time as nanoseconds on the node's clock, as its [`Stamp`] counts
/// them, or `None` for a time no stamp holds: one before the clock's origin.
pub fn ns_from_wire(time: SystemTime) -> Option<i64> {
    Stamp::from_time(time)
        .ok()
        .and_then(|stamp| i64::try_from(stamp.as_nanos()).ok())
}

#[cfg(test)]
mod tests {
    use super::*;

    use control_core::node_clock::wire_from_ns;

    #[test]
    fn a_wire_time_and_its_nanoseconds_round_trip() {
        let time_ns = 1_234_567_891_011;
        assert_eq!(ns_from_wire(wire_from_ns(time_ns)), Some(time_ns));
    }

    #[test]
    fn a_time_before_the_clock_origin_reads_none() {
        let before = SystemTime::UNIX_EPOCH - std::time::Duration::from_secs(1);
        assert_eq!(ns_from_wire(before), None);
    }
}
