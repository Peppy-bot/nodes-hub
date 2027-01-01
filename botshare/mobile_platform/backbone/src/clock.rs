//! The node's clock: the wall clock, or the simulation clock the launcher binds the
//! node to, fed the ticks of its domain, which the limiter's steps and the wait of each
//! placement by the robot's tree read, in integer nanoseconds as control_core's limiter
//! compares times.

/// The node's clock now, in nanoseconds, or `None` while it reads no time:
/// on a simulated domain before its first tick.
pub fn now_ns() -> Option<i64> {
    peppygen::clock::now_ns()
        .ok()
        .and_then(|now| i64::try_from(now).ok())
}
