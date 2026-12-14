//! The node's monotonic clock as the backbone's parts read it: the reading
//! behavior times itself on, the machine's monotonic clock under wall time
//! and the simulated time passed in a simulation.

use std::sync::Arc;
use std::time::Instant;

use peppygen::clock::PeppyClock;

/// A reader of the node's monotonic clock, which a part that reads the
/// time on its own keeps: a leader's stream as a command arrives, and a
/// planner once its plan is ready.
#[derive(Clone)]
pub struct Monotonic(Arc<dyn Fn() -> Instant + Send + Sync>);

impl Monotonic {
    /// The monotonic reading of the instance clock `clock`.
    pub fn of(clock: &PeppyClock) -> Self {
        let clock = clock.clone();
        Self(Arc::new(move || clock.monotonic()))
    }

    /// The machine's monotonic clock: the reading of a wall instance, for
    /// the unit tests that build a part with no node.
    #[cfg(test)]
    #[expect(
        clippy::disallowed_methods,
        reason = "the unit tests' stand-in for a wall instance's clock"
    )]
    pub fn wall() -> Self {
        Self(Arc::new(Instant::now))
    }

    /// The reading now.
    pub fn now(&self) -> Instant {
        (self.0)()
    }
}
