//! The `action_time` a goal's result reports: the wall-clock duration of the
//! action, as limb_motion states it, counted from the start of the goal's
//! motion whatever clock that motion plays on.

use tokio::time::Instant;

/// When a goal's motion started on the machine's clock: its `action_time`
/// counts from here.
#[derive(Clone, Copy, Debug)]
pub struct WallStart(Instant);

impl WallStart {
    /// The reading of the machine's clock now.
    #[expect(
        clippy::disallowed_methods,
        reason = "action_time is the wall-clock duration of the action, as limb_motion states it"
    )]
    pub fn now() -> Self {
        Self(Instant::now())
    }

    /// The seconds since the start on the machine's clock: the goal's
    /// `action_time`.
    #[expect(
        clippy::disallowed_methods,
        reason = "action_time is the wall-clock duration of the action, as limb_motion states it"
    )]
    pub fn action_time(self) -> f64 {
        self.0.elapsed().as_secs_f64()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::time::Duration;

    #[tokio::test(start_paused = true)]
    async fn the_action_time_is_the_wall_time_since_the_start() {
        let started = WallStart::now();
        assert_eq!(started.action_time(), 0.0);
        tokio::time::advance(Duration::from_millis(1500)).await;
        assert_eq!(started.action_time(), 1.5);
    }
}
