//! Whether a follower is still delivering state the backbone can act on.
//!
//! A limb the backbone cannot currently see is a limb it must not command. Its
//! held setpoint keeps advancing on the operator's stream while the real arm
//! does whatever an uncommanded arm does (droops, gets power-cycled, gets moved
//! by hand), and the two diverge without bound. When the follower comes back it
//! is handed that setpoint, and a position-controlled arm steps to it in one
//! tick: the larger the divergence, the larger the torque.
//!
//! Two rules close that. A limb whose deliveries have stopped is frozen and its
//! wire goes silent, so the follower holds its own last setpoint (which is
//! about where it actually is) rather than tracking one the backbone can no
//! longer vouch for. And the first delivery after any gap is flagged for
//! re-anchoring, so the held setpoint is reset to the measured pose before the
//! limb moves again, leaving the ordinary per-joint velocity limit to walk it
//! back to the operator's command. A clock that goes back, as a simulator that
//! starts over moves its arms, is such a gap ([`Liveness::forget`]).

use std::time::{Duration, Instant};

use control_core::stream_window::StreamWindow;

/// The longest silence a follower may be allowed. Past this the watchdog no
/// longer bounds the divergence it exists to catch; the relays' motor_health
/// gate sits at the same 500 ms.
pub const MAX_STALE_TIMEOUT: Duration = Duration::from_millis(500);

/// A `follower_stale_timeout_s` the backbone cannot honor.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[error(
    "follower_stale_timeout_s is {got_s}: set it from {min_s} s, one period of \
     control_rate_hz {control_rate_hz}, to {max_s} s"
)]
pub struct StaleTimeoutOutOfRange {
    got_s: f64,
    min_s: f64,
    control_rate_hz: u32,
    max_s: f64,
}

/// The window within which a follower's newest delivery keeps its limb live:
/// `stale_timeout_s` seconds, from one `cycle_period`, the period of
/// `control_rate_hz`, to [`MAX_STALE_TIMEOUT`], both included. Deliveries are
/// observed once per control tick, so a window under one period can never be
/// met.
pub fn follower_window(
    stale_timeout_s: f64,
    control_rate_hz: u32,
    cycle_period: Duration,
) -> Result<StreamWindow<Duration>, StaleTimeoutOutOfRange> {
    let out_of_range = || StaleTimeoutOutOfRange {
        got_s: stale_timeout_s,
        min_s: cycle_period.as_secs_f64(),
        control_rate_hz,
        max_s: MAX_STALE_TIMEOUT.as_secs_f64(),
    };
    let timeout = Duration::try_from_secs_f64(stale_timeout_s).map_err(|_| out_of_range())?;
    if timeout < cycle_period || timeout > MAX_STALE_TIMEOUT {
        return Err(out_of_range());
    }
    Ok(StreamWindow::new(timeout))
}

/// What the backbone may do with a limb this tick.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Admission {
    /// Deliveries are current; command the limb normally.
    Live,
    /// First delivery after a gap. Re-anchor the held setpoint on the measured
    /// pose before commanding, or the limb steps by however far it drifted
    /// while the backbone could not see it.
    Reanchor,
    /// Nothing delivered within the limit. Freeze the limb and stay silent on
    /// its wire.
    Stale,
}

/// Per-limb delivery watchdog.
#[derive(Debug)]
pub struct Liveness {
    window: StreamWindow<Duration>,
    last_delivery: Option<Instant>,
    live: bool,
}

impl Liveness {
    /// Start live, judged against `window`: the caller seeds a limb from a
    /// measurement `received` before the loop runs, which is the anchor a
    /// `Reanchor` would establish.
    pub fn seeded(window: StreamWindow<Duration>, received: Instant) -> Self {
        Self {
            window,
            last_delivery: Some(received),
            live: true,
        }
    }

    /// Whether the limb delivered since the loop's start or the last
    /// [`Self::forget`].
    pub fn has_delivered(&self) -> bool {
        self.last_delivery.is_some()
    }

    /// Forget every delivery: the limb is stale until its next one, which
    /// re-anchors it.
    pub fn forget(&mut self) {
        self.last_delivery = None;
        self.live = false;
    }

    /// Judge the limb at `now`, given when the delivery that came since the
    /// last tick was received.
    pub fn admit(&mut self, delivered: Option<Instant>, now: Instant) -> Admission {
        self.last_delivery = delivered.or(self.last_delivery);
        match (self.window.streams(self.last_delivery, now), self.live) {
            (true, true) => Admission::Live,
            (true, false) => {
                self.live = true;
                Admission::Reanchor
            }
            (false, _) => {
                self.live = false;
                Admission::Stale
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The control rate of the tests, and its period.
    const RATE_HZ: u32 = 100;
    const PERIOD: Duration = Duration::from_millis(10);

    /// The launchers' stale timeout.
    const TIMEOUT: Duration = Duration::from_millis(100);

    fn window() -> StreamWindow<Duration> {
        follower_window(TIMEOUT.as_secs_f64(), RATE_HZ, PERIOD).expect("0.1 s is inside the bounds")
    }

    #[test]
    fn the_window_is_the_stale_timeout() {
        assert_eq!(window(), StreamWindow::new(TIMEOUT));
    }

    #[test]
    fn both_bounds_are_inclusive() {
        assert_eq!(
            follower_window(0.01, RATE_HZ, PERIOD),
            Ok(StreamWindow::new(PERIOD))
        );
        assert_eq!(
            follower_window(0.5, RATE_HZ, PERIOD),
            Ok(StreamWindow::new(MAX_STALE_TIMEOUT))
        );
    }

    #[test]
    fn timeouts_outside_the_bounds_are_refused_with_the_bounds_named() {
        for stale_timeout_s in [0.0099, 0.5001, 0.0, -0.1, f64::NAN, f64::INFINITY] {
            let refused =
                follower_window(stale_timeout_s, RATE_HZ, PERIOD).expect_err("must be refused");
            assert_eq!(refused.got_s.to_bits(), stale_timeout_s.to_bits());
            assert_eq!(refused.min_s, 0.01);
            assert_eq!(refused.control_rate_hz, RATE_HZ);
            assert_eq!(refused.max_s, 0.5);
        }
    }

    #[test]
    fn a_delivering_limb_stays_live() {
        let start = Instant::now();
        let mut l = Liveness::seeded(window(), start);
        for tick in 1..=100 {
            let now = start + PERIOD * tick;
            assert_eq!(l.admit(Some(now), now), Admission::Live);
        }
    }

    #[test]
    fn silence_past_the_timeout_goes_stale_and_the_first_delivery_back_re_anchors() {
        let start = Instant::now();
        let mut l = Liveness::seeded(window(), start);

        // Up to the timeout, silence is tolerated: jitter is not a fault.
        assert_eq!(l.admit(None, start + TIMEOUT), Admission::Live);
        // Past it, the limb is stale.
        assert_eq!(l.admit(None, start + TIMEOUT + PERIOD), Admission::Stale);
        assert_eq!(l.admit(None, start + PERIOD * 50), Admission::Stale);
        // The follower returns: exactly one Reanchor, then ordinary Live.
        let back = start + PERIOD * 51;
        assert_eq!(l.admit(Some(back), back), Admission::Reanchor);
        assert_eq!(l.admit(Some(back + PERIOD), back + PERIOD), Admission::Live);
    }

    #[test]
    fn a_forgotten_limb_is_stale_until_its_next_delivery_re_anchors_it() {
        let start = Instant::now();
        let mut l = Liveness::seeded(window(), start);
        l.forget();
        assert_eq!(l.admit(None, start), Admission::Stale);
        l.forget();
        assert_eq!(l.admit(Some(start), start), Admission::Reanchor);
    }

    #[test]
    fn a_one_tick_gap_never_re_anchors() {
        // Re-anchoring mid-motion would discard the governed setpoint and
        // restart from the measured pose, which under normal tracking lag is a
        // step backwards. Only a real gap may trigger it.
        let start = Instant::now();
        let mut l = Liveness::seeded(window(), start);
        assert_eq!(l.admit(None, start + PERIOD), Admission::Live);
        assert_eq!(
            l.admit(Some(start + PERIOD * 2), start + PERIOD * 2),
            Admission::Live
        );
    }

    #[test]
    fn repeated_gaps_each_re_anchor() {
        let start = Instant::now();
        let mut l = Liveness::seeded(window(), start);
        let mut now = start;
        for _ in 0..3 {
            now += TIMEOUT + PERIOD;
            assert_eq!(l.admit(None, now), Admission::Stale);
            now += PERIOD;
            assert_eq!(l.admit(Some(now), now), Admission::Reanchor);
        }
    }
}
