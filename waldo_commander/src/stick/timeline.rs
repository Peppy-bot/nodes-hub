//! The node's clock as the stick counts arrivals and steps on it.

/// Nanoseconds of the node's clock that never go back: a reading earlier
/// than the one before it counts as no time passing, so every age the
/// stick counts, of a target or of a base's drive_states, stays what it
/// was across a clock that steps back.
#[derive(Debug, Default)]
pub struct Timeline {
    last_reading_ns: Option<i64>,
    elapsed_ns: i64,
}

impl Timeline {
    /// The time on the timeline at the clock's reading `reading_ns`, or
    /// `None` while the clock has given no time, as a simulation clock
    /// before its first tick.
    pub fn at(&mut self, reading_ns: Option<i64>) -> Option<i64> {
        let Some(reading_ns) = reading_ns else {
            return self.last_reading_ns.map(|_| self.elapsed_ns);
        };
        if let Some(last_ns) = self.last_reading_ns {
            self.elapsed_ns += (reading_ns - last_ns).max(0);
        }
        self.last_reading_ns = Some(reading_ns);
        Some(self.elapsed_ns)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_timeline_follows_the_clock_forward_and_stands_still_when_it_goes_back() {
        let mut timeline = Timeline::default();
        assert_eq!(timeline.at(None), None, "no time before the clock's first");
        assert_eq!(timeline.at(Some(5_000)), Some(0));
        assert_eq!(timeline.at(Some(5_300)), Some(300));
        assert_eq!(
            timeline.at(Some(1_000)),
            Some(300),
            "a step back passes no time"
        );
        assert_eq!(timeline.at(Some(1_200)), Some(500));
        assert_eq!(
            timeline.at(None),
            Some(500),
            "a clock that gives no time stands still"
        );
    }
}
