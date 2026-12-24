//! The setpoints an arm was sent lately, by their send times: which of them
//! was in force when the arm measured itself. A follower holds each setpoint
//! until the next one comes, so the one in force is the last one sent by
//! then, never a point between two of them.

use std::collections::VecDeque;
use std::time::{Duration, SystemTime};

use srs_model::JointVec;

/// The longest time before the last setpoint that [`SentCommands::in_force_at`]
/// looks back, however old the measurement's stamp is: a follower whose clock
/// runs behind or whose stamps stand still gets the setpoint of this long ago.
const LOOK_BACK: Duration = Duration::from_millis(100);

/// The setpoints sent to one arm over the last [`LOOK_BACK`], each with its
/// send time on the clock its follower stamps measurements on, oldest first.
#[derive(Default)]
pub(super) struct SentCommands(VecDeque<(SystemTime, JointVec)>);

impl SentCommands {
    /// Record `setpoint`, sent at `at`. A send time before the last one is of
    /// a clock that went back, which forgets the setpoints of its old run.
    pub(super) fn record(&mut self, at: SystemTime, setpoint: JointVec) {
        if self.0.back().is_some_and(|(last, _)| at < *last) {
            self.forget();
        }
        self.0.push_back((at, setpoint));
        // The oldest one kept is the one in force `LOOK_BACK` ago.
        let sent_by_then = |(sent, _): &(SystemTime, JointVec)| *sent + LOOK_BACK <= at;
        while self.0.get(1).is_some_and(sent_by_then) {
            self.0.pop_front();
        }
    }

    /// Forget every setpoint: the command moved without being sent.
    pub(super) fn forget(&mut self) {
        self.0.clear();
    }

    /// The setpoint in force at `stamp`: the last one sent by then, or the
    /// one in force [`LOOK_BACK`] before the last one for an older stamp, or
    /// the first one recorded when none is that old. None with none recorded.
    pub(super) fn in_force_at(&self, stamp: SystemTime) -> Option<&JointVec> {
        let (last, _) = self.0.back()?;
        let sent_by_then = self
            .0
            .partition_point(|(sent, _)| *sent <= stamp || *sent + LOOK_BACK <= *last);
        self.0
            .get(sent_by_then.saturating_sub(1))
            .map(|(_, setpoint)| setpoint)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::measured_at;

    use srs_model::ARM_DOF;

    const PERIOD: Duration = Duration::from_millis(10);

    /// The setpoint sent on tick `k`.
    fn setpoint(k: u32) -> JointVec {
        [f64::from(k); ARM_DOF]
    }

    /// The setpoints of the ticks 0 to `last`, a [`PERIOD`] apart from
    /// [`measured_at`] on.
    fn sent_through(last: u32) -> SentCommands {
        let mut sent = SentCommands::default();
        for k in 0..=last {
            sent.record(measured_at() + PERIOD * k, setpoint(k));
        }
        sent
    }

    #[test]
    fn the_setpoint_in_force_is_the_last_one_sent_by_the_stamp() {
        let sent = sent_through(30);
        let ms = Duration::from_millis;
        for (stamp_ms, k) in [(300, 30), (299, 29), (290, 29), (255, 25), (200, 20)] {
            let in_force = sent.in_force_at(measured_at() + ms(stamp_ms));
            assert_eq!(in_force, Some(&setpoint(k)), "at {stamp_ms} ms");
        }
        let ahead = sent.in_force_at(measured_at() + ms(5_000));
        assert_eq!(ahead, Some(&setpoint(30)), "a stamp ahead of the last one");
    }

    #[test]
    fn a_stamp_past_the_look_back_gets_the_setpoint_of_the_look_back() {
        let sent = sent_through(30);
        for stamp in [
            measured_at() + PERIOD * 19,
            measured_at(),
            SystemTime::UNIX_EPOCH,
        ] {
            assert_eq!(sent.in_force_at(stamp), Some(&setpoint(20)), "{stamp:?}");
        }
        assert_eq!(sent.0.len(), 11, "no setpoint past the look-back is kept");
    }

    /// Setpoints of a loop that paused: the last one before the pause was in
    /// force until the next one was sent.
    #[test]
    fn a_setpoint_stays_in_force_until_the_next_one() {
        let mut sent = sent_through(3);
        let resumed = measured_at() + Duration::from_secs(2);
        sent.record(resumed, setpoint(4));
        assert_eq!(sent.in_force_at(resumed - PERIOD), Some(&setpoint(3)));
        assert_eq!(sent.in_force_at(measured_at()), Some(&setpoint(3)));
        assert_eq!(sent.in_force_at(resumed), Some(&setpoint(4)));
    }

    #[test]
    fn a_clock_that_goes_back_forgets_the_setpoints_of_its_old_run() {
        let mut sent = sent_through(30);
        let back = measured_at() + PERIOD * 5;
        sent.record(back, setpoint(99));
        for stamp in [measured_at(), back, measured_at() + PERIOD * 30] {
            assert_eq!(sent.in_force_at(stamp), Some(&setpoint(99)), "{stamp:?}");
        }
    }

    #[test]
    fn with_none_recorded_no_setpoint_is_in_force() {
        let mut sent = sent_through(3);
        sent.forget();
        assert_eq!(sent.in_force_at(measured_at()), None);
    }
}
