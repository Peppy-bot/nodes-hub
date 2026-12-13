//! drive_link's follower as botshare_backbone runs it, for the trace tests of
//! the stick: the follow_state of each drive_states, when the follower
//! publishes one, and when each reaches the stick. Every time is on the
//! clock that the stick and the follower read in a simulation, in ns.

use control_core::drive_link::{FollowState, LEADER_STREAM};

/// The longest the follower goes without a drive_states while the wheels
/// report: base_state's 0.1 s (botshare_backbone's `REPORT_PERIOD_NS`).
pub const REPORT_PERIOD_NS: i64 = 100_000_000;
/// The longest a message takes to arrive in a trace: 0.5 s, past which a
/// leader counts the base as not reporting.
pub const MAX_DELIVERY_DELAY_NS: i64 = 500_000_000;

/// One drive_states as the follower publishes it: when, and its
/// follow_state as drive_link names it.
pub struct Published {
    pub published_ns: i64,
    pub follow_state: FollowState,
}

/// The follower of one pair. Events happen at the time of the last
/// [`FollowerModel::advance_to`], which gives the drive_states published
/// since the time before, each with the follow_state at its own time.
pub struct FollowerModel {
    report_period_ns: i64,
    now_ns: Option<i64>,
    last_setpoint_ns: Option<i64>,
    fleet_holds: bool,
    silent: bool,
    silence_lingers: bool,
    stop_ns: Option<i64>,
    goal_runs: bool,
    next_publish_ns: Option<i64>,
}

impl FollowerModel {
    /// The follower at its start: before its clock's first reading, the
    /// wheels silent (`Follower::default`), and once they report, a
    /// drive_states every `report_period_ns` (`Base::publish`).
    pub fn new(report_period_ns: i64) -> Self {
        assert!(
            0 < report_period_ns && report_period_ns <= REPORT_PERIOD_NS,
            "a report period of {report_period_ns} ns lies outside (0, {REPORT_PERIOD_NS}] ns: \
             base_state reports at least every 0.1 s"
        );
        Self {
            report_period_ns,
            now_ns: None,
            last_setpoint_ns: None,
            fleet_holds: false,
            silent: true,
            silence_lingers: false,
            stop_ns: None,
            goal_runs: false,
            next_publish_ns: None,
        }
    }

    /// The clock reads `now_ns`, its first reading at the first call: each
    /// drive_states published after the reading before and up to it.
    pub fn advance_to(&mut self, now_ns: i64) -> Vec<Published> {
        match self.now_ns {
            Some(last_ns) => assert!(
                now_ns >= last_ns,
                "the clock reads {now_ns} ns, before its last reading of {last_ns} ns: give the \
                 step back to clock_went_back"
            ),
            None if !self.silent => self.next_publish_ns = Some(now_ns + self.report_period_ns),
            None => {}
        }
        self.now_ns = Some(now_ns);
        let mut published = Vec::new();
        while let Some(at_ns) = self.next_publish_ns.filter(|&at_ns| at_ns <= now_ns) {
            let follow_state = self.state_at(at_ns);
            published.push(Published {
                published_ns: at_ns,
                follow_state,
            });
            self.next_publish_ns = Some(at_ns + self.report_period_ns);
        }
        published
    }

    /// The clock stepped back to `now_ns`: the newest setpoint and the robot
    /// stop take `now_ns` when they came after it
    /// (`Follower::clock_went_back`), the goal fails, and the wheels fall
    /// silent (`Base::start_timing_over`).
    pub fn clock_went_back(&mut self, now_ns: i64) {
        assert!(
            self.now_ns.is_some_and(|last_ns| now_ns < last_ns),
            "{now_ns} ns is no step back from {:?} ns",
            self.now_ns
        );
        self.now_ns = Some(now_ns);
        self.last_setpoint_ns = self.last_setpoint_ns.map(|last_ns| last_ns.min(now_ns));
        self.stop_ns = self.stop_ns.map(|stop_ns| stop_ns.min(now_ns));
        self.goal_runs = false;
        self.silence_starts();
    }

    /// A setpoint arrives now: whether the base follows it. One that arrives
    /// before the clock's first reading is dropped uncounted
    /// (`run_setpoint_listener`); one during a hold is dropped and counts
    /// (`Follower::setpoint`).
    pub fn setpoint(&mut self) -> bool {
        let Some(now_ns) = self.now_ns else {
            return false;
        };
        self.release(now_ns);
        self.last_setpoint_ns = Some(now_ns);
        self.state_at(now_ns) == FollowState::Following
    }

    /// The follower takes a robot stop now: whether it holds the base, which
    /// it does once the clock has a reading (`Base::stop`).
    pub fn stop(&mut self) -> bool {
        let Some(now_ns) = self.now_ns else {
            return false;
        };
        self.release(now_ns);
        self.stop_ns = Some(now_ns);
        true
    }

    /// The fleet hold starts now: the stack halts, or the follower's node
    /// loses its fleet listing (control_core's `HaltGate`).
    pub fn fleet_hold_starts(&mut self) {
        self.fleet_holds = true;
    }

    /// The fleet hold ends now, with no pause: the base follows the next
    /// setpoint that no other hold drops.
    pub fn fleet_hold_ends(&mut self) {
        self.fleet_holds = false;
    }

    /// The wheels fall silent now: the hold lingers when the leader streams
    /// (`Follower::silence_starts`), the goal fails (`Base::step`), and no
    /// drive_states goes out (`Base::publish_reports`).
    pub fn silence_starts(&mut self) {
        if self.silent {
            return;
        }
        if let Some(now_ns) = self.now_ns {
            self.release(now_ns);
            self.silence_lingers = self.streams_at(now_ns);
        }
        self.silent = true;
        self.goal_runs = false;
        self.next_publish_ns = None;
    }

    /// The wheels report again now (`Follower::silence_ends`); the first
    /// drive_states goes out one report period on.
    pub fn silence_ends(&mut self) {
        if !self.silent {
            return;
        }
        self.silent = false;
        let Some(now_ns) = self.now_ns else {
            return;
        };
        self.release(now_ns);
        self.next_publish_ns = Some(now_ns + self.report_period_ns);
    }

    /// A goal of the follower's node asks to start now: admitted while the
    /// wheels report, the leader does not stream and no goal runs
    /// (`BaseStatus::admit`).
    pub fn start_goal(&mut self) -> bool {
        let admitted = self
            .now_ns
            .is_some_and(|now_ns| !self.silent && !self.streams_at(now_ns) && !self.goal_runs);
        self.goal_runs |= admitted;
        admitted
    }

    /// The goal ends now.
    pub fn end_goal(&mut self) {
        self.goal_runs = false;
    }

    /// Whether the leader streams at `now_ns` (`Follower::streams_at`).
    fn streams_at(&self, now_ns: i64) -> bool {
        LEADER_STREAM.streams(self.last_setpoint_ns, now_ns)
    }

    /// Ends each hold whose pause has passed by `now_ns`
    /// (`Follower::release`).
    fn release(&mut self, now_ns: i64) {
        if let Some(stop_ns) = self.stop_ns {
            let quiet_from = self
                .last_setpoint_ns
                .map_or(stop_ns, |last_ns| last_ns.max(stop_ns));
            if !LEADER_STREAM.streams(Some(quiet_from), now_ns) {
                self.stop_ns = None;
            }
        }
        if self.silence_lingers && !self.silent && !self.streams_at(now_ns) {
            self.silence_lingers = false;
        }
    }

    /// drive_states' follow_state at `now_ns`: the first hold that holds
    /// (`Follower::state`).
    fn state_at(&mut self, now_ns: i64) -> FollowState {
        self.release(now_ns);
        if self.fleet_holds {
            return FollowState::FleetHold;
        }
        if self.silent || self.silence_lingers {
            return FollowState::BaseSilence;
        }
        if self.stop_ns.is_some() {
            return FollowState::RobotStop;
        }
        if self.goal_runs {
            return FollowState::FollowerGoal;
        }
        FollowState::Following
    }
}

/// How one stream's messages arrive: each after a delay of at most
/// [`MAX_DELIVERY_DELAY_NS`], never before one sent earlier. A message the
/// generator drops gets no arrival.
#[derive(Default)]
pub struct InOrderDelivery {
    last_arrival_ns: Option<i64>,
}

impl InOrderDelivery {
    /// When the message sent at `sent_ns` arrives, `delay_ns` on.
    pub fn arrival_ns(&mut self, sent_ns: i64, delay_ns: i64) -> i64 {
        assert!(
            (0..=MAX_DELIVERY_DELAY_NS).contains(&delay_ns),
            "a delay of {delay_ns} ns lies outside [0, {MAX_DELIVERY_DELAY_NS}] ns"
        );
        let arrival_ns = self.last_arrival_ns.map_or(sent_ns + delay_ns, |last_ns| {
            last_ns.max(sent_ns + delay_ns)
        });
        self.last_arrival_ns = Some(arrival_ns);
        arrival_ns
    }

    /// The clock stepped back: the messages in flight are dropped, and the
    /// order starts over.
    pub fn clock_went_back(&mut self) {
        self.last_arrival_ns = None;
    }
}
