//! The panel's drive controls as the node leads the robot's base on drive_link: the page's
//! controls as the node last heard them, the base paired into the `base` slot with its newest
//! drive_states, the stream toward it, the count of changes of its pair, and what the panel
//! is told of them. control_core's `drive_controls` maps the controls to setpoints. Every
//! time is on the node's timeline (ns): an arrival counts when it arrives, never by a
//! message's timestamp.

use control_core::drive_controls::{
    BaseLine, BaseReport, Deflection, PageReport, Stream, VelocityRanges,
};
use control_core::twist::PlanarTwist;
use peppylib::messaging::PeerInfo;
use serde::{Serialize, Serializer};

/// How many times the pair of the base changed, counted from 0 before any pair.
pub type Change = u64;

/// What the page tells the drive controls.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PageEvent {
    /// The page's controls are deflected as `deflection`, acting on the node's count
    /// `change`.
    Controls {
        deflection: Deflection,
        change: Change,
    },
    /// Every control rests: a socket of the panel closed, or the panel sent a command the
    /// node could not read.
    Rest,
}

/// The base paired into the slot.
#[derive(Debug)]
struct Base {
    pair: PeerInfo,
    /// The newest drive_states read, as the drive controls keep it, with the base's mode
    /// in it.
    report: Option<(BaseReport, String)>,
    /// Why the newest drive_states was dropped, while no drive_states read since has
    /// replaced it.
    refusal: Option<String>,
}

#[derive(Debug, Default)]
pub struct Driver {
    /// The base paired into the slot, while one is.
    base: Option<Base>,
    stream: Stream<PeerInfo>,
    page: Option<PageReport>,
    change: Change,
}

/// What the panel is told of the drive controls.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct DriveStatus {
    /// How many times the pair of the base changed, from 0 before any pair: the panel sends
    /// back the count it acts on with its controls.
    pub change: Change,
    /// Whether the base drives sideways, its range along y not 0 to 0 in its newest
    /// drive_states read; absent until one is.
    pub sideways: Option<bool>,
    /// Whether the base follows the controls, or why not; absent while no base is paired.
    #[serde(serialize_with = "line_name")]
    pub line: Option<BaseLine>,
    /// The base's mode in its newest drive_states read, as drive_states names it; absent
    /// until one is read.
    pub mode: Option<String>,
    /// Why the base's newest drive_states was dropped, while the line is `unreadable`.
    pub why: Option<String>,
}

/// `line` by the name the panel reads it by.
fn line_name<S: Serializer>(line: &Option<BaseLine>, serializer: S) -> Result<S::Ok, S::Error> {
    line.map(BaseLine::as_str).serialize(serializer)
}

impl Driver {
    /// Follows the slot's pair, `paired`: a pair other than the one before, none included,
    /// counts one change and comes with no drive_states read.
    pub fn follow_pair(&mut self, paired: Option<PeerInfo>) {
        if self.base.as_ref().map(|base| &base.pair) == paired.as_ref() {
            return;
        }
        self.change += 1;
        self.base = paired.map(|pair| Base {
            pair,
            report: None,
            refusal: None,
        });
    }

    /// Reads the drive_states of `pair` that arrived at `now_ns`, saying `follow_state`, with
    /// the velocity ranges `ranges` and the base's `mode`: its ranges lay out and scale the
    /// controls from then on. One whose follow_state is none of drive_link's, or one of whose
    /// ranges is not finite or does not hold 0, is dropped, and the panel is told why. One of
    /// a pair other than the slot's is skipped: the next of the slot's pair counts.
    pub fn report(
        &mut self,
        pair: &PeerInfo,
        follow_state: &str,
        ranges: &VelocityRanges,
        mode: &str,
        now_ns: i64,
    ) -> Result<(), String> {
        let Some(base) = self.base.as_mut().filter(|base| base.pair == *pair) else {
            return Ok(());
        };
        match BaseReport::parse(follow_state, ranges, now_ns) {
            Ok(report) => {
                base.report = Some((report, mode.to_owned()));
                base.refusal = None;
                Ok(())
            }
            Err(why) => {
                let why = why.to_string();
                base.refusal = Some(why.clone());
                Err(format!("dropped a drive_states of the base: {why}"))
            }
        }
    }

    /// What the page said, arrived at `now_ns`, `None` while the node's clock has given no
    /// time. A report of the controls replaces the report before it, and one that arrives
    /// with no time to count from is dropped.
    pub fn page(&mut self, event: PageEvent, now_ns: Option<i64>) {
        match event {
            PageEvent::Controls { deflection, change } => {
                if let Some(arrived_ns) = now_ns {
                    self.page = Some(PageReport::new(deflection, change, arrived_ns));
                }
            }
            PageEvent::Rest => self.page = None,
        }
    }

    /// The controls at `now_ns`: as the newest report gives them while it acts on the node's
    /// count and arrived within 0.25 s, every one at rest otherwise.
    fn controls(&self, now_ns: i64) -> Deflection {
        self.page.map_or(Deflection::REST, |report| {
            report.controls_at(now_ns, self.change)
        })
    }

    /// One step of the stream at `now_ns`: each setpoint to send now. Each goes to the
    /// slot's pair, the one paired at the last [`Driver::follow_pair`].
    pub fn step(&mut self, now_ns: i64) -> Vec<PlanarTwist> {
        let controls = self.controls(now_ns);
        let paired = self.base.as_ref().map(|base| &base.pair);
        let wanted = self.base.as_ref().and_then(|base| {
            let (report, _) = base.report.as_ref()?;
            Some((base.pair.clone(), report.setpoint_at(now_ns, controls)?))
        });
        self.stream
            .step(now_ns, wanted, |pair| Some(pair) == paired)
            .into_iter()
            .map(|(_, setpoint)| setpoint)
            .collect()
    }

    /// What the panel is told at `now_ns`.
    pub fn status(&self, now_ns: i64) -> DriveStatus {
        let base = self.base.as_ref();
        let report = base.and_then(|base| base.report.as_ref());
        DriveStatus {
            change: self.change,
            sideways: report.map(|(report, _)| report.limits().has_sideways()),
            line: base.map(|base| {
                BaseLine::of(
                    base.report.as_ref().map(|(report, _)| report),
                    base.refusal.is_some(),
                    now_ns,
                )
            }),
            mode: report.map(|(_, mode)| mode.clone()),
            why: base.and_then(|base| base.refusal.clone()),
        }
    }
}

#[cfg(test)]
mod tests {
    use peppylib::messaging::ProducerRef;

    use super::*;

    const MS: i64 = 1_000_000;
    /// How often the drive task steps the driver: its clock poll.
    const POLL_MS: i64 = 10;
    /// How often the page reports a control out of rest.
    const REPORT_MS: i64 = 50;
    const ZERO: [f64; 3] = [0.0; 3];

    /// The pair of the base node `instance_id`.
    fn pair(instance_id: &str) -> PeerInfo {
        PeerInfo {
            producer: ProducerRef::new("cn-a", instance_id),
            peer_link_id: "leader_base".into(),
        }
    }

    /// The velocity ranges of a base along x, along y and of its turn.
    fn ranges(x: [f64; 2], y: [f64; 2], turn: [f64; 2]) -> VelocityRanges {
        VelocityRanges {
            min_velocity: [x[0], y[0]],
            max_velocity: [x[1], y[1]],
            min_rate: turn[0],
            max_rate: turn[1],
        }
    }

    /// A differential base: forward faster than back, no sideways, and a turn faster one way
    /// than the other.
    fn differential() -> VelocityRanges {
        ranges([-0.2, 0.5], [0.0, 0.0], [-0.8, 1.0])
    }

    /// The same base, driving sideways too.
    fn holonomic() -> VelocityRanges {
        ranges([-0.2, 0.5], [-0.3, 0.4], [-0.8, 1.0])
    }

    /// The driver as the drive task runs it: stepped at each poll, the page reporting its
    /// controls every [`REPORT_MS`] while one is out of rest and the page is open, with the
    /// count it acts on, and the base sending a drive_states at each poll that says
    /// `follow_state` and gives `ranges`.
    struct Rig {
        driver: Driver,
        now_ns: i64,
        controls: Deflection,
        page_open: bool,
        last_report_ns: Option<i64>,
        follow_state: &'static str,
        ranges: VelocityRanges,
        page_change: Change,
    }

    impl Rig {
        /// The base `alpha` paired, giving `ranges`, one drive_states, then the count the page
        /// takes.
        fn paired(ranges: VelocityRanges) -> Self {
            let mut rig = Self {
                driver: Driver::default(),
                now_ns: 0,
                controls: Deflection::REST,
                page_open: true,
                last_report_ns: None,
                follow_state: "following",
                ranges,
                page_change: 0,
            };
            rig.driver.follow_pair(Some(pair("alpha")));
            rig.report_base().unwrap();
            assert_eq!(rig.driver.step(0), []);
            rig.page_change = rig.status().change;
            rig
        }

        fn report_base(&mut self) -> Result<(), String> {
            self.driver.report(
                &pair("alpha"),
                self.follow_state,
                &self.ranges,
                "standing",
                self.now_ns,
            )
        }

        /// The page holds its controls at `x`, `y` and `turn`, and reports them at once.
        fn hold(&mut self, x: f64, y: f64, turn: f64) {
            self.controls = Deflection::parse(x, y, turn).unwrap();
            self.driver.page(
                PageEvent::Controls {
                    deflection: self.controls,
                    change: self.page_change,
                },
                Some(self.now_ns),
            );
            self.last_report_ns = Some(self.now_ns);
        }

        /// Runs the drive task for `ms`: each setpoint it sent, with when (ms).
        fn run(&mut self, ms: i64) -> Vec<(i64, [f64; 3])> {
            let until_ns = self.now_ns + ms * MS;
            let mut sent = Vec::new();
            while self.now_ns < until_ns {
                self.now_ns += POLL_MS * MS;
                let report_due = self
                    .last_report_ns
                    .is_some_and(|last_ns| self.now_ns - last_ns >= REPORT_MS * MS);
                if self.page_open && self.controls != Deflection::REST && report_due {
                    let (x, y, turn) = (self.controls.x(), self.controls.y(), self.controls.turn());
                    self.hold(x, y, turn);
                }
                self.report_base().unwrap();
                let at_ms = self.now_ns / MS;
                sent.extend(
                    self.driver
                        .step(self.now_ns)
                        .into_iter()
                        .map(|setpoint| (at_ms, setpoint.axes())),
                );
            }
            sent
        }

        fn status(&self) -> DriveStatus {
            self.driver.status(self.now_ns)
        }
    }

    fn axes(sent: &[(i64, [f64; 3])]) -> Vec<[f64; 3]> {
        sent.iter().map(|(_, axes)| *axes).collect()
    }

    fn times(sent: &[(i64, [f64; 3])]) -> Vec<i64> {
        sent.iter().map(|(at_ms, _)| *at_ms).collect()
    }

    /// Asserts that `sent` is the release burst: zeros 0.05 s apart for 0.25 s, 6 of them.
    fn assert_burst(sent: &[(i64, [f64; 3])]) {
        assert_eq!(axes(sent), vec![ZERO; 6], "{sent:?}");
        assert!(
            times(sent).windows(2).all(|pair| pair[1] - pair[0] == 50),
            "{sent:?}"
        );
    }

    #[test]
    fn a_held_control_streams_its_fraction_of_the_limit_at_20_hz() {
        let mut rig = Rig::paired(differential());
        assert_eq!(rig.run(500), [], "nothing while every control rests");
        rig.hold(0.5, 0.0, 0.0);
        let forward = rig.run(500);
        assert_eq!(axes(&forward), vec![[0.25, 0.0, 0.0]; 10]);
        assert_eq!(
            times(&forward),
            (0..10).map(|step| 510 + 50 * step).collect::<Vec<_>>()
        );
        // Back, by the limit backward; the turn, each way by its own.
        rig.hold(-0.5, 0.0, 0.5);
        assert_eq!(rig.run(100)[0].1, [-0.1, 0.0, 0.5]);
        rig.hold(0.0, 0.0, -1.0);
        assert_eq!(rig.run(100)[0].1, [0.0, 0.0, -0.8]);
    }

    #[test]
    fn the_newest_limits_lay_out_and_scale_the_controls() {
        let mut rig = Rig::paired(differential());
        assert_eq!(rig.status().sideways, Some(false));
        rig.hold(1.0, 1.0, 0.0);
        assert_eq!(rig.run(100)[0].1, [0.5, 0.0, 0.0], "no sideways");
        rig.ranges = holonomic();
        let sideways = rig.run(100);
        assert_eq!(rig.status().sideways, Some(true));
        assert!(sideways.iter().all(|(_, axes)| *axes == [0.5, 0.4, 0.0]));
        // Sideways alone on a base without commands nothing: the stream ends with the
        // burst.
        rig.ranges = differential();
        rig.hold(0.0, 1.0, 0.0);
        assert_burst(&rig.run(1_000));
    }

    #[test]
    fn a_release_streams_the_burst_then_nothing() {
        let mut rig = Rig::paired(differential());
        rig.hold(1.0, 0.0, 0.0);
        rig.run(300);
        rig.hold(0.0, 0.0, 0.0);
        let released = rig.run(1_000);
        assert_burst(&released);
        assert_eq!(released[0].0, 310, "the burst starts at the next poll");
        assert_eq!(rig.run(1_000), []);
    }

    #[test]
    fn a_page_silent_for_a_quarter_second_rests_the_controls() {
        let mut rig = Rig::paired(differential());
        rig.hold(1.0, 0.0, 0.0);
        rig.run(300);
        rig.page_open = false;
        let silent = rig.run(1_000);
        let (held, burst): (Vec<_>, Vec<_>) =
            silent.into_iter().partition(|(_, axes)| *axes != ZERO);
        assert_eq!(times(&held), [310, 360, 410, 460, 510]);
        assert_eq!(burst[0].0, 560);
        assert_burst(&burst);
    }

    #[test]
    fn a_rest_of_the_page_ends_the_stream_with_the_burst() {
        let mut rig = Rig::paired(differential());
        rig.hold(1.0, 0.0, 0.0);
        rig.run(300);
        rig.driver.page(PageEvent::Rest, Some(rig.now_ns));
        rig.page_open = false;
        assert_burst(&rig.run(1_000));
    }

    #[test]
    fn a_hold_ends_the_stream_with_the_burst_and_the_line_names_it() {
        let mut rig = Rig::paired(differential());
        rig.hold(1.0, 0.0, 0.0);
        rig.run(300);
        rig.follow_state = "robot_stop";
        assert_burst(&rig.run(1_000));
        assert_eq!(rig.status().line, Some(BaseLine::RobotStop));
        // The base follows again: the control still held drives it at once.
        rig.follow_state = "following";
        assert_eq!(rig.run(10), [(1_310, [0.5, 0.0, 0.0])]);
        assert_eq!(rig.status().line, Some(BaseLine::Following));
    }

    #[test]
    fn a_base_that_stops_reporting_is_released_and_its_line_says_so() {
        let mut rig = Rig::paired(differential());
        rig.hold(1.0, 0.0, 0.0);
        rig.run(100);
        // The base's last drive_states arrived at 100 ms: it follows until 600 ms, while
        // the page goes on reporting its control.
        let run_unreported = |rig: &mut Rig, ms: i64| {
            let until_ns = rig.now_ns + ms * MS;
            let mut sent = Vec::new();
            while rig.now_ns < until_ns {
                rig.now_ns += POLL_MS * MS;
                rig.hold(1.0, 0.0, 0.0);
                sent.extend(
                    rig.driver
                        .step(rig.now_ns)
                        .into_iter()
                        .map(|setpoint| setpoint.axes()),
                );
            }
            sent
        };
        let silent = run_unreported(&mut rig, 1_000);
        assert_eq!(silent.iter().filter(|axes| **axes != ZERO).count(), 10);
        assert_eq!(silent.iter().filter(|axes| **axes == ZERO).count(), 6);
        assert_eq!(rig.status().line, Some(BaseLine::NotReporting));
    }

    #[test]
    fn a_report_of_a_count_other_than_the_nodes_drives_nothing() {
        let mut rig = Rig::paired(differential());
        assert_eq!(rig.status().change, 1, "the pair joined");
        rig.page_change = 0;
        rig.hold(1.0, 0.0, 0.0);
        assert_eq!(rig.run(500), []);
        rig.page_change = 1;
        rig.hold(1.0, 0.0, 0.0);
        assert_eq!(rig.run(10), [(510, [0.5, 0.0, 0.0])]);
    }

    #[test]
    fn a_pair_that_leaves_ends_the_stream_and_counts_a_change() {
        let mut rig = Rig::paired(differential());
        rig.hold(1.0, 0.0, 0.0);
        rig.run(100);
        rig.driver.follow_pair(None);
        assert_eq!(rig.driver.step(rig.now_ns + POLL_MS * MS), []);
        let status = rig.status();
        assert_eq!(
            (status.change, status.line, status.sideways),
            (2, None, None)
        );
        // The same base pairs again: a new pair, whose controls the page acts on from the
        // next count alone.
        rig.driver.follow_pair(Some(pair("alpha")));
        rig.driver.follow_pair(Some(pair("alpha")));
        assert_eq!(rig.status().change, 3);
        assert_eq!(rig.status().line, Some(BaseLine::NotReporting));
    }

    #[test]
    fn an_unreadable_drive_states_is_dropped_and_the_panel_is_told_why() {
        let mut rig = Rig::paired(differential());
        rig.hold(1.0, 0.0, 0.0);
        rig.run(100);
        rig.ranges = ranges([0.1, 0.5], [0.0, 0.0], [-0.8, 1.0]);
        let dropped = rig.report_base().unwrap_err();
        assert!(
            dropped.starts_with("dropped a drive_states of the base: linear_limits along x"),
            "{dropped}"
        );
        let status = rig.status();
        assert_eq!(status.line, Some(BaseLine::Unreadable));
        assert!(
            status
                .why
                .unwrap()
                .starts_with("linear_limits along x runs from 0.1")
        );
        // A drive_states of another pair is skipped.
        assert_eq!(
            rig.driver
                .report(&pair("bravo"), "resting", &differential(), "standing", 0),
            Ok(())
        );
    }

    #[test]
    fn the_status_serializes_its_line_by_name() {
        let status = DriveStatus {
            change: 3,
            sideways: Some(false),
            line: Some(BaseLine::FollowerGoal),
            mode: Some("standing".into()),
            why: None,
        };
        assert_eq!(
            serde_json::to_value(&status).unwrap(),
            serde_json::json!({
                "change": 3,
                "sideways": false,
                "line": "follower_goal",
                "mode": "standing",
                "why": null,
            })
        );
        assert_eq!(
            serde_json::to_value(DriveStatus::default()).unwrap()["line"],
            serde_json::Value::Null
        );
    }
}
