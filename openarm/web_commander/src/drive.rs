//! The panel's drive controls as the node leads the robot's base on drive_link and steps
//! the lift that carries the arms on lift_motion: the page's controls as the node last
//! heard them, the base paired into the `base` slot with its newest drive_states, the
//! stream toward it, the count of changes of its pair, the lift with what its
//! describe_lift gives and its newest lift_states, the steps of the lift, and what the
//! panel is told of them. control_core's `drive_controls` maps the controls to setpoints
//! and to the lift's goals, the stick whose left and right turn the base and whose up and
//! down step the lift registering one axis at a time. Every time is on the node's
//! timeline (ns): an arrival counts when it arrives, never by a message's timestamp.

use control_core::drive_controls::{
    BaseLine, BaseReport, Deflection, DescriptionRead, LiftDeflection, LiftDescription, LiftLine,
    LiftOrder, LiftReport, LiftStep, LiftSteps, LiftView, OneAxisStick, PageReport,
    STICK_REST_BAND, StepEnd, Stream, VelocityRanges,
};
use control_core::twist::PlanarTwist;
use peppylib::messaging::PeerInfo;
use serde::{Serialize, Serializer};

use crate::drive_stream::CLOCK_POLL;

/// One step of the drive task's loop, which steps the driver (ns): its clock poll.
const LOOP_STEP_NS: i64 = CLOCK_POLL.as_nanos() as i64;

/// How many times the pair of the base changed, counted from 0 before any pair.
pub type Change = u64;

/// What the page tells the drive controls.
#[derive(Debug)]
pub enum PageEvent {
    /// The page's controls of the base are deflected as `deflection` and its control of
    /// the lift as `lift`, acting on the node's count `change`.
    Controls {
        deflection: Deflection,
        lift: LiftDeflection,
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

/// The lift the drive controls step: what its describe_lift gives, and its newest
/// lift_states.
#[derive(Debug)]
struct Lift {
    description: DescriptionRead,
    /// Whether a describe_lift is asked and not answered.
    asked: bool,
    report: Option<LiftReport>,
}

impl Lift {
    /// A lift whose describe_lift is not asked yet, and which has measured nothing.
    fn unread() -> Self {
        Self {
            description: DescriptionRead::Unread,
            asked: false,
            report: None,
        }
    }
}

#[derive(Debug, Default)]
pub struct Driver {
    /// The base paired into the slot, while one is.
    base: Option<Base>,
    stream: Stream<PeerInfo>,
    page: Option<PageReport>,
    change: Change,
    /// The stick whose left and right turn the base and whose up and down step the lift.
    stick: OneAxisStick,
    /// The lift the controls step; none where the node reaches no lift: a robot whose
    /// arms ride none, or whose lift_state or lift_motion slot is vacant.
    lift: Option<Lift>,
    steps: LiftSteps,
    /// The step of the lift the controls held at the last step.
    lift_held: Option<LiftStep>,
}

/// What a step of the driver gives the drive controls' task to send: each setpoint, each
/// to the slot's pair, and the order for the lift's node.
#[derive(Debug, PartialEq)]
pub struct Orders {
    pub setpoints: Vec<PlanarTwist>,
    pub lift: Option<LiftOrder>,
}

/// What the panel is told of the drive controls.
#[derive(Clone, Debug, PartialEq, Serialize)]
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
    /// How the steps of the lift go: the goal in flight, else the last step that stopped
    /// until the next press, else, while a step is held, why no goal goes; absent
    /// otherwise.
    #[serde(serialize_with = "lift_line_name")]
    pub lift_line: Option<LiftLine>,
    /// The target of the goal in flight (m), while the lift's line is `raising` or
    /// `lowering`; absent otherwise.
    pub lift_target: Option<f64>,
    /// Why, while the lift's line is `refused`, `failed`, `ended` or
    /// `description_unreadable`; absent otherwise.
    pub lift_why: Option<String>,
    /// How far a stick lies from its center while it rests, a fraction of its travel
    /// (control_core's `STICK_REST_BAND`): the page applies it before it reports.
    pub rest_band: f64,
}

impl Default for DriveStatus {
    /// What the panel is told before the drive controls tell it anything: no base
    /// paired, no line of the lift, and the rest band.
    fn default() -> Self {
        Self {
            change: 0,
            sideways: None,
            line: None,
            mode: None,
            why: None,
            lift_line: None,
            lift_target: None,
            lift_why: None,
            rest_band: STICK_REST_BAND,
        }
    }
}

/// `line` by the name the panel reads it by.
fn line_name<S: Serializer>(line: &Option<BaseLine>, serializer: S) -> Result<S::Ok, S::Error> {
    line.map(BaseLine::as_str).serialize(serializer)
}

/// `lift_line` by the name the panel reads it by.
fn lift_line_name<S: Serializer>(
    lift_line: &Option<LiftLine>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    lift_line
        .as_ref()
        .map(LiftLine::as_str)
        .serialize(serializer)
}

impl Driver {
    /// The drive controls of a robot whose lift they step: the lift carries the arms, and
    /// the node's lift_state and lift_motion slots are bound.
    pub fn stepping_a_lift() -> Self {
        Self {
            lift: Some(Lift::unread()),
            ..Self::default()
        }
    }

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
            PageEvent::Controls {
                deflection,
                lift,
                change,
            } => {
                if let Some(arrived_ns) = now_ns {
                    self.page =
                        Some(PageReport::new(deflection, change, arrived_ns).with_lift(lift));
                }
            }
            PageEvent::Rest => self.page = None,
        }
    }

    /// Reads a lift_states that arrived at `now_ns`, giving `joint_position`: the steps go
    /// from it while it is the newest, for 0.5 s. A position that is not finite is dropped,
    /// and the refusal says so.
    pub fn lift_states(&mut self, joint_position: f64, now_ns: i64) -> Result<(), String> {
        let report = LiftReport::parse(joint_position, now_ns)
            .map_err(|e| format!("dropped a lift_states of the lift: {e}"))?;
        if let Some(lift) = self.lift.as_mut() {
            lift.report = Some(report);
        }
        Ok(())
    }

    /// Whether the drive controls' task asks the lift's describe_lift now: unread and not
    /// asked, counted as asked from then on.
    pub fn description_to_ask(&mut self) -> bool {
        let Some(lift) = self.lift.as_mut() else {
            return false;
        };
        let ask = lift.description == DescriptionRead::Unread && !lift.asked;
        lift.asked |= ask;
        ask
    }

    /// The answer of the lift's describe_lift: what it gives, or why it cannot be read.
    pub fn description_read(&mut self, read: Result<LiftDescription, String>) {
        let Some(lift) = self.lift.as_mut() else {
            return;
        };
        lift.asked = false;
        lift.description = match read {
            Ok(description) => DescriptionRead::Read(description),
            Err(why) => DescriptionRead::Unreadable(why),
        };
    }

    /// The answer of the lift's node to the goal the task sent: accepted, or refused, why.
    /// The order for the lift's node, if any.
    pub fn lift_answered(&mut self, answer: Result<(), String>) -> Option<LiftOrder> {
        self.steps.answered(answer)
    }

    /// The goal that the lift's node accepted ended as `end`.
    pub fn lift_ended(&mut self, end: StepEnd) {
        self.steps.ended(end);
    }

    /// The controls at `now_ns`: as the newest report gives them while it acts on the node's
    /// count and arrived within 0.25 s, every one at rest otherwise. The controls of the
    /// base come first, the control of the lift second.
    fn controls(&self, now_ns: i64) -> (Deflection, LiftDeflection) {
        self.page
            .map_or((Deflection::REST, LiftDeflection::REST), |report| {
                (
                    report.controls_at(now_ns, self.change),
                    report.lift_at(now_ns, self.change),
                )
            })
    }

    /// One step at `now_ns`: the controls as the stick registers them, then each setpoint
    /// to send now, each to the slot's pair, the one paired at the last
    /// [`Driver::follow_pair`], and the order for the lift's node.
    pub fn step(&mut self, now_ns: i64) -> Orders {
        let (controls, lift) = self.controls(now_ns);
        let (controls, held) = self.stick.register(controls, lift);
        let paired = self.base.as_ref().map(|base| &base.pair);
        let wanted = self.base.as_ref().and_then(|base| {
            let (report, _) = base.report.as_ref()?;
            Some((base.pair.clone(), report.setpoint_at(now_ns, controls)?))
        });
        let setpoints = self
            .stream
            .step(now_ns, wanted, |pair| Some(pair) == paired)
            .into_iter()
            .map(|(_, setpoint)| setpoint)
            .collect();
        Orders {
            setpoints,
            lift: self.step_lift(held, now_ns),
        }
    }

    /// One step of the lift's steps while the controls hold `held`: a press asks again for
    /// a describe_lift that could not be read.
    fn step_lift(&mut self, held: Option<LiftStep>, now_ns: i64) -> Option<LiftOrder> {
        let pressed = held.is_some() && held != self.lift_held;
        self.lift_held = held;
        if pressed
            && let Some(lift) = self.lift.as_mut()
            && matches!(lift.description, DescriptionRead::Unreadable(_))
        {
            lift.description = DescriptionRead::Unread;
        }
        let view = self.lift_view(now_ns);
        self.steps.step(held, &view)
    }

    /// What the drive controls know at `now_ns` of the lift they step, with drive_link's
    /// window of their own stream to the base and one step of the drive task's loop.
    fn lift_view(&self, now_ns: i64) -> LiftView {
        self.lift.as_ref().map_or(LiftView::NoLift, |lift| {
            LiftView::of(
                &lift.description,
                lift.report.as_ref(),
                self.stream.window_ends_ns(LOOP_STEP_NS),
                now_ns,
            )
        })
    }

    /// What the panel is told at `now_ns`.
    pub fn status(&self, now_ns: i64) -> DriveStatus {
        let base = self.base.as_ref();
        let report = base.and_then(|base| base.report.as_ref());
        let lift_line = self.steps.line(&self.lift_view(now_ns));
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
            lift_target: lift_line.as_ref().and_then(LiftLine::target),
            lift_why: lift_line
                .as_ref()
                .and_then(LiftLine::why)
                .map(str::to_owned),
            lift_line,
            rest_band: STICK_REST_BAND,
        }
    }
}

#[cfg(test)]
mod tests {
    use control_core::drive_controls::{LiftLimits, StepGoal};
    use peppylib::messaging::ProducerRef;

    use super::*;

    const MS: i64 = 1_000_000;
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

    /// A lift of 0.375 m stroke at 0.0625 m/s, each a sum of powers of 2, so every target
    /// and time below is exact.
    fn lift_limits() -> LiftLimits {
        LiftLimits::parse(0.0, 0.375, 0.0625).unwrap()
    }

    /// The lift whose named states stand at its two limits and between them.
    fn by_named_states() -> LiftDescription {
        LiftDescription::parse(lift_limits(), vec![0.0, 0.1875, 0.375], 0.1875).unwrap()
    }

    /// The lift of no named state, stepped 0.125 m at a time.
    fn by_step_length() -> LiftDescription {
        LiftDescription::parse(lift_limits(), Vec::new(), 0.125).unwrap()
    }

    /// The goal of a step to `target` (m) that settles within `tolerance` (m) by `timeout`
    /// (s) after its planned end, the fastest the lift allows.
    fn goal_to(target: f64, tolerance: f64, timeout: f64) -> LiftOrder {
        LiftOrder::Send(StepGoal {
            joint_position: target,
            duration_s: 0.0,
            settle_tolerance_m: tolerance,
            settle_timeout_s: timeout,
        })
    }

    /// The goal of a step to a named state at `target`, which settles within control_core's
    /// 0.002 m of it in the time a step of 0.1875 m takes.
    fn to_named_state(target: f64) -> LiftOrder {
        goal_to(target, 0.002, 3.0)
    }

    /// The driver as the drive task runs it: stepped at each poll, the page reporting its
    /// controls every [`REPORT_MS`] while one is out of rest and the page is open, with the
    /// count it acts on, the base sending a drive_states at each poll that says
    /// `follow_state` and gives `ranges`, and the lift a lift_states at each poll while it
    /// stands somewhere.
    struct Rig {
        driver: Driver,
        now_ns: i64,
        controls: Deflection,
        /// The page's control of the lift.
        lift: LiftDeflection,
        page_open: bool,
        last_report_ns: Option<i64>,
        follow_state: &'static str,
        ranges: VelocityRanges,
        page_change: Change,
        /// Where the lift stands (m), none while it sends no lift_states.
        lift_at: Option<f64>,
        /// Each order for the lift's node since the last take.
        lift_orders: Vec<LiftOrder>,
    }

    impl Rig {
        /// The base `alpha` paired, giving `ranges`, one drive_states, then the count the page
        /// takes.
        fn paired(ranges: VelocityRanges) -> Self {
            Self::driving(Driver::default(), ranges)
        }

        /// A differential base paired as [`Rig::paired`] pairs it, and the lift of
        /// `description`, its describe_lift read, standing at `at` (m).
        fn lifted(description: LiftDescription, at: f64) -> Self {
            let mut rig = Self::driving(Driver::stepping_a_lift(), differential());
            assert!(rig.driver.description_to_ask());
            rig.driver.description_read(Ok(description));
            rig.lift_at = Some(at);
            rig
        }

        /// `driver` with the base `alpha` paired, giving `ranges`, one drive_states, then
        /// the count the page takes.
        fn driving(driver: Driver, ranges: VelocityRanges) -> Self {
            let mut rig = Self {
                driver,
                now_ns: 0,
                controls: Deflection::REST,
                lift: LiftDeflection::REST,
                page_open: true,
                last_report_ns: None,
                follow_state: "following",
                ranges,
                page_change: 0,
                lift_at: None,
                lift_orders: Vec::new(),
            };
            rig.driver.follow_pair(Some(pair("alpha")));
            rig.report_base().unwrap();
            assert_eq!(
                rig.driver.step(0),
                Orders {
                    setpoints: Vec::new(),
                    lift: None
                }
            );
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
                    lift: self.lift,
                    change: self.page_change,
                },
                Some(self.now_ns),
            );
            self.last_report_ns = Some(self.now_ns);
        }

        /// The page holds its control of the lift at `lift` and its turn at `turn`, and
        /// reports them at once.
        fn hold_lift(&mut self, turn: f64, lift: f64) {
            self.lift = LiftDeflection::parse(lift).unwrap();
            self.hold(0.0, 0.0, turn);
        }

        /// The page lets every control rest, and reports it at once.
        fn release(&mut self) {
            self.lift = LiftDeflection::REST;
            self.hold(0.0, 0.0, 0.0);
        }

        /// Runs the drive task for `ms`: each setpoint it sent, with when (ms).
        fn run(&mut self, ms: i64) -> Vec<(i64, [f64; 3])> {
            let until_ns = self.now_ns + ms * MS;
            let mut sent = Vec::new();
            while self.now_ns < until_ns {
                self.now_ns += LOOP_STEP_NS;
                let report_due = self
                    .last_report_ns
                    .is_some_and(|last_ns| self.now_ns - last_ns >= REPORT_MS * MS);
                let rests = self.controls == Deflection::REST && self.lift == LiftDeflection::REST;
                if self.page_open && !rests && report_due {
                    let (x, y, turn) = (self.controls.x(), self.controls.y(), self.controls.turn());
                    self.hold(x, y, turn);
                }
                self.report_base().unwrap();
                if let Some(at) = self.lift_at {
                    self.driver.lift_states(at, self.now_ns).unwrap();
                }
                let at_ms = self.now_ns / MS;
                let orders = self.driver.step(self.now_ns);
                self.lift_orders.extend(orders.lift);
                sent.extend(
                    orders
                        .setpoints
                        .into_iter()
                        .map(|setpoint| (at_ms, setpoint.axes())),
                );
            }
            sent
        }

        fn status(&self) -> DriveStatus {
            self.driver.status(self.now_ns)
        }

        /// The lift's line the panel is told, with its target and why.
        fn lift_line(&self) -> (Option<LiftLine>, Option<f64>, Option<String>) {
            let status = self.status();
            (status.lift_line, status.lift_target, status.lift_why)
        }

        /// The orders for the lift's node since the last take.
        fn take_lift_orders(&mut self) -> Vec<LiftOrder> {
            std::mem::take(&mut self.lift_orders)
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
                rig.now_ns += LOOP_STEP_NS;
                rig.hold(1.0, 0.0, 0.0);
                sent.extend(
                    rig.driver
                        .step(rig.now_ns)
                        .setpoints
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
        assert_eq!(rig.driver.step(rig.now_ns + LOOP_STEP_NS).setpoints, []);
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
    fn the_status_serializes_its_lines_by_name_and_carries_the_rest_band() {
        let why = "leader_streaming: a leader of drive_link drives the base";
        let status = DriveStatus {
            change: 3,
            sideways: Some(false),
            line: Some(BaseLine::FollowerGoal),
            mode: Some("standing".into()),
            why: None,
            lift_line: Some(LiftLine::Refused { why: why.into() }),
            lift_target: None,
            lift_why: Some(why.into()),
            rest_band: STICK_REST_BAND,
        };
        assert_eq!(
            serde_json::to_value(&status).unwrap(),
            serde_json::json!({
                "change": 3,
                "sideways": false,
                "line": "follower_goal",
                "mode": "standing",
                "why": null,
                "lift_line": "refused",
                "lift_target": null,
                "lift_why": why,
                "rest_band": 0.05,
            })
        );
        let before_any = serde_json::to_value(DriveStatus::default()).unwrap();
        assert_eq!(
            (&before_any["line"], &before_any["lift_line"]),
            (&serde_json::Value::Null, &serde_json::Value::Null)
        );
        assert_eq!(
            before_any["rest_band"], 0.05,
            "the band from the first message"
        );
        assert_eq!(Driver::default().status(0), DriveStatus::default());
    }

    // While a step is held, one goal at a time goes to the next named state, and the next
    // once it completes, from the new measured position, until the last.
    #[test]
    fn a_held_step_goes_one_goal_at_a_time_from_named_state_to_named_state_to_the_last() {
        let mut rig = Rig::lifted(by_named_states(), 0.0);
        rig.hold_lift(0.0, 1.0);
        rig.run(10);
        assert_eq!(rig.take_lift_orders(), [to_named_state(0.1875)]);
        assert_eq!(rig.driver.lift_answered(Ok(())), None);
        rig.run(200);
        assert_eq!(rig.take_lift_orders(), [], "one goal at a time while held");
        assert_eq!(
            rig.lift_line(),
            (
                Some(LiftLine::Raising { target: 0.1875 }),
                Some(0.1875),
                None
            )
        );
        rig.lift_at = Some(0.1875);
        rig.driver.lift_ended(StepEnd::Completed);
        rig.run(10);
        assert_eq!(rig.take_lift_orders(), [to_named_state(0.375)]);
        rig.driver.lift_answered(Ok(()));
        rig.lift_at = Some(0.375);
        rig.driver.lift_ended(StepEnd::Completed);
        rig.run(100);
        assert_eq!(
            rig.take_lift_orders(),
            [],
            "the highest named state is the last"
        );
        assert_eq!(rig.lift_line().0, Some(LiftLine::AtTop));
        rig.release();
        rig.run(10);
        rig.hold_lift(0.0, -1.0);
        rig.run(10);
        assert_eq!(rig.take_lift_orders(), [to_named_state(0.1875)]);
    }

    // On a lift of no named state, a step goes the step length on from the measured
    // position, within the limits, and settles within half its travel.
    #[test]
    fn on_a_lift_of_no_named_state_a_step_goes_a_step_length_on_within_the_limits() {
        let mut rig = Rig::lifted(by_step_length(), 0.3125);
        rig.hold_lift(0.0, -1.0);
        rig.run(10);
        assert_eq!(rig.take_lift_orders(), [goal_to(0.1875, 0.0625, 2.0)]);
        rig.driver.lift_answered(Ok(()));
        rig.driver.lift_ended(StepEnd::Completed);
        rig.release();
        rig.run(10);
        rig.hold_lift(0.0, 1.0);
        rig.run(10);
        assert_eq!(
            rig.take_lift_orders(),
            [goal_to(0.375, 0.03125, 1.0)],
            "half a step to the top: within half its travel, in its time"
        );
    }

    #[test]
    fn releasing_the_lift_control_cancels_the_running_goal() {
        let mut rig = Rig::lifted(by_step_length(), 0.125);
        rig.hold_lift(0.0, 1.0);
        rig.run(10);
        assert_eq!(rig.take_lift_orders(), [goal_to(0.25, 0.0625, 2.0)]);
        rig.driver.lift_answered(Ok(()));
        rig.run(100);
        rig.release();
        rig.run(10);
        assert_eq!(rig.take_lift_orders(), [LiftOrder::Cancel]);
        assert_eq!(rig.lift_line().0, Some(LiftLine::Stopping));
        rig.driver.lift_ended(StepEnd::Cancelled {
            reason: "cancelled by its caller".into(),
        });
        assert_eq!(
            rig.lift_line(),
            (None, None, None),
            "its own cancel says nothing"
        );
        // A page that goes silent, and one whose socket closes, release the step the
        // same way.
        let silences: [fn(&mut Rig); 2] = [
            |rig| rig.page_open = false,
            |rig| rig.driver.page(PageEvent::Rest, Some(rig.now_ns)),
        ];
        for silence in silences {
            rig.page_open = true;
            rig.hold_lift(0.0, 1.0);
            rig.run(10);
            assert_eq!(rig.take_lift_orders(), [goal_to(0.25, 0.0625, 2.0)]);
            rig.driver.lift_answered(Ok(()));
            silence(&mut rig);
            rig.page_open = false;
            rig.run(300);
            assert_eq!(rig.take_lift_orders(), [LiftOrder::Cancel]);
            rig.driver.lift_ended(StepEnd::Cancelled {
                reason: "cancelled by its caller".into(),
            });
        }
    }

    // A refusal for another leader's stream or for the base moving stops the held step.
    #[test]
    fn a_refused_step_is_told_to_the_panel_and_sends_nothing_until_released() {
        for why in [
            "leader_streaming: another leader of drive_link drives the base",
            "precondition_failed: the base moves",
        ] {
            let mut rig = Rig::lifted(by_named_states(), 0.375);
            rig.hold_lift(0.0, -1.0);
            rig.run(10);
            assert_eq!(rig.take_lift_orders(), [to_named_state(0.1875)]);
            assert_eq!(rig.driver.lift_answered(Err(why.into())), None);
            rig.run(200);
            assert_eq!(rig.take_lift_orders(), [], "{why}");
            let (line, target, told_why) = rig.lift_line();
            assert_eq!(line.as_ref().map(LiftLine::as_str), Some("refused"));
            assert_eq!((target, told_why.as_deref()), (None, Some(why)));
            rig.release();
            rig.run(10);
            assert_eq!(
                rig.lift_line().2.as_deref(),
                Some(why),
                "until the next press"
            );
            rig.hold_lift(0.0, -1.0);
            rig.run(10);
            assert_eq!(
                rig.take_lift_orders(),
                [to_named_state(0.1875)],
                "again at a press"
            );
        }
    }

    // A step pressed during the release burst after the controls drove the base waits
    // through drive_link's window after the burst's last zero, through which the base
    // refuses a move_lift, and one poll more, and its goal goes at the poll after, the step
    // still held.
    #[test]
    fn a_step_pressed_after_a_drive_waits_out_drive_links_window_then_goes_while_held() {
        let mut rig = Rig::lifted(by_step_length(), 0.125);
        rig.hold(1.0, 0.0, 0.0);
        rig.run(300);
        rig.release();
        let mut burst = rig.run(100);
        rig.hold_lift(0.0, 1.0);
        burst.extend(rig.run(670));
        assert_burst(&burst);
        assert_eq!(times(&burst).last(), Some(&560));
        assert_eq!(
            rig.take_lift_orders(),
            [],
            "through 0.5 s and one poll after the last zero"
        );
        assert_eq!(rig.lift_line(), (Some(LiftLine::Waiting), None, None));
        rig.run(10);
        assert_eq!(rig.take_lift_orders(), [goal_to(0.25, 0.0625, 2.0)]);
    }

    // A step held while the controls drive the base, pressed in the poll the drive starts,
    // waits while they drive and through drive_link's window and one poll after the drive's
    // release burst, then goes while still held.
    #[test]
    fn a_step_held_while_the_controls_drive_waits_until_the_drive_has_passed_its_window() {
        let mut rig = Rig::lifted(by_step_length(), 0.125);
        rig.lift = LiftDeflection::parse(1.0).unwrap();
        rig.hold(1.0, 0.0, 0.0);
        let driven = rig.run(1_000);
        assert_eq!(axes(&driven), vec![[0.5, 0.0, 0.0]; 20]);
        assert_eq!(rig.take_lift_orders(), []);
        assert_eq!(rig.lift_line().0, Some(LiftLine::Waiting));
        rig.hold_lift(0.0, 1.0);
        let burst = rig.run(770);
        assert_burst(&burst);
        assert_eq!(times(&burst).last(), Some(&1_260));
        assert_eq!(rig.take_lift_orders(), []);
        rig.run(10);
        assert_eq!(rig.take_lift_orders(), [goal_to(0.25, 0.0625, 2.0)]);
    }

    // A step released while it waits sends nothing, then or once the window passes.
    #[test]
    fn a_step_released_while_it_waits_sends_nothing() {
        let mut rig = Rig::lifted(by_step_length(), 0.125);
        rig.hold(1.0, 0.0, 0.0);
        rig.run(300);
        rig.hold_lift(0.0, 1.0);
        rig.run(100);
        assert_eq!(rig.lift_line().0, Some(LiftLine::Waiting));
        rig.release();
        rig.run(1_000);
        assert_eq!(rig.take_lift_orders(), []);
        assert_eq!(rig.lift_line(), (None, None, None));
    }

    #[test]
    fn the_turn_and_the_lift_take_the_stick_one_at_a_time() {
        let mut rig = Rig::lifted(by_step_length(), 0.125);
        rig.hold_lift(0.5, 0.0);
        assert_eq!(rig.run(50)[0].1, [0.0, 0.0, 0.5]);
        rig.hold_lift(0.5, 0.5);
        let turned = rig.run(100);
        assert!(
            turned.iter().all(|(_, axes)| *axes == [0.0, 0.0, 0.5]),
            "{turned:?}"
        );
        assert_eq!(
            rig.take_lift_orders(),
            [],
            "the lift rests while the turn holds it"
        );
        rig.release();
        assert_burst(&rig.run(1_000));
        rig.hold_lift(0.0, 0.5);
        rig.run(10);
        assert_eq!(rig.take_lift_orders(), [goal_to(0.25, 0.0625, 2.0)]);
        rig.hold_lift(0.5, 0.5);
        assert_eq!(rig.run(100), [], "the turn rests while the lift holds it");
    }

    // A step held on a robot whose lift the node reaches not sends nothing and says so; a
    // describe_lift that fails is asked again at the next press, and a step held until it
    // is read goes then.
    #[test]
    fn a_held_step_says_why_no_goal_goes_until_the_lift_is_read() {
        let mut rig = Rig::paired(differential());
        rig.hold_lift(0.0, 1.0);
        rig.run(10);
        assert_eq!(rig.take_lift_orders(), []);
        assert_eq!(rig.lift_line().0, Some(LiftLine::NoLift));
        assert!(!rig.driver.description_to_ask(), "no lift to ask");

        let mut rig = Rig::driving(Driver::stepping_a_lift(), differential());
        rig.lift_at = Some(0.125);
        assert!(rig.driver.description_to_ask());
        assert!(!rig.driver.description_to_ask(), "asked once");
        rig.hold_lift(0.0, 1.0);
        rig.run(10);
        assert_eq!(rig.lift_line().0, Some(LiftLine::ReadingDescription));
        rig.driver.description_read(Err("no answer".into()));
        rig.run(10);
        assert_eq!(rig.lift_line().2.as_deref(), Some("no answer"));
        assert!(!rig.driver.description_to_ask(), "not until the next press");
        rig.release();
        rig.run(10);
        rig.hold_lift(0.0, 1.0);
        rig.run(10);
        assert_eq!(rig.lift_line().0, Some(LiftLine::ReadingDescription));
        assert!(rig.driver.description_to_ask(), "a press asks again");
        rig.driver.description_read(Ok(by_step_length()));
        rig.run(10);
        assert_eq!(rig.take_lift_orders(), [goal_to(0.25, 0.0625, 2.0)]);
        assert_eq!(
            rig.driver.lift_states(f64::NAN, rig.now_ns),
            Err(
                "dropped a lift_states of the lift: a lift_states gives a joint_position of NaN: \
                 a finite position (m)"
                    .into()
            )
        );
    }
}
