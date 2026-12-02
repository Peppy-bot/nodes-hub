//! The run of the lift's goals, which arm_control_core's coordination loop
//! drives once a tick ([`LiftControl`]): the pre-move check, the plan and its
//! chase, the ends of a goal and the command after each, lift_motion's.
//!
//! A goal the loop takes is judged first: the loop checks the move over the
//! span that holds the lift's measured position, its command and the target
//! against the robot's body ([`check_span`]), and the plan starts on the
//! runtime clock once the check passes. The plan runs from the command sent
//! last to the target in T = max(duration, |target - command| / max_velocity),
//! sampled at the runtime clock's time each tick ([`Plan::sample`]), and the
//! command chases the sample from the command sent last by at most
//! max_velocity times the loop's period, so time a late tick leaves behind is
//! made up on the next ticks wherever the plan runs below max_velocity.
//!
//! Each tick of a goal, the first end that holds ends it ([`ending`]): a
//! cancel or robot_stop's stop; the lift's or the base's silence, or a clock
//! gone back; the base's motion; a failed check; a settle at or after the
//! planned end; the settle timeout. A goal that ends once the lift moved and
//! while the lift reports, but by completing, holds: its command chases the
//! position measured at the end, each step a hold step, and the goal replies
//! once the command stands there or the guard holds the chase short. Every
//! other end replies on its tick. Each end frees the goal's claims before its
//! reply is built.

use std::time::{Duration, Instant};

use arm_control_core::failure::{Failure, FailureKind, PathFailure};
use arm_control_core::lift::{
    LiftCheck, LiftCommand, LiftContext, LiftControl, LiftGoal, LiftSent, LiftStep, LiftTick,
};
use arm_control_core::planner::GoalEnd;
use base_control_core::status::BaseStatus;
use control_core::chase::rate_limited;

/// The refusal of a goal whose lift falls silent.
const LIFT_SILENT: &str = "the lift's position sensing fell silent: retry once lift_states reports";
/// The refusal of a goal whose base falls silent.
const BASE_SILENT: &str = "the base's motion sensing fell silent: retry once base_states reports";
/// The refusal of a goal whose runtime clock went back.
const CLOCK_BACK: &str = "the clock went back: retry once it runs on";
/// The refusal of a goal whose base moves.
const BASE_MOVES: &str = "the base moved, and the lift moves only while the base rests: retry once base_states \
     reports it standing";

/// The base's state as a goal of the lift reads it: whether its motion
/// sensing reports and whether the newest base_states reported it standing,
/// as base_control_core's [`BaseStatus`] gives them.
pub trait BaseReading: Send + Sync + 'static {
    fn reports(&self) -> bool;
    fn at_rest(&self) -> bool;
}

impl BaseReading for BaseStatus {
    fn reports(&self) -> bool {
        BaseStatus::reports(self)
    }

    fn at_rest(&self) -> bool {
        BaseStatus::at_rest(self)
    }
}

/// How a goal of the lift ends.
#[derive(Clone, Debug, PartialEq)]
enum End {
    Completed,
    Cancelled(String),
    Failed(PathFailure),
}

/// What a tick tells of a running goal, in lift_motion's order of its ends.
#[derive(Clone, Default)]
struct Conditions {
    /// The reason of the caller's cancel, or of robot_stop's stop.
    cancel: Option<String>,
    lift_silent: bool,
    base_silent: bool,
    clock_back: bool,
    base_moves: bool,
    /// The failure of the pre-move check.
    check_failed: Option<PathFailure>,
    /// At or after the planned end, the measurement within the settle
    /// tolerance of the target.
    settled: bool,
    /// Past the planned end and the settle timeout: how far (m) the lift
    /// stands from its target.
    timed_out: Option<f64>,
}

/// The end of a goal on a tick of `conditions`, the first that holds in
/// lift_motion's order, or none.
fn ending(conditions: Conditions) -> Option<End> {
    let unavailable =
        |why: &str| End::Failed(Failure::new(FailureKind::ResourceUnavailable, why).into());
    if let Some(reason) = conditions.cancel {
        return Some(End::Cancelled(reason));
    }
    if conditions.lift_silent {
        return Some(unavailable(LIFT_SILENT));
    }
    if conditions.base_silent {
        return Some(unavailable(BASE_SILENT));
    }
    if conditions.clock_back {
        return Some(unavailable(CLOCK_BACK));
    }
    if conditions.base_moves {
        return Some(End::Failed(
            Failure::new(FailureKind::AttemptFailed, BASE_MOVES).into(),
        ));
    }
    if let Some(failure) = conditions.check_failed {
        return Some(End::Failed(failure));
    }
    if conditions.settled {
        return Some(End::Completed);
    }
    conditions.timed_out.map(|off_by| {
        End::Failed(
            Failure::new(
                FailureKind::Timeout,
                format!("the lift stands {off_by} m from its target past its settle timeout"),
            )
            .into(),
        )
    })
}

/// The span the pre-move check judges: from the lift's `measured` position
/// or its `commanded` one, whichever lies farther from `target`, to the
/// target, or past it to the other where the target lies between them, so
/// the span holds all three.
fn check_span(measured: f64, commanded: f64, target: f64) -> (f64, f64) {
    let (farther, nearer) = if (measured - target).abs() >= (commanded - target).abs() {
        (measured, commanded)
    } else {
        (commanded, measured)
    };
    let beyond_target = (nearer - target) * (farther - target) < 0.0;
    (farther, if beyond_target { nearer } else { target })
}

/// One tick's chase from `commanded` toward `toward`, at most `max_velocity`
/// (m/s) over `period_s` (s): onto `toward` exactly once it lies within the
/// step, so a hold sees the command stand where it chased.
fn chase(commanded: f64, toward: f64, max_velocity: f64, period_s: f64) -> f64 {
    if (toward - commanded).abs() <= max_velocity * period_s {
        return toward;
    }
    rate_limited(commanded, toward, max_velocity, period_s)
}

/// The plan of a move of the lift on the runtime clock: from `from` at
/// `t0_ns` to `target` over `duration_ns`, at constant velocity.
struct Plan {
    from: f64,
    target: f64,
    t0_ns: i64,
    duration_ns: i64,
}

impl Plan {
    /// The plan from `from` to `target` starting at `t0_ns`, over the longer
    /// of `duration` and the time `max_velocity` (m/s) takes.
    fn new(from: f64, target: f64, t0_ns: i64, duration: Duration, max_velocity: f64) -> Self {
        let fastest_s = (target - from).abs() / max_velocity;
        let duration_s = duration.as_secs_f64().max(fastest_s);
        Self {
            from,
            target,
            t0_ns,
            duration_ns: (duration_s * 1e9).ceil() as i64,
        }
    }

    /// The planned end (ns).
    fn end_ns(&self) -> i64 {
        self.t0_ns.saturating_add(self.duration_ns)
    }

    /// The plan's position at `now_ns`: the start before it, the target from
    /// its end.
    fn sample(&self, now_ns: i64) -> f64 {
        if now_ns >= self.end_ns() {
            return self.target;
        }
        let elapsed = (now_ns - self.t0_ns).max(0) as f64;
        self.from + (self.target - self.from) * (elapsed / self.duration_ns as f64)
    }
}

/// Where a running goal stands.
enum Phase {
    /// The pre-move check: asked of the loop once the runtime clock gives a
    /// time, `asked` from then.
    Checking { asked: bool },
    /// The plan runs.
    Moving(Plan),
    /// The goal ended once the lift moved, and the command chases `at`, the
    /// position measured at the end, before the goal replies with `end`.
    Holding { at: f64, end: End },
}

/// A goal the run took.
struct Running {
    goal: LiftGoal,
    /// When the loop took it, on the wall clock.
    taken: Instant,
    /// The command when the loop took it: a command sent other than it means
    /// the lift moved.
    taken_at: f64,
    moved: bool,
    phase: Phase,
}

/// The run of the lift's goals, one at a time, on a base whose state `B`
/// gives.
pub struct LiftRun<B> {
    /// The fastest the lift moves (m/s).
    max_velocity: f64,
    /// The loop's period (s).
    period_s: f64,
    /// The base's state, which a goal's ends read.
    base: B,
    goal: Option<Running>,
    /// The command the loop sent last, as the last tick gave it.
    commanded: f64,
    /// The end the tick decided that replies on its `sent`, before the lift
    /// moved or with no hold.
    finishing: Option<End>,
    /// The reason of robot_stop's stop that ended the running goal.
    stopped: Option<String>,
    /// The newest position the lift measured.
    newest: Option<f64>,
    /// Where the lift is commanded to between goals, none before the first
    /// end: a completed goal's target, or the command at another's end.
    idle_at: Option<f64>,
    /// The context of the goal whose reply the last `sent` built, kept for
    /// the reply to borrow until the next tick.
    replied: Option<Box<dyn LiftContext>>,
}

impl<B: BaseReading> LiftRun<B> {
    /// The run of a lift of `max_velocity` (m/s) on a loop of `period_s`
    /// (s), on a base whose state `base` gives.
    pub fn new(max_velocity: f64, period_s: f64, base: B) -> Self {
        Self {
            max_velocity,
            period_s,
            base,
            goal: None,
            commanded: 0.0,
            finishing: None,
            stopped: None,
            newest: None,
            idle_at: None,
            replied: None,
        }
    }

    /// The command of an idle lift that reports: a hold step toward where
    /// the lift is commanded to between goals.
    fn idle_command(&self, commanded: f64) -> LiftCommand {
        LiftCommand {
            position: chase(
                commanded,
                self.idle_at.unwrap_or(commanded),
                self.max_velocity,
                self.period_s,
            ),
            holds: true,
        }
    }

    /// Free the claims of the running goal, keep its context for the reply,
    /// and build the reply of `end`, the lift's newest position its result.
    fn finish(&mut self, end: End, command: f64) -> Option<GoalEnd<'_>> {
        let Running {
            goal:
                LiftGoal {
                    request,
                    ctx,
                    claims,
                },
            taken,
            ..
        } = self.goal.take()?;
        drop(claims);
        self.stopped = None;
        self.idle_at = Some(match end {
            End::Completed => request.target,
            End::Cancelled(_) | End::Failed(_) => command,
        });
        let final_position = self.newest.unwrap_or(command);
        let action_time_s = taken.elapsed().as_secs_f64();
        let ctx: &dyn LiftContext = &**self.replied.insert(ctx);
        Some(match end {
            End::Completed => ctx.complete(final_position, action_time_s),
            End::Cancelled(reason) => ctx.complete_cancelled(reason, final_position, action_time_s),
            End::Failed(failure) => ctx.fail(failure),
        })
    }
}

impl<B: BaseReading> LiftControl for LiftRun<B> {
    fn tick(&mut self, tick: LiftTick) -> LiftStep {
        let LiftTick {
            now_ns,
            clock_went_back: clock_back,
            measured,
            commanded,
            arrived,
            verdict,
        } = tick;
        self.replied = None;
        self.commanded = commanded;
        if let Some(measured) = measured {
            self.newest = Some(measured.position);
        }
        if let Some(goal) = arrived {
            assert!(
                self.goal.is_none(),
                "the lift's slot admits one goal of the lift at a time"
            );
            self.goal = Some(Running {
                goal,
                taken: Instant::now(),
                taken_at: commanded,
                moved: false,
                phase: Phase::Checking { asked: false },
            });
        }
        let idle = self.idle_command(commanded);
        let (max_velocity, period_s) = (self.max_velocity, self.period_s);
        let Some(running) = self.goal.as_mut() else {
            return LiftStep {
                command: measured.map(|_| idle),
                check: None,
            };
        };
        // A clock that gives no time leaves the command and the ends as they
        // are.
        let Some(now_ns) = now_ns else {
            return LiftStep {
                command: None,
                check: None,
            };
        };
        let request = running.goal.request;
        let checking = matches!(running.phase, Phase::Checking { asked: true });
        let (check_failed, started) = match (&running.phase, verdict) {
            (Phase::Checking { .. }, Some(Err(failure))) => (Some(failure), false),
            (Phase::Checking { .. }, Some(Ok(()))) => (None, true),
            _ => (None, false),
        };
        if started {
            running.phase = Phase::Moving(Plan::new(
                commanded,
                request.target,
                now_ns,
                request.duration,
                max_velocity,
            ));
        }
        let (settled, timed_out) = match (&running.phase, measured) {
            (Phase::Moving(plan), Some(measured)) if now_ns >= plan.end_ns() => {
                let off_by = (measured.position - request.target).abs();
                let timeout_ns =
                    i64::try_from(request.settle.timeout.as_nanos()).unwrap_or(i64::MAX);
                (
                    off_by <= request.settle.tolerance,
                    (now_ns > plan.end_ns().saturating_add(timeout_ns)).then_some(off_by),
                )
            }
            _ => (false, None),
        };
        let holding = matches!(running.phase, Phase::Holding { .. });
        let conditions = Conditions {
            cancel: self
                .stopped
                .clone()
                .or_else(|| running.goal.ctx.cancel_reason()),
            lift_silent: measured.is_none(),
            base_silent: !self.base.reports(),
            clock_back,
            base_moves: !self.base.at_rest(),
            check_failed,
            settled,
            timed_out,
        };
        // A goal that holds keeps the end it took, and its silence replies
        // at once.
        let end = match &running.phase {
            Phase::Holding { end, .. } => conditions.lift_silent.then(|| end.clone()),
            Phase::Checking { .. } | Phase::Moving(_) => ending(conditions),
        };
        let stop_check = checking && end.is_some();
        let hold_step = |position| LiftCommand {
            position: chase(commanded, position, max_velocity, period_s),
            holds: true,
        };
        // The command the goal's phase wants this tick.
        let phase_command = match &running.phase {
            Phase::Checking { .. } => LiftCommand {
                position: commanded,
                holds: true,
            },
            Phase::Moving(plan) => LiftCommand {
                position: chase(commanded, plan.sample(now_ns), max_velocity, period_s),
                holds: false,
            },
            Phase::Holding { at, .. } => hold_step(*at),
        };
        let command = match (end, measured) {
            // A completed goal's last command is its plan's, on its target.
            (Some(End::Completed), _) => {
                self.finishing = Some(End::Completed);
                Some(phase_command)
            }
            (Some(end), Some(measured)) if running.moved && !holding => {
                running.phase = Phase::Holding {
                    at: measured.position,
                    end,
                };
                Some(hold_step(measured.position))
            }
            (Some(end), measured) => {
                self.finishing = Some(end);
                measured.map(|_| LiftCommand {
                    position: commanded,
                    holds: true,
                })
            }
            (None, measured) => measured.map(|_| phase_command),
        };
        let check = match &mut running.phase {
            _ if stop_check => Some(LiftCheck::Stop),
            Phase::Checking { asked } if !*asked && self.finishing.is_none() => {
                *asked = true;
                let measured = measured.map_or(commanded, |measured| measured.position);
                let (from, to) = check_span(measured, commanded, request.target);
                Some(LiftCheck::Judge { from, to })
            }
            _ => None,
        };
        LiftStep { command, check }
    }

    fn sent(&mut self, sent: Option<LiftSent>) -> Option<GoalEnd<'_>> {
        let running = self.goal.as_mut()?;
        if let Some(LiftSent { command, .. }) = sent
            && command != running.taken_at
        {
            running.moved = true;
        }
        let command = sent.map_or(self.commanded, |sent| sent.command);
        if let Some(end) = self.finishing.take() {
            return self.finish(end, command);
        }
        let Phase::Holding { at, end } = &running.phase else {
            return None;
        };
        let LiftSent { command, wanted } = sent?;
        if command != *at && command == wanted {
            return None;
        }
        let end = end.clone();
        self.finish(end, command)
    }

    fn stop(&mut self, reason: &str) -> bool {
        let Some(running) = &self.goal else {
            return false;
        };
        if matches!(running.phase, Phase::Holding { .. }) {
            return false;
        }
        let reason = running
            .goal
            .ctx
            .cancel_reason()
            .unwrap_or_else(|| reason.to_string());
        self.stopped = Some(reason);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::SystemTime;

    use arm_control_core::lift::{LiftRequest, LiftState};
    use arm_control_core::settle::Settle;
    use control_core::loop_time::LastTick;
    use control_core::move_slot::MoveSlot;

    /// The platform's lift's fastest (m/s).
    const MAX_VELOCITY: f64 = 0.018;
    /// A loop of 100 Hz.
    const PERIOD_S: f64 = 0.01;
    /// One loop period (ns).
    const PERIOD_NS: i64 = 10_000_000;
    /// The most the command moves a tick (m).
    const STEP_M: f64 = MAX_VELOCITY * PERIOD_S;
    /// The time the tests start at (ns).
    const START_NS: i64 = 1_000_000_000;

    /// A base whose state the test sets.
    #[derive(Clone)]
    struct TestBase {
        reports: Arc<AtomicBool>,
        at_rest: Arc<AtomicBool>,
    }

    impl TestBase {
        fn resting() -> Self {
            Self {
                reports: Arc::new(AtomicBool::new(true)),
                at_rest: Arc::new(AtomicBool::new(true)),
            }
        }
    }

    impl BaseReading for TestBase {
        fn reports(&self) -> bool {
            self.reports.load(Ordering::SeqCst)
        }

        fn at_rest(&self) -> bool {
            self.at_rest.load(Ordering::SeqCst)
        }
    }

    /// An end a goal of the tests got: its kind, its result's position for
    /// one with a result, and whether its slot was still claimed when it was
    /// built.
    #[derive(Clone, Debug, PartialEq)]
    enum Seen {
        Completed(f64),
        Cancelled(String, f64),
        Failed(PathFailure),
    }

    /// The context of a goal of the tests: its caller's cancel, which the
    /// test sends, and each end it got with whether its slot was claimed.
    struct TestContext {
        slot: MoveSlot,
        cancel: Arc<Mutex<Option<String>>>,
        seen: Arc<Mutex<Vec<(Seen, bool)>>>,
    }

    impl TestContext {
        fn saw(&self, seen: Seen) -> GoalEnd<'_> {
            self.seen
                .lock()
                .expect("no panic while noting")
                .push((seen, self.slot.is_claimed()));
            Box::pin(std::future::ready(Ok(())))
        }
    }

    impl LiftContext for TestContext {
        fn cancel_reason(&self) -> Option<String> {
            self.cancel.lock().expect("no panic while noting").clone()
        }

        fn complete(&self, final_position: f64, _: f64) -> GoalEnd<'_> {
            self.saw(Seen::Completed(final_position))
        }

        fn complete_cancelled(&self, reason: String, final_position: f64, _: f64) -> GoalEnd<'_> {
            self.saw(Seen::Cancelled(reason, final_position))
        }

        fn fail(&self, failure: PathFailure) -> GoalEnd<'_> {
            self.saw(Seen::Failed(failure))
        }
    }

    /// The loop of the tests around a run: the lift's follower stands at
    /// each command, the guard lets each command through, or holds it where
    /// it stood while `guard_holds`, and a tick whose time lies before the
    /// last tick's is a step back of the runtime clock, as the coordination
    /// loop reads it.
    struct Loop {
        run: LiftRun<TestBase>,
        runtime_ticks: LastTick<i64>,
        base: TestBase,
        commanded: f64,
        measured: Option<f64>,
        cancel: Arc<Mutex<Option<String>>>,
        seen: Arc<Mutex<Vec<(Seen, bool)>>>,
        /// Every command the loop sent, in order.
        sent: Vec<LiftCommand>,
        guard_holds: bool,
    }

    impl Loop {
        /// A loop of a lift standing at `at`, commanded there.
        fn at(at: f64) -> Self {
            let base = TestBase::resting();
            Self {
                run: LiftRun::new(MAX_VELOCITY, PERIOD_S, base.clone()),
                runtime_ticks: LastTick::none(),
                base,
                commanded: at,
                measured: Some(at),
                cancel: Arc::default(),
                seen: Arc::default(),
                sent: Vec::new(),
                guard_holds: false,
            }
        }

        /// A goal to `target` over `duration`, its slot claimed, settled
        /// within `tolerance` (m) by `timeout` past its planned end.
        fn goal(
            &self,
            target: f64,
            duration: Duration,
            tolerance: f64,
            timeout: Duration,
        ) -> (LiftGoal, MoveSlot) {
            let slot = MoveSlot::default();
            let claim = slot.claim().expect("a free slot");
            let goal = LiftGoal {
                request: LiftRequest {
                    target,
                    duration,
                    settle: Settle { tolerance, timeout },
                },
                ctx: Box::new(TestContext {
                    slot: slot.clone(),
                    cancel: self.cancel.clone(),
                    seen: self.seen.clone(),
                }),
                claims: vec![claim],
            };
            (goal, slot)
        }

        /// One tick at `now_ns`, with `arrived` and `verdict`: the step the
        /// run asks for, the command sent as the guard lets it through or
        /// holds it, and the reply of a goal that ends.
        async fn tick(
            &mut self,
            now_ns: Option<i64>,
            arrived: Option<LiftGoal>,
            verdict: Option<arm_control_core::path_checks::Verdict>,
        ) -> LiftStep {
            let clock_went_back = self.runtime_ticks.went_back_to(now_ns).is_some();
            let step = self.run.tick(LiftTick {
                now_ns,
                clock_went_back,
                measured: self.measured.map(|position| LiftState {
                    position,
                    velocity: 0.0,
                    timestamp: SystemTime::UNIX_EPOCH,
                }),
                commanded: self.commanded,
                arrived,
                verdict,
            });
            let sent = step.command.map(|command| {
                let position = if self.guard_holds {
                    self.commanded
                } else {
                    command.position
                };
                self.sent.push(LiftCommand {
                    position,
                    ..command
                });
                LiftSent {
                    command: position,
                    wanted: command.position,
                }
            });
            if let Some(sent) = sent {
                self.commanded = sent.command;
                if self.measured.is_some() {
                    self.measured = Some(sent.command);
                }
            }
            if let Some(reply) = self.run.sent(sent) {
                reply.await.expect("the reply goes");
            }
            step
        }

        /// What the goals of the loop saw.
        fn seen(&self) -> Vec<(Seen, bool)> {
            self.seen.lock().expect("no panic while noting").clone()
        }

        /// Take `goal` at `now_ns` and pass its check on the next tick.
        async fn take_and_pass(&mut self, goal: LiftGoal, now_ns: i64) {
            let asked = self.tick(Some(now_ns), Some(goal), None).await;
            assert!(
                matches!(asked.check, Some(LiftCheck::Judge { .. })),
                "{asked:?}"
            );
            self.tick(Some(now_ns + PERIOD_NS), None, Some(Ok(())))
                .await;
        }
    }

    // Each pair of ends that hold on one tick ends the goal by the earlier in
    // lift_motion's order.
    #[test]
    fn of_two_ends_on_one_tick_the_earlier_ends_the_goal() {
        let ends: [(&str, Conditions); 8] = [
            (
                "cancel",
                Conditions {
                    cancel: Some("asked".into()),
                    ..Conditions::default()
                },
            ),
            (
                "lift silent",
                Conditions {
                    lift_silent: true,
                    ..Conditions::default()
                },
            ),
            (
                "base silent",
                Conditions {
                    base_silent: true,
                    ..Conditions::default()
                },
            ),
            (
                "clock back",
                Conditions {
                    clock_back: true,
                    ..Conditions::default()
                },
            ),
            (
                "base moves",
                Conditions {
                    base_moves: true,
                    ..Conditions::default()
                },
            ),
            (
                "check failed",
                Conditions {
                    check_failed: Some(PathFailure::Unreachable("held".into())),
                    ..Conditions::default()
                },
            ),
            (
                "settled",
                Conditions {
                    settled: true,
                    ..Conditions::default()
                },
            ),
            (
                "timed out",
                Conditions {
                    timed_out: Some(0.01),
                    ..Conditions::default()
                },
            ),
        ];
        let both = |a: &Conditions, b: &Conditions| Conditions {
            cancel: a.cancel.clone().or(b.cancel.clone()),
            lift_silent: a.lift_silent || b.lift_silent,
            base_silent: a.base_silent || b.base_silent,
            clock_back: a.clock_back || b.clock_back,
            base_moves: a.base_moves || b.base_moves,
            check_failed: a.check_failed.clone().or(b.check_failed.clone()),
            settled: a.settled || b.settled,
            timed_out: a.timed_out.or(b.timed_out),
        };
        for (earlier, (first, a)) in ends.iter().enumerate() {
            let alone = ending(a.clone()).expect("each end ends the goal");
            for (second, b) in &ends[earlier + 1..] {
                assert_eq!(
                    ending(both(a, b)),
                    Some(alone.clone()),
                    "{first} with {second}"
                );
            }
        }
        assert_eq!(ending(Conditions::default()), None);
    }

    // The ends' kinds and words: a silence and a clock gone back are
    // resource_unavailable, the base's motion attempt_failed, a settle the
    // completion, and the timeout says how far the lift stands.
    #[test]
    fn each_end_has_its_kind() {
        let failed = |conditions| match ending(conditions) {
            Some(End::Failed(PathFailure::Failed(failure))) => failure.kind,
            other => panic!("a failure: {other:?}"),
        };
        assert_eq!(
            failed(Conditions {
                lift_silent: true,
                ..Conditions::default()
            }),
            FailureKind::ResourceUnavailable
        );
        assert_eq!(
            failed(Conditions {
                base_moves: true,
                ..Conditions::default()
            }),
            FailureKind::AttemptFailed
        );
        assert_eq!(
            ending(Conditions {
                timed_out: Some(0.25),
                ..Conditions::default()
            }),
            Some(End::Failed(
                Failure::new(
                    FailureKind::Timeout,
                    "the lift stands 0.25 m from its target past its settle timeout"
                )
                .into()
            ))
        );
    }

    // The check judges the span that holds the measured position, the command
    // and the target, from the end away from the target.
    #[test]
    fn the_check_judges_the_span_of_the_measurement_the_command_and_the_target() {
        assert_eq!(check_span(0.10, 0.11, 0.20), (0.10, 0.20));
        assert_eq!(check_span(0.11, 0.10, 0.20), (0.10, 0.20));
        assert_eq!(check_span(0.30, 0.29, 0.20), (0.30, 0.20));
        assert_eq!(
            check_span(0.19, 0.215, 0.20),
            (0.215, 0.19),
            "the target between them"
        );
    }

    // The plan runs at constant velocity over the longer of its duration and
    // the time max_velocity takes, from its start to its target.
    #[test]
    fn the_plan_runs_over_the_longer_of_its_duration_and_its_fastest() {
        let fastest = Plan::new(0.0, 0.18, 0, Duration::ZERO, MAX_VELOCITY);
        assert_eq!(fastest.end_ns(), 10_000_000_000);
        assert_eq!(fastest.sample(-1), 0.0);
        assert!((fastest.sample(5_000_000_000) - 0.09).abs() < 1e-12);
        assert_eq!(fastest.sample(10_000_000_000), 0.18);
        let slower = Plan::new(0.18, 0.0, 0, Duration::from_secs(20), MAX_VELOCITY);
        assert_eq!(slower.end_ns(), 20_000_000_000);
        assert!((slower.sample(5_000_000_000) - 0.135).abs() < 1e-12);
        let still = Plan::new(0.1, 0.1, 7, Duration::ZERO, MAX_VELOCITY);
        assert_eq!((still.end_ns(), still.sample(7)), (7, 0.1));
    }

    /// Run a goal from 0 to `target` over `duration` under a loop ticking at
    /// each of `ticks_ns` after the check passes, the runtime clock reading
    /// `clock(tick)` on each; give the command on each tick.
    async fn chase_under(
        target: f64,
        duration: Duration,
        ticks_ns: &[i64],
        clock: impl Fn(i64) -> i64,
    ) -> (Loop, Vec<f64>) {
        let mut sim = Loop::at(0.0);
        let (goal, _slot) = sim.goal(target, duration, 0.001, Duration::from_secs(1));
        sim.take_and_pass(goal, START_NS).await;
        let mut commands = Vec::new();
        for &tick_ns in ticks_ns {
            sim.tick(Some(clock(tick_ns)), None, None).await;
            commands.push(sim.commanded);
        }
        (sim, commands)
    }

    /// The loop's ticks every period from the check's pass to `until_ns`
    /// past it, each shifted by `jitter(index)` (ns).
    fn loop_ticks(until_ns: i64, jitter: impl Fn(usize) -> i64) -> Vec<i64> {
        (1..)
            .map(|index| START_NS + PERIOD_NS + index * PERIOD_NS)
            .take_while(|&tick| tick <= START_NS + PERIOD_NS + until_ns)
            .enumerate()
            .map(|(index, tick)| tick + jitter(index))
            .collect()
    }

    /// The command steps at most max_velocity times the period each tick,
    /// and stands on `target` from one tick after `end_ns` on.
    fn assert_chases_onto(commands: &[f64], ticks_ns: &[i64], target: f64, end_ns: i64) {
        let mut last = 0.0;
        for (&command, &tick) in commands.iter().zip(ticks_ns) {
            assert!(
                (command - last).abs() <= STEP_M + 1e-15,
                "a step of {} at {tick}",
                command - last
            );
            if tick >= end_ns + PERIOD_NS {
                assert_eq!(command, target, "at {tick}, past the end at {end_ns}");
            }
            last = command;
        }
    }

    // At T's floor, the plan at max_velocity, the command stands on the
    // target within one tick of the planned end on a loop that ticks on time.
    #[tokio::test]
    async fn at_its_floor_the_command_stands_on_the_target_a_tick_after_the_end() {
        let target = 0.009;
        let end_ns = START_NS + PERIOD_NS + 500_000_000;
        let ticks = loop_ticks(700_000_000, |_| 0);
        let (_, on_time) = chase_under(target, Duration::ZERO, &ticks, |tick| tick).await;
        assert_chases_onto(&on_time, &ticks, target, end_ns);
    }

    // A plan below max_velocity lets the command make up what a tick left
    // behind: under a 100 Hz loop it stands on the target within one tick of
    // the planned end on a 60 Hz runtime clock, with a skipped tick and with
    // jittered ticks.
    #[tokio::test]
    async fn below_max_velocity_the_command_makes_up_late_ticks_by_the_end() {
        let target = 0.009;
        let duration = Duration::from_secs(1);
        let end_ns = START_NS + PERIOD_NS + 1_000_000_000;
        let ticks = loop_ticks(1_200_000_000, |_| 0);
        let sixty_hz = |tick: i64| tick - (tick - START_NS).rem_euclid(16_666_667);
        let (_, slow_clock) = chase_under(target, duration, &ticks, sixty_hz).await;
        assert_chases_onto(&slow_clock, &ticks, target, end_ns + 16_666_667);
        let skipped: Vec<i64> = ticks
            .iter()
            .copied()
            .filter(|tick| (tick / PERIOD_NS) % 7 != 0)
            .collect();
        let (_, skipping) = chase_under(target, duration, &skipped, |tick| tick).await;
        assert_chases_onto(&skipping, &skipped, target, end_ns + PERIOD_NS);
        let jittered = loop_ticks(1_200_000_000, |index| [0, 4_000_000, -3_000_000][index % 3]);
        let (_, jittering) = chase_under(target, duration, &jittered, |tick| tick).await;
        assert_chases_onto(&jittering, &jittered, target, end_ns + 4_000_000);
    }

    // A command the guard holds short resumes the plan from where it stood
    // once let through, at most max_velocity times the period a tick: below
    // max_velocity the plan makes up the held ticks, and the command stands
    // on the target within one tick of the planned end.
    #[tokio::test]
    async fn a_held_command_resumes_the_plan_from_where_it_stood() {
        let target = 0.009;
        let end_ns = START_NS + PERIOD_NS + 1_000_000_000;
        let ticks = loop_ticks(1_200_000_000, |_| 0);
        let held = 20..30;
        let mut sim = Loop::at(0.0);
        let (goal, _slot) = sim.goal(
            target,
            Duration::from_secs(1),
            0.001,
            Duration::from_secs(1),
        );
        sim.take_and_pass(goal, START_NS).await;
        let mut commands = Vec::new();
        for (index, &tick_ns) in ticks.iter().enumerate() {
            sim.guard_holds = held.contains(&index);
            sim.tick(Some(tick_ns), None, None).await;
            commands.push(sim.commanded);
        }
        let stood = commands[held.start - 1];
        assert!(
            commands[held.clone()]
                .iter()
                .all(|&command| command == stood),
            "{commands:?}"
        );
        assert!(
            (commands[held.end] - stood - STEP_M).abs() < 1e-15,
            "the first step past the hold runs at max_velocity: {}",
            commands[held.end] - stood
        );
        assert_chases_onto(&commands, &ticks, target, end_ns);
    }

    // The plan's commands ask the lift for their step's rate, and the
    // commands of the idle lift, of the check and of the hold after an end
    // are hold steps, which ask for the filtered rate of no step.
    #[tokio::test]
    async fn the_plans_commands_ask_their_rate_and_every_other_is_a_hold_step() {
        let holds = |step: LiftStep| step.command.map(|command| command.holds);
        let mut sim = Loop::at(0.0);
        let mut now = START_NS;
        assert_eq!(holds(sim.tick(Some(now), None, None).await), Some(true));
        let (goal, _slot) = sim.goal(0.1, Duration::ZERO, 0.001, Duration::from_secs(1));
        now += PERIOD_NS;
        assert_eq!(
            holds(sim.tick(Some(now), Some(goal), None).await),
            Some(true)
        );
        now += PERIOD_NS;
        assert_eq!(
            holds(sim.tick(Some(now), None, Some(Ok(()))).await),
            Some(false)
        );
        for _ in 0..5 {
            now += PERIOD_NS;
            assert_eq!(holds(sim.tick(Some(now), None, None).await), Some(false));
        }
        sim.measured = Some(sim.commanded - 2.0 * STEP_M);
        *sim.cancel.lock().expect("no panic") = Some("cancelled by its caller".into());
        while sim.seen().is_empty() {
            now += PERIOD_NS;
            assert_eq!(holds(sim.tick(Some(now), None, None).await), Some(true));
        }
        now += PERIOD_NS;
        assert_eq!(holds(sim.tick(Some(now), None, None).await), Some(true));
    }

    // A goal that settles completes at its planned end, its slot freed before
    // its reply is built, and leaves the lift commanded to its target.
    #[tokio::test]
    async fn a_goal_that_settles_completes_with_its_slot_free() {
        let mut sim = Loop::at(0.0);
        let (goal, slot) = sim.goal(0.0018, Duration::ZERO, 0.001, Duration::from_secs(1));
        sim.take_and_pass(goal, START_NS).await;
        let mut now = START_NS + PERIOD_NS;
        while sim.seen().is_empty() {
            now += PERIOD_NS;
            sim.tick(Some(now), None, None).await;
        }
        // The measurement the tick of the planned end reads: the command of
        // the tick before.
        let measured_at_the_end = 0.0018 - STEP_M;
        assert!(
            matches!(
                sim.seen()[..],
                [(Seen::Completed(at), false)] if (at - measured_at_the_end).abs() < 1e-15
            ),
            "{:?}",
            sim.seen()
        );
        assert!(!slot.is_claimed());
        let idle = sim.tick(Some(now + PERIOD_NS), None, None).await;
        assert_eq!(
            idle.command,
            Some(LiftCommand {
                position: 0.0018,
                holds: true
            }),
            "the lift stays commanded to its target"
        );
    }

    // A stop before the lift moved ends the goal cancelled for it on its
    // tick, the command unchanged and the check stopped; the stop names the
    // lift.
    #[tokio::test]
    async fn a_stop_before_the_lift_moved_cancels_the_goal_and_leaves_the_command() {
        let mut sim = Loop::at(0.1);
        let (goal, slot) = sim.goal(0.2, Duration::ZERO, 0.001, Duration::from_secs(1));
        sim.tick(Some(START_NS), Some(goal), None).await;
        assert!(sim.run.stop("stopped: asked"));
        let step = sim.tick(Some(START_NS + PERIOD_NS), None, None).await;
        assert_eq!(step.check, Some(LiftCheck::Stop));
        assert_eq!(
            sim.seen(),
            [(Seen::Cancelled("stopped: asked".into(), 0.1), false)]
        );
        assert!(!slot.is_claimed());
        assert!(sim.sent.iter().all(|command| command.position == 0.1));
        assert!(!sim.run.stop("stopped: again"), "no goal runs");
    }

    // A cancel once the lift moved holds the lift: the command chases the
    // position measured at the cancel, each a hold step, the goal replies
    // once the command stands there, and a stop in the hold keeps the
    // cancel's end and names no lift.
    #[tokio::test]
    async fn a_cancel_once_the_lift_moved_holds_it_where_it_measures() {
        let mut sim = Loop::at(0.0);
        let (goal, _slot) = sim.goal(0.1, Duration::ZERO, 0.001, Duration::from_secs(1));
        sim.take_and_pass(goal, START_NS).await;
        let mut now = START_NS + PERIOD_NS;
        for _ in 0..10 {
            now += PERIOD_NS;
            sim.tick(Some(now), None, None).await;
        }
        // The follower lags its command by two steps.
        let lagging = sim.commanded - 2.0 * STEP_M;
        sim.measured = Some(lagging);
        *sim.cancel.lock().expect("no panic") = Some("cancelled by its caller".into());
        now += PERIOD_NS;
        let held = sim.tick(Some(now), None, None).await;
        assert_eq!(
            held.command,
            Some(LiftCommand {
                position: sim.commanded,
                holds: true
            })
        );
        assert!(!sim.run.stop("stopped: asked"), "the hold keeps its end");
        while sim.seen().is_empty() {
            now += PERIOD_NS;
            let step = sim.tick(Some(now), None, None).await;
            assert!(
                step.command.is_some_and(|command| command.holds),
                "{step:?}"
            );
        }
        // The reply goes on the tick whose command stands at the position
        // measured at the cancel, with that tick's measurement: the command
        // of the tick before.
        assert_eq!(
            sim.seen(),
            [(
                Seen::Cancelled("cancelled by its caller".into(), lagging + STEP_M),
                false
            )]
        );
        assert_eq!(sim.commanded, lagging);
    }

    // The lift falling silent mid-move fails the goal resource_unavailable at
    // once, its command left where it was.
    #[tokio::test]
    async fn the_lifts_silence_fails_a_running_goal_and_leaves_its_command() {
        let mut sim = Loop::at(0.0);
        let (goal, _slot) = sim.goal(0.1, Duration::ZERO, 0.001, Duration::from_secs(1));
        sim.take_and_pass(goal, START_NS).await;
        let mut now = START_NS + PERIOD_NS;
        for _ in 0..5 {
            now += PERIOD_NS;
            sim.tick(Some(now), None, None).await;
        }
        let last = sim.commanded;
        sim.measured = None;
        let silent = sim.tick(Some(now + PERIOD_NS), None, None).await;
        assert_eq!(silent.command, None);
        assert_eq!(
            sim.seen(),
            [(
                Seen::Failed(Failure::new(FailureKind::ResourceUnavailable, LIFT_SILENT).into()),
                false
            )]
        );
        sim.measured = Some(last);
        let resumed = sim.tick(Some(now + 2 * PERIOD_NS), None, None).await;
        assert_eq!(
            resumed.command,
            Some(LiftCommand {
                position: last,
                holds: true
            })
        );
    }

    // The base moving mid-move fails the goal attempt_failed, holding the
    // lift where it measures first.
    #[tokio::test]
    async fn the_bases_motion_fails_a_running_goal_once_the_lift_holds() {
        let mut sim = Loop::at(0.0);
        let (goal, _slot) = sim.goal(0.1, Duration::ZERO, 0.001, Duration::from_secs(1));
        sim.take_and_pass(goal, START_NS).await;
        let mut now = START_NS + 2 * PERIOD_NS;
        sim.tick(Some(now), None, None).await;
        sim.base.at_rest.store(false, Ordering::SeqCst);
        while sim.seen().is_empty() {
            now += PERIOD_NS;
            sim.tick(Some(now), None, None).await;
        }
        assert_eq!(
            sim.seen(),
            [(
                Seen::Failed(Failure::new(FailureKind::AttemptFailed, BASE_MOVES).into()),
                false
            )]
        );
    }

    // A failed check fails the goal with its failure before the lift moves.
    #[tokio::test]
    async fn a_failed_check_fails_the_goal_before_the_lift_moves() {
        let mut sim = Loop::at(0.2);
        let (goal, _slot) = sim.goal(0.0, Duration::ZERO, 0.001, Duration::from_secs(1));
        sim.tick(Some(START_NS), Some(goal), None).await;
        let blocked = PathFailure::Unreachable("the arm stands in the way".into());
        sim.tick(Some(START_NS + PERIOD_NS), None, Some(Err(blocked.clone())))
            .await;
        assert_eq!(sim.seen(), [(Seen::Failed(blocked), false)]);
        assert!(sim.sent.iter().all(|command| command.position == 0.2));
    }

    // A clock that gives no time leaves the command and the ends as they are,
    // and one gone back fails a running goal.
    #[tokio::test]
    async fn a_clock_of_no_time_waits_and_one_gone_back_fails_the_goal() {
        let mut sim = Loop::at(0.0);
        let (goal, _slot) = sim.goal(0.1, Duration::ZERO, 0.001, Duration::from_secs(1));
        sim.take_and_pass(goal, START_NS).await;
        let paused = sim.tick(None, None, None).await;
        assert_eq!(paused.command, None);
        assert!(sim.seen().is_empty());
        sim.tick(Some(START_NS), None, None).await;
        assert_eq!(
            sim.seen(),
            [(
                Seen::Failed(Failure::new(FailureKind::ResourceUnavailable, CLOCK_BACK).into()),
                false
            )]
        );
    }
}
