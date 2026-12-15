//! The run clock of the director: wall time, or the simulation clock the
//! launcher binds it to, and the watch for a simulation clock that stops
//! while a run goes; and the steps of a goal's progress on the machine's
//! clock.

use std::collections::BTreeSet;
use std::time::Duration;

use std::sync::Arc;

use control_core::node_clock::NodeClock;
use peppygen::NodeRunner;
use peppygen::clock::{PeppyClock, Steps};
use tokio::sync::{mpsc, watch};
use workflow_documents::Name;

use crate::engine::failure::{DirectorKind, Failure};
use crate::engine::{Phase, RunCommand};

/// How long the simulation clock may give no tick, in wall time, before a
/// running lane fails with `clock_stopped`, and before a run that waits for
/// its first tick is refused.
const CLOCK_STOP: Duration = Duration::from_secs(10);

/// How often a goal that follows a run, and a trial, gives its progress, in
/// wall time.
pub const PROGRESS_EVERY: Duration = Duration::from_secs(5);

/// The steps of a goal's progress, every [`PROGRESS_EVERY`] on the machine's
/// clock, which goes on while a simulation is paused: the first comes a
/// period after the goal, since the first event of the run is its own.
pub fn progress_steps() -> Steps {
    PeppyClock::wall()
        .steps(PROGRESS_EVERY)
        .expect("PROGRESS_EVERY is longer than zero")
}

/// The clock of the director, with the simulation domain it reads.
#[derive(Clone)]
pub struct ClockSource {
    /// The node's clock: the simulation clock, 0 before its first tick, or
    /// the wall clock.
    pub clock: NodeClock,
    /// The simulation domain as the fleet listing names it; none on wall
    /// time.
    pub domain: Option<String>,
}

impl ClockSource {
    /// The node's clock that `node_clock!` gives the director, fed by the
    /// instance's clock until the node stops, with the domain the launcher
    /// binds the director to.
    pub async fn of(runner: &Arc<NodeRunner>) -> peppygen::Result<ClockSource> {
        let instance_clock = peppygen::clock::init(runner).await?;
        Ok(ClockSource {
            clock: control_core::node_clock!(runner, instance_clock),
            domain: runner.processor().clock().domain().map(ToString::to_string),
        })
    }
}

/// Waits up to [`CLOCK_STOP`] of wall time for the first tick of `clock`; the
/// wall clock reads its time at once.
pub async fn first_tick(clock: &NodeClock) -> Result<(), String> {
    let Some(mut ticks) = clock.ticks() else {
        return Ok(());
    };
    if ticks.has_changed().is_err() {
        return Err("the simulation clock closed".to_owned());
    }
    match tokio::time::timeout(CLOCK_STOP, ticks.wait_for(|now| *now > 0)).await {
        Ok(Ok(_)) => Ok(()),
        Ok(Err(_)) => Err("the simulation clock closed".to_owned()),
        Err(_) => Err(format!(
            "the simulation clock gave no tick in {} s",
            CLOCK_STOP.as_secs()
        )),
    }
}

/// Fails each lane of `roles` with `clock_stopped` once the clock has given
/// no tick for [`CLOCK_STOP`] while the run is running, and again after
/// each new stop. A stop that still stands once the phase of the run
/// changed fails them again while the run runs: a run that suspended on the
/// stop meets it again when a resume or a jump runs it.
pub async fn watch_for_stops(
    mut ticks: watch::Receiver<u64>,
    mut phase: watch::Receiver<Phase>,
    roles: BTreeSet<Name>,
    commands: mpsc::UnboundedSender<RunCommand>,
) {
    // The stop that stands failed the lanes in the phase that the run has.
    let mut reported = false;
    loop {
        match tokio::time::timeout(CLOCK_STOP, ticks.changed()).await {
            Ok(Ok(())) => reported = false,
            Ok(Err(_)) => return,
            Err(_) => {
                if phase.has_changed().unwrap_or(false) {
                    reported = false;
                }
                if reported || *phase.borrow_and_update() != Phase::Running {
                    continue;
                }
                reported = true;
                let message = format!(
                    "the simulation clock gave no tick for {} s of wall time",
                    CLOCK_STOP.as_secs()
                );
                for role in &roles {
                    let failure = Failure::of(DirectorKind::ClockStopped, message.clone());
                    if commands
                        .send(RunCommand::Fault {
                            role: role.clone(),
                            failure,
                        })
                        .is_err()
                    {
                        return;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use peppygen::fixtures::harness::{Config, Harness};
    use peppylib::testing::{HARNESS_CLOCK_DOMAIN, HarnessClock};
    use workflow_documents::result::Suspension;

    use super::*;
    use crate::testing::name;

    /// The `(role, kind)` of each fault that the watch sent.
    fn faults(commands: &mut mpsc::UnboundedReceiver<RunCommand>) -> Vec<(String, String)> {
        std::iter::from_fn(|| commands.try_recv().ok())
            .map(|command| match command {
                RunCommand::Fault { role, failure } => (role.to_string(), failure.kind),
                _ => panic!("the watch sends faults alone"),
            })
            .collect()
    }

    /// While the run runs, a clock that gives no tick for [`CLOCK_STOP`]
    /// fails each lane once with `clock_stopped`; a tick ends the stop, and
    /// the next stop fails them again. A stop while the run does not run
    /// fails none.
    #[tokio::test(start_paused = true)]
    async fn a_clock_that_stops_while_the_run_runs_fails_each_lane_once_a_stop() {
        let (ticks, ticks_rx) = watch::channel(1u64);
        let (phase, phase_rx) = watch::channel(Phase::Running);
        let (commands, mut sent) = mpsc::unbounded_channel();
        let roles = BTreeSet::from([name("left"), name("right")]);
        let stopped = || {
            ["left", "right"]
                .map(|role| (role.to_owned(), "clock_stopped".to_owned()))
                .to_vec()
        };
        let watching = tokio::spawn(watch_for_stops(ticks_rx, phase_rx, roles, commands));
        let second = Duration::from_secs(1);

        tokio::time::sleep(CLOCK_STOP - second).await;
        ticks.send_replace(2);
        tokio::time::sleep(CLOCK_STOP - second).await;
        assert!(
            faults(&mut sent).is_empty(),
            "a tick within the bound keeps the clock going"
        );
        tokio::time::sleep(2 * second).await;
        assert_eq!(faults(&mut sent), stopped());
        tokio::time::sleep(3 * CLOCK_STOP).await;
        assert!(
            faults(&mut sent).is_empty(),
            "one stop fails each lane once"
        );

        ticks.send_replace(3);
        tokio::time::sleep(CLOCK_STOP + second).await;
        assert_eq!(faults(&mut sent), stopped());

        phase.send_replace(Phase::Preparing);
        ticks.send_replace(4);
        tokio::time::sleep(3 * CLOCK_STOP).await;
        assert!(
            faults(&mut sent).is_empty(),
            "a run that does not run has no stopped clock"
        );

        drop(ticks);
        watching.await.unwrap();
    }

    /// A stop that still stands when the run suspended and runs again, here
    /// within one bound of the clock, fails each lane again, once.
    #[tokio::test(start_paused = true)]
    async fn a_stop_that_stands_fails_the_lanes_again_once_the_run_runs_again() {
        let (ticks, ticks_rx) = watch::channel(1u64);
        let (phase, phase_rx) = watch::channel(Phase::Running);
        let (commands, mut sent) = mpsc::unbounded_channel();
        let roles = BTreeSet::from([name("left"), name("right")]);
        let stopped = || {
            ["left", "right"]
                .map(|role| (role.to_owned(), "clock_stopped".to_owned()))
                .to_vec()
        };
        let watching = tokio::spawn(watch_for_stops(ticks_rx, phase_rx, roles, commands));
        let second = Duration::from_secs(1);

        tokio::time::sleep(CLOCK_STOP + second).await;
        assert_eq!(faults(&mut sent), stopped());
        let suspension = Suspension {
            lanes: Vec::new(),
            incidents: Vec::new(),
            resume_refusal: None,
        };
        phase.send_replace(Phase::Suspended(suspension));
        tokio::time::sleep(second).await;
        phase.send_replace(Phase::Running);
        tokio::time::sleep(CLOCK_STOP).await;
        assert_eq!(faults(&mut sent), stopped(), "the jump meets the stop");
        tokio::time::sleep(3 * CLOCK_STOP).await;
        assert!(
            faults(&mut sent).is_empty(),
            "one stop fails each lane once a phase"
        );

        drop(ticks);
        watching.await.unwrap();
    }

    /// The clock of a director bound to a simulated domain reads the domain's
    /// ticks, and names the domain as the fleet listing names the clock of a
    /// robot that reads it.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_clock_of_a_director_on_a_simulated_domain_reads_its_ticks() -> peppygen::Result<()>
    {
        const TICK_NS: u64 = 1_000_000_000_000;
        let (given, taken) = tokio::sync::oneshot::channel();
        let config = Config {
            // The node boots with every parameter; the setup of the test reads none.
            parameters: Some(peppygen::Parameters {
                allowed_contracts: String::new(),
                cancel_timeout_s: 1.0,
                journal_max_mib: 1,
                journal_max_runs: 1,
                journal_root: String::new(),
                poll_s: 1.0,
            }),
            clock: HarnessClock::Consumer,
            ..Config::default()
        };
        let (harness, _mocks) = Harness::start_with(config, move |_, runner| async move {
            let _ = given.send(ClockSource::of(&runner).await?);
            Ok(())
        })
        .await?;
        let source = taken.await.expect("the setup gives the clock");
        harness.clock.tick(TICK_NS).await?;
        let mut ticks = source.clock.ticks().expect("a simulation clock");
        tokio::time::timeout(CLOCK_STOP, ticks.wait_for(|now| *now == TICK_NS))
            .await
            .expect("the clock reads the tick")
            .expect("the clock stays open while the node runs");
        let core_node = harness.node_runner().processor().bound_core_node();
        assert_eq!(
            source.domain,
            Some(format!("{HARNESS_CLOCK_DOMAIN}@{core_node}"))
        );
        harness.shutdown().await
    }

    /// A clock that closed gives no first tick: a run refuses it. A clock
    /// that ticked gives its first tick at once, and the wall clock needs none.
    #[tokio::test(start_paused = true)]
    async fn a_closed_clock_gives_no_first_tick_and_a_ticked_one_does() {
        let (clock, feed) = NodeClock::simulation();
        feed.tick(5);
        assert_eq!(first_tick(&clock).await, Ok(()));
        drop(feed);
        assert_eq!(
            first_tick(&clock).await,
            Err("the simulation clock closed".to_owned())
        );
        assert_eq!(first_tick(&NodeClock::wall()).await, Ok(()));
    }

    /// A simulation clock that gives no tick within [`CLOCK_STOP`] of wall
    /// time gives no first tick.
    #[tokio::test(start_paused = true)]
    async fn a_clock_with_no_tick_within_the_bound_gives_no_first_tick() {
        let (clock, _feed) = NodeClock::simulation();
        assert_eq!(
            first_tick(&clock).await,
            Err(format!(
                "the simulation clock gave no tick in {} s",
                CLOCK_STOP.as_secs()
            ))
        );
    }
}
