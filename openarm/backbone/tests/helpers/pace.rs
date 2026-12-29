//! The pace of a node under test and of the followers the test plays: the
//! node's clock goes on only once each follower's report has reached the node.
//! So no follower goes silent on that clock, however long a busy machine holds
//! up a task of the test or a message on its way.

use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

use peppygen::NodeRunner;
use peppygen::fixtures::harness::Harness;
use peppylib::testing::{HarnessClock, MockClock};
use tokio::sync::{mpsc, oneshot};
use tokio::time::MissedTickBehavior;

/// How often a follower reports, on the node's clock: well inside the
/// follower stale limit, faster than the control cycle.
pub const STATE_PUMP_PERIOD: Duration = Duration::from_millis(10);

/// One follower's turn to report. The node's clock goes on once every follower
/// has dropped its turn.
pub struct Turn {
    /// The node's time, which the follower measures its state at.
    pub at: SystemTime,
    /// The node's control period on a clock that waits for the followers.
    control_period: Option<Duration>,
    _taken: oneshot::Sender<()>,
}

impl Turn {
    /// Whether the node, which streams a setpoint to the follower on each
    /// control step, sent one after that of `newest` by the time of this turn.
    pub fn awaits_a_setpoint_after(&self, newest: Option<SystemTime>) -> bool {
        self.control_period
            .zip(newest)
            .is_some_and(|(period, newest)| newest + period <= self.at)
    }
}

/// The turns of the followers of one node.
#[derive(Clone)]
pub struct Pace {
    node: Arc<NodeRunner>,
    followers: Arc<Mutex<Vec<mpsc::UnboundedSender<Turn>>>>,
}

impl Pace {
    /// The pace of the node under `harness`, which gives no turn until it is
    /// kept ([`Self::keep`]).
    pub fn of(harness: &Harness) -> Self {
        Self {
            node: harness.node_runner().clone(),
            followers: Arc::default(),
        }
    }

    /// The node under test. A subscription of its own to a follower's states
    /// shows when each of them has reached it.
    pub fn node(&self) -> &NodeRunner {
        &self.node
    }

    /// The turns of one more follower, from the next one on.
    pub fn join(&self) -> mpsc::UnboundedReceiver<Turn> {
        let (turns, taken) = mpsc::unbounded_channel();
        self.followers
            .lock()
            .expect("no panic while joining")
            .push(turns);
        taken
    }

    /// Waits until each follower has taken a turn that starts after this call.
    /// An arm's follower then has each setpoint that the node sent before it. A
    /// goal's result and a setpoint reach the test over links of their own, so
    /// without the wait the result can come first.
    pub async fn catch_up(&self) {
        let mut turns = self.join();
        for _ in 0..2 {
            turns.recv().await.expect("the pace is kept");
        }
    }

    /// Gives the followers their turns every [`STATE_PUMP_PERIOD`], for as
    /// long as the test runs. The node of `harness`, whose control loop runs
    /// at `control_rate_hz`, reads `clock`: a simulated one
    /// ([`HarnessClock::Consumer`]) goes on by that period between two turns
    /// and never runs ahead of the machine's clock.
    pub async fn keep(
        &self,
        harness: &mut Harness,
        clock: HarnessClock,
        control_rate_hz: u32,
    ) -> peppygen::Result<()> {
        let simulated = if clock == HarnessClock::Consumer {
            let idle = MockClock::start(
                harness.session(),
                "no-core-node",
                "no-clock",
                HarnessClock::Publisher,
            )
            .await?;
            Some(std::mem::replace(&mut harness.clock, idle))
        } else {
            None
        };
        // A node refuses a rate of 0 and sends no setpoint.
        let control_period = Duration::from_secs(1).checked_div(control_rate_hz);
        let pace = self.clone();
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(STATE_PUMP_PERIOD);
            ticker.set_missed_tick_behavior(MissedTickBehavior::Delay);
            let Some(clock) = simulated else {
                loop {
                    ticker.tick().await;
                    pace.give_turns(SystemTime::now(), None).await;
                }
            };
            let mut at = SystemTime::now();
            loop {
                ticker.tick().await;
                if let Err(e) = clock.tick(nanos(at)).await {
                    eprintln!("the clock of the node under test stands still: {e}");
                    return;
                }
                pace.give_turns(at, control_period).await;
                at += STATE_PUMP_PERIOD;
            }
        });
        Ok(())
    }

    /// Gives each follower its turn at `at`, and returns once each has taken
    /// it.
    async fn give_turns(&self, at: SystemTime, control_period: Option<Duration>) {
        let followers = self
            .followers
            .lock()
            .expect("no panic while joining")
            .clone();
        let given: Vec<_> = followers
            .iter()
            .map(|follower| {
                let (taken, done) = oneshot::channel();
                let turn = Turn {
                    at,
                    control_period,
                    _taken: taken,
                };
                // A follower that has ended drops its turn at once.
                let _ = follower.send(turn);
                done
            })
            .collect();
        for done in given {
            let _ = done.await;
        }
    }
}

/// `at` in nanoseconds since the epoch, as the clock's ticks carry it.
pub fn nanos(at: SystemTime) -> u64 {
    let since_epoch = at
        .duration_since(SystemTime::UNIX_EPOCH)
        .expect("a time after the epoch");
    u64::try_from(since_epoch.as_nanos()).expect("a time within u64 nanoseconds")
}

/// The publisher of a follower's states, with the pace the follower reports
/// at.
pub struct Paced<Publisher> {
    pub publisher: Publisher,
    pub pace: Pace,
}
