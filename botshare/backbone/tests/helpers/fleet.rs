//! The fleet of the rig's stack, on the harness's mock of the daemon target
//! `fleet`, by the rules of robot_leases.v1 that the base reads. The daemon
//! accepts each `changes` goal of the node. While it serves, a goal gives
//! the listing of the fleet as it stands and then each start and end of the
//! halt that the test heard; while it does not, it ends the goal that runs
//! and gives a goal it accepts nothing. It answers each check_move from how
//! the fleet stands, refused `halted` during a halt and allowed otherwise, or
//! with an error reply while it answers no check.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use peppygen::consumed_actions::fleet::changes::RobotLeasesChangesActionFeedbackMessageListing as Listing;
use peppygen::mock::deps::fleet;
use tokio::sync::watch;

/// How long a mock waits for the next request of the node.
const IDLE: Duration = Duration::from_secs(3600);

/// Why the daemon ends a follow, and fails a check, while it does not serve.
const RESTARTING: &str = "the daemon restarts";

/// How the scripted fleet stands.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FleetState {
    /// Who halted the stack, while it is halted.
    pub halted_by: Option<String>,
    /// The revision of the fleet, which each change moves on.
    pub revision: u64,
    /// Whether the daemon serves `changes`.
    pub serving: bool,
    /// Whether the daemon answers check_move.
    pub answers_checks: bool,
}

impl FleetState {
    /// A daemon that serves the fleet at `revision`, the stack not halted.
    pub fn serving_at(revision: u64) -> Self {
        Self {
            halted_by: None,
            revision,
            serving: true,
            answers_checks: true,
        }
    }

    /// A daemon that serves the fleet at revision 1, the stack halted by
    /// `by`.
    pub fn halted_by(by: &str) -> Self {
        Self {
            halted_by: Some(by.to_owned()),
            ..Self::serving_at(1)
        }
    }

    /// A daemon that gives a follow nothing until the test serves it.
    pub fn silent() -> Self {
        Self {
            serving: false,
            ..Self::serving_at(1)
        }
    }
}

/// The feedback of a follow that gives `change` of the fleet standing as
/// `state` after it.
fn feedback(change: &str, state: &FleetState) -> fleet::changes::FeedbackMessage {
    fleet::changes::FeedbackMessage {
        change: change.to_owned(),
        robot: String::new(),
        revision: state.revision,
        listing: Listing {
            version: "unknown".to_owned(),
            core_node: "core".to_owned(),
            launcher: "tests".to_owned(),
            halted: state.halted_by.is_some(),
            halted_by: state.halted_by.clone().unwrap_or_default(),
            robots: Vec::new(),
            leases: Vec::new(),
            options: Vec::new(),
            documents: Vec::new(),
            nodes: Vec::new(),
        },
    }
}

/// The answer of check_move while the fleet stands as `state`.
fn move_check(state: &FleetState) -> fleet::check_move::ResponseData {
    let refusal = state.halted_by.as_ref().map(|by| {
        peppygen::consumed_services::fleet::check_move::ResponseDataRefusal {
            failure_kind: "halted".to_owned(),
            message: format!("the stack is halted by {by}"),
        }
    });
    fleet::check_move::ResponseData::new(refusal, state.revision)
}

/// Gives `goal` the fleet as `watched` holds it: once the daemon serves, the
/// listing, then the start or the end of the halt at each change the test
/// heard, until the node cancels the goal or the daemon stops serving, which
/// ends it.
async fn give_changes(goal: fleet::changes::ActiveGoal, mut watched: watch::Receiver<FleetState>) {
    let listed = tokio::select! {
        () = goal.cancel_signal() => return,
        served = watched.wait_for(|state| state.serving) => match served {
            Ok(state) => state.clone(),
            Err(_) => return,
        },
    };
    if goal
        .publish_feedback(&feedback("listing", &listed))
        .await
        .is_err()
    {
        return;
    }
    let mut halted = listed.halted_by.is_some();
    loop {
        tokio::select! {
            () = goal.cancel_signal() => return,
            changed = watched.changed() => if changed.is_err() {
                return;
            },
        }
        let now = watched.borrow_and_update().clone();
        if !now.serving {
            let _ = goal
                .fail(fleet::changes::FailureKind::AttemptFailed, RESTARTING)
                .await;
            return;
        }
        if now.halted_by.is_some() == halted {
            continue;
        }
        halted = now.halted_by.is_some();
        let change = if halted { "halt_start" } else { "halt_end" };
        if goal
            .publish_feedback(&feedback(change, &now))
            .await
            .is_err()
        {
            return;
        }
    }
}

/// The scripted fleet, which the test halts, clears, and loses and serves
/// again as a restarted daemon.
pub struct ScriptedFleet {
    state: watch::Sender<FleetState>,
    /// The instance each check_move named, in order.
    checks: Arc<Mutex<Vec<Option<String>>>>,
}

impl ScriptedFleet {
    /// Serves `mock` for a fleet that stands as `state`.
    pub fn serve(mock: fleet::Mock, state: FleetState) -> Self {
        let (state, _) = watch::channel(state);
        let checks = Arc::new(Mutex::new(Vec::new()));
        let fleet::Mock {
            check_move,
            mut changes,
            ..
        } = mock;
        {
            let (state, checks) = (state.subscribe(), checks.clone());
            tokio::spawn(async move {
                while let Ok((request, responder)) = check_move.next_request(IDLE).await {
                    checks.lock().unwrap().push(request.instance);
                    let now = state.borrow().clone();
                    let _ = match now.answers_checks {
                        true => responder.respond(move_check(&now)).await,
                        false => {
                            responder
                                .respond_failure(
                                    fleet::check_move::FailureKind::AttemptFailed,
                                    RESTARTING,
                                )
                                .await
                        }
                    };
                }
            });
        }
        {
            let state = state.clone();
            tokio::spawn(async move {
                while let Ok(pending) = changes.next_goal(IDLE).await {
                    if let Ok(goal) = pending.accept().await {
                        tokio::spawn(give_changes(goal, state.subscribe()));
                    }
                }
            });
        }
        Self { state, checks }
    }

    /// Changes the fleet by `change` at its next revision, which each
    /// follow gives.
    fn change(&self, change: impl FnOnce(&mut FleetState)) {
        self.state.send_modify(|state| {
            change(state);
            state.revision += 1;
        });
    }

    /// Changes the fleet by `change` at its next revision, which check_move
    /// answers from at once and no follow gives until
    /// [`ScriptedFleet::give_unheard`].
    fn change_unheard(&self, change: impl FnOnce(&mut FleetState)) {
        self.state.send_if_modified(|state| {
            change(state);
            state.revision += 1;
            false
        });
    }

    /// Halts the stack for `by`.
    pub fn halt(&self, by: &str) {
        self.change(|state| state.halted_by = Some(by.to_owned()));
    }

    /// Ends the halt.
    pub fn clear_halt(&self) {
        self.change(|state| state.halted_by = None);
    }

    /// Ends the halt, which no follow gives yet.
    pub fn clear_halt_unheard(&self) {
        self.change_unheard(|state| state.halted_by = None);
    }

    /// Each follow gives how the fleet stands now.
    pub fn give_unheard(&self) {
        self.state.send_modify(|_| {});
    }

    /// The daemon stops serving: it ends the follow that runs and gives the
    /// next one nothing.
    pub fn lose_feed(&self) {
        self.state.send_modify(|state| state.serving = false);
    }

    /// The daemon serves again, its revisions started over at `revision`, as
    /// a restarted daemon's do.
    pub fn serve_from(&self, revision: u64) {
        self.state.send_modify(|state| {
            state.serving = true;
            state.revision = revision;
        });
    }

    /// The daemon answers each check_move from now on when `answers`, and
    /// gives an error reply to each when not.
    pub fn answer_checks(&self, answers: bool) {
        self.state.send_if_modified(|state| {
            state.answers_checks = answers;
            false
        });
    }

    /// The instance each check_move named so far, in order.
    pub fn checks(&self) -> Vec<Option<String>> {
        self.checks.lock().unwrap().clone()
    }
}
