//! The fleet the tests serve on the fleet mock of the harness, as the daemon
//! serves robot_leases' `changes`: it accepts each goal of the panel and
//! sends the listing that starts it, then the listing after each halt and
//! each clear, until the test ends the follow. The listing that starts a
//! follow after such an end waits for the test's word, so the panel stands
//! with no listing until then.

use std::sync::Arc;
use std::time::Duration;

use control_core::robot_leases::ChangeKind;
use peppygen::consumed_actions::fleet::changes::{
    FeedbackMessage, RobotLeasesChangesActionFeedbackMessageListing as Listing,
};
use peppygen::mock::deps::fleet;
use tokio::sync::{Notify, Semaphore, watch};

/// How long the mock waits for the next goal of the panel.
const IDLE: Duration = Duration::from_secs(3600);

/// The halt as the fleet keeps it: the client that halted the stack, and
/// the revision of the fleet, which each halt and each clear move on.
#[derive(Clone, Debug)]
struct Halt {
    by: Option<String>,
    revision: u64,
}

/// The fleet of a test. It serves the stack clear, and the listing of the
/// first follow at once.
pub struct ScriptedFleet {
    halt: watch::Sender<Halt>,
    ends: Arc<Notify>,
    listings: Arc<Semaphore>,
}

impl ScriptedFleet {
    /// Serves `mock`, the fleet mock of the harness.
    pub fn serve(mut mock: fleet::Mock) -> ScriptedFleet {
        let (halt, _) = watch::channel(Halt {
            by: None,
            revision: 1,
        });
        let ends = Arc::new(Notify::new());
        let listings = Arc::new(Semaphore::new(1));
        let (served, ending, listing) = (halt.clone(), ends.clone(), listings.clone());
        tokio::spawn(async move {
            while let Ok(pending) = mock.changes.next_goal(IDLE).await {
                let Ok(goal) = pending.accept().await else {
                    continue;
                };
                let Ok(permit) = listing.acquire().await else {
                    return;
                };
                permit.forget();
                let mut watched = served.subscribe();
                let mut change = ChangeKind::Listing;
                loop {
                    let feedback = feedback_of(change, &watched.borrow_and_update());
                    if goal.publish_feedback(&feedback).await.is_err() {
                        break;
                    }
                    tokio::select! {
                        _ = watched.changed() => {
                            change = match watched.borrow().by {
                                Some(_) => ChangeKind::HaltStart,
                                None => ChangeKind::HaltEnd,
                            };
                        }
                        () = ending.notified() => {
                            let _ = goal.complete().await;
                            break;
                        }
                        () = goal.cancel_signal() => break,
                    }
                }
            }
        });
        ScriptedFleet {
            halt,
            ends,
            listings,
        }
    }

    /// Halts the stack for the client `by`.
    pub fn halt(&self, by: &str) {
        self.change(Some(by.to_owned()));
    }

    /// Ends the halt.
    pub fn clear_halt(&self) {
        self.change(None);
    }

    /// Ends the follow that runs, as a daemon that ends the goal does.
    pub fn end_the_follow(&self) {
        self.ends.notify_one();
    }

    /// Gives the listing that starts the next follow.
    pub fn list_again(&self) {
        self.listings.add_permits(1);
    }

    fn change(&self, by: Option<String>) {
        self.halt.send_modify(|halt| {
            halt.by = by;
            halt.revision += 1;
        });
    }
}

/// The feedback of `change` whose listing gives `halt`, and nothing else.
fn feedback_of(change: ChangeKind, halt: &Halt) -> FeedbackMessage {
    FeedbackMessage {
        change: change.as_str().to_owned(),
        robot: String::new(),
        revision: halt.revision,
        listing: Listing {
            version: String::new(),
            core_node: String::new(),
            launcher: String::new(),
            halted: halt.by.is_some(),
            halted_by: halt.by.clone().unwrap_or_default(),
            robots: Vec::new(),
            leases: Vec::new(),
            options: Vec::new(),
            documents: Vec::new(),
            nodes: Vec::new(),
        },
    }
}
