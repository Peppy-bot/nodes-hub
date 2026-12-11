//! Bringup gate: before it exposes actions or streams, the backbone waits for
//! the launcher-bound robot_initializer, so it never commands an arm whose
//! driver has not finished coming up, and for its first fleet listing, so it
//! moves no limb before it reads whether the stack is halted.

use std::sync::Arc;
use std::time::Duration;

use control_core::asking::ask_until_ready;
use control_core::halt::HaltGate;
use peppygen::NodeRunner;
use peppygen::consumed_services::robot_init::is_ready as robot_init_is_ready;
use peppylib::runtime::CancellationToken;
use tracing::info;

const SERVICE_TIMEOUT: Duration = Duration::from_secs(5);

/// Wait until the launcher-bound robot_initializer reports ready
/// ([`ask_until_ready`]), so the backbone can expose its own actions; false
/// once the node is cancelled first. Left/right arm and gripper identity is
/// launcher-pinned via link_ids, so no runtime discovery is needed.
pub async fn wait_until_ready(runner: &Arc<NodeRunner>) -> bool {
    let asker = runner.clone();
    let ready = ask_until_ready(
        "robot_init is_ready",
        runner.cancellation_token().cancelled(),
        async move || {
            robot_init_is_ready::poll(
                &asker,
                robot_init_is_ready::bound_producer(&asker),
                SERVICE_TIMEOUT,
            )
            .await
            .map(|response| response.data.ready)
        },
    )
    .await;
    if ready {
        info!("robot_initializer reported ready");
    }
    ready
}

/// Runs `start` once `gate` has its first fleet listing, halted or not, so
/// the backbone serves nothing before it, and gives what `start` gives;
/// `None`, with `start` not run, once `token` is cancelled first.
pub async fn once_listed<T>(
    token: &CancellationToken,
    gate: &HaltGate,
    start: impl FnOnce() -> T,
) -> Option<T> {
    tokio::select! {
        biased;
        () = token.cancelled() => None,
        () = gate.first_listing() => {
            info!("the fleet listed");
            Some(start())
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    use control_core::halt::{FeedEvent, HaltReading};

    use super::*;

    /// A start of the servers that marks `started`.
    fn marking(started: &Arc<AtomicBool>) -> impl FnOnce() + use<> {
        let started = started.clone();
        move || started.store(true, Ordering::SeqCst)
    }

    #[tokio::test]
    async fn the_servers_start_at_the_first_listing_and_not_before() {
        let (token, gate) = (CancellationToken::new(), HaltGate::default());
        let started = Arc::new(AtomicBool::new(false));
        let starting = tokio::spawn({
            let (token, gate, start) = (token.clone(), gate.clone(), marking(&started));
            async move { once_listed(&token, &gate, start).await }
        });
        tokio::task::yield_now().await;
        let _ = gate.follow(FeedEvent::Lost);
        tokio::task::yield_now().await;
        assert!(
            !starting.is_finished() && !started.load(Ordering::SeqCst),
            "a loss of the feed before the first listing starts nothing"
        );
        let _ = gate.follow(FeedEvent::Listing(HaltReading {
            revision: 1,
            halted_by: Some("peppy-cli".to_owned()),
        }));
        assert_eq!(starting.await.expect("the start runs"), Some(()));
        assert!(
            started.load(Ordering::SeqCst),
            "a listing of a halted stack starts the servers too: they refuse the goals"
        );
    }

    #[tokio::test]
    async fn a_node_that_stops_before_its_first_listing_starts_nothing() {
        let (token, gate) = (CancellationToken::new(), HaltGate::default());
        let started = Arc::new(AtomicBool::new(false));
        token.cancel();
        assert_eq!(once_listed(&token, &gate, marking(&started)).await, None);
        assert!(!started.load(Ordering::SeqCst));
    }
}
