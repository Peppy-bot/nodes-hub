//! The proximity readout ages on the instance's clock. Bound to a simulated
//! domain, it stands while the domain sends no tick, and the panel falls back to
//! n/a once the domain passed its window with no report.
//!
//! One booting test per binary: `limits::init_limits` is once-per-process.

mod helpers;

use std::time::{Duration, SystemTime};

use peppygen::consumed_topics::collision_status::collision_status;
use peppygen::fixtures::harness::Config;
use peppylib::testing::HarnessClock;

const PANEL_PORT: u16 = 18640;

/// The domain's first tick, which passes no simulated time.
const FIRST_TICK: Duration = Duration::from_secs(1_000);

/// The window of the readout, the tick that ends it, and the tick just before.
const WINDOW: Duration = Duration::from_millis(500);
const BEFORE_THE_END: Duration = Duration::from_millis(499);

/// The snapshots read while the domain sends no tick: at the panel's 10 Hz of the
/// machine's clock, twice the window.
const STANDING_SNAPSHOTS: usize = 10;

const SNAPSHOT_BUDGET: Duration = Duration::from_secs(10);

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_proximity_readout_ages_on_the_instances_clock() -> peppygen::Result<()> {
    let (harness, mocks) = helpers::start(Config {
        parameters: Some(helpers::test_parameters(PANEL_PORT)),
        clock: HarnessClock::Consumer,
        ..Config::default()
    })
    .await?;
    let tick_at = |passed: Duration| harness.clock.tick((FIRST_TICK + passed).as_nanos() as u64);
    tick_at(Duration::ZERO).await?;
    mocks
        .deps
        .collision_status
        .collision_status
        .publish(&collision_status::Message {
            timestamp: SystemTime::UNIX_EPOCH + FIRST_TICK,
            distance: 0.0123,
            link_a: "left_link4".to_string(),
            link_b: "right_link4".to_string(),
            throttled: false,
            stopped: false,
        })
        .await?;
    let mut ws = helpers::WsClient::connect(PANEL_PORT).await;
    ws.snapshot_until(SNAPSHOT_BUDGET, "the proximity reported", |s| {
        !s["proximity"].is_null()
    })
    .await;

    for passed in [Duration::ZERO, BEFORE_THE_END] {
        tick_at(passed).await?;
        for _ in 0..STANDING_SNAPSHOTS {
            let snapshot = ws
                .next_snapshot(SNAPSHOT_BUDGET, "a standing snapshot")
                .await;
            assert!(
                !snapshot["proximity"].is_null(),
                "the readout stands {passed:?} of simulated time after its report"
            );
        }
    }

    tick_at(WINDOW).await?;
    ws.snapshot_until(SNAPSHOT_BUDGET, "the readout at n/a", |s| {
        s["proximity"].is_null()
    })
    .await;

    harness.shutdown().await
}
