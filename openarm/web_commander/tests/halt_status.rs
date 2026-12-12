//! The halt of the stack on the panel's status line, over the panel's
//! WebSocket, against control_core's scripted fleet: the line says that the
//! panel has no fleet listing until the fleet answers, shows the halt above
//! the status while the stack is halted and nothing more once it is clear,
//! reads the halt through the follow the panel starts after a lost one, and
//! says again that the panel has no fleet listing once the fleet's server
//! ends, as a daemon that goes away.
//!
//! One booting test per binary: `limits::init_limits` is once-per-process.

mod helpers;

use std::time::Duration;

use control_core::halt::halt_reason;
use control_core::test_support::fleet::ScriptedFleet;
use peppygen::fixtures::harness::Config;

const PANEL_PORT: u16 = 18639;

/// How long a test waits for the status line it expects, and for the
/// panel's next follow.
const BUDGET: Duration = Duration::from_secs(20);

/// The status of a panel nothing has happened on.
const READY: &str = "ready";

/// The client that halts the stack.
const BY: &str = "mcp_inst";

/// What the line says above the status while the panel has no fleet listing.
const NO_LISTING: &str =
    "the panel has no fleet listing to tell whether the stack is halted: run peppy fleet list";

/// Reads snapshots until the status line reads `line`.
async fn status_until(ws: &mut helpers::WsClient, what: &str, line: &str) {
    ws.snapshot_until(BUDGET, what, |s| s["status"] == line)
        .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_status_line_shows_the_halt_while_the_stack_is_halted() -> peppygen::Result<()> {
    let (harness, mocks) = helpers::start(Config {
        parameters: Some(helpers::test_parameters(PANEL_PORT)),
        ..Config::default()
    })
    .await?;
    let mut ws = helpers::WsClient::connect(PANEL_PORT).await;
    let halted = format!("{}\n{READY}", halt_reason(BY));
    let no_listing = format!("{NO_LISTING}\n{READY}");

    status_until(&mut ws, "the panel before the fleet answers", &no_listing).await;
    let fleet = ScriptedFleet::open(helpers::ROBOT);
    let server = control_core::serve_fleet_changes!(mocks.deps.fleet.changes, &fleet);
    status_until(&mut ws, "the clear listing", READY).await;
    fleet.halt(BY);
    status_until(&mut ws, "the halt", &halted).await;
    fleet.clear_halt();
    status_until(&mut ws, "the clear", READY).await;

    // The feed holds the halt back from the follow it loses, so the halt
    // reaches the panel through the follow the panel starts next.
    fleet.hold_feed();
    fleet.halt(BY);
    fleet.lose_follow();
    tokio::time::timeout(BUDGET, fleet.followed(2))
        .await
        .expect("the panel follows the fleet again");
    fleet.release_feed();
    status_until(&mut ws, "the halt on the next follow", &halted).await;
    fleet.clear_halt();
    status_until(&mut ws, "the clear on the next follow", READY).await;

    server.abort();
    status_until(&mut ws, "the end of the fleet's server", &no_listing).await;

    harness.shutdown().await
}
