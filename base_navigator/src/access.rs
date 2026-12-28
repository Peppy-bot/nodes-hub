//! Whether the navigator may drive the base: its write access of drive_link
//! comes with its link to the base, and ends when the base's node ends or an
//! operator frees the base. The checks of a goal and each step of the goal in
//! flight read the watch that [`run_listener`] keeps.

use std::sync::Arc;

use peppygen::write_access::base;
use peppygen::{NodeRunner, Result};
use tokio::sync::watch;
use tracing::{info, warn};

use crate::lockstep::{Report, Reporter};

/// What a caller reads of a goal that the navigator cannot drive.
pub const NO_WRITE_ACCESS: &str = "the navigator has no write access to the base: the base's node \
     does not run, or an operator freed the base with `peppy node free`. The navigator gets it \
     back when the base's node starts again, and after `peppy node free` once the navigator \
     itself starts again";

/// Keep `access` until the node stops, and report each change to `reporter`.
pub async fn run_listener(
    runner: Arc<NodeRunner>,
    access: watch::Sender<bool>,
    reporter: Reporter,
) -> Result<()> {
    let device = base::bound_producer(&runner);
    let tell = |held| {
        access.send_replace(held);
        reporter.report(|| Report::WriteAccess(held));
    };
    while base::wait_linked(&runner, device).await? {
        info!("the navigator has the write access to the base");
        tell(true);
        if !base::wait_unlinked(&runner, device).await? {
            break;
        }
        warn!("{NO_WRITE_ACCESS}");
        tell(false);
    }
    Ok(())
}
