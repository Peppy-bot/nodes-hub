//! transform_server: holds a robot's tree of frames and answers lookups in it. See
//! README.md.

use peppygen::{NodeBuilder, Result};
use transform_server::setup;

fn main() -> Result<()> {
    tracing_subscriber::fmt().init();
    NodeBuilder::new().run(setup)
}
