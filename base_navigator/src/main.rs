//! Binary entry point for the base navigator: tracing, then hand the
//! library's [`base_navigator::setup`] to the node runtime. All node logic
//! lives in the library so the harness tests boot the same entry point
//! in-process.

#![forbid(unsafe_code)]

fn main() -> peppygen::Result<()> {
    tracing_subscriber::fmt()
        .with_max_level(tracing::Level::INFO)
        .init();
    peppygen::NodeBuilder::new().run(base_navigator::setup)
}
