//! The node boots on the harness's simulated clock with one surface, a
//! scripted fleet and one robot, alpha (`common`). Before the clock's first
//! tick it offers alpha and streams the left hand's pose to alpha's arm;
//! the opening, which goes at the time of the node's clock, reaches alpha's
//! gripper at the time of the first tick. The clock is the process's own,
//! so this test runs in its own binary.

mod common;

use std::time::{Duration, SystemTime};

use common::{Rig, TARGET_AT, next_pose, offered_with, start, stream_targets};
use peppylib::testing::HarnessClock;
use tokio::time::timeout;

/// The time of the clock's first tick, in ns since the Unix epoch.
const FIRST_TICK_NS: u64 = 1_000_000_000_000;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn before_the_clocks_first_tick_the_pose_streams_and_the_opening_waits_for_it()
-> peppygen::Result<()> {
    let Rig {
        mut harness,
        surface,
        mut arm,
        mut gripper,
        ..
    } = start(HarnessClock::Consumer, 0, Vec::new()).await?;
    offered_with(&mut harness, None).await?;
    let _streaming = stream_targets(surface, TARGET_AT);
    let pose = next_pose(&mut arm.pose_setpoints).await?;
    assert_eq!(pose.position, TARGET_AT);

    harness.clock.tick(FIRST_TICK_NS).await?;
    let opening = timeout(common::BUDGET, gripper.gripper_setpoints.next())
        .await
        .expect("the opening reaches alpha's gripper")?
        .expect("the gripper's subscription is open");
    let ticked = SystemTime::UNIX_EPOCH + Duration::from_nanos(FIRST_TICK_NS);
    assert!(
        opening.timestamp >= ticked && opening.timestamp < ticked + Duration::from_secs(1000),
        "the opening goes at the time of the simulated clock: {:?}",
        opening.timestamp
    );
    Ok(())
}
