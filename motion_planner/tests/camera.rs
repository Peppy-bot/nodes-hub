//! The depth camera placed by the robot's tree at the stamp of each depth frame, by the
//! frame its header names: a frame whose camera transform has not arrived waits for it, up
//! to lookup_timeout_s of the node's clock, the simulation clock in a simulation, and one
//! the tree cannot place once the wait runs out is skipped, naming the lookup's failure
//! kind, unknown_frame for a frame the tree does not hold. The
//! geometry's depth_to_color pose parses as every pose of the contracts does, and depths it
//! reports that make no clipping planes are refused, naming them.

use chain_kinematics::nalgebra::Isometry3;
use motion_planner::node::NO_DEPTH_FRAME;
use peppygen::Parameters;
use peppygen::fixtures::harness::{Config, Harness, Mocks};
use peppylib::testing::HarnessClock;

mod common;
use common::{
    ALIGNED, CAMERA_FRAME, HEIGHT, RENDERED_DEPTHS_M, TIMEOUT, WIDTH, arms, at_ms, camera_rig,
    check, describe_camera_reporting, describe_camera_with_depth_turned, facing_the_robot,
    fix_frame, left_path, left_ready, move_the_camera, parameters, publish_arms, publish_frame,
    refused_naming, right_ready, robot_frame, start, wait_for_the_arms,
};

const NANOS_PER_SECOND: u64 = 1_000_000_000;

/// How long (s) a depth frame waits for the robot's tree on the node's clock in the test of
/// the simulation clock: past every wait of the test on the machine's clock.
const SIMULATED_LOOKUP_TIMEOUT_S: u32 = 600;

/// The node over the harness with the depth camera linked and its description
/// scripted, a depth frame waiting up to `lookup_timeout_s` for the robot's tree, and the
/// arms measured standing at 0 ms and at 100 ms.
async fn started_waiting_up_to(lookup_timeout_s: f64) -> peppygen::Result<(Harness, Mocks)> {
    started_with_depth_turned(lookup_timeout_s, [0.0, 0.0, 0.0, 1.0]).await
}

/// `started_waiting_up_to`, the geometry turning the depth optical frame by `orientation` in
/// the color one.
async fn started_with_depth_turned(
    lookup_timeout_s: f64,
    orientation: [f64; 4],
) -> peppygen::Result<(Harness, Mocks)> {
    started_on(HarnessClock::Wall, lookup_timeout_s, orientation).await
}

/// `started_with_depth_turned`, the node on the clock `clock`.
async fn started_on(
    clock: HarnessClock,
    lookup_timeout_s: f64,
    orientation: [f64; 4],
) -> peppygen::Result<(Harness, Mocks)> {
    let (harness, mocks) = start(Config {
        clock,
        ..camera_rig(Parameters {
            lookup_timeout_s,
            ..parameters()
        })
    })
    .await?;
    describe_camera_with_depth_turned(&mocks, ALIGNED, orientation)?;
    let stand = arms(left_ready(), right_ready());
    publish_arms(&mocks, at_ms(0), &stand).await?;
    publish_arms(&mocks, at_ms(100), &stand).await?;
    Ok((harness, mocks))
}

/// A depth frame of nothing in view.
fn nothing() -> Vec<Option<[f64; 3]>> {
    vec![None; (WIDTH * HEIGHT) as usize]
}

// A camera the tree moves is placed at the frame's stamp: the frame of 100 ms waits while
// the tree holds the camera at 0 ms alone, and the map takes it once the camera's transform
// of 100 ms arrives.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_depth_frame_waits_for_the_tree_to_place_its_camera() -> peppygen::Result<()> {
    let (harness, mocks) = started_waiting_up_to(TIMEOUT.as_secs_f64()).await?;
    let camera = facing_the_robot();
    move_the_camera(&mocks, at_ms(0), &camera).await?;
    publish_frame(&mocks, at_ms(100), &nothing(), ALIGNED).await?;
    let waiting = check(&harness, &left_path(None, &[left_ready()]))
        .await
        .expect_err("the frame waits for the camera's transform of 100 ms");
    assert!(waiting.message.starts_with(NO_DEPTH_FRAME), "{waiting}");

    move_the_camera(&mocks, at_ms(100), &camera).await?;
    let taken = wait_for_the_arms(&harness, left_ready()).await;
    assert_eq!(taken.map_stamp, Some(at_ms(100)));
    harness.shutdown().await
}

// The geometry's depth_to_color pose parses as each pose of the contracts does: an orientation
// [0, 0, 0, 1.001], whose squared norm lies 0.002 from 1, within the 0.01 tf2 takes, is taken
// normalized, and the map takes the camera's frames.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_depth_pose_takes_an_orientation_tf2_takes() -> peppygen::Result<()> {
    let (harness, mocks) =
        started_with_depth_turned(TIMEOUT.as_secs_f64(), [0.0, 0.0, 0.0, 1.001]).await?;
    move_the_camera(&mocks, at_ms(100), &facing_the_robot()).await?;
    publish_frame(&mocks, at_ms(100), &nothing(), ALIGNED).await?;
    let taken = wait_for_the_arms(&harness, left_ready()).await;
    assert_eq!(taken.map_stamp, Some(at_ms(100)));
    harness.shutdown().await
}

// With no wait, a frame the tree cannot place at its stamp is skipped, and the refusal of
// a check names the lookup's failure.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_depth_frame_the_tree_cannot_place_is_skipped_naming_the_failure() -> peppygen::Result<()>
{
    let (harness, mocks) = started_waiting_up_to(0.0).await?;
    move_the_camera(&mocks, at_ms(0), &facing_the_robot()).await?;
    publish_frame(&mocks, at_ms(100), &nothing(), ALIGNED).await?;
    let skipped = refused_naming(
        &harness,
        &format!(
            "a depth frame was skipped: the robot's tree places no frame {CAMERA_FRAME} in {} \
             at its stamp: extrapolation: ",
            robot_frame()
        ),
    )
    .await;
    assert!(
        skipped
            .message
            .contains(&format!("{} -> {CAMERA_FRAME}", robot_frame())),
        "{skipped}"
    );
    harness.shutdown().await
}

// A frame whose header names a frame the robot's tree does not hold is dropped, its skip
// naming unknown_frame, as a consumer places a picture by the frame it names.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_depth_frame_in_a_frame_the_tree_does_not_hold_is_dropped_as_unknown_frame()
-> peppygen::Result<()> {
    let (harness, mocks) = started_waiting_up_to(0.0).await?;
    fix_frame(&mocks, &robot_frame(), "table", &Isometry3::identity()).await?;
    publish_frame(&mocks, at_ms(100), &nothing(), ALIGNED).await?;
    refused_naming(
        &harness,
        &format!(
            "a depth frame was skipped: the robot's tree places no frame {CAMERA_FRAME} in {} \
             at its stamp: unknown_frame: no transform of the tree names the frame \
             {CAMERA_FRAME}",
            robot_frame()
        ),
    )
    .await;
    harness.shutdown().await
}

// On the simulation clock, a frame whose header names a frame the robot's tree does not
// hold waits up to lookup_timeout_s of that clock, which each tick runs past, and is then
// dropped as unknown_frame.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_depth_frames_wait_for_the_tree_ends_once_the_simulation_clock_passes_lookup_timeout_s()
-> peppygen::Result<()> {
    let (harness, mocks) = started_on(
        HarnessClock::Consumer,
        f64::from(SIMULATED_LOOKUP_TIMEOUT_S),
        [0.0, 0.0, 0.0, 1.0],
    )
    .await?;
    let mut now_s = 1_000;
    harness.clock.tick(now_s * NANOS_PER_SECOND).await?;
    fix_frame(&mocks, &robot_frame(), "table", &Isometry3::identity()).await?;
    publish_frame(&mocks, at_ms(100), &nothing(), ALIGNED).await?;
    let skipped = format!(
        "a depth frame was skipped: the robot's tree places no frame {CAMERA_FRAME} in {} at \
         its stamp: unknown_frame",
        robot_frame()
    );
    {
        let refused = refused_naming(&harness, &skipped);
        tokio::pin!(refused);
        loop {
            now_s += u64::from(SIMULATED_LOOKUP_TIMEOUT_S);
            tokio::select! {
                _ = &mut refused => break,
                ticked = harness.clock.tick(now_s * NANOS_PER_SECOND) => ticked?,
            }
        }
    }
    harness.shutdown().await
}

// The depths a camera reports set the mesh filter's clipping planes: a camera whose least
// depth is below 0 or lies at its most, or whose most depth lies at or short of the near
// plane, 1 cm from the lens at the nearest, is described again a second later, and the
// refusal of a check names the answer and its values. Each ask the node makes while the
// test waits, one a second, takes a scripted answer.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn depths_that_make_no_clipping_planes_are_refused_naming_them() -> peppygen::Result<()> {
    let most = RENDERED_DEPTHS_M[1];
    for (depths, named) in [
        (
            [-0.001, most],
            "min_depth_m is -0.001; it is a finite number of 0 or more".to_string(),
        ),
        (
            [most, most],
            format!(
                "the least depth, {most} m, lies at or past the most, {most} m: give a least \
                 depth below the most"
            ),
        ),
        (
            [0.0, 0.01],
            "the near clipping plane, 0.01 m, lies at or past the far one, 0.01 m: give a near \
             plane nearer than the far one"
                .to_string(),
        ),
    ] {
        let (harness, mocks) = start(camera_rig(parameters())).await?;
        for _ in 0..TIMEOUT.as_secs() {
            describe_camera_reporting(&mocks, depths)?;
        }
        publish_arms(&mocks, at_ms(0), &arms(left_ready(), right_ready())).await?;
        refused_naming(
            &harness,
            &format!("the depth camera: get_depth_intrinsics: {named}; asking again"),
        )
        .await;
        harness.shutdown().await?;
    }
    Ok(())
}
