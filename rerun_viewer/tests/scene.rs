//! The planning scene over the wire: each read that differs from the one before is
//! drawn, and its changes are logged; the reads step on the machine's clock while a
//! simulation's clock stands still.

mod common;

use common::{
    ODOM_FRAME, ROBOT_FRAME, TIMEOUT, bound, drew_at, free_lime, held_lime, hold_the_robot_frame,
    logged, right_arm, scene, start,
};
use peppygen::Parameters;
use peppygen::fixtures::harness::Config;
use peppylib::testing::HarnessClock;
use rerun_viewer::config::default_parameters;
use rerun_viewer::draw::scene::CHANGES_PATH;
use rerun_viewer::drawn::Drawn;

// The scene is read on the machine's clock: at once, and again one scene_poll_hz period of
// wall time later, while the simulation's clock stands at its first tick.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_scene_is_read_on_wall_time_while_the_simulation_clock_stands_still()
-> Result<(), String> {
    let config = Config {
        clock: HarnessClock::Consumer,
        ..bound(
            &["motion_planning"],
            Parameters {
                scene_poll_hz: 10.0,
                ..default_parameters()
            },
        )
    };
    let (harness, mocks, _canvas) = start(config).await?;
    harness
        .clock
        .tick(1_000_000_000_000)
        .await
        .map_err(|e| e.to_string())?;
    let planner = mocks
        .deps
        .motion_planning
        .as_ref()
        .expect("the planner is linked");
    planner
        .describe_arms
        .next_request(TIMEOUT)
        .await
        .map_err(|e| e.to_string())?
        .respond(right_arm())
        .await
        .map_err(|e| e.to_string())?;
    for _ in 0..2 {
        planner
            .get_planning_scene
            .next_request(TIMEOUT)
            .await
            .map_err(|e| e.to_string())?
            .respond(scene(vec![], vec![]))
            .await
            .map_err(|e| e.to_string())?;
    }
    harness.shutdown().await.map_err(|e| e.to_string())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_lime_is_added_then_attached_to_the_right_arm() -> Result<(), String> {
    let (harness, mocks, canvas) = start(bound(&["motion_planning"], default_parameters())).await?;
    let planner = mocks
        .deps
        .motion_planning
        .as_ref()
        .expect("the planner is linked");
    planner
        .describe_arms
        .next_request(TIMEOUT)
        .await
        .map_err(|e| e.to_string())?
        .respond(right_arm())
        .await
        .map_err(|e| e.to_string())?;
    planner
        .get_planning_scene
        .next_request(TIMEOUT)
        .await
        .map_err(|e| e.to_string())?
        .respond(scene(vec![free_lime([0.4, -0.2, 0.1])], vec![]))
        .await
        .map_err(|e| e.to_string())?;
    canvas
        .wait_until(TIMEOUT, "the free lime", |drawn| {
            drew_at(drawn, "world/scene/shells/brain/lime_1/shell_0_sphere")
        })
        .await?;
    let Drawn::Shape { shape, look, .. } =
        &canvas.at("world/scene/shells/brain/lime_1/shell_0_sphere")[0]
    else {
        panic!("the shell is a shape")
    };
    assert!(look.wireframe);
    assert_eq!(shape.pose.position(), [0.4, -0.2, 0.1]);
    planner
        .get_planning_scene
        .next_request(TIMEOUT)
        .await
        .map_err(|e| e.to_string())?
        .respond(scene(vec![], vec![held_lime()]))
        .await
        .map_err(|e| e.to_string())?;
    canvas
        .wait_until(TIMEOUT, "the attach", |drawn| {
            drawn.iter().any(|call| {
                matches!(call, Drawn::LogLine { line, .. }
                    if line == "attached brain/lime_1 to openarm_right_tcp")
            })
        })
        .await?;
    assert_eq!(
        canvas.log_lines(CHANGES_PATH),
        [
            "added brain/lime_1",
            "attached brain/lime_1 to openarm_right_tcp"
        ]
    );
    let Drawn::Shape { shape, .. } =
        &canvas.at("world/arms/right_arm/grasp/attached/brain/lime_1/shape_0_sphere")[0]
    else {
        panic!("the carried lime is a shape")
    };
    assert_eq!(
        shape.pose.position(),
        [0.0, 0.0, 0.05],
        "in the grasp link's frame"
    );
    assert!(matches!(
        &canvas.at("world/scene/objects/brain/lime_1/shape_0_sphere")[..],
        [Drawn::Shape { .. }, Drawn::Clear { .. }]
    ));
    harness.shutdown().await.map_err(|e| e.to_string())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_unchanged_scene_is_drawn_again_and_logs_nothing() -> Result<(), String> {
    let (harness, mocks, canvas) = start(bound(&["motion_planning"], default_parameters())).await?;
    let planner = mocks
        .deps
        .motion_planning
        .as_ref()
        .expect("the planner is linked");
    planner
        .describe_arms
        .next_request(TIMEOUT)
        .await
        .map_err(|e| e.to_string())?
        .respond(right_arm())
        .await
        .map_err(|e| e.to_string())?;
    let reads = [
        scene(vec![free_lime([0.4, -0.2, 0.1])], vec![]),
        scene(vec![free_lime([0.4, -0.2, 0.1])], vec![]),
        scene(vec![free_lime([0.4, -0.2, 0.2])], vec![]),
    ];
    for read in reads {
        planner
            .get_planning_scene
            .next_request(TIMEOUT)
            .await
            .map_err(|e| e.to_string())?
            .respond(read)
            .await
            .map_err(|e| e.to_string())?;
    }
    canvas
        .wait_until(TIMEOUT, "the move", |drawn| {
            drawn.iter().any(
                |call| matches!(call, Drawn::LogLine { line, .. } if line == "moved brain/lime_1"),
            )
        })
        .await?;
    assert_eq!(
        canvas.log_lines(CHANGES_PATH),
        ["added brain/lime_1", "moved brain/lime_1"]
    );
    assert_eq!(
        canvas.at("scene/allowed_pairs").len(),
        3,
        "each read is drawn, the one that changes nothing too"
    );
    assert_eq!(
        canvas
            .at("world/scene/objects/brain/lime_1/shape_0_sphere")
            .len(),
        3
    );
    harness.shutdown().await.map_err(|e| e.to_string())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_scene_in_another_frame_than_the_robot_frame_is_dropped_and_logged() -> Result<(), String>
{
    let (harness, mocks, canvas) = start(bound(
        &["motion_planning", "sensor_mounts"],
        default_parameters(),
    ))
    .await?;
    hold_the_robot_frame(&mocks, &canvas).await?;
    let planner = mocks
        .deps
        .motion_planning
        .as_ref()
        .expect("the planner is linked");
    planner
        .describe_arms
        .next_request(TIMEOUT)
        .await
        .map_err(|e| e.to_string())?
        .respond(right_arm())
        .await
        .map_err(|e| e.to_string())?;
    let mut elsewhere = scene(vec![free_lime([9.0, 9.0, 9.0])], vec![]);
    elsewhere.frame = ODOM_FRAME.to_string();
    let reads = [elsewhere, scene(vec![free_lime([0.4, -0.2, 0.1])], vec![])];
    for read in reads {
        planner
            .get_planning_scene
            .next_request(TIMEOUT)
            .await
            .map_err(|e| e.to_string())?
            .respond(read)
            .await
            .map_err(|e| e.to_string())?;
    }
    canvas
        .wait_until(TIMEOUT, "the add", |drawn| {
            drawn.iter().any(
                |call| matches!(call, Drawn::LogLine { line, .. } if line == "added brain/lime_1"),
            )
        })
        .await?;
    logged(&[
        "get_planning_scene names the frame",
        ODOM_FRAME,
        ROBOT_FRAME,
    ])
    .await?;
    let Drawn::Shape { shape, .. } =
        &canvas.at("world/scene/shells/brain/lime_1/shell_0_sphere")[0]
    else {
        panic!("the shell is a shape")
    };
    assert_eq!(shape.pose.position(), [0.4, -0.2, 0.1]);
    assert_eq!(canvas.log_lines(CHANGES_PATH), ["added brain/lime_1"]);
    harness.shutdown().await.map_err(|e| e.to_string())
}
