//! The map over the generated harness, as a subscriber of occupancy_map sees it: before
//! a depth frame reaches the map, each message says why the map waits and holds no
//! cube; once the camera has seen a table, the cubes stand on the table, in the robot frame;
//! depth read in an arm link's shadow leaves its cube as it was, depth read inside the
//! link's padding frees its cube, and depth read in front of the link marks its cube; depth
//! read nearer than padding_offset_m short of the least depth the camera reports, or
//! nearer than 1 cm, marks nothing; a planner that reads no camera waits on nothing; in a
//! simulation the map and the planning scene go out from the clock's first tick on, and the
//! map then goes out on the machine's clock while the simulation's clock stands still.

mod common;

use std::time::{Duration, SystemTime};

use chain_kinematics::nalgebra::{Point3, Vector3};
use common::{
    ARM_DOF, DEPTH_UNIT, FOCAL_PX, HEIGHT, LEFT, OPENARM_V2, RENDERED_DEPTHS_M, Seen, TIMEOUT,
    WIDTH, arms, at_ms, left_ready, looking_at, next_map_where, over_the_table, parameters,
    publish_arms, render_seen, right_ready, robot_frame, start, start_with_camera,
    start_with_camera_reporting, start_without_camera, table_across, take_frame,
    under_a_seen_table, under_the_table, vacant_camera_rig,
};
use peppygen::Parameters;
use peppygen::fixtures::exposed_services::motion_planning::{
    clear_occupancy_map, get_planning_scene,
};
use peppygen::fixtures::harness::{Config, Harness, Mocks};
use peppylib::testing::HarnessClock;

/// The left arm's upper arm, the link the camera of
/// `depth_behind_an_arm_link_is_ignored_inside_its_padding_cut_out_and_in_front_marked`
/// looks at.
const UPPER_ARM: &str = "openarm_left_link3";
/// How far (m) that test reads the pixels on the upper arm's outline behind it, and its
/// middle pixel in front of it.
const MISREAD_M: f64 = 0.12;
/// How far (px) inside the upper arm's outline a pixel of that test lies when every pixel
/// within that many of it sees the upper arm: the arm's faces there turn toward the camera.
const INSIDE_THE_OUTLINE_PX: i64 = 2;
/// How far (m) short of padding_offset_m in front of the upper arm's mesh that test reads
/// the pixels inside its outline.
const SHORT_OF_THE_PADDING_M: f64 = 0.01;
/// The angle (rad) of the left arm's first joint that swings it out of the view of that
/// test's camera.
const SWUNG_AWAY_RAD: f64 = -2.5;
/// The least depths (m) the cameras of
/// `the_near_plane_lies_the_padding_short_of_the_least_depth_and_1_cm_out_at_the_nearest`
/// report, and their near planes (m): one past padding_offset_m, its near plane
/// padding_offset_m short of it, and a RealSense's, one depth step, 1 mm, whose near plane
/// lies 1 cm out.
const LEAST_DEPTH_M: f64 = 0.5;
const ONE_DEPTH_STEP_M: f64 = 0.001;
const NEAREST_NEAR_PLANE_M: f64 = 0.01;
/// How far (m) short of the near plane that test reads one pixel, and past it another: for
/// the first camera, the first lies past MoveIt's default near clipping plane, 0.3 m
/// (depth_image_octomap_updater.cpp:68), and the second short of the least depth.
const AROUND_THE_NEAR_PLANE_M: f64 = 0.005;
/// How many pixels right of the middle one that test reads its second pixel.
const BESIDE_PX: usize = 10;

/// The point `seen`, in a camera's optical frame, read `by` meters deeper along its ray:
/// nearer the camera for a negative `by`.
fn read_deeper([x, y, z]: [f64; 3], by: f64) -> [f64; 3] {
    let scale = (z + by) / z;
    [x * scale, y * scale, z * scale]
}

/// Whether the cube of the occupied voxel at `center` holds `point`, of the robot frame, to
/// a depth unit.
fn holds(center: &[f64; 3], point: &Point3<f64>) -> bool {
    let reach = parameters().voxel_size_m / 2.0 + f64::from(DEPTH_UNIT);
    (0..3).all(|i| (center[i] - point[i]).abs() <= reach)
}

/// The point `depth` meters along the camera's axis on the ray of the rendered pixel
/// `index`, in the camera's optical frame.
fn on_the_ray_of(index: usize, depth: f64) -> [f64; 3] {
    let (u, v) = (index as u32 % WIDTH, index as u32 / WIDTH);
    let x = (f64::from(u) - f64::from(WIDTH) / 2.0) / FOCAL_PX;
    let y = (f64::from(v) - f64::from(HEIGHT) / 2.0) / FOCAL_PX;
    [x * depth, y * depth, depth]
}

/// The centers of the occupied voxels once the map has taken in `frame`, taken at `at`
/// with the left arm at `left`: the first message of occupancy_map whose map the node read
/// after that.
async fn centers_once_taken(
    harness: &mut Harness,
    mocks: &Mocks,
    at: SystemTime,
    frame: &[Option<[f64; 3]>],
    left: [f64; ARM_DOF],
) -> peppygen::Result<Vec<[f64; 3]>> {
    take_frame(harness, mocks, at, frame, left).await?;
    let taken = SystemTime::now();
    let message = next_map_where(harness, |message| message.timestamp >= taken).await;
    Ok(message
        .centers
        .iter()
        .map(|center| center.position)
        .collect())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn before_a_frame_each_message_says_why_the_map_waits() -> peppygen::Result<()> {
    let camera = looking_at(Vector3::new(0.8, 0.3, 1.0), Vector3::new(0.3, 0.3, 0.3));
    let (mut harness, mocks) = start_with_camera(&camera).await?;
    publish_arms(&mocks, at_ms(0), &arms(under_the_table(), right_ready())).await?;
    let message = next_map_where(&mut harness, |_| true).await;
    assert!(!message.waiting.is_empty(), "the map says why it waits");
    assert!(message.centers.is_empty(), "{:?}", message.centers);
    assert_eq!(message.voxel_size_m, 0.02);
    harness.shutdown().await
}

// A planner on a simulation's clock reports from the clock's first tick on: the scene has no
// answer before it, and the first map and the scene stand at its time, the time of a report
// whose robot frame no moving transform places.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_map_and_the_scene_go_out_from_the_simulation_clocks_first_tick_on()
-> peppygen::Result<()> {
    let first_tick = Duration::from_secs(1_000);
    let (mut harness, mocks) = start(Config {
        clock: HarnessClock::Consumer,
        ..vacant_camera_rig()
    })
    .await?;
    let limb_states = &mocks.deps.limb_state.limb_states;
    assert!(
        limb_states.wait_for_subscriber(TIMEOUT).await?,
        "the node subscribes to limb_states"
    );
    let early = get_planning_scene::poll(&harness, Duration::from_secs(1)).await;
    assert!(early.is_err(), "an answer before the first tick: {early:?}");
    harness.clock.tick(first_tick.as_nanos() as u64).await?;
    let at_the_first_tick = SystemTime::UNIX_EPOCH + first_tick;
    let map = next_map_where(&mut harness, |_| true).await;
    assert_eq!(map.timestamp, at_the_first_tick, "the map");
    let scene = get_planning_scene::poll(&harness, TIMEOUT).await?;
    assert_eq!(scene.timestamp, at_the_first_tick, "the scene");
    harness.shutdown().await
}

// The map goes out on the machine's clock: at once, and again one occupancy_map_rate_hz
// period of wall time later, while the simulation's clock stands at its first tick.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_map_goes_out_on_wall_time_while_the_simulation_clock_stands_still()
-> peppygen::Result<()> {
    let (mut harness, _mocks) = start(Config {
        parameters: Some(Parameters {
            occupancy_map_rate_hz: 10.0,
            ..parameters()
        }),
        clock: HarnessClock::Consumer,
        ..vacant_camera_rig()
    })
    .await?;
    harness.clock.tick(1_000_000_000_000).await?;
    for _ in 0..2 {
        next_map_where(&mut harness, |_| true).await;
    }
    harness.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn once_the_camera_has_seen_a_table_the_cubes_stand_on_it() -> peppygen::Result<()> {
    let started_at = SystemTime::now();
    let (mut harness, _mocks, _crossing) = under_a_seen_table().await?;
    let ([x0, y0, z0], [x1, y1, top]) = table_across(&under_the_table(), &over_the_table()).0;
    let message = next_map_where(&mut harness, |message| {
        message.waiting.is_empty() && !message.centers.is_empty()
    })
    .await;
    // The map stands in the robot frame, which no moving transform places on OpenArm, so it
    // holds at every time: the message gives the time the node read the map.
    assert_eq!(message.frame, robot_frame());
    assert!(
        (started_at..=SystemTime::now()).contains(&message.timestamp),
        "{:?} after {started_at:?}",
        message.timestamp
    );
    // A cube whose center lies within half a cube of the table's box touches the table.
    let half = message.voxel_size_m / 2.0;
    for [x, y, z] in message.centers.iter().map(|center| center.position) {
        assert!(
            (x0 - half..=x1 + half).contains(&x)
                && (y0 - half..=y1 + half).contains(&y)
                && (z0 - half..=top + half).contains(&z),
            "the cube at ({x}, {y}, {z}) is off the table from ({x0}, {y0}, {z0}) to ({x1}, \
             {y1}, {top})"
        );
    }
    harness.shutdown().await
}

// A camera half a meter out from the left arm's upper arm sees it at the middle of its
// image. A frame, the arm at Ready, reads the pixels inside the upper arm's outline in front
// of its mesh by 1 cm less than padding_offset_m, the other pixels of the upper arm but the
// middle one 12 cm behind it, and the middle pixel 12 cm in front of it, past
// padding_offset_m and shadow_threshold_m: on an empty map it marks the middle pixel's cube
// alone. Once the map is cleared, a first frame, taken while the left arm stands swung out
// of the camera's view at its first joint, reads the same points where they stand: nothing
// drawn hides the points inside the outline, nor most of those behind, and they mark their
// cubes. A second frame, the arm at Ready, reads them as the first: the points inside the outline lie
// within padding_offset_m of the upper arm's mesh, behind the arm drawn into the image by
// less than shadow_threshold_m, the robot seen, and their cubes read free; the points 12
// cm behind lie in its shadow, which MoveIt's depth image updater skips, and leave their
// cubes marked; the middle pixel, read 12 cm in front of the upper arm, marks its cube.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn depth_behind_an_arm_link_is_ignored_inside_its_padding_cut_out_and_in_front_marked()
-> peppygen::Result<()> {
    let launched = parameters();
    assert!(MISREAD_M > launched.padding_offset_m && MISREAD_M > launched.shadow_threshold_m);
    let inside_the_padding_m = launched.padding_offset_m - SHORT_OF_THE_PADDING_M;
    assert!(inside_the_padding_m > 0.0);
    let standing = arms(left_ready(), right_ready());
    let (upper_arm, _) = OPENARM_V2.arms[LEFT]
        .geometry
        .place(&standing[LEFT])
        .pieces()
        .find(|(link, _)| *link == UPPER_ARM)
        .map(|(_, piece)| piece.bounding_sphere())
        .expect("the upper arm has a piece");
    let camera = looking_at(
        upper_arm.coords + Vector3::new(0.0, 0.5, 0.0),
        upper_arm.coords,
    );

    let seen = render_seen(&camera, Some(&standing), &[]);
    let (width, height) = (i64::from(WIDTH), i64::from(HEIGHT));
    let sees_the_upper_arm = |u: i64, v: i64| {
        (0..width).contains(&u)
            && (0..height).contains(&v)
            && matches!(
                seen[(v * width + u) as usize],
                Some((_, Seen::Link(UPPER_ARM)))
            )
    };
    let pixel = |index: usize| (index as i64 % width, index as i64 / width);
    let on_the_upper_arm = |index: usize| {
        let (u, v) = pixel(index);
        sees_the_upper_arm(u, v)
    };
    let inside_the_outline = |index: usize| {
        let (u, v) = pixel(index);
        let around = -INSIDE_THE_OUTLINE_PX..=INSIDE_THE_OUTLINE_PX;
        around
            .clone()
            .all(|du| around.clone().all(|dv| sees_the_upper_arm(u + du, v + dv)))
    };
    let middle = (HEIGHT / 2 * WIDTH + WIDTH / 2) as usize;
    assert!(
        on_the_upper_arm(middle),
        "the middle of the image sees the upper arm: {:?}",
        seen[middle]
    );
    let (inside, outline): (Vec<usize>, Vec<usize>) = (0..seen.len())
        .filter(|&index| index != middle && on_the_upper_arm(index))
        .partition(|&index| inside_the_outline(index));
    assert!(
        inside.len() > 10 && outline.len() > 10,
        "the camera sees {} pixels inside the upper arm's outline and {} on it",
        inside.len(),
        outline.len()
    );
    let point = |index: usize| seen[index].expect("the pixel sees the upper arm").0;
    let read_inside_the_padding = |index: usize| read_deeper(point(index), -inside_the_padding_m);
    let read_behind = |index: usize| read_deeper(point(index), MISREAD_M);
    let in_front = read_deeper(point(middle), -MISREAD_M);
    let first: Vec<Option<[f64; 3]>> = (0..seen.len())
        .map(|index| {
            if inside.contains(&index) {
                Some(read_inside_the_padding(index))
            } else if outline.contains(&index) {
                Some(read_behind(index))
            } else {
                None
            }
        })
        .collect();
    let second: Vec<Option<[f64; 3]>> = first
        .iter()
        .enumerate()
        .map(|(index, read)| {
            if index == middle {
                Some(in_front)
            } else {
                *read
            }
        })
        .collect();
    let inside_the_padding: Vec<[f64; 3]> = inside
        .iter()
        .map(|&index| read_inside_the_padding(index))
        .collect();
    let behind: Vec<[f64; 3]> = outline.iter().map(|&index| read_behind(index)).collect();

    let holds = |center: &[f64; 3], seen: &[f64; 3]| holds(center, &(camera * Point3::from(*seen)));
    let swung_away = {
        let mut left = left_ready();
        left[0] = SWUNG_AWAY_RAD;
        left
    };
    let (mut harness, mocks) = start_with_camera(&camera).await?;
    publish_arms(&mocks, at_ms(0), &standing).await?;
    let fresh = centers_once_taken(&mut harness, &mocks, at_ms(0), &second, left_ready()).await?;
    assert!(
        matches!(fresh.as_slice(), [center] if holds(center, &in_front)),
        "on an empty map the point read in front of the upper arm, {in_front:?}, marks its \
         cube alone: {fresh:?}"
    );

    clear_occupancy_map::poll(&harness, TIMEOUT).await?;
    publish_arms(&mocks, at_ms(1_000), &arms(swung_away, right_ready())).await?;
    let marked = centers_once_taken(&mut harness, &mocks, at_ms(1_000), &first, swung_away).await?;
    let unheld: Vec<&[f64; 3]> = inside_the_padding
        .iter()
        .filter(|point| !marked.iter().any(|center| holds(center, point)))
        .collect();
    assert!(
        unheld.is_empty(),
        "the first frame marks the cube of each point inside the upper arm's outline; it \
         leaves {unheld:?}: {marked:?}"
    );
    let kept: Vec<[f64; 3]> = marked
        .iter()
        .filter(|center| !inside_the_padding.iter().any(|point| holds(center, point)))
        .copied()
        .collect();
    let behind_marked = behind
        .iter()
        .filter(|point| kept.iter().any(|center| holds(center, point)))
        .count();
    assert!(
        2 * behind_marked >= behind.len(),
        "the first frame marks the cubes of most points behind the upper arm: {behind_marked} \
         of {}",
        behind.len()
    );

    publish_arms(&mocks, at_ms(2_000), &standing).await?;
    let centers =
        centers_once_taken(&mut harness, &mocks, at_ms(2_000), &second, left_ready()).await?;
    let freed: Vec<&[f64; 3]> = kept
        .iter()
        .filter(|center| !centers.contains(center))
        .collect();
    assert!(
        freed.is_empty(),
        "the points in the upper arm's shadow leave their cubes marked; freed {freed:?}"
    );
    let stray: Vec<&[f64; 3]> = centers
        .iter()
        .filter(|center| !kept.contains(center) && !holds(center, &in_front))
        .collect();
    assert!(
        stray.is_empty(),
        "the points inside the upper arm's padding free their cubes; marked {stray:?}"
    );
    assert!(
        centers.iter().any(|center| holds(center, &in_front)),
        "the point read in front of the upper arm, {in_front:?}, marks its cube: {centers:?}"
    );
    harness.shutdown().await
}

// A camera above the left of the map's box looks down where no part of the robot stands,
// and answers that its depth stream reports depths from 0.5 m: the mesh filter's near plane
// lies padding_offset_m short of that. Answering that it reports depths from 1 mm, within
// padding_offset_m of its lens, the near plane lies 1 cm out. A frame that reads its middle
// pixel 5 mm short of the near plane and a pixel beside it 5 mm past it, short of the least
// depth for the first answer, marks the cube of the second point alone.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_near_plane_lies_the_padding_short_of_the_least_depth_and_1_cm_out_at_the_nearest()
-> peppygen::Result<()> {
    let padding = parameters().padding_offset_m;
    assert!(AROUND_THE_NEAR_PLANE_M < padding);
    let camera = looking_at(Vector3::new(0.6, 0.65, 1.3), Vector3::new(0.6, 0.65, 0.3));
    let standing = arms(left_ready(), right_ready());
    let seen = render_seen(&camera, Some(&standing), &[]);
    let middle = (HEIGHT / 2 * WIDTH + WIDTH / 2) as usize;
    let beside = middle + BESIDE_PX;
    let width = WIDTH as usize;
    let sees_the_robot_near = |index: usize| {
        (index - 3 * width..=index + 3 * width)
            .step_by(width)
            .any(|row| seen[row - 3..=row + 3].iter().any(Option::is_some))
    };
    assert!(
        !sees_the_robot_near(middle) && !sees_the_robot_near(beside),
        "the camera sees no part of the robot within 3 pixels of the pixels it reads"
    );
    for (least, near) in [
        (LEAST_DEPTH_M, LEAST_DEPTH_M - padding),
        (ONE_DEPTH_STEP_M, NEAREST_NEAR_PLANE_M),
    ] {
        let short = on_the_ray_of(middle, near - AROUND_THE_NEAR_PLANE_M);
        let past = on_the_ray_of(beside, near + AROUND_THE_NEAR_PLANE_M);
        let frame: Vec<Option<[f64; 3]>> = (0..seen.len())
            .map(|index| {
                if index == middle {
                    Some(short)
                } else if index == beside {
                    Some(past)
                } else {
                    None
                }
            })
            .collect();

        let (mut harness, mocks) =
            start_with_camera_reporting(&camera, [least, RENDERED_DEPTHS_M[1]]).await?;
        publish_arms(&mocks, at_ms(0), &standing).await?;
        let centers =
            centers_once_taken(&mut harness, &mocks, at_ms(0), &frame, left_ready()).await?;
        let past = camera * Point3::from(past);
        assert!(
            matches!(centers.as_slice(), [center] if holds(center, &past)),
            "a least depth of {least} m: the point read past the near plane, {past}, marks \
             its cube alone: {centers:?}"
        );
        harness.shutdown().await?;
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_planner_that_reads_no_camera_waits_on_nothing() -> peppygen::Result<()> {
    let (mut harness, _mocks) =
        start_without_camera(&arms(under_the_table(), right_ready())).await?;
    let message = next_map_where(&mut harness, |_| true).await;
    assert_eq!(message.waiting, "");
    assert!(message.centers.is_empty(), "{:?}", message.centers);
    harness.shutdown().await
}
