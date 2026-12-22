//! room_map:v1's estimate over the wire, on the rig of `common`, in a map of the room's
//! loop loaded: set_initial_pose matches near the base, refuses a target in odom, fails
//! `no_match` far from the base with the estimate unchanged, runs a second call once the
//! first has answered, and fails `resource_unavailable` when no scan arrives; get_map_state
//! reports what holds; map to odom places the base after the odometry starts over and starts
//! over at a load_map after displacement; a target outside the odometry history fails
//! `extrapolation`; a search localizes the base as it turns in place, and ends when no scan
//! arrives; and a node whose timeouts lie past its clock's range loads a map and matches.

use std::time::SystemTime;

use peppygen::fixtures::emitted_topics::room_map::map_poses;
use peppygen::fixtures::emitted_topics::transforms::transforms;
use peppygen::fixtures::exposed_services::room_map::{
    get_map_state, load_map, reinitialize_global_localization, set_initial_pose,
};

mod common;
use common::{DRAWN_FAN, HANG, RAYS, Rig, WIRE, at, first_after, logged};

fn kind(answer: Result<set_initial_pose::Response, set_initial_pose::Failure>) -> String {
    format!("{:?}", answer.expect_err("a refusal").kind)
}

/// The first map_poses stamped after `after`.
async fn map_pose_after(rig: &mut Rig, after: SystemTime) -> map_poses::Message {
    first_after(
        async || {
            rig.harness
                .emitted
                .room_map_map_poses
                .next()
                .await
                .ok()
                .flatten()
        },
        |pose: &map_poses::Message| pose.timestamp,
        after,
    )
    .await
}

async fn transform_after(rig: &mut Rig, after: SystemTime) -> transforms::Message {
    first_after(
        async || {
            rig.harness
                .emitted
                .transforms_transforms
                .next()
                .await
                .ok()
                .flatten()
        },
        |placed: &transforms::Message| placed.timestamp,
        after,
    )
    .await
}

/// The estimate at a scan of the base where it stands: the position and the orientation
/// of that scan's map_poses.
async fn estimate_at_a_scan(rig: &mut Rig) -> ([f64; 3], [f64; 4]) {
    let before_the_scan = at(rig.now_s.get());
    rig.scan().await;
    let pose = map_pose_after(rig, before_the_scan).await;
    (pose.position, pose.orientation)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn set_initial_pose_matches_near_the_base_and_refuses_a_target_in_odom() {
    let rig = Rig::mapped_and_loaded("match").await;
    assert_eq!(
        kind(rig.set_initial_pose(&rig.target("odom", 0.0, 0.3)).await),
        "Rejected"
    );
    // The map frame is the odometry frame where mapping started, so the base's true pose
    // in odom is its pose in the map.
    let matched = rig
        .set_initial_pose(&rig.target("map", 0.1, 0.3))
        .await
        .expect("the scan matches near the base");
    let [x, y, _] = rig.pose.get();
    let [mx, my, _] = matched.current_pose.position;
    assert!((mx - x).hypot(my - y) < 0.1, "{matched:?} at ({x}, {y})");
    assert_eq!(matched.current_pose.frame, "map");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_scan_from_another_laser_does_not_refresh_the_map_pose() {
    let mut rig = Rig::mapped_and_loaded("another_laser").await;
    rig.set_initial_pose(&rig.target("map", 0.1, 0.3))
        .await
        .expect("the scan matches near the base");
    let before = at(rig.now_s.get());
    let [x, y, yaw] = rig.pose.get();
    rig.tick(0.05).await;
    rig.publish_base_state(rig.now_s.get(), [x + 0.3, y, yaw])
        .await;
    rig.publish_scan(rig.now_s.get(), &DRAWN_FAN, vec![1.0; RAYS / 2])
        .await;
    logged("another laser than the map's").await;
    let refused = at(rig.now_s.get());
    rig.odometry_start_s.set(2_000.0);
    rig.tick(0.05).await;
    rig.scan().await;
    let pose = map_pose_after(&mut rig, before).await;
    assert!(pose.timestamp > refused && pose.localized, "{pose:?}");
    assert_eq!(
        transform_after(&mut rig, before).await.timestamp,
        pose.timestamp
    );
    let [px, py, _] = pose.position;
    assert!((px - x).hypot(py - y) < 0.1, "{pose:?} at ({x}, {y})");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_unmeasured_move_loses_localization_until_the_base_is_placed_again() {
    for restart in [false, true] {
        let mut rig = Rig::mapped(if restart { "tow_restart" } else { "tow" }).await;
        if restart {
            rig.set_initial_pose(&rig.target("map", 0.1, 0.3))
                .await
                .expect("the base is placed");
        }
        let state = get_map_state::poll(&rig.harness, WIRE)
            .await
            .expect("map state");
        assert!(state.localized);
        let [x, y, yaw] = rig.pose.get();
        rig.pose.set([x + 2.0, y, yaw]);
        if restart {
            rig.odometry_start_s.set(2_000.0);
            rig.odometry_offset.set(rig.pose.get());
            rig.tick(1.0).await;
        } else {
            rig.odometry_offset.set([2.0, 0.0, 0.0]);
        }
        let stamp = at(rig.now_s.get());
        rig.scan().await;
        let lost = map_pose_after(&mut rig, stamp).await;
        assert!(!lost.localized, "{lost:?}");
        let state = get_map_state::poll(&rig.harness, WIRE)
            .await
            .expect("map state");
        assert!(!state.localized && !state.searching);
        rig.scan().await;
        assert!(!map_pose_after(&mut rig, lost.timestamp).await.localized);
        let placed = at(rig.now_s.get());
        rig.set_initial_pose(&rig.target("map", 0.1, 0.3))
            .await
            .expect("the new pose matches");
        let recovered = map_pose_after(&mut rig, placed).await;
        assert!(
            recovered.localized
                && (recovered.position[0] - x - 2.0).hypot(recovered.position[1] - y) < 0.1,
            "{recovered:?}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_target_far_from_the_base_fails_no_match_and_the_estimate_stays() {
    let mut rig = Rig::mapped_and_loaded("no_match").await;
    rig.set_initial_pose(&rig.target("map", 0.1, 0.3))
        .await
        .expect("the scan matches near the base");
    let matched = estimate_at_a_scan(&mut rig).await;
    assert_eq!(
        kind(rig.set_initial_pose(&rig.target("map", 2.0, 0.3)).await),
        "NoMatch"
    );
    // The base stands still, so the odometry carries the estimate nowhere.
    assert_eq!(
        estimate_at_a_scan(&mut rig).await,
        matched,
        "the estimate stays"
    );
    let state = get_map_state::poll(&rig.harness, WIRE)
        .await
        .expect("a state");
    assert!(state.localized, "the estimate stays: {state:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_match_past_the_matching_limits_names_its_deviations_and_the_limits() {
    // No match's deviations lie within limits of a micrometer and a microradian.
    let rig = Rig::mapped_and_loaded("no_match_limits")
        .await
        .restart_tuned("measured", "", 8, |parameters| {
            parameters.matching_limits.position_std_m = 1e-6;
            parameters.matching_limits.orientation_std_rad = 1e-6;
        })
        .await;
    rig.enqueue_mount();
    rig.measure_base().await;
    load_map::poll(
        &rig.harness,
        &load_map::RequestData {
            map_name: "lab".into(),
        },
        WIRE,
    )
    .await
    .expect("the saved map loads");
    let failure = rig
        .set_initial_pose(&rig.target("map", 0.1, 0.3))
        .await
        .expect_err("no match lies within the limits");
    assert_eq!(
        failure.kind,
        set_initial_pose::FailureKind::NoMatch,
        "{failure:?}"
    );
    assert!(
        failure
            .message
            .contains("past the matching's limits, 0.000001 m and 0.000001 rad"),
        "{failure:?}"
    );
    assert!(
        failure
            .message
            .contains("launch with larger matching_limits"),
        "{failure:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_second_set_initial_pose_waits_for_the_first_then_runs() {
    let rig = Rig::mapped_and_loaded("second_call").await;
    let (first, second) = (rig.target("map", 0.1, 0.3), rig.target("map", 2.0, 0.3));
    rig.measure_base().await;
    // The test sees each call from its caller's side: when it is made and when it answers.
    // The second call is made while the first waits, the node reports a call waiting again
    // once the first has answered, and the second answers on the scan sent then.
    let (made, answered) = (&std::cell::Cell::new(0), &std::cell::Cell::new(0));
    let harness = &rig.harness;
    // A call's answer, with the calls made by then and the calls answered before it.
    let call = move |request| async move {
        made.set(made.get() + 1);
        let answer = set_initial_pose::poll(harness, request, WIRE).await;
        let (made_by_then, answered_before) = (made.get(), answered.get());
        answered.set(answered_before + 1);
        (
            answer.map_err(|error| set_initial_pose::Failure::of(&error).expect("an error reply")),
            made_by_then,
            answered_before,
        )
    };
    let ((first, made_by_the_first_answer, _), (second, _, answered_before_the_second), ()) = tokio::join!(
        call(&first),
        // The second call is made while the first waits.
        async {
            rig.until_state(|state| state.waiting).await;
            call(&second).await
        },
        // Each scan is sent once both calls are made, a call waits and the calls before it
        // answered: the first call waits until the second is made.
        async {
            for answers in 0..2 {
                rig.until_state(|state| state.waiting).await;
                while made.get() < 2 {
                    tokio::task::yield_now().await;
                }
                rig.scan().await;
                while answered.get() <= answers {
                    tokio::task::yield_now().await;
                }
            }
        }
    );
    first.expect("the first call matches");
    assert_eq!(
        made_by_the_first_answer, 2,
        "the second call was made before the first answered"
    );
    assert_eq!(
        answered_before_the_second, 1,
        "the second call answered after the first"
    );
    assert_eq!(
        kind(second),
        "NoMatch",
        "the second call ran after the first"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn set_initial_pose_fails_resource_unavailable_when_no_scan_arrives() {
    let rig = Rig::mapped_and_loaded("no_scan").await;
    let request = rig.target("map", 0.0, 0.3);
    let answered = std::cell::Cell::new(false);
    let (answer, ()) = tokio::join!(
        async {
            let answer = set_initial_pose::poll(&rig.harness, &request, WIRE).await;
            answered.set(true);
            answer
        },
        async {
            // Once the call waits, the base is heard and the lidar silent while the clock
            // passes the source timeout, 2 s.
            rig.until_state(|state| state.waiting).await;
            for _ in 0..30 {
                if answered.get() {
                    break;
                }
                rig.tick(0.1).await;
                rig.measure_base().await;
                tokio::task::yield_now().await;
            }
        }
    );
    let failure =
        set_initial_pose::Failure::of(&answer.expect_err("a refusal")).expect("an error reply");
    assert_eq!(
        failure.kind,
        set_initial_pose::FailureKind::ResourceUnavailable
    );
    let state = get_map_state::poll(&rig.harness, WIRE)
        .await
        .expect("a state");
    assert!(!state.waiting && !state.localized, "{state:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn get_map_state_reports_searching_waiting_and_localized_as_each_holds() {
    let rig = Rig::mapped_and_loaded("state").await;
    let state = || async {
        get_map_state::poll(&rig.harness, WIRE)
            .await
            .expect("a state")
    };
    let loaded = state().await;
    assert!(
        !loaded.mapping && !loaded.searching && !loaded.waiting && !loaded.localized,
        "{loaded:?}"
    );
    let request = rig.target("map", 0.1, 0.3);
    let pending = set_initial_pose::poll(&rig.harness, &request, WIRE);
    tokio::pin!(pending);
    let waiting = tokio::select! {
        answer = &mut pending => panic!("answered before a scan was sent: {answer:?}"),
        waiting = rig.until_state(|state| state.waiting) => waiting,
    };
    assert!(waiting.waiting && !waiting.localized, "{waiting:?}");
    rig.scan().await;
    pending.await.expect("the scan matches");
    let localized = state().await;
    assert!(localized.localized && !localized.waiting, "{localized:?}");
    reinitialize_global_localization::poll(&rig.harness, WIRE)
        .await
        .expect("a search starts");
    let searching = state().await;
    assert!(searching.searching && !searching.localized, "{searching:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_late_scan_carries_the_odometry_start_that_encloses_it() {
    let mut rig = Rig::start_with("late_scan", "measured", "", 1).await;
    rig.enqueue_mount();
    rig.start_mapping_unread("lab")
        .await
        .expect("mapping starts");
    let first_start = at(rig.odometry_start_s.get());
    let first = rig.now_s.get();
    rig.tick(0.25).await;
    rig.measure_base().await;
    rig.tick(0.25).await;
    rig.odometry_start_s.set(2_000.0);
    rig.measure_base().await;
    rig.mocks
        .deps
        .base
        .describe_base
        .next_request(HANG)
        .await
        .expect("the mapper has read the new odometry start")
        .respond(common::base_answer("measured"))
        .await
        .expect("the base answers");

    let late = first + 0.125;
    rig.publish_scan(late, &DRAWN_FAN, vec![1.0; RAYS]).await;
    let old = map_pose_after(&mut rig, at(first)).await;
    assert_eq!(
        (old.timestamp, old.odometry_start_timestamp),
        (at(late), first_start)
    );
    assert_eq!(old.map_load_timestamp, rig.map_load_timestamp().await);
    rig.scan().await;
    let new = map_pose_after(&mut rig, old.timestamp).await;
    assert_eq!(new.odometry_start_timestamp, at(rig.odometry_start_s.get()));
    assert_eq!(new.map_load_timestamp, old.map_load_timestamp);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn map_to_odom_places_the_base_after_its_odometry_starts_over() {
    let mut rig = Rig::mapped_and_loaded("start_over").await;
    rig.set_initial_pose(&rig.target("map", 0.1, 0.3))
        .await
        .expect("the scan matches near the base");
    // The base's odometry starts over where it stands: base_states give odom's origin
    // while the base stays where it was in the room.
    let [x, y, yaw] = rig.pose.get();
    let restarted = common::at(rig.now_s.get());
    rig.odometry_start_s.set(2_000.0);
    rig.odometry_offset.set([x, y, yaw]);
    rig.tick(1.0).await;
    rig.scan().await;
    let pose = map_pose_after(&mut rig, restarted).await;
    assert!(pose.localized, "{pose:?}");
    assert_eq!(
        pose.odometry_start_timestamp,
        at(rig.odometry_start_s.get())
    );
    let [px, py, _] = pose.position;
    assert!((px - x).hypot(py - y) < 0.1, "{pose:?} at ({x}, {y})");
    let placed = transform_after(&mut rig, restarted).await;
    let map_to_odom = &placed.transforms[0];
    assert_eq!(pose.timestamp, placed.timestamp);
    let embedded = pose.map_from_odometry;
    assert_eq!(embedded.frame, map_to_odom.frame);
    assert_eq!(embedded.child_frame, map_to_odom.child_frame);
    assert_eq!(embedded.position, map_to_odom.position);
    assert_eq!(embedded.orientation, map_to_odom.orientation);
    assert_eq!(
        (map_to_odom.frame.as_str(), map_to_odom.child_frame.as_str()),
        ("map", "odom")
    );
    // odom's origin, where the base's odometry now places it, lies at the base in the map.
    let [ox, oy, _] = map_to_odom.position;
    assert!((ox - x).hypot(oy - y) < 0.1, "{placed:?} at ({x}, {y})");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_stamped_target_that_the_odometry_does_not_hold_fails_extrapolation() {
    let rig = Rig::mapped_and_loaded("extrapolation").await;
    let mut request = rig.target("map", 0.1, 0.3);
    // The odometry keeps 10 s of base_states; the drive took 30 s.
    request.target.timestamp = Some(at(1.0));
    assert_eq!(kind(rig.set_initial_pose(&request).await), "Extrapolation");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn map_to_odom_starts_over_at_a_load_map() {
    let mut rig = Rig::mapped_and_loaded("transform_start").await;
    let matched = at(rig.now_s.get());
    rig.set_initial_pose(&rig.target("map", 0.1, 0.3))
        .await
        .expect("the scan matches near the base");
    let before = transform_after(&mut rig, matched).await;
    let old = map_pose_after(&mut rig, matched).await;
    assert!(old.localized);

    // Move the base 2 m along map x with stationary wheels.
    let [x, y, yaw] = rig.pose.get();
    let displacement = 2.0;
    rig.pose.set([x + displacement, y, yaw]);
    rig.odometry_offset.set([displacement, 0.0, 0.0]);
    load_map::poll(
        &rig.harness,
        &load_map::RequestData {
            map_name: "lab".into(),
        },
        WIRE,
    )
    .await
    .expect("the map loads again");
    let state = get_map_state::poll(&rig.harness, WIRE)
        .await
        .expect("the map state after reloading");
    assert!(!state.localized && !state.searching, "{state:?}");

    let loaded = at(rig.now_s.get());
    rig.set_initial_pose(&rig.target("map", 0.1, 0.3))
        .await
        .expect("the scan matches near the base");
    let after = transform_after(&mut rig, loaded).await;
    let new = map_pose_after(&mut rig, loaded).await;
    let [mx, my, _] = new.position;
    assert!(
        new.localized && (mx - x - displacement).hypot(my - y) < 0.1,
        "{new:?}"
    );
    let [dx, dy, _] = new.map_from_odometry.position;
    assert!((dx - displacement).hypot(dy) < 0.1, "{new:?}");
    assert_eq!(old.odometry_start_timestamp, new.odometry_start_timestamp);
    assert_ne!(new.map_load_timestamp, old.map_load_timestamp);
    assert_eq!(new.map_load_timestamp, rig.map_load_timestamp().await);
    assert!(
        after.start_timestamp > before.start_timestamp,
        "{before:?} then {after:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_search_localizes_the_base_as_it_turns_in_place() {
    let mut rig = Rig::mapped_and_loaded("search").await;
    reinitialize_global_localization::poll(&rig.harness, WIRE)
        .await
        .expect("a search starts");
    let localized = async {
        loop {
            // Each turn passes AMCL's update_min_a, 0.2 rad, so the search updates, resamples
            // and answers each scan; the next turn waits for that answer, and the search
            // takes the same scans on every host.
            let [x, y, yaw] = rig.pose.get();
            rig.pose.set([x, y, yaw + 0.3]);
            rig.tick(1.0).await;
            rig.scan().await;
            // The scan is stamped 0.075 s before the clock's time after it.
            let before_the_scan = at(rig.now_s.get() - 0.08);
            let answer = map_pose_after(&mut rig, before_the_scan).await;
            if answer.localized {
                return;
            }
        }
    };
    tokio::time::timeout(HANG, localized)
        .await
        .expect("the search localizes the base before the hang guard");
    let state = get_map_state::poll(&rig.harness, WIRE)
        .await
        .expect("a state");
    assert!(state.localized && !state.searching, "{state:?}");
    let matched = rig
        .set_initial_pose(&rig.target("map", 0.0, 0.1))
        .await
        .expect("the localization holds the base where it stands");
    let [x, y, _] = rig.pose.get();
    let [mx, my, _] = matched.current_pose.position;
    assert!((mx - x).hypot(my - y) < 0.1, "{matched:?} at ({x}, {y})");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_search_ends_when_no_scan_arrives_within_the_source_timeout() {
    let rig = Rig::mapped_and_loaded("search_silent").await;
    reinitialize_global_localization::poll(&rig.harness, WIRE)
        .await
        .expect("a search starts");
    let searching = get_map_state::poll(&rig.harness, WIRE)
        .await
        .expect("a state");
    assert!(searching.searching, "{searching:?}");
    // The lidar falls silent past the source timeout, 2 s; the search then ends.
    for _ in 0..30 {
        rig.tick(0.1).await;
        rig.measure_base().await;
    }
    let ended = rig.until_state(|state| !state.searching).await;
    assert!(!ended.localized, "{ended:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_future_stamp_cannot_extend_a_search_after_the_lidar_falls_silent() {
    let rig = Rig::mapped_and_loaded("future_search").await;
    reinitialize_global_localization::poll(&rig.harness, WIRE)
        .await
        .expect("a search starts");
    rig.publish_scan(1000.0, &common::DRAWN_FAN, vec![1.0; common::RAYS])
        .await;
    common::logged("Check the lidar clock").await;
    let state = get_map_state::poll(&rig.harness, WIRE)
        .await
        .expect("a state");
    assert!(state.searching, "{state:?}");
    rig.tick(2.1).await;
    let ended = rig.until_state(|state| !state.searching).await;
    assert!(!ended.localized, "{ended:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_node_whose_timeouts_lie_past_its_clocks_range_loads_a_map_and_matches() {
    // 1e12 s holds more nanoseconds than a u64 does, so each deadline of the node lies at the
    // end of its clock's range.
    let mut rig = Rig::mapped_and_loaded("long_timeouts")
        .await
        .restart_tuned("measured", "", 8, |parameters| {
            parameters.source_timeout_s = 1e12;
            parameters.mapping.map_update_interval = 1e12;
        })
        .await;
    rig.enqueue_mount();
    rig.measure_base().await;
    load_map::poll(
        &rig.harness,
        &load_map::RequestData {
            map_name: "lab".into(),
        },
        WIRE,
    )
    .await
    .expect("the saved map loads");
    rig.set_initial_pose(&rig.target("map", 0.1, 0.3))
        .await
        .expect("the scan matches near the base");
    // The worker has waited on the lidar's silence from a scan's arrival once it takes
    // the next scan.
    estimate_at_a_scan(&mut rig).await;
}
