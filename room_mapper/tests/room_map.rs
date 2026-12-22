//! room_map:v1's maps over the wire, on the rig of `common`: a map built while the base
//! drives is saved, listed and loaded; the saved maps list by name, and removing the loaded
//! map unloads it; removing the map being built ends its mapping and discards it; map_grids
//! carries the loaded map's grid; a ray that ends on the base's own body marks nothing;
//! start_mapping refuses in room_map's order; a base whose odometry is commanded is
//! refused; start_mapping is refused until the lidar's place on the base is known; a lookup
//! of the lidar's place left unanswered fails on the machine's clock; a new
//! map's grid has no cell until its first scan; map_grids carries when its map was loaded;
//! a lidar that a part carries stops the node; and describe_base is asked again until it
//! answers.

use peppygen::fixtures::emitted_topics::room_map::{map_grids, map_poses};
use peppygen::fixtures::exposed_services::room_map::{
    finish_mapping, get_map_state, list_maps, load_map, remove_map, start_mapping,
};
use peppygen::mock::deps::transform_lookup::lookup_transform;

mod common;
use common::{
    DRAWN_FAN, Fan, HANG, LOOP_SCANS, RAYS, Rig, WIRE, at, distance_to_walls, first_after,
};

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_future_ray_cannot_evict_a_waiting_sweep_or_block_the_next_one() {
    let mut rig = Rig::start("future_ray", "measured", "").await;
    rig.enqueue_mount();
    rig.start_mapping_unread("lab")
        .await
        .expect("mapping starts");
    let start = rig.now_s.get();
    // Faults at ray 0 and at the end of a sweep fall both inside and outside
    // the 10 s history. The short sweeps wait for their closing base state.
    let first = start + 0.125;
    let second = start + 0.25;
    for (stamp, time_increment_s) in [
        (first, -0.0001),
        (1000.0, 0.0),
        (start + 9.0, 0.0),
        (start + 0.2, 8.0 / RAYS as f32),
        (start + 0.2, 1.0),
        (second, 0.0001),
    ] {
        let fan = Fan {
            time_increment_s,
            ..DRAWN_FAN
        };
        rig.publish_scan(stamp, &fan, vec![1.0; RAYS]).await;
    }
    rig.tick(0.5).await;
    rig.measure_base().await;
    let expect_pose = async |rig: &mut Rig, stamp| {
        let pose = tokio::time::timeout(WIRE, rig.harness.emitted.room_map_map_poses.next())
            .await
            .expect("a pose before the hang guard")
            .expect("a pose")
            .expect("the topic stays open");
        assert_eq!(pose.timestamp, at(stamp));
    };
    expect_pose(&mut rig, first).await;
    expect_pose(&mut rig, second).await;

    // A late scan the retained odometry already encloses needs no wait.
    let late = start + 0.375;
    rig.tick(11.0).await;
    rig.publish_scan(late, &DRAWN_FAN, vec![1.0; RAYS]).await;
    expect_pose(&mut rig, late).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_room_mapped_while_the_base_drives_is_saved_listed_and_loaded() {
    let rig = Rig::start("round_trip", "measured", "").await;
    rig.enqueue_mount();
    rig.start_mapping("lab").await.expect("mapping starts");
    let mapping = get_map_state::poll(&rig.harness, WIRE)
        .await
        .expect("a state");
    assert!(mapping.mapping && mapping.localized, "{mapping:?}");
    rig.drive_a_loop().await;
    let finished = finish_mapping::poll(&rig.harness, WIRE)
        .await
        .expect("the map is saved");
    assert_eq!(finished.map.map_name, "lab");
    assert!(finished.map.scans >= LOOP_SCANS, "{:?}", finished.map);
    let listed = list_maps::poll(&rig.harness, WIRE).await.expect("the maps");
    assert_eq!(
        listed
            .maps
            .iter()
            .map(|map| map.map_name.as_str())
            .collect::<Vec<_>>(),
        ["lab"]
    );
    let loaded = load_map::poll(
        &rig.harness,
        &load_map::RequestData {
            map_name: "lab".into(),
        },
        WIRE,
    )
    .await
    .expect("the map loads");
    assert_eq!(loaded.map.extent, finished.map.extent);
    let state = get_map_state::poll(&rig.harness, WIRE)
        .await
        .expect("a state");
    assert!(
        !state.mapping && !state.localized && state.map.is_some(),
        "{state:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn start_mapping_refuses_in_room_maps_order() {
    let rig = Rig::start("refusals", "measured", "").await;
    rig.enqueue_mount();
    let kind = |result: Result<(), start_mapping::Failure>| result.expect_err("a refusal").kind;
    assert_eq!(
        kind(rig.start_mapping("Lab").await),
        start_mapping::FailureKind::Rejected,
        "Lab is no map name"
    );
    rig.start_mapping("lab").await.expect("mapping starts");
    assert_eq!(
        kind(rig.start_mapping("kitchen").await),
        start_mapping::FailureKind::PreconditionFailed,
        "mapping runs"
    );
    rig.drive_a_loop().await;
    finish_mapping::poll(&rig.harness, WIRE)
        .await
        .expect("the map is saved");
    assert_eq!(
        kind(rig.start_mapping("lab").await),
        start_mapping::FailureKind::Rejected,
        "lab is saved"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_base_whose_odometry_is_commanded_maps_nothing() {
    let rig = Rig::start("commanded", "commanded", "").await;
    rig.enqueue_mount();
    let refused = rig.start_mapping("lab").await.expect_err("a refusal");
    assert_eq!(refused.kind, start_mapping::FailureKind::PreconditionFailed);
    assert!(
        refused.message.contains("commanded odometry"),
        "{refused:?}"
    );
}

/// The next scan's lookup, held by the test until it answers.
async fn next_lookup(rig: &Rig) -> (lookup_transform::Request, lookup_transform::Responder) {
    rig.scan().await;
    rig.mocks
        .deps
        .transform_lookup
        .lookup_transform
        .next_request(WIRE)
        .await
        .expect("a lookup of the lidar's frame")
}

/// A single start_mapping call while the lidar's place is unknown.
async fn lidar_refusal(rig: &Rig) -> start_mapping::Failure {
    rig.measure_base().await;
    let failure = rig
        .request_start_mapping("lab")
        .await
        .expect_err("the lidar's place is unknown");
    assert_eq!(
        failure.kind,
        start_mapping::FailureKind::ResourceUnavailable
    );
    failure
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn start_mapping_refuses_a_scan_measured_before_the_source_timeout() {
    let rig = Rig::start("late_scan", "measured", "").await;
    rig.enqueue_mount();
    rig.tick(3.0).await;
    let failure = rig
        .start_mapping_unread("lab")
        .await
        .expect_err("a delayed scan");
    assert_eq!(
        failure.kind,
        start_mapping::FailureKind::ResourceUnavailable
    );
    assert!(failure.message.contains("lidar is silent"), "{failure:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn start_mapping_reports_the_pending_lidar_lookup() {
    let rig = Rig::start("pending_lookup", "measured", "").await;
    // The request proves the scan named its frame. Keep the answer until the refusal.
    let (_, pending) = next_lookup(&rig).await;
    let failure = lidar_refusal(&rig).await;
    assert!(
        failure
            .message
            .contains("lidar mount lookup is in progress"),
        "{failure:?}"
    );
    drop(pending);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn start_mapping_is_refused_until_the_lidars_place_is_known() {
    let rig = Rig::start("lookup", "measured", "").await;
    let (request, first) = next_lookup(&rig).await;
    // Sending the reply does not mean the listener has stored it. Stop the listener
    // at its warning so start_mapping sees exactly the state it reports there.
    let warning = format!(
        "the lidar's place on the base: the lookup of {} in base_footprint failed",
        request.source_frame
    );
    let hold = common::pause_at_log(&warning);
    first
        .respond_failure(
            lookup_transform::FailureKind::UnknownFrame,
            format!("no transform names {}", request.source_frame),
        )
        .await
        .expect("the failure is answered");
    common::logged(&warning).await;
    let failure = lidar_refusal(&rig).await;
    drop(hold);
    assert!(failure.message.contains("unknown_frame"), "{failure:?}");

    // The next scan asks again. Its pending lookup still has the first failure to report.
    let (_, second) = next_lookup(&rig).await;
    assert_eq!(lidar_refusal(&rig).await.message, failure.message);
    second
        .respond(rig.mount_answer())
        .await
        .expect("the lookup is answered");
    rig.start_mapping_when_placed("lab")
        .await
        .expect("mapping starts once the lookup answers");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_lidar_lookup_left_unanswered_fails_on_the_machines_clock() {
    let rig = Rig::start("unanswered_lookup", "measured", "").await;
    // The request proves the scan named its frame. The answer never comes.
    let (request, unanswered) = next_lookup(&rig).await;
    let pending = lidar_refusal(&rig).await;
    assert!(
        pending
            .message
            .contains("lidar mount lookup is in progress"),
        "{pending:?}"
    );
    // The node's clock passes the length of the wait, and the wait for the answer goes on.
    rig.tick(2.0).await;
    let failed = format!(
        "the lookup of {} in base_footprint failed: ",
        request.source_frame
    );
    common::logged(&format!("the lidar's place on the base: {failed}")).await;
    // The next scan asks again, and a refusal names the failure meanwhile.
    let (_, asked_again) = next_lookup(&rig).await;
    let failure = lidar_refusal(&rig).await;
    assert!(failure.message.contains(&failed), "{failure:?}");
    drop((unanswered, asked_again));
}

/// The names `list_maps` gives.
async fn listed(rig: &Rig) -> Vec<String> {
    list_maps::poll(&rig.harness, WIRE)
        .await
        .expect("the maps")
        .maps
        .into_iter()
        .map(|map| map.map_name)
        .collect()
}

/// A copy of the saved map `from` saved as `to`.
fn copy_map(rig: &Rig, from: &str, to: &str) {
    let target = rig.maps.join(to);
    std::fs::create_dir_all(&target).expect("a map's directory");
    for entry in std::fs::read_dir(rig.maps.join(from)).expect("the saved map") {
        let entry = entry.expect("a file of the map");
        std::fs::copy(entry.path(), target.join(entry.file_name())).expect("a copied file");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_saved_maps_list_by_name_and_removing_the_loaded_map_unloads_it() {
    let rig = Rig::mapped_and_loaded("remove").await;
    copy_map(&rig, "lab", "zoo");
    copy_map(&rig, "lab", "attic");
    assert_eq!(listed(&rig).await, ["attic", "lab", "zoo"]);
    let remove = |name: &str| remove_map::RequestData {
        map_name: name.into(),
    };
    remove_map::poll(&rig.harness, &remove("lab"), WIRE)
        .await
        .expect("the loaded map is removed");
    let state = get_map_state::poll(&rig.harness, WIRE)
        .await
        .expect("a state");
    assert!(state.map.is_none() && !state.localized, "{state:?}");
    let refused = remove_map::poll(&rig.harness, &remove("lab"), WIRE)
        .await
        .expect_err("no map named lab is saved");
    assert_eq!(
        remove_map::Failure::of(&refused)
            .expect("an error reply")
            .kind,
        remove_map::FailureKind::Rejected
    );
    assert_eq!(listed(&rig).await, ["attic", "zoo"]);
}

// remove_map of the map being built ends its mapping and discards the map, as slam_toolbox's
// reset discards the map it builds (slam_toolbox 2.10.0 src/slam_toolbox_common.cpp:1380-1400):
// no map is loaded, no saved map has its name, the first map_poses after it is of the next
// mapping, whichever mapping takes the scan after the removal, and a mapping of the removed
// map's name starts.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn removing_the_map_being_built_ends_its_mapping_and_discards_it() {
    let mut rig = Rig::mapped_and_loaded("remove_building").await;
    rig.start_mapping("kitchen").await.expect("mapping starts");
    rig.scan().await;
    rig.wait_for_scans(1).await;
    let remove = |name: &str| remove_map::RequestData {
        map_name: name.into(),
    };
    remove_map::poll(&rig.harness, &remove("kitchen"), WIRE)
        .await
        .expect("the map being built is removed");
    let removed = at(rig.now_s.get());
    let state = get_map_state::poll(&rig.harness, WIRE)
        .await
        .expect("a state");
    assert!(
        state.map.is_none() && !state.mapping && !state.localized,
        "{state:?}"
    );
    assert_eq!(listed(&rig).await, ["lab"]);
    rig.scan().await;
    rig.start_mapping("pantry")
        .await
        .expect("a new mapping starts");
    rig.scan().await;
    let first = first_after(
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
        removed,
    )
    .await;
    assert_eq!(first.map_name, "pantry", "{first:?}");
    remove_map::poll(&rig.harness, &remove("pantry"), WIRE)
        .await
        .expect("the next map being built is removed");
    rig.start_mapping("kitchen")
        .await
        .expect("a mapping of the removed map's name starts");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn map_grids_carries_the_loaded_maps_grid() {
    let mut rig = Rig::mapped_and_loaded("grids").await;
    let state = get_map_state::poll(&rig.harness, WIRE)
        .await
        .expect("a state");
    let extent = state
        .map
        .and_then(|map| map.extent)
        .expect("the loaded map's extent");
    let grid = first_after(
        async || {
            rig.harness
                .emitted
                .room_map_map_grids
                .next()
                .await
                .ok()
                .flatten()
        },
        |grid: &map_grids::Message| grid.timestamp,
        // The grids of the finished and the loaded map, stamped at the clock's time then;
        // the grids of the map being built come before.
        at(rig.now_s.get() - 0.01),
    )
    .await;
    assert_eq!(
        (grid.frame.as_str(), grid.map_name.as_str()),
        ("map", "lab")
    );
    assert_eq!(grid.extent, Some(extent));
    assert_eq!(grid.cells.len(), (grid.columns * grid.rows) as usize);
    for state in [0, 100, 255] {
        assert!(grid.cells.contains(&state), "a cell of {state}");
    }
    assert!(grid.cells.iter().all(|cell| [0, 100, 255].contains(cell)));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_ray_that_ends_on_the_bases_own_body_marks_nothing() {
    let mut rig = Rig::start("own_body", "measured", "").await;
    rig.enqueue_mount();
    // A pole on the base, behind the lidar, ends the rays behind the base at 0.2 m.
    rig.own_body.set(Some([2.6, 3.1]));
    rig.start_mapping("lab").await.expect("mapping starts");
    rig.drive_a_loop().await;
    finish_mapping::poll(&rig.harness, WIRE)
        .await
        .expect("the map is saved");
    let grid = first_after(
        async || {
            rig.harness
                .emitted
                .room_map_map_grids
                .next()
                .await
                .ok()
                .flatten()
        },
        |grid: &map_grids::Message| grid.timestamp,
        // The grids of the finished and the loaded map, stamped at the clock's time then;
        // the grids of the map being built come before.
        at(rig.now_s.get() - 0.01),
    )
    .await;
    let [x_min, _, y_min, _] = grid.extent.expect("the saved map's extent");
    let away: Vec<[f64; 2]> = (0..grid.rows)
        .flat_map(|row| (0..grid.columns).map(move |column| (column, row)))
        .filter(|&(column, row)| grid.cells[(row * grid.columns + column) as usize] == 100)
        .map(|(column, row)| {
            [
                x_min + (f64::from(column) + 0.5) * grid.cell_size_m,
                y_min + (f64::from(row) + 0.5) * grid.cell_size_m,
            ]
        })
        .filter(|&center| distance_to_walls(center) > 0.15)
        .collect();
    assert!(
        away.is_empty(),
        "occupied cells away from every wall: {away:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_lidar_that_a_part_carries_stops_the_node() {
    let rig = Rig::start("carried", "measured", "left_arm").await;
    let stopped = rig.harness.node_runner().cancellation_token().clone();
    // A scan is sent again until one reaches the node, as the lidar streams them.
    tokio::time::timeout(HANG, async {
        loop {
            rig.scan().await;
            tokio::select! {
                () = stopped.cancelled() => break,
                () = tokio::time::sleep(std::time::Duration::from_millis(50)) => {}
            }
        }
    })
    .await
    .expect("the fault stops the node");
    let fault = rig.fault.take().expect("the node ends with a fault");
    assert!(
        fault.to_string().starts_with(
            "sensor_mounts' describe_sensors names \"mock-lidar\" a sensor that \"left_arm\" \
                 carries"
        ),
        "{fault}"
    );
}

/// The next grid on map_grids.
async fn next_grid(rig: &mut Rig) -> map_grids::Message {
    tokio::time::timeout(WIRE, rig.harness.emitted.room_map_map_grids.next())
        .await
        .expect("a grid within the wire's time")
        .expect("the topic stays open")
        .expect("a grid")
}

/// A grid period of 5 s and more, the base heard throughout.
async fn tick_a_grid_period(rig: &Rig) {
    for _ in 0..12 {
        rig.tick(0.5).await;
        rig.measure_base().await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_new_maps_grid_has_no_cell_until_its_first_scan() {
    let mut rig = Rig::start("first_grid", "measured", "").await;
    rig.enqueue_mount();
    rig.start_mapping("lab").await.expect("mapping starts");
    let started = next_grid(&mut rig).await;
    assert_eq!(
        (
            started.map_name.as_str(),
            started.extent,
            started.columns,
            started.rows
        ),
        ("lab", None, 0, 0),
        "the grid at start_mapping"
    );
    assert!(started.cells.is_empty(), "{:?}", started.cells);
    // Two grid periods with the base heard and no scan.
    tick_a_grid_period(&rig).await;
    tick_a_grid_period(&rig).await;
    rig.scan().await;
    rig.wait_for_scans(1).await;
    tick_a_grid_period(&rig).await;
    let scanned = next_grid(&mut rig).await;
    assert!(
        scanned.extent.is_some(),
        "the grid after start_mapping's has the first scan's cells: {scanned:?}"
    );
    assert_eq!(
        scanned.cells.len(),
        (scanned.columns * scanned.rows) as usize
    );
}

/// load_map of lab, then the map_load_timestamp of the grid it publishes.
async fn load_lab(rig: &mut Rig) -> std::time::SystemTime {
    load_map::poll(
        &rig.harness,
        &load_map::RequestData {
            map_name: "lab".into(),
        },
        WIRE,
    )
    .await
    .expect("the map loads");
    let loaded = next_grid(rig).await.map_load_timestamp;
    assert_eq!(loaded, rig.map_load_timestamp().await);
    loaded
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn map_grids_carries_when_its_map_was_loaded() {
    let mut rig = Rig::start("load_stamps", "measured", "").await;
    rig.enqueue_mount();
    rig.start_mapping("lab").await.expect("mapping starts");
    let started = next_grid(&mut rig).await.map_load_timestamp;
    assert_eq!(started, rig.map_load_timestamp().await);
    rig.scan().await;
    rig.wait_for_scans(1).await;
    // The grid of the first scan: the base stands still, so no later scan joins the graph.
    tick_a_grid_period(&rig).await;
    let scanned = next_grid(&mut rig).await;
    assert_eq!(scanned.map_load_timestamp, started, "the mapping's grid");
    let finished = finish_mapping::poll(&rig.harness, WIRE)
        .await
        .expect("the map is saved");
    let saved = next_grid(&mut rig).await;
    assert_eq!(
        (saved.map_load_timestamp, saved.extent),
        (started, Some(finished.map.extent)),
        "finish_mapping keeps the stamp of its mapping"
    );
    assert_eq!(saved.map_load_timestamp, rig.map_load_timestamp().await);
    let loaded = load_lab(&mut rig).await;
    assert!(loaded > started, "load_map: {loaded:?} after {started:?}");
    let reloaded = load_lab(&mut rig).await;
    assert!(
        reloaded > loaded,
        "a load of the loaded map: {reloaded:?} after {loaded:?}"
    );
    copy_map(&rig, "lab", "zoo");
    remove_map::poll(
        &rig.harness,
        &remove_map::RequestData {
            map_name: "zoo".into(),
        },
        WIRE,
    )
    .await
    .expect("zoo is removed");
    // The next grid is the next load's: remove_map published none.
    let after_removal = load_lab(&mut rig).await;
    assert!(
        after_removal > reloaded,
        "the grid after remove_map: {after_removal:?} after {reloaded:?}"
    );
    rig.start_mapping("kitchen").await.expect("mapping starts");
    let kitchen = next_grid(&mut rig).await;
    assert_eq!(kitchen.map_name, "kitchen");
    assert!(
        kitchen.map_load_timestamp > after_removal,
        "start_mapping: {:?} after {after_removal:?}",
        kitchen.map_load_timestamp
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn describe_base_is_asked_again_until_it_answers() {
    // The mock base serves no describe_base on its own: each ask parks for the test.
    let rig = Rig::start_with("asked_again", "measured", "", 0).await;
    rig.measure_base().await;
    let asks = &rig.mocks.deps.base.describe_base;
    // The first ask gets no answer, and the node asks again.
    drop(asks.next_request(HANG).await.expect("the first ask"));
    asks.next_request(HANG)
        .await
        .expect("the node asks again")
        .respond(common::base_answer("measured"))
        .await
        .expect("the answer goes out");
    rig.enqueue_mount();
    rig.start_mapping("lab").await.expect("mapping starts");
}
