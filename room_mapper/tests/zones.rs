//! room_map:v1's zones and saved grids over the wire, on the rig of `common`: zones added to
//! a saved map are given again after a restart and a load_map, ride map_grids with the
//! grid and the timestamp of the message before, and go with remove_map; add_zones takes
//! each zone on its own as Nav2's AddShapes takes a shape, replacing a zone of the same
//! name in its place, refusing the zones it cannot take and naming each; a whole call is
//! refused for a map no saved map names, the map being built among them, or an outline in
//! another frame; a name given twice in one call holds its later zone; remove_zones
//! removes the names it finds as RemoveShapes does and names the others; clear_zones
//! removes every zone as RemoveShapes with all_objects does, a zones file that does not
//! read among them, which fails get_zones and load_map; and get_map gives a saved map's
//! grid as its saved files hold it.

// The fixture's module re-exports a member's request data alone: the records of its lists
// are the served member's.
use peppygen::exposed_services::room_map::add_zones as items;
use peppygen::fixtures::emitted_topics::room_map::map_grids;
use peppygen::fixtures::exposed_services::room_map::{
    add_zones, clear_zones, get_map, get_map_state, get_zones, load_map, remove_map, remove_zones,
};

mod common;
use common::{Rig, WIRE, mount_answer};

/// A keepout zone `name` over `corners` in `frame`.
fn keepout_in(name: &str, frame: &str, corners: &[[f64; 3]]) -> items::AddZonesKeepoutZonesItem {
    items::AddZonesKeepoutZonesItem {
        name: name.into(),
        polygon: items::AddZonesKeepoutZonesItemPolygon {
            frame: frame.into(),
            timestamp: None,
            points: corners
                .iter()
                .map(|&position| items::AddZonesKeepoutZonesItemPolygonPointsItem { position })
                .collect(),
        },
    }
}

/// A keepout zone `name`, the square of side `side` (m) whose least corner is `[x, y]`.
fn keepout(name: &str, [x, y]: [f64; 2], side: f64) -> items::AddZonesKeepoutZonesItem {
    keepout_in(name, "map", &square([x, y], side))
}

/// A speed zone `name` of `max_speed_m_s` over `corners`, in map.
fn speed(name: &str, corners: &[[f64; 3]], max_speed_m_s: f64) -> items::AddZonesSpeedZonesItem {
    items::AddZonesSpeedZonesItem {
        name: name.into(),
        polygon: items::AddZonesSpeedZonesItemPolygon {
            frame: "map".into(),
            timestamp: None,
            points: corners
                .iter()
                .map(|&position| items::AddZonesSpeedZonesItemPolygonPointsItem { position })
                .collect(),
        },
        max_speed_m_s,
    }
}

/// The corners of the square of side `side` (m) whose least corner is `[x, y]`.
fn square([x, y]: [f64; 2], side: f64) -> Vec<[f64; 3]> {
    vec![
        [x, y, 0.0],
        [x + side, y, 0.0],
        [x + side, y + side, 0.0],
        [x, y + side, 0.0],
    ]
}

/// add_zones' answer for `keepout_zones` and `speed_zones` on the map `map_name`.
async fn add(
    rig: &Rig,
    map_name: &str,
    keepout_zones: Vec<items::AddZonesKeepoutZonesItem>,
    speed_zones: Vec<items::AddZonesSpeedZonesItem>,
) -> Result<(), add_zones::Failure> {
    add_lists(rig, map_name, Some(keepout_zones), Some(speed_zones)).await
}

/// add_zones' answer for the lists `keepout_zones` and `speed_zones`, each left out when
/// none, on the map `map_name`.
async fn add_lists(
    rig: &Rig,
    map_name: &str,
    keepout_zones: Option<Vec<items::AddZonesKeepoutZonesItem>>,
    speed_zones: Option<Vec<items::AddZonesSpeedZonesItem>>,
) -> Result<(), add_zones::Failure> {
    add_zones::poll(
        &rig.harness,
        &add_zones::RequestData {
            map_name: map_name.into(),
            keepout_zones,
            speed_zones,
        },
        WIRE,
    )
    .await
    .map_err(|error| add_zones::Failure::of(&error).expect("an error reply"))
}

/// get_zones' answer for `map_name`.
async fn zones_of(rig: &Rig, map_name: &str) -> Result<get_zones::Response, get_zones::Failure> {
    get_zones::poll(
        &rig.harness,
        &get_zones::RequestData {
            map_name: map_name.into(),
        },
        WIRE,
    )
    .await
    .map_err(|error| get_zones::Failure::of(&error).expect("an error reply"))
}

/// The names get_zones gives for `map_name`: its keepout zones' and its speed zones'.
async fn names_of(rig: &Rig, map_name: &str) -> (Vec<String>, Vec<String>) {
    let zones = zones_of(rig, map_name).await.expect("the map's zones");
    (
        zones
            .keepout_zones
            .into_iter()
            .map(|zone| zone.name)
            .collect(),
        zones
            .speed_zones
            .into_iter()
            .map(|zone| zone.name)
            .collect(),
    )
}

/// remove_zones' answer for `names` of `map_name`.
async fn remove(rig: &Rig, map_name: &str, names: &[&str]) -> Result<(), remove_zones::Failure> {
    remove_zones::poll(
        &rig.harness,
        &remove_zones::RequestData {
            map_name: map_name.into(),
            names: names.iter().map(|&name| name.into()).collect(),
        },
        WIRE,
    )
    .await
    .map_err(|error| remove_zones::Failure::of(&error).expect("an error reply"))
}

/// clear_zones' answer for `map_name`.
async fn clear(rig: &Rig, map_name: &str) -> Result<(), clear_zones::Failure> {
    clear_zones::poll(
        &rig.harness,
        &clear_zones::RequestData {
            map_name: map_name.into(),
        },
        WIRE,
    )
    .await
    .map_err(|error| clear_zones::Failure::of(&error).expect("an error reply"))
}

/// The loaded map's extent, `[x_min, x_max, y_min, y_max]`.
async fn loaded_extent(rig: &Rig) -> [f64; 4] {
    get_map_state::poll(&rig.harness, WIRE)
        .await
        .expect("a state")
        .map
        .and_then(|map| map.extent)
        .expect("the loaded map's extent")
}

/// The next grid on map_grids.
async fn next_grid(rig: &mut Rig) -> map_grids::Message {
    tokio::time::timeout(WIRE, rig.harness.emitted.room_map_map_grids.next())
        .await
        .expect("a grid within the wire's time")
        .expect("the topic stays open")
        .expect("a grid")
}

/// The grids on map_grids up to the first whose keepout zones `holds` accepts, with the
/// grid before it.
async fn grid_whose_zones(
    rig: &mut Rig,
    holds: impl Fn(&[map_grids::MessageKeepoutZonesItem]) -> bool,
) -> (map_grids::Message, map_grids::Message) {
    let mut before = next_grid(rig).await;
    loop {
        let grid = next_grid(rig).await;
        if holds(&grid.keepout_zones) {
            return (before, grid);
        }
        before = grid;
    }
}

fn load(map_name: &str) -> load_map::RequestData {
    load_map::RequestData {
        map_name: map_name.into(),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn zones_ride_map_grids_last_across_a_restart_and_a_load_and_go_with_their_map() {
    let mut rig = Rig::mapped_and_loaded("zones_kept").await;
    let [x_min, x_max, y_min, y_max] = loaded_extent(&rig).await;
    let far_corner = [
        [x_max - 0.5, y_max - 0.5, 0.0],
        [x_max, y_max - 0.5, 0.0],
        [x_max, y_max, 0.0],
    ];
    // A later clock: the zones' message keeps the timestamp of the grid before it.
    rig.tick(1.0).await;
    add(
        &rig,
        "lab",
        vec![keepout("stairs", [x_min + 0.5, y_min + 0.5], 0.5)],
        vec![speed("hall", &far_corner, 0.25)],
    )
    .await
    .expect("the zones are added, a point on the far edges among them");
    let given = zones_of(&rig, "lab").await.expect("the map's zones");
    assert_eq!(given.keepout_zones.len(), 1);
    let stairs = &given.keepout_zones[0];
    assert_eq!(stairs.name, "stairs");
    assert_eq!(
        (stairs.polygon.frame.as_str(), stairs.polygon.timestamp),
        ("map", None)
    );
    assert_eq!(
        stairs
            .polygon
            .points
            .iter()
            .map(|point| point.position)
            .collect::<Vec<_>>(),
        square([x_min + 0.5, y_min + 0.5], 0.5)
    );
    assert_eq!(given.speed_zones.len(), 1);
    assert_eq!(
        (
            given.speed_zones[0].name.as_str(),
            given.speed_zones[0].max_speed_m_s
        ),
        ("hall", 0.25)
    );
    let (before, zoned) = grid_whose_zones(&mut rig, |zones| !zones.is_empty()).await;
    assert_eq!(
        (zoned.timestamp, zoned.map_load_timestamp, &zoned.cells),
        (before.timestamp, before.map_load_timestamp, &before.cells),
        "a change of the zones carries the grid and the timestamps of the message before"
    );
    assert_eq!(zoned.keepout_zones[0].name, "stairs");
    assert_eq!(zoned.speed_zones[0].name, "hall");
    assert_eq!(zoned.speed_zones[0].polygon.points.len(), 3);

    let mut rig = rig.restart("measured", "", 8).await;
    assert_eq!(
        names_of(&rig, "lab").await,
        (vec!["stairs".to_owned()], vec!["hall".to_owned()]),
        "the zones last across a restart"
    );
    load_map::poll(&rig.harness, &load("lab"), WIRE)
        .await
        .expect("the map loads");
    let loaded = next_grid(&mut rig).await;
    assert_eq!(
        loaded.keepout_zones.len(),
        1,
        "the loaded map's grid holds its zones"
    );
    assert_eq!(loaded.speed_zones.len(), 1);

    remove_map::poll(
        &rig.harness,
        &remove_map::RequestData {
            map_name: "lab".into(),
        },
        WIRE,
    )
    .await
    .expect("the map is removed");
    assert_eq!(
        zones_of(&rig, "lab").await.expect_err("no map").kind,
        get_zones::FailureKind::Rejected
    );
    assert!(!rig.maps.join("lab").exists(), "the zones go with the map");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn add_zones_takes_each_zone_it_can_and_names_each_it_refuses() {
    let rig = Rig::mapped_and_loaded("zones_refused").await;
    let [x_min, x_max, y_min, _] = loaded_extent(&rig).await;
    let inside = [x_min + 0.5, y_min + 0.5];
    let mut two_points = square(inside, 0.5);
    two_points.truncate(2);
    let mut not_finite = square(inside, 0.5);
    not_finite[1][0] = f64::NAN;
    let mut off_the_floor = square(inside, 0.5);
    off_the_floor[2][2] = 0.01;
    let refused = add(
        &rig,
        "lab",
        vec![
            keepout_in("pair", "map", &two_points),
            keepout("kept", inside, 0.5),
            keepout_in("not_finite", "map", &not_finite),
            keepout_in("raised", "map", &off_the_floor),
            keepout("outside", [x_max - 0.2, y_min + 0.5], 0.5),
            keepout("Stairs", inside, 0.5),
        ],
        vec![
            speed("still", &square(inside, 0.5), 0.0),
            speed("slow", &square(inside, 0.5), 0.1),
            speed("infinite", &square(inside, 0.5), f64::INFINITY),
        ],
    )
    .await
    .expect_err("zones are refused");
    assert_eq!(refused.kind, add_zones::FailureKind::Rejected);
    for named in [
        "keepout_zones[0] \"pair\"",
        "keepout_zones[2] \"not_finite\"",
        "keepout_zones[3] \"raised\"",
        "keepout_zones[4] \"outside\"",
        "keepout_zones[5] \"Stairs\"",
        "speed_zones[0] \"still\"",
        "speed_zones[2] \"infinite\"",
    ] {
        assert!(
            refused.message.contains(named),
            "{named}: {}",
            refused.message
        );
    }
    for taken in ["keepout_zones[1]", "speed_zones[1]"] {
        assert!(
            !refused.message.contains(taken),
            "{taken}: {}",
            refused.message
        );
    }
    assert_eq!(
        names_of(&rig, "lab").await,
        (vec!["kept".to_owned()], vec!["slow".to_owned()]),
        "the zones it took stand"
    );

    let unknown = add(&rig, "attic", vec![keepout("kept", inside, 0.5)], vec![])
        .await
        .expect_err("no saved map is named attic");
    assert_eq!(unknown.kind, add_zones::FailureKind::Rejected);
    let in_odom = add(
        &rig,
        "lab",
        vec![
            keepout("first", inside, 0.25),
            keepout_in("second", "odom", &square(inside, 0.25)),
        ],
        vec![],
    )
    .await
    .expect_err("an outline in odom");
    assert_eq!(in_odom.kind, add_zones::FailureKind::Rejected);
    assert!(in_odom.message.contains("keepout_zones[1]"), "{in_odom:?}");
    assert_eq!(
        names_of(&rig, "lab").await,
        (vec!["kept".to_owned()], vec!["slow".to_owned()]),
        "a refused call changes no zone"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_zone_replaces_the_zone_of_its_name_in_its_place_and_remove_zones_names_the_missing() {
    let rig = Rig::mapped_and_loaded("zones_replaced").await;
    let [x_min, _, y_min, _] = loaded_extent(&rig).await;
    let at = |offset: f64| [x_min + 0.5 + offset, y_min + 0.5];
    add(
        &rig,
        "lab",
        vec![
            keepout("a", at(0.0), 0.2),
            keepout("b", at(0.5), 0.2),
            keepout("c", at(1.0), 0.2),
        ],
        vec![],
    )
    .await
    .expect("three zones");
    add(
        &rig,
        "lab",
        vec![keepout("b", at(1.5), 0.3), keepout("d", at(2.0), 0.2)],
        vec![],
    )
    .await
    .expect("b replaced and d added");
    let given = zones_of(&rig, "lab").await.expect("the map's zones");
    assert_eq!(
        given
            .keepout_zones
            .iter()
            .map(|zone| zone.name.as_str())
            .collect::<Vec<_>>(),
        ["a", "b", "c", "d"],
        "a replaced zone keeps its place"
    );
    assert_eq!(
        given.keepout_zones[1].polygon.points[0].position,
        [at(1.5)[0], at(1.5)[1], 0.0]
    );
    add(
        &rig,
        "lab",
        vec![],
        vec![speed("c", &square(at(1.0), 0.2), 0.3)],
    )
    .await
    .expect("c becomes a speed zone");
    assert_eq!(
        names_of(&rig, "lab").await,
        (
            vec!["a".to_owned(), "b".to_owned(), "d".to_owned()],
            vec!["c".to_owned()]
        )
    );

    let missing = remove(&rig, "lab", &["a", "zz", "c", "a"])
        .await
        .expect_err("zz and the second a are missing");
    assert_eq!(missing.kind, remove_zones::FailureKind::Rejected);
    assert!(
        missing.message.contains("\"zz\", \"a\""),
        "each name the map holds no zone of then, in order: {}",
        missing.message
    );
    assert_eq!(
        names_of(&rig, "lab").await,
        (vec!["b".to_owned(), "d".to_owned()], vec![]),
        "the names it found are removed"
    );
    remove(&rig, "lab", &["b", "d"])
        .await
        .expect("the rest removed");
    assert!(
        !rig.maps.join("lab").join("zones.json").exists(),
        "a map with no zones has no zones file"
    );
    assert_eq!(
        remove(&rig, "attic", &["b"])
            .await
            .expect_err("no map")
            .kind,
        remove_zones::FailureKind::Rejected
    );
}

/// The cells of the map saver's `map.pgm` in `directory`, as map_grids gives a grid: row
/// by row from y_min, 0 free, 100 occupied and 255 unknown, from the image's 254, 0 and
/// 205, its rows from y_max.
fn saved_image_cells(directory: &std::path::Path) -> (u32, u32, Vec<u8>) {
    let bytes = std::fs::read(directory.join("map.pgm")).expect("the saved image");
    let mut fields = Vec::new();
    let mut at = 0;
    while fields.len() < 4 {
        while bytes[at].is_ascii_whitespace() {
            at += 1;
        }
        if bytes[at] == b'#' {
            while bytes[at] != b'\n' {
                at += 1;
            }
            continue;
        }
        let start = at;
        while !bytes[at].is_ascii_whitespace() {
            at += 1;
        }
        fields.push(String::from_utf8_lossy(&bytes[start..at]).into_owned());
    }
    assert_eq!((fields[0].as_str(), fields[3].as_str()), ("P5", "255"));
    let width: u32 = fields[1].parse().expect("a width");
    let height: u32 = fields[2].parse().expect("a height");
    let pixels = &bytes[at + 1..];
    let cells = (0..height)
        .rev()
        .flat_map(|row| (0..width).map(move |column| (row, column)))
        .map(
            |(row, column)| match pixels[(row * width + column) as usize] {
                254 => 0,
                0 => 100,
                205 => 255,
                other => panic!("the saver writes no pixel {other}"),
            },
        )
        .collect();
    (width, height, cells)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn get_map_gives_the_cells_of_a_saved_maps_grid() {
    let mut rig = Rig::mapped_and_loaded("saved_grid").await;
    let request = |name: &str| get_map::RequestData {
        map_name: name.into(),
    };
    let given = get_map::poll(&rig.harness, &request("lab"), WIRE)
        .await
        .expect("the saved map's grid");
    let (width, height, cells) = saved_image_cells(&rig.maps.join("lab"));
    assert_eq!((given.columns, given.rows), (width, height));
    assert_eq!(given.cells, cells, "cell for cell, the saved image's");
    assert_eq!(given.extent, loaded_extent(&rig).await);
    let loaded = loop {
        let grid = next_grid(&mut rig).await;
        if grid.extent == Some(given.extent) && grid.cells.len() == cells.len() {
            break grid;
        }
    };
    assert_eq!(
        (loaded.cell_size_m, loaded.cells),
        (given.cell_size_m, given.cells),
        "the grid map_grids gives once the map is loaded"
    );
    let unknown = get_map::poll(&rig.harness, &request("attic"), WIRE)
        .await
        .expect_err("no saved map is named attic");
    assert_eq!(
        get_map::Failure::of(&unknown).expect("an error reply").kind,
        get_map::FailureKind::Rejected
    );
}

// The map being built holds no zone: each zone member refuses it with rejected, naming it
// as the map being built.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_map_being_built_holds_no_zone() {
    let rig = Rig::start("zones_building", "measured", "").await;
    rig.mocks
        .deps
        .transform_lookup
        .lookup_transform
        .enqueue_response(mount_answer())
        .expect("a lookup answer");
    rig.start_mapping_unread("draft")
        .await
        .expect("mapping starts");
    let building = "is being built";
    let added = add(&rig, "draft", vec![keepout("a", [0.0, 0.0], 0.2)], vec![])
        .await
        .expect_err("the map being built");
    assert_eq!(added.kind, add_zones::FailureKind::Rejected);
    assert!(added.message.contains(building), "{}", added.message);
    let given = zones_of(&rig, "draft")
        .await
        .expect_err("the map being built");
    assert_eq!(given.kind, get_zones::FailureKind::Rejected);
    assert!(given.message.contains(building), "{}", given.message);
    let removed = remove(&rig, "draft", &["a"])
        .await
        .expect_err("the map being built");
    assert_eq!(removed.kind, remove_zones::FailureKind::Rejected);
    assert!(removed.message.contains(building), "{}", removed.message);
    let cleared = clear(&rig, "draft").await.expect_err("the map being built");
    assert_eq!(cleared.kind, clear_zones::FailureKind::Rejected);
    assert!(cleared.message.contains(building), "{}", cleared.message);
}

// One name twice in one add_zones call: its later zone replaces the earlier one in its
// place, of either kind, as the zone of a name the map holds is replaced.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_name_given_twice_in_one_call_holds_its_later_zone() {
    let rig = Rig::mapped_and_loaded("zones_twice").await;
    let [x_min, _, y_min, _] = loaded_extent(&rig).await;
    let at = |offset: f64| [x_min + 0.5 + offset, y_min + 0.5];
    add(
        &rig,
        "lab",
        vec![
            keepout("a", at(0.0), 0.2),
            keepout("b", at(0.5), 0.2),
            keepout("a", at(1.0), 0.3),
        ],
        vec![speed("b", &square(at(1.5), 0.2), 0.2)],
    )
    .await
    .expect("every zone is taken");
    let given = zones_of(&rig, "lab").await.expect("the map's zones");
    assert_eq!(
        given
            .keepout_zones
            .iter()
            .map(|zone| (zone.name.as_str(), zone.polygon.points[0].position))
            .collect::<Vec<_>>(),
        [("a", [at(1.0)[0], at(1.0)[1], 0.0])],
        "the later a in the first a's place"
    );
    assert_eq!(
        given
            .speed_zones
            .iter()
            .map(|zone| (zone.name.as_str(), zone.max_speed_m_s))
            .collect::<Vec<_>>(),
        [("b", 0.2)],
        "the speed zone b in the keepout zone b's place"
    );
}

// clear_zones removes every zone of the map, and map_grids carries the loaded map with
// none, with the grid and the timestamps of the message before; a zones file that does not
// read fails get_zones and load_map with attempt_failed, and clear_zones removes it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn clear_zones_removes_every_zone_a_zones_file_that_does_not_read_among_them() {
    let mut rig = Rig::mapped_and_loaded("zones_cleared").await;
    let [x_min, _, y_min, _] = loaded_extent(&rig).await;
    let inside = [x_min + 0.5, y_min + 0.5];
    add(
        &rig,
        "lab",
        vec![keepout("a", inside, 0.2)],
        vec![speed("b", &square(inside, 0.4), 0.2)],
    )
    .await
    .expect("two zones");
    let (_, zoned) = grid_whose_zones(&mut rig, |zones| !zones.is_empty()).await;
    clear(&rig, "lab").await.expect("the zones are cleared");
    let cleared = next_grid(&mut rig).await;
    assert!(
        cleared.keepout_zones.is_empty() && cleared.speed_zones.is_empty(),
        "no zone"
    );
    assert_eq!(
        (
            cleared.timestamp,
            cleared.map_load_timestamp,
            &cleared.cells
        ),
        (zoned.timestamp, zoned.map_load_timestamp, &zoned.cells),
        "a clear carries the grid and the timestamps of the message before"
    );
    assert_eq!(names_of(&rig, "lab").await, (vec![], vec![]));
    let file = rig.maps.join("lab").join("zones.json");
    assert!(!file.exists(), "a map with no zones has no zones file");

    std::fs::write(&file, "{\"zones\": [").expect("a torn zones file");
    let given = zones_of(&rig, "lab")
        .await
        .expect_err("the file does not read");
    assert_eq!(given.kind, get_zones::FailureKind::AttemptFailed);
    assert!(given.message.contains("clear_zones"), "{}", given.message);
    let loaded = load_map::poll(&rig.harness, &load("lab"), WIRE)
        .await
        .expect_err("the file does not read");
    assert_eq!(
        load_map::Failure::of(&loaded).expect("an error reply").kind,
        load_map::FailureKind::AttemptFailed
    );
    clear(&rig, "lab").await.expect("the torn file is removed");
    assert!(!file.exists());
    assert_eq!(names_of(&rig, "lab").await, (vec![], vec![]));
    assert_eq!(
        clear(&rig, "attic").await.expect_err("no map").kind,
        clear_zones::FailureKind::Rejected
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn add_zones_takes_a_list_left_out_as_no_zone_and_a_call_with_none_changes_nothing() {
    let rig = Rig::mapped_and_loaded("zones_lists_left_out").await;
    let [x_min, _, y_min, _] = loaded_extent(&rig).await;
    let inside = [x_min + 0.5, y_min + 0.5];
    add_lists(&rig, "lab", Some(vec![keepout("kept", inside, 0.5)]), None)
        .await
        .expect("keepout zones alone");
    assert_eq!(
        names_of(&rig, "lab").await,
        (vec!["kept".to_owned()], vec![]),
        "speed_zones left out adds no speed zone"
    );
    add_lists(
        &rig,
        "lab",
        None,
        Some(vec![speed("slow", &square(inside, 0.5), 0.1)]),
    )
    .await
    .expect("speed zones alone");
    assert_eq!(
        names_of(&rig, "lab").await,
        (vec!["kept".to_owned()], vec!["slow".to_owned()]),
        "keepout_zones left out adds no keepout zone"
    );
    add_lists(&rig, "lab", None, None)
        .await
        .expect("a call with no zone succeeds, as AddShapes with no shape");
    assert_eq!(
        names_of(&rig, "lab").await,
        (vec!["kept".to_owned()], vec!["slow".to_owned()]),
        "a call with no zone changes no zone"
    );
    assert_eq!(
        add_lists(&rig, "attic", None, None)
            .await
            .expect_err("no saved map is named attic")
            .kind,
        add_zones::FailureKind::Rejected
    );
}
