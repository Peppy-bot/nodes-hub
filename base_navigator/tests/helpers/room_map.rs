//! A fake room_map on the generated mock of the navigator's room_map link: the
//! grids of maps of boxes on map_grids, each of a load of its map; a map_poses
//! after each report of the base, placing the robot frame where it truly stands
//! in the map, by a map frame the test sets turned and moved in the world; and a
//! task that answers each get_map_state from the state the test sets, so no
//! request of the node waits in the mock when the rig shuts down, counting the
//! asks it answered. The test switches map_poses off, skips the next few,
//! reports the base not localized in the next few, and holds the answers of
//! get_map_state, as a silent mapper holds them. Each grid and each map_poses
//! it publishes joins the readings the rig awaits ([`super::lockstep`]).

use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

use control_core::sync::lock_ignoring_poison;
use frame_tree::arithmetic::quaternion_of_yaw;
use peppygen::consumed_services::room_map::get_map_state;
use peppygen::consumed_topics::room_map::map_grids::{
    MessageKeepoutZonesItem, MessageKeepoutZonesItemPolygon,
    MessageKeepoutZonesItemPolygonPointsItem, MessageSpeedZonesItem, MessageSpeedZonesItemPolygon,
    MessageSpeedZonesItemPolygonPointsItem,
};
use peppygen::consumed_topics::room_map::map_poses::MessageMapFromOdometry;
use peppygen::mock::deps::room_map::{self, map_grids, map_poses};
use tokio::sync::watch;
use tokio::task::JoinHandle;

use super::lockstep::{Awaited, Reading, Stream};
use super::mock_base::Planar;
use super::scene::Box3;
use super::{ODOMETRY_FRAME, OdometryReport, ns, wire};

/// The map frame, as room_map names it.
pub const MAP_FRAME: &str = "map";

/// How long the answering task waits for the node's next get_map_state: a
/// bound no test reaches.
const NEXT_ASK: Duration = Duration::from_secs(3600);

/// When room_map loaded the tests' maps, unless a test loads one again.
const LOADED_AT: Duration = Duration::from_secs(7);

/// What a zone of a map does: the base keeps out of a keepout zone, and keeps
/// at or below a speed zone's speed (m/s).
#[derive(Clone, Copy, Debug, PartialEq)]
enum FakeZoneKind {
    Keepout,
    Speed(f64),
}

/// A zone of a map: its name, its kind, and the rectangle from `min` to `max`
/// in map its outline draws.
#[derive(Clone, Debug, PartialEq)]
pub struct FakeZone {
    pub name: &'static str,
    kind: FakeZoneKind,
    pub min: [f64; 2],
    pub max: [f64; 2],
}

impl FakeZone {
    /// The keepout zone `name` over the rectangle from `min` to `max` in map.
    pub fn keepout(name: &'static str, min: [f64; 2], max: [f64; 2]) -> Self {
        Self {
            name,
            kind: FakeZoneKind::Keepout,
            min,
            max,
        }
    }

    /// The speed zone `name` of `max_speed_m_s` over the rectangle from `min`
    /// to `max` in map.
    pub fn speed(name: &'static str, min: [f64; 2], max: [f64; 2], max_speed_m_s: f64) -> Self {
        Self {
            name,
            kind: FakeZoneKind::Speed(max_speed_m_s),
            min,
            max,
        }
    }

    /// Whether `[x, y]`, in map, lies in the zone's rectangle.
    pub fn holds(&self, [x, y]: [f64; 2]) -> bool {
        (self.min[0]..=self.max[0]).contains(&x) && (self.min[1]..=self.max[1]).contains(&y)
    }

    /// The outline's points as map_grids gives them, the rectangle's corners
    /// counterclockwise, z 0.
    fn points(&self) -> Vec<[f64; 3]> {
        let ([x0, y0], [x1, y1]) = (self.min, self.max);
        vec![[x0, y0, 0.0], [x1, y0, 0.0], [x1, y1, 0.0], [x0, y1, 0.0]]
    }
}

/// A map of boxes: its name, when room_map loaded it, its cells' side, the
/// corner of its first cell in map, its columns and rows, the boxes it holds
/// occupied, in map, every other cell free, and its zones in their order.
#[derive(Clone, Debug, PartialEq)]
pub struct FakeMap {
    pub name: &'static str,
    pub loaded_at: SystemTime,
    pub cell_m: f64,
    pub origin: [f64; 2],
    pub columns: u32,
    pub rows: u32,
    pub occupied: Vec<Box3>,
    pub zones: Vec<FakeZone>,
}

impl FakeMap {
    /// The map `name`, loaded at [`LOADED_AT`], 10 m along map's x from -3 m
    /// and 6 m along its y from -3 m, in cells of 0.05 m, holding `occupied`.
    pub fn named(name: &'static str, occupied: &[Box3]) -> Self {
        Self {
            name,
            loaded_at: SystemTime::UNIX_EPOCH + LOADED_AT,
            cell_m: 0.05,
            origin: [-3.0, -3.0],
            columns: 200,
            rows: 120,
            occupied: occupied.to_vec(),
            zones: Vec::new(),
        }
    }

    /// The map with `zones`, as add_zones and remove_zones leave a map's zones.
    pub fn with_zones(&self, zones: Vec<FakeZone>) -> Self {
        Self {
            zones,
            ..self.clone()
        }
    }

    /// `[x_min, x_max, y_min, y_max]` in map, as room_map gives a map's extent.
    pub fn extent(&self) -> [f64; 4] {
        let [x, y] = self.origin;
        [
            x,
            x + f64::from(self.columns) * self.cell_m,
            y,
            y + f64::from(self.rows) * self.cell_m,
        ]
    }

    /// The map loaded again `later` after its load.
    pub fn loaded_again(&self, later: Duration) -> Self {
        Self {
            loaded_at: self.loaded_at + later,
            ..self.clone()
        }
    }

    /// The map's grid stamped `timestamp`: 100 each cell whose center a box
    /// covers, 0 every other, row by row from the first.
    pub fn grid(&self, timestamp: SystemTime) -> map_grids::Message {
        let [x, y] = self.origin;
        let cells = (0..self.rows)
            .flat_map(|row| (0..self.columns).map(move |column| (column, row)))
            .map(|(column, row)| {
                let center = [
                    x + (f64::from(column) + 0.5) * self.cell_m,
                    y + (f64::from(row) + 0.5) * self.cell_m,
                ];
                if self.occupied.iter().any(|b| b.covers(center)) {
                    100
                } else {
                    0
                }
            })
            .collect();
        map_grids::Message {
            frame: MAP_FRAME.to_string(),
            timestamp,
            map_name: self.name.to_string(),
            map_load_timestamp: self.loaded_at,
            cell_size_m: self.cell_m,
            extent: Some(self.extent()),
            columns: self.columns,
            rows: self.rows,
            cells,
            keepout_zones: self
                .zones
                .iter()
                .filter(|zone| zone.kind == FakeZoneKind::Keepout)
                .map(|zone| MessageKeepoutZonesItem {
                    name: zone.name.to_string(),
                    polygon: MessageKeepoutZonesItemPolygon {
                        frame: MAP_FRAME.to_string(),
                        timestamp: None,
                        points: zone
                            .points()
                            .into_iter()
                            .map(|position| MessageKeepoutZonesItemPolygonPointsItem { position })
                            .collect(),
                    },
                })
                .collect(),
            speed_zones: self
                .zones
                .iter()
                .filter_map(|zone| match zone.kind {
                    FakeZoneKind::Speed(max_speed_m_s) => Some((zone, max_speed_m_s)),
                    FakeZoneKind::Keepout => None,
                })
                .map(|(zone, max_speed_m_s)| MessageSpeedZonesItem {
                    name: zone.name.to_string(),
                    polygon: MessageSpeedZonesItemPolygon {
                        frame: MAP_FRAME.to_string(),
                        timestamp: None,
                        points: zone
                            .points()
                            .into_iter()
                            .map(|position| MessageSpeedZonesItemPolygonPointsItem { position })
                            .collect(),
                    },
                    max_speed_m_s,
                })
                .collect(),
        }
    }

    /// get_map_state's map, as room_map describes the loaded map.
    pub fn described(&self) -> get_map_state::ResponseDataMap {
        get_map_state::ResponseDataMap {
            map_name: self.name.to_string(),
            cell_size_m: self.cell_m,
            extent: Some(self.extent()),
            scans: 120,
            mapping_start_timestamp: SystemTime::UNIX_EPOCH,
            map_load_timestamp: self.loaded_at,
        }
    }
}

/// room_map's estimate of the robot frame in its loaded map: the map it is
/// in, where the world stands in that map, and whether the base is localized.
#[derive(Clone, Debug, PartialEq)]
pub struct FakeEstimate {
    pub map_name: &'static str,
    pub loaded_at: SystemTime,
    pub map_from_world: Planar,
    pub localized: bool,
}

/// What the fake gives, as the test sets it.
#[derive(Clone, Debug)]
pub struct RoomState {
    /// What get_map_state answers.
    pub answer: get_map_state::ResponseData,
    /// Whether get_map_state answers; while it does not, each ask waits.
    pub answers: bool,
    /// The estimate the map_poses carry, none while room_map holds none.
    pub estimate: Option<FakeEstimate>,
    /// Whether a map_poses follows each report of the base.
    pub poses_on: bool,
    /// An earlier report to republish instead of the current one.
    pub replay: Option<OdometryReport>,
    /// How many of the next reports of the base get no map_poses.
    pub skip_poses: usize,
    /// How many of the next map_poses report the base not localized.
    pub unlocalized_poses: usize,
}

impl RoomState {
    /// `map` loaded and the base localized in it, the world standing in map
    /// at `map_from_world`.
    pub fn localized_in(map: &FakeMap, map_from_world: Planar) -> Self {
        Self {
            answer: get_map_state::ResponseData::new(
                Some(map.described()),
                false,
                false,
                false,
                true,
            ),
            answers: true,
            estimate: Some(FakeEstimate {
                map_name: map.name,
                loaded_at: map.loaded_at,
                map_from_world,
                localized: true,
            }),
            poses_on: true,
            replay: None,
            skip_poses: 0,
            unlocalized_poses: 0,
        }
    }

    /// The next map_poses, if the fake publishes one for this report.
    fn next_pose(&mut self, report: OdometryReport) -> Option<map_poses::Message> {
        if !self.poses_on {
            return None;
        }
        if self.skip_poses > 0 {
            self.skip_poses -= 1;
            return None;
        }
        let estimate = self.estimate.as_ref()?;
        let unlocalized = self.unlocalized_poses > 0;
        self.unlocalized_poses = self.unlocalized_poses.saturating_sub(1);
        Some(map_pose(
            estimate,
            self.replay.unwrap_or(report),
            !unlocalized,
        ))
    }
}

/// `inner`, a pose in the frame `outer` places, in the frame `outer` is
/// placed in.
pub fn placed(outer: Planar, inner: Planar) -> Planar {
    let (sin, cos) = outer.yaw.sin_cos();
    Planar {
        x: outer.x + cos * inner.x - sin * inner.y,
        y: outer.y + sin * inner.x + cos * inner.y,
        yaw: outer.yaw + inner.yaw,
    }
}

/// The map pose and transform at the same odometry sample.
fn map_pose(
    estimate: &FakeEstimate,
    report: OdometryReport,
    localized: bool,
) -> map_poses::Message {
    let pose = placed(estimate.map_from_world, report.truth);
    let odom = report.odometry;
    let yaw = pose.yaw - odom.yaw;
    let (sin, cos) = yaw.sin_cos();
    map_poses::Message {
        frame: MAP_FRAME.to_string(),
        timestamp: wire(report.stamp_ns),
        map_load_timestamp: estimate.loaded_at,
        odometry_start_timestamp: wire(report.start_ns),
        map_from_odometry: MessageMapFromOdometry {
            frame: MAP_FRAME.to_string(),
            child_frame: ODOMETRY_FRAME.to_string(),
            position: [
                pose.x - cos * odom.x + sin * odom.y,
                pose.y - sin * odom.x - cos * odom.y,
                0.0,
            ],
            orientation: quaternion_of_yaw(yaw),
        },
        map_name: estimate.map_name.to_string(),
        position: [pose.x, pose.y, 0.0],
        orientation: quaternion_of_yaw(pose.yaw),
        position_std_m: 0.05,
        orientation_std_rad: 0.02,
        localized: localized && estimate.localized,
    }
}

/// The fake room_map: its mock, the state the test sets, the task that
/// answers get_map_state, which ends with the fake, the number of asks it
/// answered, and the readings the rig awaits, which each grid and each
/// map_poses it publishes joins.
pub struct FakeRoomMap {
    mock: Arc<room_map::Mock>,
    pub state: Arc<Mutex<RoomState>>,
    answering: JoinHandle<()>,
    answered: watch::Receiver<u64>,
    awaited: Awaited,
}

impl Drop for FakeRoomMap {
    fn drop(&mut self) {
        self.answering.abort();
    }
}

/// Answer each get_map_state of the node from `state` while it answers,
/// counting each answer in `answered` once it went out; while it does not,
/// hold each ask unanswered.
async fn answer_each(
    mock: Arc<room_map::Mock>,
    state: Arc<Mutex<RoomState>>,
    answered: watch::Sender<u64>,
) {
    let mut held = Vec::new();
    while let Ok(responder) = mock.get_map_state.next_request(NEXT_ASK).await {
        let (answers, answer) = {
            let state = lock_ignoring_poison(&state);
            (state.answers, state.answer.clone())
        };
        if !answers {
            held.push(responder);
            continue;
        }
        // An ask the node gave up on takes no answer, which nothing reads.
        let _ = responder.respond(answer).await;
        answered.send_modify(|count| *count += 1);
    }
}

impl FakeRoomMap {
    /// The fake on `mock`, giving `state`, each of its publishes joining
    /// `awaited`.
    pub fn new(mock: room_map::Mock, state: RoomState, awaited: Awaited) -> Self {
        let mock = Arc::new(mock);
        let state = Arc::new(Mutex::new(state));
        let (counting, answered) = watch::channel(0);
        let answering = tokio::spawn(answer_each(mock.clone(), state.clone(), counting));
        Self {
            mock,
            state,
            answering,
            answered,
            awaited,
        }
    }

    /// The asks of get_map_state the fake answered, which a test reads changes of.
    pub fn answered(&self) -> watch::Receiver<u64> {
        self.answered.clone()
    }

    /// Whether the fake answers get_map_state.
    pub fn answers(&self) -> bool {
        lock_ignoring_poison(&self.state).answers
    }

    /// Change the state the fake gives.
    pub fn set(&self, change: impl FnOnce(&mut RoomState)) {
        change(&mut lock_ignoring_poison(&self.state));
    }

    /// Publish the grid of `map` stamped `timestamp`.
    pub async fn publish_grid(&self, map: &FakeMap, timestamp: SystemTime) {
        self.mock
            .map_grids
            .publish(&map.grid(timestamp))
            .await
            .expect("the fake publishes the map's grid");
        self.awaited.published(Reading {
            stream: Stream::MapGrids,
            stamp_ns: ns(timestamp),
        });
    }

    /// Publish the map_poses that follows this report, if any.
    pub async fn follow_report(&self, report: OdometryReport) {
        let pose = lock_ignoring_poison(&self.state).next_pose(report);
        if let Some(pose) = pose {
            self.mock
                .map_poses
                .publish(&pose)
                .await
                .expect("the fake publishes map_poses");
            self.awaited.published(Reading {
                stream: Stream::MapPoses,
                stamp_ns: ns(pose.timestamp),
            });
        }
    }
}
