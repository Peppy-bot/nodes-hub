//! room_map's loaded map as the navigator reads it, for a navigation, a follow_path or a
//! compute_path whose poses are in the map frame. Two listeners follow the link and ask
//! nothing:
//!
//! - map_grids: each grid in map is of a load of the loaded map ([`MapLoad`]), its map's
//!   name and its map_load_timestamp; the newest is kept ([`LoadedGrid`]). A grid whose
//!   extent holds `columns` by `rows` cells of its cell's side from its least corner
//!   becomes navigation_core's saved grid ([`MapGrid`]); a new map's grid before its
//!   mapping read a scan, with no extent and no cell, builds none. A grid in another
//!   frame, with a cell off 0, 100 and 255, whose extent does not hold its cells, or with
//!   cells and no extent, is dropped and logged, its reason kept until a grid reads, and
//!   the grid before it stays.
//!   The navigator logs the first grid of each load. Each zone is a polygon of at
//!   least three points inside the grid's closed extent. Speed limits are positive.
//!   A grid with no extent has no zones. Each change to the zones starts a new
//!   generation.
//! - map_poses: each estimate carries its map load, odometry start and the transform
//!   from odom into map. Only a pose and transform in those frames on the floor plane
//!   are taken. The source timeout applies to both the pose timestamp and its arrival.
//!
//! A map-frame goal or compute_path asks get_map_state, the generated poll raced against
//! the source timeout on the node's clock ([`RoomLink::state`]). It waits up to the
//! source timeout from the answer for a fresh map_poses of the current odometry after
//! the ask, and a grid, both of the load in the answer ([`RoomMap::admitted_load`]).
//! At each step of a map-frame goal and before and after a compute_path's plan,
//! [`RoomMap::place`] gives where map stands in odom by the newest estimate and
//! the map's newest grid. It fails with not_localized if the grid or the estimate
//! belongs to another load, the base is not localized, or the current odometry
//! has no fresh map pose.
//! A plan of a navigation or a compute_path runs on [`PlanLattice`]: the map's
//! newest grid, padded with unknown cells out to the extent its poses were admitted
//! against. The follow, the stop and the turns read the grid of the floor alone, which
//! holds what the sensors see, for a goal in map too, as Nav2's controller, Spin and
//! BackUp read a local costmap that holds no static layer (nav2_bringup
//! params/nav2_params.yaml:251); the map's occupied cells count in the plans, as Nav2's
//! global costmap holds its static layer (:305).

use std::ops::ControlFlow;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

use control_core::geometry::Pose;
use control_core::latched_log::LatchedLog;
use control_core::node_clock::{BackSteps, NodeClock};
use control_core::planar_pose::PlanarPose;
use control_core::positive_finite::PositiveFinite;
use control_core::receiving::receive;
use control_core::sync::lock_ignoring_poison;
use control_core::time::seconds;
use frame_tree::Stamp;
use navigation_core::grid::GridGeometry;
use navigation_core::saved_grid::{MapExtent, SavedGrid, SavedGridError};
use navigation_core::zones::{Zone, ZoneKind, ZonePolygon};
use peppygen::consumed_services::room_map::get_map_state;
use peppygen::consumed_topics::room_map::{map_grids, map_poses};
use peppygen::{NodeRunner, ProducerRef};
use tokio::sync::watch;
use tracing::{error, info};

use crate::base::ANSWER_TIMEOUT;
use crate::clock;
use crate::follow::{MAP_FRAME, ODOMETRY_FRAME};
use crate::link::Link;
use crate::lockstep::{Report, Reporter};

/// An unknown cell's value in map_grids: the occupancy grid's -1 read unsigned.
const UNKNOWN_VALUE: u8 = 255;

/// How near a whole number of cells an edge of an extent lies, in cells, to count as on
/// that cell's side: room_mapper writes each edge as an origin plus a count of cells
/// times the cell, so an edge lies a rounding error off the side.
const ON_A_CELL_SIDE_CELLS: f64 = 1e-6;

/// `cells`, a distance in cells, on the nearest cell side when it lies within
/// [`ON_A_CELL_SIDE_CELLS`] of one.
fn snapped(cells: f64) -> f64 {
    let side = cells.round();
    if (cells - side).abs() <= ON_A_CELL_SIDE_CELLS {
        side
    } else {
        cells
    }
}

/// A load of room_map's loaded map, as map_grids gives it: the map's name, and when
/// room_map loaded it, on the wall clock of the mapper's machine. Each load_map and each
/// start_mapping is a new load; finish_mapping keeps its mapping's.
#[derive(Clone, Debug, PartialEq)]
pub struct MapLoad {
    pub map_name: String,
    pub loaded_at: SystemTime,
}

/// The newest map_grids the navigator took: the load it is of, its grid of cells, none
/// for a new map's grid before its mapping read a scan, and the loaded map's zones.
#[derive(Debug)]
pub struct LoadedGrid {
    pub load: MapLoad,
    pub grid: Option<Arc<MapGrid>>,
    pub zones: Arc<[Zone]>,
}

/// A zone record of map_grids as [`zone_of`] reads it: its name, its outline's
/// frame, and its points on the floor plane. It reads a keepout record and a
/// speed record alike, the generated types holding the same fields.
macro_rules! outline_of {
    ($zone:expr) => {{
        let zone = $zone;
        let points: Vec<[f64; 2]> = zone
            .polygon
            .points
            .iter()
            .map(|point| [point.position[0], point.position[1]])
            .collect();
        (zone.name.as_str(), zone.polygon.frame.as_str(), points)
    }};
}

/// The zone `name` of `kind` whose outline in `frame` has `points`, on a grid of
/// `extent`: its outline in map, 3 points or more, each finite and inside the
/// grid's closed extent; or why the grid is dropped.
fn zone_of(
    (name, frame, points): (&str, &str, Vec<[f64; 2]>),
    kind: ZoneKind,
    extent: &MapExtent,
) -> Result<Zone, String> {
    if frame != MAP_FRAME {
        return Err(format!(
            "the zone {name:?} is in the frame {frame:?}, where room_map gives the loaded map's \
             zones in {MAP_FRAME:?}"
        ));
    }
    let polygon = ZonePolygon::parse(&points).map_err(|e| format!("the zone {name:?}: {e}"))?;
    polygon
        .refuse_outside(extent)
        .map_err(|e| format!("the zone {name:?}: {e}"))?;
    Ok(Zone {
        name: name.to_owned(),
        kind,
        polygon,
    })
}

/// The zones of `message`, keepout then speed, each in its order, inside `extent`, the
/// grid's; or why the grid is dropped. A grid with no extent holds no zone.
fn zones_of(
    message: &map_grids::Message,
    extent: Option<&MapExtent>,
) -> Result<Arc<[Zone]>, String> {
    let Some(extent) = extent else {
        if message.keepout_zones.is_empty() && message.speed_zones.is_empty() {
            return Ok(Arc::from([]));
        }
        return Err(
            "the grid has no extent and gives zones: room_map gives a map being built no zone"
                .to_string(),
        );
    };
    let keepout = message
        .keepout_zones
        .iter()
        .map(|zone| zone_of(outline_of!(zone), ZoneKind::Keepout, extent));
    let speed = message.speed_zones.iter().map(|zone| {
        let kind = ZoneKind::speed(zone.max_speed_m_s)
            .map_err(|e| format!("the zone {:?}: {e}", zone.name))?;
        zone_of(outline_of!(zone), kind, extent)
    });
    keepout.chain(speed).collect()
}

impl LoadedGrid {
    /// The grid of `message`, or why it is dropped.
    pub fn parse(message: map_grids::Message) -> Result<Self, String> {
        if message.frame != MAP_FRAME {
            return Err(format!(
                "the grid is in the frame {:?}, where room_map gives the loaded map's grid in \
                 {MAP_FRAME:?}",
                message.frame
            ));
        }
        let load = MapLoad {
            map_name: message.map_name.clone(),
            loaded_at: message.map_load_timestamp,
        };
        let extent = message
            .extent
            .map(MapExtent::parse)
            .transpose()
            .map_err(|e| e.to_string())?;
        let zones = zones_of(&message, extent.as_ref())?;
        let grid = match extent {
            Some(extent) => Some(Arc::new(MapGrid::parse(extent, message)?)),
            None => {
                refuse_cells_without_extent(&message)?;
                None
            }
        };
        Ok(Self { load, grid, zones })
    }
}

/// Refuses a grid with no extent that gives a column, a row or a cell: room_map gives
/// a new map's grid before its first scan with none.
fn refuse_cells_without_extent(message: &map_grids::Message) -> Result<(), String> {
    if message.columns == 0 && message.rows == 0 && message.cells.is_empty() {
        return Ok(());
    }
    Err(format!(
        "the grid has no extent and gives {} columns, {} rows and {} cells: room_map gives a \
         grid with no extent only before a new map's first scan, with no column, row or cell",
        message.columns,
        message.rows,
        message.cells.len()
    ))
}

/// The loaded map's grid of one map_grids that has an extent: its cells as map_grids
/// gives them, and the saved grid they make in map.
#[derive(Debug)]
pub struct MapGrid {
    cells: Vec<u8>,
    pub saved: SavedGrid,
}

impl MapGrid {
    /// The grid of `message`, whose extent is `extent`, or why it is dropped.
    fn parse(extent: MapExtent, message: map_grids::Message) -> Result<Self, String> {
        let cell = PositiveFinite::parse_field("cell_size_m", message.cell_size_m)?;
        for (index, axis, cells, given) in [
            (0, "x", "columns", message.columns),
            (1, "y", "rows", message.rows),
        ] {
            let spanned = ((extent.max()[index] - extent.min()[index]) / cell.get()).round();
            if spanned != f64::from(given) {
                return Err(format!(
                    "the extent {:?} spans {spanned} cells of {} m along {axis}, where the grid \
                     gives {given} {cells}",
                    extent,
                    cell.get()
                ));
            }
        }
        let saved = SavedGrid::from_cells(
            message.columns,
            message.rows,
            cell,
            extent.min(),
            &message.cells,
        )
        .map_err(|e| e.to_string())?;
        Ok(Self {
            cells: message.cells,
            saved,
        })
    }

    /// The value map_grids gave the cell `x` along and `y` up, or the unknown value off
    /// the grid.
    fn value_at(&self, x: i64, y: i64) -> u8 {
        let geometry = self.saved.grid().geometry();
        let (Ok(x), Ok(y)) = (u32::try_from(x), u32::try_from(y)) else {
            return UNKNOWN_VALUE;
        };
        if x >= geometry.size_x() || y >= geometry.size_y() {
            return UNKNOWN_VALUE;
        }
        self.cells[y as usize * geometry.size_x() as usize + x as usize]
    }
}

/// The grid a navigation in map plans on: the cells of the extent it was admitted
/// against and of its map's newest grid, on that grid's lattice, and where that grid's
/// first cell lies on it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanLattice {
    pub geometry: GridGeometry,
    grid_at: [i64; 2],
}

impl PlanLattice {
    /// The static layer of `grid`, the lattice's map grid: its cells where it holds them,
    /// and unknown every other cell, as Nav2's static layer leaves a cell its map does not
    /// cover.
    pub fn static_layer(&self, grid: &MapGrid) -> Result<SavedGrid, SavedGridError> {
        let geometry = self.geometry;
        let [at_x, at_y] = self.grid_at;
        let cells: Vec<u8> = (0..i64::from(geometry.size_y()))
            .flat_map(|y| {
                (0..i64::from(geometry.size_x())).map(move |x| grid.value_at(x - at_x, y - at_y))
            })
            .collect();
        let cell = PositiveFinite::parse(geometry.resolution_m())
            .expect("a grid's resolution is a positive finite number");
        SavedGrid::from_cells(
            geometry.size_x(),
            geometry.size_y(),
            cell,
            geometry.origin(),
            &cells,
        )
    }
}

/// An interruption observed since a request began invalidates it even if both
/// streams have recovered by the next control step or the end of a plan.
#[derive(Clone, Copy, Debug)]
struct Interruption {
    sequence: u64,
    reason: &'static str,
}

/// The map load and geometry get_map_state gives a navigation in map.
#[derive(Clone, Debug, PartialEq)]
pub struct MapRun {
    /// Interruptions through this sequence precede admission.
    pub admitted_after: u64,
    pub load: MapLoad,
    pub extent: MapExtent,
    pub cell_size_m: PositiveFinite,
}

impl MapRun {
    /// The lattice a plan of this run reads with `grid`, the map's newest grid, none
    /// while it has no cell: from the grid's lattice, or from the extent's least corner at
    /// get_map_state's cell, the fewest cells that hold the grid and the closed extent, a
    /// point on the extent's far edge in the last cell.
    pub fn plan_lattice(&self, grid: Option<&MapGrid>) -> Result<PlanLattice, String> {
        let extent = self.extent;
        let (origin, cell, held) = match grid {
            Some(grid) => {
                let geometry = grid.saved.grid().geometry();
                (
                    geometry.origin(),
                    geometry.resolution_m(),
                    [geometry.size_x(), geometry.size_y()].map(i64::from),
                )
            }
            None => (extent.min(), self.cell_size_m.get(), [0, 0]),
        };
        let cell_of =
            |axis: usize, point: f64| snapped((point - origin[axis]) / cell).floor() as i64;
        let first = [0, 1].map(|axis| cell_of(axis, extent.min()[axis]).min(0));
        let last = [0, 1].map(|axis| cell_of(axis, extent.max()[axis]).max(held[axis] - 1));
        let size = [0, 1].map(|axis| {
            last[axis]
                .checked_sub(first[axis])
                .and_then(|span| span.checked_add(1))
                .and_then(|cells| u32::try_from(cells).ok())
        });
        let [Some(size_x), Some(size_y)] = size else {
            return Err(format!(
                "the extent {extent:?} and the map's grid span more cells of {cell} m than a grid \
                 holds"
            ));
        };
        let corner = [0, 1].map(|axis| origin[axis] + first[axis] as f64 * cell);
        let geometry = GridGeometry::new(
            size_x,
            size_y,
            PositiveFinite::parse(cell).expect("a grid's resolution is a positive finite number"),
            corner,
        )
        .map_err(|e| format!("the grid that holds the extent {extent:?}: {e}"))?;
        Ok(PlanLattice {
            geometry,
            grid_at: first.map(|cell| -cell),
        })
    }
}

/// get_map_state's loaded map, parsed: its load, its cell's side, and its extent, none
/// while a new map's mapping has read no scan.
#[derive(Clone, Debug, PartialEq)]
pub struct LoadedMap {
    pub load: MapLoad,
    pub cell_size_m: PositiveFinite,
    pub extent: Option<MapExtent>,
}

/// get_map_state's answer as a map-frame goal reads it: the loaded map, none while no map
/// is loaded; whether a set_initial_pose waits for its scan; and whether the base is
/// localized.
#[derive(Clone, Debug, PartialEq)]
pub struct MapState {
    pub map: Option<LoadedMap>,
    pub waiting: bool,
    pub localized: bool,
}

impl MapState {
    /// The state `answer` gives, or why it gives none: a cell's side that is not a
    /// positive number, or an extent whose edges make no rectangle.
    pub fn parse(answer: get_map_state::ResponseData) -> Result<Self, String> {
        let map = answer
            .map
            .map(|map| {
                let cell_size_m = PositiveFinite::parse_field("cell_size_m", map.cell_size_m)?;
                let extent = map
                    .extent
                    .map(MapExtent::parse)
                    .transpose()
                    .map_err(|e| e.to_string())?;
                Ok::<_, String>(LoadedMap {
                    load: MapLoad {
                        map_name: map.map_name,
                        loaded_at: map.map_load_timestamp,
                    },
                    cell_size_m,
                    extent,
                })
            })
            .transpose()?;
        Ok(Self {
            map,
            waiting: answer.waiting,
            localized: answer.localized,
        })
    }
}

/// The transform and localization status of one map_poses, bound to its map load
/// and odometry start. Both identifiers are compared for equality on their own clocks.
#[derive(Debug)]
struct Estimate {
    load: MapLoad,
    map_from_odom: PlanarPose,
    odom_from_map: PlanarPose,
    localized: bool,
    odometry_start: SystemTime,
    latest_ns: i64,
    arrived_ns: i64,
    interruption: Option<Interruption>,
    freshness_start_ns: i64,
    arrival: u64,
}

impl Estimate {
    fn parse(message: &map_poses::Message, arrived_ns: i64, arrival: u64) -> Result<Self, String> {
        let stamp = Stamp::from_time(message.timestamp)
            .map_err(|e| format!("the pose's timestamp: {e}"))?;
        if message.frame != MAP_FRAME {
            return Err(format!(
                "the pose is in the frame {:?}, where room_map gives the robot frame's place in \
                 the loaded map in {MAP_FRAME:?}",
                message.frame
            ));
        }
        Pose::parse(message.position, message.orientation)
            .and_then(Pose::planar)
            .map_err(|e| format!("the pose in map: {e}"))?;
        let transform = &message.map_from_odometry;
        if transform.frame != MAP_FRAME || transform.child_frame != ODOMETRY_FRAME {
            return Err(format!(
                "map_from_odometry gives {:?} in {:?}, expected {ODOMETRY_FRAME:?} in {MAP_FRAME:?}",
                transform.child_frame, transform.frame
            ));
        }
        let map_from_odom = Pose::parse(transform.position, transform.orientation)
            .and_then(Pose::planar)
            .map_err(|e| format!("map_from_odometry: {e}"))?;
        let odom_from_map = PlanarPose::IDENTITY
            .seen_from(map_from_odom)
            .map_err(|e| format!("the inverse of map_from_odometry: {e}"))?;
        Ok(Self {
            load: MapLoad {
                map_name: message.map_name.clone(),
                loaded_at: message.map_load_timestamp,
            },
            map_from_odom,
            odom_from_map,
            localized: message.localized,
            odometry_start: message.odometry_start_timestamp,
            latest_ns: i64::try_from(stamp.as_nanos())
                .map_err(|_| "the pose timestamp exceeds the navigator clock range")?,
            arrived_ns,
            interruption: None,
            freshness_start_ns: clock::freshness_start_ns(arrived_ns, stamp),
            arrival,
        })
    }

    fn fresh(&self, now_ns: i64, source_timeout_ns: i64) -> bool {
        now_ns.saturating_sub(self.freshness_start_ns) <= source_timeout_ns
    }
}

/// Where map stands in odom at a step of a navigation in map, the map's newest grid, none
/// while it has no cell, and the newest grid's zones with their generation.
#[derive(Clone, Debug)]
pub struct MapPlacement {
    pub map_from_odom: PlanarPose,
    pub odom_from_map: PlanarPose,
    pub grid: Option<Arc<MapGrid>>,
    pub zones: Arc<[Zone]>,
    pub zone_generation: u64,
}

/// What the listeners hold.
#[derive(Debug)]
struct Held {
    back_steps: BackSteps,
    sequence: u64,
    interruption: Option<Interruption>,
    /// The newest grid that read, none before the first.
    grid: Option<LoadedGrid>,
    /// How many grids that read held zones other than those of the grid before them.
    zone_generation: u64,
    /// Why the newest map_grids was dropped, while none read after it.
    grid_dropped: Option<String>,
    newest: Option<Estimate>,
    pending: Option<Estimate>,
    /// The newest estimate of the odometry before the newest estimate's.
    of_the_odometry_before: Option<Estimate>,
    /// Why the newest map_poses was dropped, while none was placed after it.
    dropped: Option<String>,
}

impl Held {
    fn interrupted(&mut self, reason: &'static str) -> Interruption {
        self.sequence += 1;
        Interruption {
            sequence: self.sequence,
            reason,
        }
    }

    fn advance(&mut self, now_ns: i64, source_timeout_ns: i64) {
        if self.back_steps.went_back() {
            self.interruption = Some(self.interrupted("the clock stepped back"));
            self.newest = None;
            self.of_the_odometry_before = None;
            self.pending = None;
        }
        if let Some(due) = self.pending.take_if(|p| p.latest_ns <= now_ns) {
            self.record(due, source_timeout_ns);
        }
    }

    fn take_estimate(&mut self, mut estimate: Estimate, source_timeout_ns: i64) {
        let now = estimate.arrived_ns;
        self.advance(now, source_timeout_ns);
        let stamp = estimate.latest_ns;
        if estimate.localized && stamp > now {
            if stamp > now.saturating_add(source_timeout_ns) {
                self.dropped =
                    Some("a pose is more than source_timeout_s ahead of the clock".into());
            } else if self.pending.as_ref().is_none_or(|p| stamp < p.latest_ns) {
                self.pending = Some(estimate);
            }
            return;
        }
        // Loss interrupts immediately. An early loss cannot withhold a subsequent recovery.
        estimate.latest_ns = stamp.min(now);
        self.record(estimate, source_timeout_ns);
    }

    fn record(&mut self, mut estimate: Estimate, source_timeout_ns: i64) {
        let odometry_start = estimate.odometry_start;
        let previous = self.of_odometry(odometry_start);
        if let Some(previous) = previous {
            if estimate.localized
                && (estimate.latest_ns < previous.latest_ns
                    || (estimate.latest_ns == previous.latest_ns
                        && !previous.localized
                        && previous.load == estimate.load))
            {
                self.dropped = Some(
                    "a localized pose predates a newer sample or repeats a loss timestamp"
                        .to_string(),
                );
                return;
            }
            // A delayed loss still stops the run. Keep the latest measurement
            // time so an older positive report cannot clear the loss.
            estimate.latest_ns = estimate.latest_ns.max(previous.latest_ns);
            estimate.interruption = previous.interruption;
        }
        let available_ns = estimate.arrived_ns.max(estimate.latest_ns);
        let reason = match previous {
            Some(p) if p.load != estimate.load => Some("the loaded map changed"),
            Some(_) if !estimate.localized => Some("map_poses reported the base not localized"),
            Some(p) if !p.fresh(available_ns, source_timeout_ns) => {
                Some("no map_poses remained fresh within source_timeout_s")
            }
            None if self.of_the_odometry_before.is_some() => {
                Some("the previous estimate of this odometry expired")
            }
            _ => None,
        };
        if let Some(reason) = reason {
            estimate.interruption = Some(self.interrupted(reason));
        }
        self.pending = None;
        let replaced = self.newest.replace(estimate);
        if let Some(older) = replaced.filter(|older| older.odometry_start != odometry_start) {
            self.of_the_odometry_before = Some(older);
        }
        self.dropped = None;
    }

    /// The newest estimate placed in the odometry started at `odometry_start`.
    fn of_odometry(&self, odometry_start: SystemTime) -> Option<&Estimate> {
        [&self.newest, &self.of_the_odometry_before]
            .into_iter()
            .flatten()
            .find(|estimate| estimate.odometry_start == odometry_start)
    }

    /// Check both streams against the map load get_map_state reports.
    fn admitted_load(
        &mut self,
        load: &MapLoad,
        odometry_start: SystemTime,
        after: u64,
        now_ns: i64,
        source_timeout_ns: i64,
    ) -> Result<u64, String> {
        self.advance(now_ns, source_timeout_ns);
        let localized = self.newest.as_ref().is_some_and(|estimate| {
            estimate.load == *load
                && estimate.odometry_start == odometry_start
                && estimate.arrival > after
                && estimate.localized
                && estimate.fresh(now_ns, source_timeout_ns)
        });
        let grid_matches = self.grid.as_ref().is_some_and(|grid| grid.load == *load);
        if localized && grid_matches {
            return Ok(self.sequence);
        }
        let map_name = &load.map_name;
        let dropped = |what: &str, reason: &Option<String>| {
            reason
                .as_ref()
                .map(|reason| format!(", the newest {what} was dropped: {reason}"))
                .unwrap_or_default()
        };
        let waits: Vec<String> = [
            (!localized).then(|| {
                format!(
                    "no map_poses of map {map_name} fresh and localized on this load in \
                     the base's odometry arrived after get_map_state was asked{}",
                    dropped("map_poses", &self.dropped)
                )
            }),
            (!grid_matches).then(|| {
                format!(
                    "no map_grids of map {map_name} arrived for this load{}",
                    dropped("map_grids", &self.grid_dropped)
                )
            }),
        ]
        .into_iter()
        .flatten()
        .collect();
        Err(waits.join("; "))
    }
}

/// Both phases of admission use the same timeline, starting at get_map_state.
pub struct MapQuery {
    after: u64,
    back_steps: BackSteps,
}

impl MapQuery {
    const REWOUND: &'static str = "the clock stepped back during map admission";

    fn new(room: &RoomMap, clock: &NodeClock) -> Self {
        Self {
            back_steps: clock.back_steps(),
            after: room.arrivals(),
        }
    }

    fn now(&mut self, clock: &NodeClock) -> Result<i64, String> {
        let now = clock::now_ns(clock);
        if self.back_steps.went_back() {
            return Err(Self::REWOUND.into());
        }
        Ok(now)
    }

    async fn wait<T>(
        &mut self,
        clock: &NodeClock,
        deadline_ns: i64,
        ready: impl Future<Output = T>,
    ) -> Result<Option<T>, String> {
        let rewind = async {
            if let Some(mut ticks) = clock.ticks()
                && ticks
                    .wait_for(|_| self.back_steps.went_back())
                    .await
                    .is_ok()
            {
                return;
            }
            std::future::pending().await
        };
        let answer = tokio::select! {
            () = rewind => return Err(Self::REWOUND.into()),
            answer = clock.timeout_at(deadline_ns.unsigned_abs(), ready) => answer.ok(),
        };
        let now = self.now(clock)?;
        Ok(answer.filter(|_| now <= deadline_ns))
    }
}

/// The loaded map as the listeners hold it, shared with the goals' checks and the control
/// loop; each map_poses' arrival, placed or dropped, and each grid that reads changes
/// [`RoomMap::changes`].
#[derive(Debug)]
pub struct RoomMap {
    /// Count callbacks before they can wait behind a grid update.
    arrivals: AtomicU64,
    source_timeout_ns: i64,
    held: Mutex<Held>,
    changes: watch::Sender<u64>,
}

impl RoomMap {
    fn new(source_timeout_ns: i64, clock: &NodeClock) -> Self {
        Self {
            source_timeout_ns,
            arrivals: AtomicU64::new(0),
            held: Mutex::new(Held {
                back_steps: clock.back_steps(),
                sequence: 0,
                interruption: None,
                grid: None,
                zone_generation: 0,
                grid_dropped: None,
                newest: None,
                pending: None,
                of_the_odometry_before: None,
                dropped: None,
            }),
            changes: watch::Sender::new(0),
        }
    }

    /// Take the grid of `message`, or why it is dropped, the grid before staying: for
    /// the first grid of its load, the map's name and its grid's size.
    pub fn take_grid(&self, message: map_grids::Message) -> Result<Option<String>, String> {
        let first = {
            let mut held = lock_ignoring_poison(&self.held);
            let taken = LoadedGrid::parse(message)
                .inspect_err(|reason| held.grid_dropped = Some(reason.clone()))?;
            let first = (held.grid.as_ref().map(|grid| &grid.load) != Some(&taken.load))
                .then(|| first_of_its_load(&taken));
            let zones_before = held.grid.as_ref().map_or(&[][..], |grid| &grid.zones[..]);
            if zones_before != &taken.zones[..] {
                held.zone_generation += 1;
            }
            if first.is_some() && held.grid.is_some() {
                held.interruption = Some(held.interrupted("the loaded map changed"));
            }
            held.grid = Some(taken);
            held.grid_dropped = None;
            first
        };
        self.changes.send_modify(|changes| *changes += 1);
        Ok(first)
    }

    /// The number of a map_poses that arrived, in the order of their arrivals.
    fn arrived(&self) -> u64 {
        self.arrivals.fetch_add(1, Ordering::Relaxed) + 1
    }

    /// Take a map_poses' estimate, or why it is dropped.
    fn take_estimate(&self, placed: Result<Estimate, String>) {
        {
            let mut held = lock_ignoring_poison(&self.held);
            match placed {
                Ok(estimate) => held.take_estimate(estimate, self.source_timeout_ns),
                Err(reason) => held.dropped = Some(reason),
            }
        }
        self.changes.send_modify(|changes| *changes += 1);
    }

    /// How many map_poses arrived so far.
    pub fn arrivals(&self) -> u64 {
        self.arrivals.load(Ordering::Relaxed)
    }

    /// Wait for the grid and a localized pose of this load, the pose from the
    /// current odometry and received after get_map_state was asked. Read the
    /// interruption sequence under the same lock as the matching pose and grid.
    pub async fn admitted_load(
        &self,
        load: &MapLoad,
        mut query: MapQuery,
        link: &Mutex<Link>,
        clock: &NodeClock,
        deadline_ns: i64,
    ) -> Result<u64, String> {
        let mut changes = self.changes.subscribe();
        loop {
            changes.borrow_and_update();
            let odometry_start = lock_ignoring_poison(link)
                .newest()
                .expect("a goal is checked once drive_states arrived")
                .state
                .odometry_start;
            let (admitted, next, now) = {
                let mut held = lock_ignoring_poison(&self.held);
                let now = query.now(clock)?;
                let admitted = held.admitted_load(
                    load,
                    odometry_start,
                    query.after,
                    now,
                    self.source_timeout_ns,
                );
                (admitted, held.pending.as_ref().map(|p| p.latest_ns), now)
            };
            match admitted {
                Ok(_) if now > deadline_ns => {
                    return Err(
                        "map_poses and map_grids did not match by the admission deadline".into(),
                    );
                }
                Err(_) if now < deadline_ns => {}
                _ => return admitted,
            }
            let deadline = next.map_or(deadline_ns, |due| due.min(deadline_ns));
            query.wait(clock, deadline, changes.changed()).await?;
        }
    }

    /// Where map stands in odom at `now_ns` for a step of the navigation `run`, the base's
    /// odometry started at `odometry_start`, by the newest estimate placed in that
    /// odometry, and the map's newest grid; or why the navigation ends with not_localized,
    /// the first that holds of: the loaded map changed, the base is not localized, and no
    /// map_poses of the odometry remains fresh within `source_timeout_ns`.
    pub fn place(
        &self,
        run: &MapRun,
        odometry_start: SystemTime,
        now_ns: i64,
    ) -> Result<MapPlacement, String> {
        let source_timeout_ns = self.source_timeout_ns;
        let mut held = lock_ignoring_poison(&self.held);
        held.advance(now_ns, source_timeout_ns);
        let map_name = &run.load.map_name;
        if let Some(changed) = held
            .grid
            .as_ref()
            .and_then(|grid| load_changed(run, &grid.load, "map_grids gives"))
        {
            return Err(changed);
        }
        let estimate = held.of_odometry(odometry_start);
        if let Some(changed) =
            estimate.and_then(|estimate| load_changed(run, &estimate.load, "map_poses names"))
        {
            return Err(changed);
        }
        if estimate.is_some_and(|e| !e.localized) {
            return Err(format!(
                "map_poses reports the base not localized in map {map_name}: its scans stop \
                 matching the map, or a search runs"
            ));
        }
        for event in [held.interruption, estimate.and_then(|e| e.interruption)]
            .into_iter()
            .flatten()
        {
            if event.sequence > run.admitted_after {
                return Err(format!(
                    "{} while the request ran on map {map_name}",
                    event.reason
                ));
            }
        }
        let fresh = estimate.filter(|estimate| estimate.fresh(now_ns, source_timeout_ns));
        let Some(estimate) = fresh else {
            let since = estimate.map_or_else(
                || "since the base's odometry started".to_string(),
                |estimate| {
                    format!(
                        "for {} s",
                        seconds(now_ns.saturating_sub(estimate.freshness_start_ns))
                    )
                },
            );
            let dropped = held
                .dropped
                .as_ref()
                .map(|reason| format!("; the newest map_poses was dropped: {reason}"))
                .unwrap_or_default();
            return Err(format!(
                "no map_poses of map {map_name} fresh in the base's odometry {since}, \
                 longer than source_timeout_s {} s: room_map holds no estimate, as after a \
                 remove_map or a load_map, or the lidar or the mapper is silent{dropped}",
                seconds(source_timeout_ns)
            ));
        };
        Ok(MapPlacement {
            map_from_odom: estimate.map_from_odom,
            odom_from_map: estimate.odom_from_map,
            grid: held.grid.as_ref().and_then(|grid| grid.grid.clone()),
            zones: held
                .grid
                .as_ref()
                .map_or_else(|| Arc::from([]), |grid| Arc::clone(&grid.zones)),
            zone_generation: held.zone_generation,
        })
    }
}

/// What the log says of `taken`, the first grid of its load: its map, and its grid's size
/// or that it has no cell yet.
fn first_of_its_load(taken: &LoadedGrid) -> String {
    let map_name = &taken.load.map_name;
    let Some(grid) = &taken.grid else {
        return format!("map {map_name}, with no cell before its mapping reads a scan");
    };
    let geometry = grid.saved.grid().geometry();
    format!(
        "map {map_name}, {} by {} cells of {} m",
        geometry.size_x(),
        geometry.size_y(),
        geometry.resolution_m()
    )
}

/// Why `load`, from a grid or pose, says the loaded map of the navigation `run` changed:
/// it is of another map, or of another load of the run's map, as a load_map or a
/// start_mapping gives; none while it is the run's load.
fn load_changed(run: &MapRun, load: &MapLoad, source: &str) -> Option<String> {
    let map_name = &run.load.map_name;
    if load.map_name != *map_name {
        return Some(format!(
            "the loaded map changed: {source} map {}, where the navigation runs on map \
             {map_name}: a load_map or a start_mapping changed it",
            load.map_name
        ));
    }
    (load.loaded_at != run.load.loaded_at).then(|| {
        format!(
            "the loaded map changed: {source} map {map_name} loaded again, its \
             map_load_timestamp other than the navigation's: a load_map loaded it again"
        )
    })
}

/// The navigator's room_map link: the loaded map the listeners hold, and the producer the
/// goals' checks ask get_map_state of.
pub struct RoomLink {
    pub map: Arc<RoomMap>,
    runner: Arc<NodeRunner>,
    producer: ProducerRef,
}

impl RoomLink {
    pub fn new(
        runner: Arc<NodeRunner>,
        producer: ProducerRef,
        source_timeout_ns: i64,
        clock: &NodeClock,
    ) -> Self {
        Self {
            map: Arc::new(RoomMap::new(source_timeout_ns, clock)),
            runner,
            producer,
        }
    }

    /// The map state and the query that anchors admission to its clock and pose arrivals.
    pub async fn state(
        &self,
        clock: &NodeClock,
        timeout_ns: i64,
    ) -> Result<(MapState, MapQuery), String> {
        let mut query = MapQuery::new(&self.map, clock);
        let deadline = query.now(clock)?.saturating_add(timeout_ns);
        let asked = get_map_state::poll(&self.runner, &self.producer, ANSWER_TIMEOUT);
        let Some(answer) = query.wait(clock, deadline, asked).await? else {
            return Err(format!(
                "room_map's get_map_state gave no answer within source_timeout_s {} s: wait \
                 for the room mapper",
                seconds(timeout_ns)
            ));
        };
        let answer = answer
            .map_err(|e| format!("room_map's get_map_state: {e}: wait for the room mapper"))?;
        let state = MapState::parse(answer.data)
            .map_err(|e| format!("room_map's get_map_state answers {e}"))?;
        Ok((state, query))
    }
}

/// Receive map_grids until the node cancels, each into `room`, logging the first grid of
/// each load and each dropped grid, and reporting each grid taken or dropped to `reporter`.
pub async fn run_grid_listener(runner: Arc<NodeRunner>, room: Arc<RoomMap>, reporter: Reporter) {
    let mut subscription = match map_grids::subscribe(&runner).await {
        Ok(subscription) => subscription,
        Err(e) => return error!("map_grids subscribe: {e}"),
    };
    let dropped = LatchedLog::warn("map_grids");
    receive(
        "map_grids",
        runner.cancellation_token().cancelled(),
        async move || subscription.next().await,
        async move |(_producer, message): (ProducerRef, map_grids::Message)| {
            let stamp = message.timestamp;
            match tokio::task::block_in_place(|| room.take_grid(message)) {
                Ok(first) => {
                    dropped.success();
                    if let Some(map) = first {
                        info!("map_grids: the first grid of {map}");
                    }
                }
                Err(reason) => dropped.failure(format!("dropping a grid: {reason}")),
            }
            reporter.report(|| Report::MapGrid(stamp));
            ControlFlow::Continue(())
        },
    )
    .await;
}

/// Receive each pose with its transform and generation identifiers together.
pub async fn run_pose_listener(
    runner: Arc<NodeRunner>,
    room: Arc<RoomMap>,
    clock: NodeClock,
    reporter: Reporter,
) {
    let mut subscription = match map_poses::subscribe(&runner).await {
        Ok(subscription) => subscription,
        Err(e) => return error!("map_poses subscribe: {e}"),
    };
    let dropped = LatchedLog::warn("map_poses");
    receive(
        "map_poses",
        runner.cancellation_token().cancelled(),
        async move || subscription.next().await,
        async move |(_producer, message): (ProducerRef, map_poses::Message)| {
            let arrival = room.arrived();
            let received_ns = clock::now_ns(&clock);
            let placed = Estimate::parse(&message, received_ns, arrival);
            match &placed {
                Ok(_) => dropped.success(),
                Err(reason) => dropped.failure(format!("dropping a map_poses: {reason}")),
            }
            room.take_estimate(placed);
            reporter.report(|| Report::MapPoses(message.timestamp));
            ControlFlow::Continue(())
        },
    )
    .await;
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::time::Duration;

    use frame_tree::arithmetic::quaternion_of_yaw;
    use hegel::TestCase;
    use hegel::generators as gs;
    use navigation_core::grid::{FREE, LETHAL, UNKNOWN};

    const NOW_NS: i64 = 10_000_000_000;

    const TIMEOUT_NS: i64 = 500_000_000;

    fn room_map() -> RoomMap {
        RoomMap::new(TIMEOUT_NS, &NodeClock::simulation().0)
    }

    fn at(seconds: u64) -> SystemTime {
        SystemTime::UNIX_EPOCH + Duration::from_secs(seconds)
    }

    fn planar(x: f64, y: f64, yaw: f64) -> PlanarPose {
        PlanarPose::new(x, y, yaw).expect("a finite pose")
    }

    /// map in odom's place for the tests: odom stands 2 m along map's x, 1 m along its y,
    /// turned 0.4 rad.
    fn map_from_odom() -> PlanarPose {
        planar(2.0, 1.0, 0.4)
    }

    /// A map_poses of `map_name` placing the robot frame at `pose` in map.
    fn map_pose(map_name: &str, pose: PlanarPose, localized: bool) -> map_poses::Message {
        map_poses::Message {
            frame: MAP_FRAME.to_string(),
            timestamp: at(10),
            map_name: map_name.to_string(),
            map_load_timestamp: at(3),
            odometry_start_timestamp: at(1),
            map_from_odometry: map_poses::MessageMapFromOdometry {
                frame: MAP_FRAME.to_string(),
                child_frame: ODOMETRY_FRAME.to_string(),
                position: [map_from_odom().x(), map_from_odom().y(), 0.0],
                orientation: quaternion_of_yaw(map_from_odom().yaw()),
            },
            position: [pose.x(), pose.y(), 0.0],
            orientation: quaternion_of_yaw(pose.yaw()),
            position_std_m: 0.05,
            orientation_std_rad: 0.02,
            localized,
        }
    }

    /// A grid of map `map_name`, loaded at 3 s, 4 columns by 3 rows of 0.5 m from
    /// (-1, -1), its cell (1, 2) occupied and (3, 0) unknown.
    fn grid_message(map_name: &str) -> map_grids::Message {
        let mut cells = vec![0; 12];
        cells[2 * 4 + 1] = 100;
        cells[3] = 255;
        map_grids::Message {
            frame: MAP_FRAME.to_string(),
            timestamp: at(10),
            map_name: map_name.to_string(),
            map_load_timestamp: at(3),
            cell_size_m: 0.5,
            extent: Some([-1.0, 1.0, -1.0, 0.5]),
            columns: 4,
            rows: 3,
            cells,
            keepout_zones: Vec::new(),
            speed_zones: Vec::new(),
        }
    }

    /// The grid of map `map_name` loaded at 3 s before its mapping read a scan.
    fn empty_grid_message(map_name: &str) -> map_grids::Message {
        map_grids::Message {
            extent: None,
            columns: 0,
            rows: 0,
            cells: Vec::new(),
            ..grid_message(map_name)
        }
    }

    /// The grid of `message`, which has an extent.
    fn map_grid(message: map_grids::Message) -> Arc<MapGrid> {
        LoadedGrid::parse(message)
            .expect("a grid")
            .grid
            .expect("a grid of cells")
    }

    fn admitted(map_name: &str, extent: [f64; 4]) -> MapRun {
        MapRun {
            admitted_after: 0,
            load: MapLoad {
                map_name: map_name.to_string(),
                loaded_at: at(3),
            },
            extent: MapExtent::parse(extent).expect("an extent"),
            cell_size_m: PositiveFinite::parse(0.5).unwrap(),
        }
    }

    fn run(map_name: &str) -> MapRun {
        admitted(map_name, [-1.0, 1.0, -1.0, 0.5])
    }

    /// An estimate of map `map_name`, map in odom at [`map_from_odom`], placed in the
    /// odometry started at `odometry_s` and arrived at `arrived_ns`.
    fn estimate(map_name: &str, odometry_s: u64, arrived_ns: i64) -> Estimate {
        Estimate {
            load: run(map_name).load,
            map_from_odom: map_from_odom(),
            odom_from_map: PlanarPose::IDENTITY.seen_from(map_from_odom()).unwrap(),
            localized: true,
            odometry_start: at(odometry_s),
            latest_ns: arrived_ns,
            arrived_ns,
            interruption: None,
            freshness_start_ns: arrived_ns,
            arrival: 1,
        }
    }

    // Map to odom followed by odom to the robot frame gives the reported map pose.
    #[hegel::test]
    fn a_map_poses_places_map_in_odom(tc: TestCase) {
        let draw = |low: f64, high: f64| tc.draw(gs::floats().min_value(low).max_value(high));
        let odom_pose = planar(draw(-5.0, 5.0), draw(-5.0, 5.0), draw(-3.0, 3.0));
        let in_map = map_from_odom().compose(odom_pose).unwrap();
        let estimate = Estimate::parse(&map_pose("lab", in_map, true), 0, 1).expect("an estimate");
        let placed = estimate.map_from_odom.compose(odom_pose).unwrap();
        assert!(
            placed.distance_to(in_map) < 1e-9 && placed.yaw_to(in_map).abs() < 1e-9,
            "{placed:?} against {in_map:?}"
        );
        let back = estimate.odom_from_map.compose(in_map).unwrap();
        assert!(back.distance_to(odom_pose) < 1e-9, "{back:?}");
    }

    // A map_poses in another frame, or off the floor plane, is dropped naming why.
    #[test]
    fn a_map_poses_in_another_frame_or_off_the_floor_is_dropped() {
        let odom = map_pose("lab", PlanarPose::IDENTITY, true);
        let in_odom = map_poses::Message {
            frame: ODOMETRY_FRAME.to_string(),
            ..odom.clone()
        };
        let refused = Estimate::parse(&in_odom, 0, 1).expect_err("a pose in odom");
        assert!(
            refused.contains("\"odom\"") && refused.contains("\"map\""),
            "{refused}"
        );
        let lifted = map_poses::Message {
            position: [0.0, 0.0, 0.3],
            ..odom
        };
        let refused = Estimate::parse(&lifted, 0, 1).expect_err("a pose off the floor");
        assert!(refused.contains("above the floor plane"), "{refused}");
    }

    #[test]
    fn a_map_pose_requires_a_planar_transform_from_odom_into_map() {
        let mut message = map_pose("lab", PlanarPose::IDENTITY, true);
        for (frame, child, height) in [
            ("world", ODOMETRY_FRAME, 0.0),
            (MAP_FRAME, "robot", 0.0),
            (MAP_FRAME, ODOMETRY_FRAME, 0.1),
        ] {
            message.map_from_odometry.frame = frame.to_string();
            message.map_from_odometry.child_frame = child.to_string();
            message.map_from_odometry.position[2] = height;
            let why = Estimate::parse(&message, NOW_NS, 1).expect_err("invalid transform");
            assert!(why.contains("map_from_odometry"), "{why}");
        }
    }

    /// The causes a test sets, each true breaking one rule of a step's placement.
    #[derive(Clone, Copy, Debug)]
    struct Causes {
        loaded_again: bool,
        grid_of_another_map: bool,
        other_map: bool,
        not_localized: bool,
        silent: bool,
        none_of_the_odometry: bool,
    }

    /// The words of the first cause that holds, none while none does.
    fn first_cause(c: Causes) -> Option<&'static str> {
        if c.loaded_again || c.grid_of_another_map {
            return Some("the loaded map changed");
        }
        if c.none_of_the_odometry {
            return Some("no map_poses");
        }
        [
            (c.other_map, "the loaded map changed"),
            (c.not_localized, "not localized"),
            (c.silent, "no map_poses"),
        ]
        .into_iter()
        .find_map(|(holds, words)| holds.then_some(words))
    }

    // A step of a navigation in map ends it by the first of: the loaded map changed,
    // the base not localized, and no map_poses of the odometry within the source
    // timeout; with none, map stands in odom where the newest estimate places it.
    #[hegel::test]
    fn a_steps_placement_gives_the_first_cause_in_order(tc: TestCase) {
        let draw = || tc.draw(gs::booleans());
        let causes = Causes {
            loaded_again: draw(),
            grid_of_another_map: draw(),
            other_map: draw(),
            not_localized: draw(),
            silent: draw(),
            none_of_the_odometry: draw(),
        };
        let room = room_map();
        let arrived_ns = if causes.silent {
            NOW_NS - TIMEOUT_NS - 1
        } else {
            NOW_NS - TIMEOUT_NS
        };
        let newest = Estimate {
            localized: !causes.not_localized,
            ..estimate(
                if causes.other_map { "office" } else { "lab" },
                1,
                arrived_ns,
            )
        };
        room.take_estimate(Ok(newest));
        let grid = map_grids::Message {
            map_load_timestamp: if causes.loaded_again { at(4) } else { at(3) },
            ..grid_message(if causes.grid_of_another_map {
                "office"
            } else {
                "lab"
            })
        };
        room.take_grid(grid).expect("a grid");
        let odometry_start = if causes.none_of_the_odometry {
            at(2)
        } else {
            at(1)
        };
        let placed = room.place(&run("lab"), odometry_start, NOW_NS);
        match (first_cause(causes), placed) {
            (None, Ok(placement)) => {
                assert_eq!(placement.map_from_odom, map_from_odom());
                assert!(placement.grid.is_some(), "the map's grid");
            }
            (Some(words), Err(message)) => {
                assert!(message.contains(words), "{causes:?}: {message}")
            }
            (expected, placed) => panic!("{causes:?}: {expected:?} against {placed:?}"),
        }
    }

    // The simulation clock can repeat or rewind while the odometry identifiers
    // come from the wall clock. Neither ordering allows a mismatched placement.
    #[test]
    fn map_poses_require_the_current_odometry_across_a_clock_reset() {
        let run = run("lab");
        for (now_s, now_ns) in [(10, NOW_NS), (0, 0)] {
            let room = room_map();
            room.take_grid(grid_message("lab")).unwrap();
            let admits = |start| {
                lock_ignoring_poison(&room.held)
                    .admitted_load(&run.load, start, 0, now_ns, TIMEOUT_NS)
                    .is_ok()
            };
            let mut pose = map_pose("lab", PlanarPose::IDENTITY, true);
            let old = at(1000);
            let new = at(2000);
            pose.odometry_start_timestamp = old;
            room.take_estimate(Estimate::parse(&pose, now_ns, 1));
            assert!(!admits(new), "a late old pose after the new drive_states");
            assert!(room.place(&run, new, now_ns).is_err());

            pose.odometry_start_timestamp = new;
            pose.timestamp = at(now_s);
            pose.map_from_odometry.position[0] = 7.0;
            room.take_estimate(Estimate::parse(&pose, now_ns, 2));
            assert!(!admits(old), "a new pose before the new drive_states");
            assert!(admits(new));
            let placement = room.place(&run, new, now_ns).unwrap();
            assert_eq!(placement.map_from_odom.x(), 7.0);
        }
    }

    #[test]
    fn a_same_name_reload_requires_both_grid_and_pose_from_the_reported_load() {
        let room = room_map();
        let mut run = run("lab");
        run.load.loaded_at = at(4);
        let admits = || {
            lock_ignoring_poison(&room.held)
                .admitted_load(&run.load, at(1), 0, NOW_NS, TIMEOUT_NS)
                .is_ok()
        };
        let mut pose = map_pose("lab", PlanarPose::IDENTITY, true);
        room.take_estimate(Estimate::parse(&pose, NOW_NS, 1));
        room.take_grid(grid_message("lab")).unwrap();
        assert!(!admits(), "both old");
        room.take_grid(map_grids::Message {
            map_load_timestamp: at(4),
            ..grid_message("lab")
        })
        .unwrap();
        assert!(!admits(), "old pose");
        let why = room.place(&run, at(1), NOW_NS).unwrap_err();
        assert!(
            why.contains("map_poses names map lab loaded again"),
            "{why}"
        );
        pose.map_load_timestamp = at(4);
        room.take_estimate(Estimate::parse(&pose, NOW_NS, 2));
        assert!(admits());
        room.take_grid(grid_message("lab")).unwrap();
        assert!(!admits(), "old grid");
    }

    #[test]
    fn a_future_pose_cannot_place_the_robot_or_delay_recovery_from_a_loss() {
        for ahead in [1, 30_000_000_000] {
            let room = room_map();
            room.take_grid(grid_message("lab")).unwrap();
            let send = |delay, arrival, localized| {
                let mut pose = map_pose("lab", PlanarPose::IDENTITY, localized);
                pose.timestamp += Duration::from_nanos(delay);
                room.take_estimate(Estimate::parse(&pose, arrival, room.arrived()));
            };
            let admits = |now| {
                lock_ignoring_poison(&room.held)
                    .admitted_load(&run("lab").load, at(1), 0, now, TIMEOUT_NS)
                    .is_ok()
            };
            send(ahead, NOW_NS, true);
            assert!(!admits(NOW_NS), "early by {ahead} ns");
            send(0, NOW_NS, true);
            assert!(admits(NOW_NS));
            send(ahead, NOW_NS, false);
            assert!(!admits(NOW_NS));
            send(1, NOW_NS + 1, true);
            assert!(
                admits(NOW_NS + 1),
                "the next current pose allows a new goal"
            );
        }
    }

    fn admission_with_pending_pose(
        late_ns: i64,
        tick: impl FnOnce(&control_core::node_clock::TickFeed, u64),
    ) -> Result<u64, String> {
        use crate::link::tests::state;
        use control_core::drive_link::FollowState;
        use std::task::{Context, Poll, Waker};

        let (clock, feed) = NodeClock::simulation();
        let room = RoomMap::new(TIMEOUT_NS, &clock);
        let mut link = Link::default();
        link.take(state(1, 10, 0.0, FollowState::Following), NOW_NS);
        let link = Mutex::new(link);
        let load = run("lab").load;
        let deadline = NOW_NS + TIMEOUT_NS;
        feed.tick(NOW_NS as u64);
        let query = MapQuery::new(&room, &clock);
        let mut wait = std::pin::pin!(room.admitted_load(&load, query, &link, &clock, deadline));
        let mut cx = Context::from_waker(Waker::noop());
        assert!(wait.as_mut().poll(&mut cx).is_pending());
        feed.tick((deadline - 1) as u64);
        room.take_grid(grid_message("lab")).unwrap();
        let mut pose = map_pose("lab", PlanarPose::IDENTITY, true);
        pose.timestamp += Duration::from_nanos((TIMEOUT_NS + late_ns) as u64);
        room.take_estimate(Estimate::parse(&pose, deadline - 1, room.arrived()));
        assert!(wait.as_mut().poll(&mut cx).is_pending());
        tick(&feed, deadline as u64);
        let Poll::Ready(result) = wait.as_mut().poll(&mut cx) else {
            panic!("a deadline or rewind ends admission");
        };
        result
    }

    #[test]
    fn map_admission_accepts_a_pending_pose_at_the_deadline_but_not_after() {
        for late in [0, 1] {
            let result = admission_with_pending_pose(late, |feed, deadline| {
                feed.tick(deadline + late as u64);
            });
            assert_eq!(result.is_ok(), late == 0, "{result:?}");
        }
    }

    #[test]
    fn map_admission_ends_on_rewind_even_if_the_clock_catches_up() {
        for catch_up in [false, true] {
            let result = admission_with_pending_pose(0, |feed, deadline| {
                feed.tick(0);
                if catch_up {
                    feed.tick(deadline);
                }
            });
            assert!(result.unwrap_err().contains("clock stepped back"));
        }
    }

    #[tokio::test]
    async fn map_admission_rechecks_the_time_of_a_ready_answer() {
        let (clock, feed) = NodeClock::simulation();
        let room = RoomMap::new(TIMEOUT_NS, &clock);
        for late in [0, 1] {
            let mut query = MapQuery::new(&room, &clock);
            let answer = query
                .wait(&clock, NOW_NS, async {
                    feed.tick(NOW_NS as u64 + late);
                })
                .await
                .unwrap();
            assert_eq!(answer.is_some(), late == 0);
        }
    }

    #[test]
    fn a_pending_pose_cannot_relocalize_after_a_loss() {
        let room = room_map();
        room.take_grid(grid_message("lab")).unwrap();
        let mut pose = map_pose("lab", PlanarPose::IDENTITY, true);
        room.take_estimate(Estimate::parse(&pose, NOW_NS, room.arrived()));
        pose.timestamp += Duration::from_millis(50);
        room.take_estimate(Estimate::parse(&pose, NOW_NS, room.arrived()));
        assert!(room.place(&run("lab"), at(1), NOW_NS).is_ok());
        pose.localized = false;
        pose.timestamp = at(10);
        room.take_estimate(Estimate::parse(&pose, NOW_NS, room.arrived()));
        let admitted = lock_ignoring_poison(&room.held).admitted_load(
            &run("lab").load,
            at(1),
            0,
            NOW_NS + 50_000_000,
            TIMEOUT_NS,
        );
        assert!(admitted.is_err());
    }

    #[test]
    fn a_future_pose_cannot_bridge_a_gap_between_measurements() {
        let room = room_map();
        room.take_grid(grid_message("lab")).unwrap();
        let mut pose = map_pose("lab", PlanarPose::IDENTITY, true);
        room.take_estimate(Estimate::parse(&pose, NOW_NS, room.arrived()));
        pose.timestamp += Duration::from_millis(600);
        room.take_estimate(Estimate::parse(&pose, NOW_NS + 200_000_000, room.arrived()));
        let later = NOW_NS + 600_000_000;
        assert!(room.place(&run("lab"), at(1), later).is_err());
        assert!(
            lock_ignoring_poison(&room.held)
                .admitted_load(&run("lab").load, at(1), 0, later, TIMEOUT_NS)
                .is_ok()
        );
    }

    #[test]
    fn a_delayed_loss_preserves_the_latest_scan_time_for_admission() {
        let room = room_map();
        room.take_grid(grid_message("lab")).unwrap();
        let send = |age_ms, localized| {
            let mut pose = map_pose("lab", PlanarPose::IDENTITY, localized);
            pose.timestamp -= Duration::from_millis(age_ms);
            room.take_estimate(Estimate::parse(&pose, NOW_NS, room.arrived()));
        };
        send(100, false);
        send(300, false);
        for age_ms in [200, 100, 0] {
            let after = room.arrivals();
            send(age_ms, true);
            let admitted = lock_ignoring_poison(&room.held).admitted_load(
                &run("lab").load,
                at(1),
                after,
                NOW_NS,
                TIMEOUT_NS,
            );
            assert_eq!(admitted.is_ok(), age_ms == 0, "age {age_ms} ms");
        }
    }

    #[test]
    fn an_evicted_odometry_cannot_restore_an_interrupted_request() {
        let room = room_map();
        let pose = || estimate("lab", 1, NOW_NS);
        room.take_estimate(Ok(pose()));
        let request = run("lab");
        room.place(&request, at(1), NOW_NS).unwrap();
        room.take_estimate(Ok(Estimate {
            localized: false,
            ..pose()
        }));
        for start in [2, 3, 1] {
            room.take_estimate(Ok(estimate("lab", start, NOW_NS + 1)));
        }
        assert!(room.place(&request, at(1), NOW_NS + 1).is_err());
    }

    #[test]
    fn a_clock_step_back_interrupts_a_request_even_after_the_clock_catches_up() {
        let (clock, feed) = NodeClock::simulation();
        let room = RoomMap::new(TIMEOUT_NS, &clock);
        feed.tick(NOW_NS as u64);
        let request = run("lab");
        room.take_estimate(Ok(estimate("lab", 1, NOW_NS)));
        room.place(&request, at(1), NOW_NS).unwrap();
        feed.tick(0);
        feed.tick(NOW_NS as u64);
        room.take_estimate(Ok(estimate("lab", 1, NOW_NS)));
        let why = room.place(&request, at(1), NOW_NS).unwrap_err();
        assert!(why.contains("clock stepped back"), "{why}");
    }

    #[test]
    fn map_poses_expire_by_measurement_and_arrival_at_admission_and_in_motion() {
        let room = room_map();
        room.take_grid(grid_message("lab")).unwrap();
        let run = run("lab");
        let pose = map_pose("lab", PlanarPose::IDENTITY, true);
        for arrival_ns in [NOW_NS - 1, NOW_NS + 1] {
            room.take_estimate(Estimate::parse(&pose, arrival_ns, 1));
            let last = NOW_NS.min(arrival_ns) + TIMEOUT_NS;
            for (now, expected) in [(last, true), (last + 1, false)] {
                let admits = lock_ignoring_poison(&room.held)
                    .admitted_load(&run.load, at(1), 0, now, TIMEOUT_NS)
                    .is_ok();
                assert_eq!(admits, expected);
                assert_eq!(room.place(&run, at(1), now).is_ok(), expected);
            }
        }
    }

    // A step reads the newest estimate of its own odometry: one placed in a newer
    // odometry before drive_states report it leaves the step its own.
    #[test]
    fn a_step_reads_the_newest_estimate_of_its_odometry() {
        let room = room_map();
        room.take_estimate(Ok(estimate("lab", 1, NOW_NS)));
        room.take_estimate(Ok(Estimate {
            map_from_odom: PlanarPose::IDENTITY,
            ..estimate("lab", 2, NOW_NS)
        }));
        let placed = room
            .place(&run("lab"), at(1), NOW_NS)
            .expect("the estimate of odometry 1");
        assert_eq!(placed.map_from_odom, map_from_odom());
        let newer = room
            .place(&run("lab"), at(2), NOW_NS)
            .expect("the estimate of odometry 2");
        assert_eq!(newer.map_from_odom, PlanarPose::IDENTITY);
    }

    // The silent ending names the seconds since the newest map_poses and the newest
    // drop's reason.
    #[test]
    fn the_silent_ending_names_the_seconds_and_the_newest_drop() {
        let room = room_map();
        room.take_estimate(Ok(estimate("lab", 1, NOW_NS - 2 * TIMEOUT_NS)));
        room.take_estimate(Err("map_from_odometry: invalid frame".to_string()));
        let silent = room.place(&run("lab"), at(1), NOW_NS).expect_err("silent");
        for part in [
            "for 1 s",
            "source_timeout_s 0.5 s",
            "remove_map",
            "dropped: map_from_odometry: invalid frame",
        ] {
            assert!(silent.contains(part), "{part}: {silent}");
        }
    }

    /// A keepout zone record of map_grids named `name` over `points` in `frame`.
    fn keepout_record(
        name: &str,
        frame: &str,
        points: &[[f64; 2]],
    ) -> map_grids::MessageKeepoutZonesItem {
        map_grids::MessageKeepoutZonesItem {
            name: name.to_string(),
            polygon: map_grids::MessageKeepoutZonesItemPolygon {
                frame: frame.to_string(),
                timestamp: None,
                points: points
                    .iter()
                    .map(
                        |&[x, y]| map_grids::MessageKeepoutZonesItemPolygonPointsItem {
                            position: [x, y, 0.0],
                        },
                    )
                    .collect(),
            },
        }
    }

    /// A speed zone record of map_grids over the triangle inside
    /// [`grid_message`]'s extent, of `max_speed_m_s`.
    fn speed_record(max_speed_m_s: f64) -> map_grids::MessageSpeedZonesItem {
        map_grids::MessageSpeedZonesItem {
            name: "slow".to_string(),
            polygon: map_grids::MessageSpeedZonesItemPolygon {
                frame: MAP_FRAME.to_string(),
                timestamp: None,
                points: [[-1.0, -1.0], [1.0, -1.0], [1.0, 0.5]]
                    .iter()
                    .map(
                        |&[x, y]| map_grids::MessageSpeedZonesItemPolygonPointsItem {
                            position: [x, y, 0.0],
                        },
                    )
                    .collect(),
            },
            max_speed_m_s,
        }
    }

    const TRIANGLE: [[f64; 2]; 3] = [[-1.0, -1.0], [0.0, -1.0], [0.0, 0.0]];

    // A grid's zones are the loaded map's, keepout then speed, and a zone in
    // another frame, of two points, reaching past the grid's closed extent, of
    // a speed not above 0, or on a grid with no extent drops the grid, naming
    // why; a point on the extent's far corner is inside.
    #[test]
    fn a_grids_zones_read_inside_its_extent() {
        let zoned = map_grids::Message {
            keepout_zones: vec![keepout_record(
                "stairs",
                MAP_FRAME,
                &[[-1.0, -1.0], [1.0, 0.5], [0.0, 0.5]],
            )],
            speed_zones: vec![speed_record(0.2)],
            ..grid_message("lab")
        };
        let taken = LoadedGrid::parse(zoned.clone()).expect("a zoned grid");
        let kinds: Vec<(&str, ZoneKind)> = taken
            .zones
            .iter()
            .map(|zone| (zone.name.as_str(), zone.kind))
            .collect();
        assert_eq!(
            kinds,
            [
                ("stairs", ZoneKind::Keepout),
                (
                    "slow",
                    ZoneKind::Speed {
                        max_speed_m_s: PositiveFinite::parse(0.2).unwrap()
                    }
                )
            ]
        );
        let refusals = [
            (
                map_grids::Message {
                    keepout_zones: vec![keepout_record("odd", ODOMETRY_FRAME, &TRIANGLE)],
                    ..grid_message("lab")
                },
                "\"odom\"",
            ),
            (
                map_grids::Message {
                    keepout_zones: vec![keepout_record("pair", MAP_FRAME, &TRIANGLE[..2])],
                    ..grid_message("lab")
                },
                "at least 3 points",
            ),
            (
                map_grids::Message {
                    keepout_zones: vec![keepout_record(
                        "far",
                        MAP_FRAME,
                        &[[-1.0, -1.0], [1.01, -1.0], [0.0, 0.0]],
                    )],
                    ..grid_message("lab")
                },
                "lies outside the map",
            ),
            (
                map_grids::Message {
                    speed_zones: vec![speed_record(0.0)],
                    ..grid_message("lab")
                },
                "max_speed_m_s",
            ),
            (
                map_grids::Message {
                    keepout_zones: vec![keepout_record("early", MAP_FRAME, &TRIANGLE)],
                    ..empty_grid_message("lab")
                },
                "gives zones",
            ),
        ];
        for (message, words) in refusals {
            let refused = LoadedGrid::parse(message).expect_err("a refusal");
            assert!(refused.contains(words), "{words}: {refused}");
        }
    }

    // A zone that reaches the extent's far corner, as room_map takes a point on
    // the closed extent, is drawn on the plan's lattice, which holds the closed
    // extent.
    #[test]
    fn a_zone_on_the_extents_far_corner_is_drawn_on_the_plans_lattice() {
        let zoned = map_grids::Message {
            keepout_zones: vec![keepout_record(
                "corner",
                MAP_FRAME,
                &[[0.0, -1.0], [1.0, -1.0], [1.0, 0.5]],
            )],
            ..grid_message("lab")
        };
        let taken = LoadedGrid::parse(zoned).expect("a zoned grid");
        let lattice = run("lab")
            .plan_lattice(taken.grid.as_deref())
            .expect("a lattice");
        let mask = crate::zones::keepout_mask_on(lattice.geometry, &taken.zones)
            .expect("the zone lies on the lattice");
        assert!(
            mask.values()
                .contains(&navigation_core::mask::OccupancyValue::OCCUPIED),
            "the zone covers a cell"
        );
    }

    // Each grid whose zones differ from the zones of the grid before it is a
    // new generation of the zones, and the placement of a step gives the
    // newest grid's zones with their generation.
    #[test]
    fn a_grid_of_other_zones_is_a_new_generation() {
        let room = room_map();
        room.take_estimate(Ok(estimate("lab", 1, NOW_NS)));
        let zoned = map_grids::Message {
            keepout_zones: vec![keepout_record("stairs", MAP_FRAME, &TRIANGLE)],
            ..grid_message("lab")
        };
        let generation = |room: &RoomMap| {
            let placed = room.place(&run("lab"), at(1), NOW_NS).expect("a placement");
            (placed.zone_generation, placed.zones.len())
        };
        room.take_grid(grid_message("lab")).expect("a grid");
        assert_eq!(generation(&room), (0, 0));
        room.take_grid(zoned.clone()).expect("a zoned grid");
        assert_eq!(generation(&room), (1, 1));
        room.take_grid(zoned).expect("the same zones");
        assert_eq!(
            generation(&room),
            (1, 1),
            "the same zones are no new generation"
        );
        room.take_grid(grid_message("lab"))
            .expect("the zones removed");
        assert_eq!(generation(&room), (2, 0));
    }

    // The first grid of a load names the map and its size, a later one nothing. A grid
    // in another frame, with a cell off 0, 100 and 255, whose extent does not hold its
    // cells, or with cells and no extent, is dropped, and the grid before it stays.
    #[test]
    fn a_grid_that_does_not_read_keeps_the_grid_before_it() {
        let room = room_map();
        assert_eq!(
            room.take_grid(grid_message("lab")),
            Ok(Some("map lab, 4 by 3 cells of 0.5 m".to_string()))
        );
        let refusals = [
            map_grids::Message {
                frame: ODOMETRY_FRAME.to_string(),
                ..grid_message("lab")
            },
            map_grids::Message {
                cells: [vec![50], vec![0; 11]].concat(),
                ..grid_message("lab")
            },
            map_grids::Message {
                extent: Some([-1.0, 1.5, -1.0, 0.5]),
                ..grid_message("lab")
            },
            map_grids::Message {
                extent: None,
                ..grid_message("lab")
            },
        ];
        let words = ["\"odom\"", "50", "5 cells", "no extent and gives 4 columns"];
        for (message, words) in refusals.into_iter().zip(words) {
            let refused = room.take_grid(message).expect_err("a refusal");
            assert!(refused.contains(words), "{words}: {refused}");
        }
        room.take_estimate(Ok(estimate("lab", 1, NOW_NS)));
        let placed = room.place(&run("lab"), at(1), NOW_NS).expect("a placement");
        assert!(placed.grid.is_some(), "the map's grid");
        assert_eq!(room.take_grid(grid_message("lab")), Ok(None));
    }

    // The first grid of each load is logged: a new map's grid before its first scan, with
    // no cell, places map without a grid; a grid of cells of that load names nothing new;
    // a load_map of the same map, a new load, is logged again.
    #[test]
    fn the_first_grid_of_each_load_is_logged_and_an_empty_grid_holds_no_cell() {
        let room = room_map();
        assert_eq!(
            room.take_grid(empty_grid_message("lab")),
            Ok(Some(
                "map lab, with no cell before its mapping reads a scan".to_string()
            ))
        );
        room.take_estimate(Ok(estimate("lab", 1, NOW_NS)));
        let placed = room
            .place(&run("lab"), at(1), NOW_NS)
            .expect("a placement on the empty grid's load");
        assert!(placed.grid.is_none(), "{placed:?}");
        assert_eq!(room.take_grid(grid_message("lab")), Ok(None));
        let reloaded = map_grids::Message {
            map_load_timestamp: at(5),
            ..grid_message("lab")
        };
        assert_eq!(
            room.take_grid(reloaded),
            Ok(Some("map lab, 4 by 3 cells of 0.5 m".to_string()))
        );
    }

    // Admission names the missing sources and reports the newest drop's reason.
    #[test]
    fn a_map_goal_waits_for_a_matching_grid_and_pose_after_the_ask() {
        let room = room_map();
        let admitted = |after| {
            lock_ignoring_poison(&room.held).admitted_load(
                &run("lab").load,
                at(1),
                after,
                NOW_NS,
                TIMEOUT_NS,
            )
        };
        let none = admitted(0).expect_err("nothing arrived");
        for part in ["no map_poses of map lab", "no map_grids of map lab arrived"] {
            assert!(none.contains(part), "{part}: {none}");
        }
        room.take_grid(map_grids::Message {
            frame: ODOMETRY_FRAME.to_string(),
            ..grid_message("lab")
        })
        .expect_err("a grid in odom");
        room.take_estimate(Ok(estimate("lab", 1, NOW_NS)));
        let no_grid = admitted(0).expect_err("no grid read");
        assert!(
            !no_grid.contains("no map_poses")
                && no_grid.contains("map_grids was dropped: the grid is in the frame"),
            "{no_grid}"
        );
        room.take_grid(grid_message("office")).expect("a grid");
        assert!(admitted(0).is_err(), "the newest grid is of another map");
        room.take_grid(grid_message("lab")).expect("a grid");
        assert_eq!(admitted(0), Ok(1));
        assert!(
            admitted(1)
                .expect_err("arrived by the ask")
                .contains("no map_poses"),
            "a map_poses that arrived by the ask counts for none"
        );
    }

    // A grid's cells read 0, 100 and 255 as free, lethal and unknown, row by row from
    // the extent's least corner.
    #[test]
    fn a_grids_cells_read_row_by_row_from_its_least_corner() {
        let grid = map_grid(grid_message("lab"));
        let saved = grid.saved.grid();
        let cost_at = |point| saved.cost(saved.geometry().cell_of(point).expect("a cell"));
        assert_eq!(cost_at([-0.25, 0.25]), LETHAL);
        assert_eq!(cost_at([0.75, -0.75]), UNKNOWN);
        assert_eq!(cost_at([-0.75, -0.75]), FREE);
    }

    // A plan's lattice holds the map's grid and the extent the goal was admitted
    // against, a point on the extent's far edge in its last cell, the cells off the
    // map's grid unknown; with no grid it holds the extent alone.
    #[test]
    fn a_plans_lattice_pads_the_grid_out_to_the_admitted_extent() {
        let grid = map_grid(grid_message("lab"));
        let wider = admitted("lab", [-2.0, 1.0, -1.0, 0.5]);
        let lattice = wider.plan_lattice(Some(&grid)).expect("a lattice");
        let geometry = lattice.geometry;
        assert_eq!(
            (geometry.size_x(), geometry.size_y(), geometry.origin()),
            (7, 4, [-2.0, -1.0])
        );
        for far_corner in [[1.0, 0.5], [-2.0, 0.5]] {
            assert!(geometry.cell_of(far_corner).is_some(), "{far_corner:?}");
        }
        let layer = lattice.static_layer(&grid).expect("a static layer");
        let costs = layer.grid();
        let cost_at = |point| costs.cost(geometry.cell_of(point).expect("a cell"));
        assert_eq!(cost_at([-0.25, 0.25]), LETHAL, "the map's occupied cell");
        assert_eq!(cost_at([-1.75, 0.25]), UNKNOWN, "a cell off the map's grid");
        assert_eq!(cost_at([-0.75, -0.75]), FREE, "a free cell of the map");
        let alone = wider.plan_lattice(None).expect("a lattice");
        assert_eq!(
            (alone.geometry.size_x(), alone.geometry.size_y()),
            (7, 4),
            "the extent alone, its far edges in the last cells"
        );
    }

    // An extent whose edges lie past the range of a cell's index spans more cells than a
    // grid holds, its span counted without overflow.
    #[test]
    fn an_extent_past_the_range_of_a_cells_index_is_refused() {
        let far = admitted("lab", [-1e300, 1e300, -1e300, 1e300]);
        let error = far
            .plan_lattice(None)
            .expect_err("no grid holds the extent");
        assert!(error.contains("than a grid holds"), "{error}");
    }

    // get_map_state's answer is refused for a cell's side that is not positive and for
    // an extent whose edges make no rectangle, and read otherwise.
    #[test]
    fn get_map_states_answer_reads_its_map() {
        let answer = |cell_size_m, extent| {
            get_map_state::ResponseData::new(
                Some(get_map_state::ResponseDataMap {
                    map_name: "lab".to_string(),
                    cell_size_m,
                    extent,
                    scans: 3,
                    mapping_start_timestamp: at(1),
                    map_load_timestamp: at(3),
                }),
                false,
                false,
                true,
                false,
            )
        };
        let state = MapState::parse(answer(0.05, Some([-1.0, 1.0, -2.0, 2.0]))).expect("a state");
        assert_eq!(
            state,
            MapState {
                map: Some(LoadedMap {
                    load: run("lab").load,
                    cell_size_m: PositiveFinite::parse(0.05).unwrap(),
                    extent: Some(MapExtent::parse([-1.0, 1.0, -2.0, 2.0]).unwrap()),
                }),
                waiting: true,
                localized: false,
            }
        );
        assert!(MapState::parse(answer(0.0, None)).is_err());
        assert!(MapState::parse(answer(0.05, Some([1.0, -1.0, 0.0, 1.0]))).is_err());
    }
}
