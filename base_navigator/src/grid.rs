//! The grid of the floor: navigation_core's `LiveObstacles` kept in odom, a
//! square of `grid.side_m` around its center, from `grid.min_z_m` up to
//! `max_obstacle_height_m`, with the stop that reads each sensor's newest
//! reading beside it. Each reading goes in with the sensor's place on the base
//! and the base's place in odom at its time: a depth frame's at its timestamp,
//! a scan's at its first and at its last ray, each ray placed where the sensor
//! stood at the ray's time. The grid drops what lies within the base's outline,
//! marks only the returns within `obstacle_max_range_m` of the sensor along the
//! floor (of the sensor at a scan's first ray), and clears the padded footprint
//! where the base stood at the reading's time, a scan's first ray.
//!
//! The grid answers one occupancy query, [`LiveGrid::occupancy`]: the cost
//! grid of what the sensors have seen, inflated for the padded footprint,
//! built once per change. The planner of a navigation in odom, the collision
//! test, the follow's check of its arc, the sweeps of the turns and the
//! straight drives, and the slowing all read it, for a navigation in map too,
//! as Nav2's controller, Spin and BackUp read its local costmap, which holds no
//! static layer (nav2_bringup params/nav2_params.yaml:251; nav2_behaviors
//! plugins/spin.cpp:173, include/nav2_behaviors/plugins/drive_on_heading.hpp:231).
//! The slowing ([`LiveGrid::slowed`]) checks the padded footprint against each
//! sensor's newest points and against the cost grid along its outline. A
//! navigation in map plans on the obstacles projected onto its map's lattice
//! ([`LiveGrid::obstacles_on`]), over the loaded map's occupied cells. A
//! compute_path plans on a copy of what the grid holds on the square centered
//! on the base ([`LiveGrid::seen_around`]), and the grid stays where it stands.
//!
//! [`GridSlot`] holds the grid between the tasks: none from each start of the
//! odometry until describe_base's answer gives the footprint, then centered on
//! the odometry's origin, where the base stands at the start. While a goal
//! runs, and while the release burst after it streams, the grid rolls with
//! the base, as Nav2's local costmap rolls (nav2_bringup
//! params/nav2_params.yaml:246 `rolling_window: true`; nav2_costmap_2d
//! src/layered_costmap.cpp:144-148): it centers on the base when the goal is
//! accepted ([`GridSlot::roll_from`]) and with each reading, on where the
//! base stood at the reading's time, a scan's first ray, keeping what the
//! square still holds.

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::SystemTime;

use camera_core::laser_scan::{LaserScan, Sweep};
use control_core::planar_pose::PlanarPose;
use control_core::positive_finite::PositiveFinite;
use control_core::twist::PlanarTwist;
use frame_tree::{Stamp, Transform};
use navigation_core::costmap::{ComposeError, compose};
use navigation_core::grid::{CostGrid, GridGeometry};
use navigation_core::inflation::Inflation;
use navigation_core::obstacles::{
    DepthImage, GridPoses, LiveObstacles, LiveObstaclesError, ObstacleLayer, PlacementNotFinite,
};
use navigation_core::stop::{Stop, StopCause, StopDecision, StopError, StopParams, UnknownSource};
use occupancy_map::Bounds;

use crate::base::Base;
use crate::config::{GridSettings, NavigatorConfig};
use crate::follow::odometry_frame;
use crate::planning::{PlanSource, Sent};

/// Why a describe_base answer gives no grid.
#[derive(Debug, thiserror::Error)]
pub enum GridError {
    #[error(transparent)]
    Live(#[from] LiveObstaclesError),
    #[error("the stop's simulation_time_step_s against its horizon")]
    Stop(#[from] StopError),
}

/// Why the grid gives no occupancy.
#[derive(Debug, thiserror::Error)]
pub enum OccupancyError {
    #[error(transparent)]
    Placement(#[from] PlacementNotFinite),
    #[error(transparent)]
    Compose(#[from] ComposeError),
}

/// The occupancy of what `live` holds: its obstacles projected onto the grid
/// of its columns in odom, inflated by `inflation`.
fn occupancy_of(live: &LiveObstacles, inflation: &Inflation) -> Result<CostGrid, OccupancyError> {
    let columns = live.columns();
    let layer = live.project(PlanarPose::IDENTITY, columns)?;
    Ok(compose(None, &layer, Some(inflation))?)
}

/// Why a goal or a request finds no grid of the floor before describe_base's
/// answer gives the footprint, in words for the caller that `sent` it.
pub fn waits_for_describe_base(sent: Sent) -> String {
    format!("the grid of the floor waits for describe_base: send the {sent} again once it answers")
}

/// Why the grid of the floor gives no obstacles on a map's grid, for `cause`.
pub fn not_on_the_maps_grid(cause: PlacementNotFinite) -> String {
    format!("the grid of the floor's obstacles on the map's grid: {cause}")
}

/// What the grid of the floor holds on a square, in a copy: the grid a
/// compute_path plans on.
pub struct SeenAround {
    live: LiveObstacles,
    inflation: Inflation,
}

impl PlanSource for SeenAround {
    fn floor(&self) -> Result<Arc<CostGrid>, String> {
        occupancy_of(&self.live, &self.inflation)
            .map(Arc::new)
            .map_err(|e| format!("the grid of the floor: {e}"))
    }

    fn obstacles_on(
        &self,
        map_from_odom: PlanarPose,
        geometry: GridGeometry,
    ) -> Result<ObstacleLayer, String> {
        self.live
            .project(map_from_odom, geometry)
            .map_err(not_on_the_maps_grid)
    }
}

/// The square `grid.side_m` on a side around `center`, from `grid.min_z_m` up
/// to the obstacle band's top.
pub fn bounds_around(grid: &GridSettings, center: [f64; 2]) -> Bounds {
    let half = grid.half_side_m();
    Bounds {
        min: [center[0] - half, center[1] - half, grid.min_z_m],
        max: [
            center[0] + half,
            center[1] + half,
            grid.heights.max_obstacle_height_m(),
        ],
    }
}

/// The grid around one center, the stop beside it, and the occupancy of the
/// grid as it stands, once built.
pub struct LiveGrid {
    live: LiveObstacles,
    stop: Stop,
    inflation: Inflation,
    settings: GridSettings,
    center: [f64; 2],
    /// For each sensor, whether a reading of it went in since the newest
    /// refresh, or since the grid was made.
    read_since_refresh: Vec<bool>,
    /// Last frame or scan inserted per sensor for this odometry.
    last_measurement: Vec<Option<Stamp>>,
    /// The occupancy as built, none until the next query after a change.
    occupancy: Option<Arc<CostGrid>>,
}

impl LiveGrid {
    /// The empty grid of `config` around `center` for `base`, whose `sensors`
    /// sensors give its readings, with the stop for `base`'s horizon.
    pub fn new(
        config: &NavigatorConfig,
        base: &Base,
        sensors: NonZeroUsize,
        center: [f64; 2],
    ) -> Result<Self, GridError> {
        let settings = config.grid;
        let stop = Stop::parse(StopParams {
            time_before_collision_s: PositiveFinite::parse(base.stop_horizon_s(&config.stop))
                .expect("the larger of a positive time and a sum of positive times"),
            simulation_time_step_s: config.stop.simulation_time_step_s,
            source_timeout_s: config.stop.source_timeout_s,
        })?;
        Ok(Self {
            live: LiveObstacles::new(
                odometry_frame(),
                bounds_around(&settings, center),
                settings.heights,
                settings.obstacle_max_range_m,
                base.padded_footprint.clone(),
                sensors,
            )?,
            stop,
            inflation: base.inflation.clone(),
            settings,
            center,
            read_since_refresh: vec![false; sensors.get()],
            last_measurement: vec![None; sensors.get()],
            occupancy: None,
        })
    }

    /// The grid centered on `at`, keeping what the new square holds.
    fn center_on(&mut self, at: [f64; 2]) -> Result<(), LiveObstaclesError> {
        if self.center == at {
            return Ok(());
        }
        self.live = self.live.recentered(bounds_around(&self.settings, at))?;
        self.center = at;
        self.occupancy = None;
        Ok(())
    }

    /// What the grid holds on the square centered on `at`, in a copy, as
    /// [`LiveGrid::center_on`] leaves the grid: the grid stays where it
    /// stands.
    pub fn seen_around(&self, at: [f64; 2]) -> Result<SeenAround, LiveObstaclesError> {
        Ok(SeenAround {
            live: self.live.recentered(bounds_around(&self.settings, at))?,
            inflation: self.inflation.clone(),
        })
    }

    pub fn obscured(&self) -> bool {
        self.live.obscured()
    }

    /// Insert the points of a depth frame of `source`, in the sensor's frame,
    /// the base at `base` in odom and the sensor at `sensor_on_base` in the
    /// robot frame at the frame's time, a point farther than `range` clearing
    /// to it. The stop ages the reading from `freshness_start_ns`.
    pub fn insert_depth_frame(
        &mut self,
        source: usize,
        image: &DepthImage,
        base: PlanarPose,
        sensor_on_base: Transform,
        range: PositiveFinite,
        freshness_start_ns: i64,
    ) -> Result<(), UnknownSource> {
        self.live
            .insert_depth_frame(source, image, base, sensor_on_base, range)?;
        self.reading_went_in(source, freshness_start_ns)
    }

    /// Insert the hits of a scan of `source`, the base at `base`'s poses in
    /// odom at the scan's first and last rays and the sensor at
    /// `sensor_on_base` in the robot frame, each hit placed at its ray's time
    /// and `range`, the scan's farthest range, bounding its rays. The stop
    /// ages the reading from `freshness_start_ns`.
    pub fn insert_laser_scan(
        &mut self,
        source: usize,
        scan: &LaserScan,
        base: Sweep<PlanarPose>,
        sensor_on_base: Transform,
        range: PositiveFinite,
        freshness_start_ns: i64,
    ) -> Result<(), UnknownSource> {
        self.live
            .insert_laser_scan(source, scan, base, sensor_on_base, range)?;
        self.reading_went_in(source, freshness_start_ns)
    }

    fn reading_went_in(
        &mut self,
        source: usize,
        freshness_start_ns: i64,
    ) -> Result<(), UnknownSource> {
        self.stop
            .reading_arrived(&self.live, source, freshness_start_ns)?;
        self.read_since_refresh[source] = true;
        self.occupancy = None;
        Ok(())
    }

    /// The stop keeps the latest points from each sensor until its next reading.
    fn clear(&mut self) {
        self.live.clear();
        self.occupancy = None;
        self.refresh();
    }

    /// A retry requires new readings. Only observations can tell whether
    /// an obstacle outside the current field of view has moved.
    fn refresh(&mut self) {
        self.read_since_refresh.fill(false);
    }

    /// Whether every sensor's reading went in since the newest refresh.
    pub fn read_since_refresh(&self) -> bool {
        self.read_since_refresh.iter().all(|read| *read)
    }

    /// The occupancy of the grid as it stands: what the sensors have seen,
    /// projected onto the grid of the voxel map's columns in odom and inflated
    /// for the padded footprint; built once per change.
    pub fn occupancy(&mut self) -> Result<Arc<CostGrid>, OccupancyError> {
        if let Some(occupancy) = &self.occupancy {
            return Ok(occupancy.clone());
        }
        let grid = Arc::new(occupancy_of(&self.live, &self.inflation)?);
        self.occupancy = Some(grid.clone());
        Ok(grid)
    }

    /// The obstacles the sensors have seen on a grid of `geometry` in map, the
    /// voxel map, in odom, placed in map at `map_from_odom`: the obstacle layer
    /// of a plan in map.
    pub fn obstacles_on(
        &self,
        map_from_odom: PlanarPose,
        geometry: GridGeometry,
    ) -> Result<ObstacleLayer, PlacementNotFinite> {
        self.live.project(map_from_odom, geometry)
    }

    /// What the stop does with `command` at `now_ns`, the base at `base` in
    /// odom: it reads the occupancy and each sensor's newest reading.
    pub fn slowed(
        &mut self,
        command: PlanarTwist,
        base: PlanarPose,
        now_ns: i64,
    ) -> Result<StopDecision, OccupancyError> {
        let occupancy = self.occupancy()?;
        let occupied = self.live.occupied_seen_from(
            &occupancy,
            GridPoses {
                grid_from_map: PlanarPose::IDENTITY,
                base,
            },
        );
        Ok(self.stop.decide(&self.live, command, &occupied, now_ns))
    }

    /// The index of each sensor silent at `now_ns`, in the sensors' order.
    pub fn silent_sensors(&self, now_ns: i64) -> Vec<usize> {
        self.stop
            .silent_sources(&self.live, now_ns)
            .into_iter()
            .map(|cause| match cause {
                StopCause::NoReading { source } | StopCause::StaleSource { source, .. } => source,
            })
            .collect()
    }
}

/// Whether the grid centers on the base with each reading: while a goal runs
/// or the release burst after it streams. The control loop stops it apart
/// from the grid's lock, so the step that ends a burst waits for no reading's
/// insertion. Clones read one flag.
#[derive(Clone, Debug, Default)]
pub struct Rolling(Arc<AtomicBool>);

impl Rolling {
    /// No goal runs and no release burst streams: the grid stays where it
    /// stands.
    pub fn stop(&self) {
        self.0.store(false, Ordering::Relaxed);
    }

    fn start(&self) {
        self.0.store(true, Ordering::Relaxed);
    }

    fn rolls(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }
}

/// The start identifies the odometry on the base's wall clock. The first
/// drive_states measurement bounds sensor times on the node's clock.
struct Odometry {
    start: SystemTime,
    first_state: SystemTime,
}

/// The grid between the tasks: none while the grid waits for describe_base.
#[derive(Default)]
pub struct GridSlot {
    odometry: Option<Odometry>,
    grid: Option<LiveGrid>,
    rolling: Rolling,
}

impl GridSlot {
    /// Whether the grid rolls, which [`GridSlot::roll_from`] starts.
    pub fn rolling(&self) -> Rolling {
        self.rolling.clone()
    }

    pub fn grid_mut(&mut self) -> Option<&mut LiveGrid> {
        self.grid.as_mut()
    }

    pub fn set(&mut self, grid: LiveGrid) {
        self.grid = Some(grid);
    }

    /// Hold no grid: the odometry started over, and describe_base is read
    /// again.
    pub fn start_odometry(&mut self, start: SystemTime, first_state: SystemTime) {
        self.odometry = Some(Odometry { start, first_state });
        self.grid = None;
    }

    pub fn clear(&mut self) {
        if let Some(grid) = self.grid.as_mut() {
            grid.clear();
        }
    }

    pub fn refresh(&mut self) {
        if let Some(grid) = self.grid.as_mut() {
            grid.refresh();
        }
    }

    /// A goal starts with the base at `base` in odom: center the grid on it,
    /// keeping what the square still holds, and center it on the base with
    /// each reading from now on.
    pub fn roll_from(&mut self, base: [f64; 2]) -> Result<(), LiveObstaclesError> {
        self.rolling.start();
        self.grid
            .as_mut()
            .map_or(Ok(()), |grid| grid.center_on(base))
    }

    /// Check the start and measurement times before changing the grid or
    /// stop points. A clockwise sweep measures its last ray before its header
    /// stamp. A depth frame has the same time for every ray.
    pub fn insert_reading(
        &mut self,
        source: usize,
        start: SystemTime,
        stamp: Stamp,
        last_ray: Stamp,
        base: PlanarPose,
        insert: impl FnOnce(&mut LiveGrid) -> Result<(), String>,
    ) -> Result<(), String> {
        let Some(odometry) = &self.odometry else {
            return Err("the grid waits for its first drive_states".to_owned());
        };
        if start != odometry.start {
            return Err("the odometry changed since the reading arrived".to_owned());
        }
        if stamp.min(last_ray).time() < odometry.first_state {
            return Err("the reading begins before this odometry's first drive_states".to_owned());
        }
        if let Some(last) = self
            .grid
            .as_ref()
            .and_then(|grid| grid.last_measurement[source])
            && stamp <= last
        {
            return Err(format!(
                "measurement at {stamp} repeats or predates the latest at {last}: check the sensor clock and send a newer reading"
            ));
        }
        let grid = self
            .grid_for_reading(base)
            .map_err(|e| format!("the grid centered on the base: {e}"))?
            .ok_or("the grid waits for describe_base's footprint")?;
        insert(grid)?;
        grid.last_measurement[source] = Some(stamp);
        Ok(())
    }

    /// The grid a reading taken with the base at `base` in odom goes into:
    /// centered on `base` while the grid rolls; none while the grid waits for
    /// describe_base.
    fn grid_for_reading(
        &mut self,
        base: PlanarPose,
    ) -> Result<Option<&mut LiveGrid>, LiveObstaclesError> {
        let rolls = self.rolling.rolls();
        let Some(grid) = self.grid.as_mut() else {
            return Ok(None);
        };
        if rolls {
            grid.center_on([base.x(), base.y()])?;
        }
        Ok(Some(grid))
    }

    /// The index of each sensor silent at `now_ns`; every sensor of
    /// `sensors` while no grid is held.
    pub fn silent_sensors(&self, now_ns: i64, sensors: usize) -> Vec<usize> {
        match &self.grid {
            Some(grid) => grid.silent_sensors(now_ns),
            None => (0..sensors).collect(),
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    use std::f64::consts::FRAC_PI_2;

    use navigation_core::grid::LETHAL;

    use crate::base::tests::base;
    use crate::config::tests::config;

    pub(crate) fn grid() -> LiveGrid {
        LiveGrid::new(&config(), &base(1.0), NonZeroUsize::MIN, [0.0, 0.0]).expect("a grid")
    }

    /// The points of a wall of returns 1 m ahead of a sensor on the base's
    /// origin looking along +x, from 0.15 m to 0.35 m above the floor and
    /// 0.3 m to each side, in the sensor's frame.
    pub(crate) fn wall_ahead() -> Vec<[f32; 3]> {
        (0..=12)
            .flat_map(|j| {
                (0..=4).map(move |k| [1.0, -0.3 + 0.05 * j as f32, 0.15 + 0.05 * k as f32])
            })
            .collect()
    }

    fn sensor_on_base() -> Transform {
        Transform::IDENTITY
    }

    fn range() -> PositiveFinite {
        PositiveFinite::parse(4.0).expect("a range")
    }

    // A reading of a wall marks its cells, the clearing forgets them, and a
    // reading after the clearing marks them again.
    #[test]
    fn a_reading_marks_the_grid_and_a_clearing_forgets_it() {
        let mut grid = grid();
        let wall = |grid: &mut LiveGrid| {
            let occupancy = grid.occupancy().expect("an occupancy");
            let cell = occupancy.geometry().cell_of([1.0, 0.0]).expect("a cell");
            occupancy.cost(cell) == LETHAL
        };
        assert!(!grid.read_since_refresh());
        grid.insert_depth_frame(
            0,
            &wall_ahead().into(),
            PlanarPose::IDENTITY,
            sensor_on_base(),
            range(),
            0,
        )
        .expect("source 0");
        assert!(wall(&mut grid) && grid.read_since_refresh());
        grid.refresh();
        assert!(wall(&mut grid) && !grid.read_since_refresh());
        grid.clear();
        assert!(!wall(&mut grid) && !grid.read_since_refresh());
        grid.insert_depth_frame(
            0,
            &wall_ahead().into(),
            PlanarPose::IDENTITY,
            sensor_on_base(),
            range(),
            1,
        )
        .expect("source 0");
        assert!(wall(&mut grid));
    }

    // A sensor is silent before its first reading and once its newest is
    // older than the source timeout.
    #[test]
    fn a_sensor_is_silent_without_a_reading_within_the_source_timeout() {
        let mut grid = grid();
        assert_eq!(grid.silent_sensors(0), [0]);
        grid.insert_depth_frame(
            0,
            &Vec::new().into(),
            PlanarPose::IDENTITY,
            sensor_on_base(),
            range(),
            0,
        )
        .expect("source 0");
        let timeout_ns = config().stop.source_timeout_ns();
        assert!(grid.silent_sensors(timeout_ns).is_empty());
        assert_eq!(grid.silent_sensors(timeout_ns + 1), [0]);
    }

    /// Whether the occupancy of `grid` holds a cell at `point` in odom.
    pub(crate) fn covers(grid: &mut LiveGrid, point: [f64; 2]) -> bool {
        let occupancy = grid.occupancy().expect("an occupancy");
        occupancy.geometry().cell_of(point).is_some()
    }

    /// Insert `points`, a reading of the sensor on the base's origin, into
    /// the grid of `slot` for a reading with the base at `x` along odom's x,
    /// heading along it.
    pub(crate) fn read_at(slot: &mut GridSlot, x: f64, points: &[[f32; 3]]) {
        let at = PlanarPose::new(x, 0.0, 0.0).expect("a pose");
        slot.grid_for_reading(at)
            .expect("the grid recenters")
            .expect("a grid")
            .insert_depth_frame(0, &points.to_vec().into(), at, sensor_on_base(), range(), 0)
            .expect("source 0");
    }

    // While a goal runs the grid centers on the base at its acceptance and
    // with each reading, keeping what the square still holds: a wall seen
    // from the start stays marked once the base has moved 2 m along x; once
    // the grid stops rolling, a reading leaves it where it stands.
    #[test]
    fn the_grid_rolls_with_the_base_while_a_goal_runs() {
        let mut slot = GridSlot::default();
        slot.set(grid());
        read_at(&mut slot, 0.0, &wall_ahead());
        assert!(!covers(slot.grid_mut().expect("a grid"), [4.0, 0.0]));
        slot.roll_from([0.5, 0.0]).expect("the grid recenters");
        assert!(covers(slot.grid_mut().expect("a grid"), [2.9, 0.0]));
        read_at(&mut slot, 2.0, &[]);
        let grid = slot.grid_mut().expect("a grid");
        assert!(covers(grid, [4.4, 0.0]) && !covers(grid, [-0.6, 0.0]));
        let occupancy = grid.occupancy().expect("an occupancy");
        let wall = occupancy.geometry().cell_of([1.0, 0.0]).expect("a cell");
        assert_eq!(occupancy.cost(wall), LETHAL, "the wall stays marked");
        slot.rolling().stop();
        read_at(&mut slot, 3.0, &[]);
        assert!(covers(slot.grid_mut().expect("a grid"), [-0.4, 0.0]));
    }

    /// A grid that saw [`wall_ahead`] from the origin.
    fn grid_with_a_wall() -> LiveGrid {
        let mut grid = grid();
        grid.insert_depth_frame(
            0,
            &wall_ahead().into(),
            PlanarPose::IDENTITY,
            sensor_on_base(),
            range(),
            0,
        )
        .expect("source 0");
        grid
    }

    // The view of the grid around a point is a copy: the grid's own occupancy
    // stays on the square it stood on.
    #[test]
    fn a_view_around_the_base_leaves_the_grid_where_it_stands() {
        let mut grid = grid_with_a_wall();
        let before = grid.occupancy().expect("an occupancy");
        let view = grid.seen_around([1.0, 0.5]).expect("a view");
        let around = view.floor().expect("the view's occupancy").geometry();
        assert_ne!(around, before.geometry());
        let after = grid.occupancy().expect("an occupancy");
        assert_eq!(after, before);
    }

    // The view around a point holds, cell for cell, what the grid holds once
    // a goal's acceptance centers it on that point.
    #[test]
    fn a_view_around_the_base_equals_the_grid_a_goals_acceptance_centers() {
        let at = [1.0, 0.5];
        let view = grid_with_a_wall().seen_around(at).expect("a view");
        let mut centered = grid_with_a_wall();
        centered.center_on(at).expect("a center");
        assert_eq!(
            view.floor().expect("the view's occupancy"),
            centered.occupancy().expect("an occupancy")
        );
    }

    // On a map's lattice, the view's obstacles are those of the grid centered
    // on the same point.
    #[test]
    fn a_views_obstacles_on_a_maps_lattice_equal_the_centered_grids() {
        let at = [1.0, 0.5];
        let view = grid_with_a_wall().seen_around(at).expect("a view");
        let mut centered = grid_with_a_wall();
        centered.center_on(at).expect("a center");
        let lattice =
            GridGeometry::new(80, 60, PositiveFinite::parse(0.05).unwrap(), [-1.0, -1.5]).unwrap();
        let map_from_odom = PlanarPose::new(0.2, -0.1, FRAC_PI_2).unwrap();
        let on_the_lattice = view
            .obstacles_on(map_from_odom, lattice)
            .expect("the view's obstacles");
        assert_eq!(
            on_the_lattice,
            centered
                .obstacles_on(map_from_odom, lattice)
                .expect("the grid's obstacles")
        );
        let layer = on_the_lattice.grid();
        assert!(
            layer
                .geometry()
                .cells()
                .any(|cell| layer.cost(cell) == LETHAL),
            "the lattice holds the wall"
        );
    }

    // A view keeps the wall while its square holds the wall's place, and a
    // view whose square lies past the wall holds no cell there.
    #[test]
    fn a_view_keeps_what_the_new_square_still_holds() {
        let grid = grid_with_a_wall();
        let wall_at = [1.0, 0.0];
        let near = grid.seen_around([2.0, 0.0]).expect("a view");
        let near = near.floor().expect("the view's occupancy");
        let cell = near.geometry().cell_of(wall_at).expect("the wall's cell");
        assert_eq!(near.cost(cell), LETHAL);
        let far = grid.seen_around([4.0, 0.0]).expect("a view");
        let far = far.floor().expect("the view's occupancy");
        assert_eq!(far.geometry().cell_of(wall_at), None);
    }

    #[test]
    fn retries_keep_a_drop_until_an_explicit_clear_or_an_odometry_restart() {
        let mut slot = GridSlot::default();
        let sensor = Transform::new([0.225, 0.0, 0.30], Transform::IDENTITY.orientation()).unwrap();
        let mark = |slot: &mut GridSlot| {
            let mut live = grid();
            live.insert_depth_frame(
                0,
                &vec![[1.0, 0.025, -0.55]; 3].into(),
                PlanarPose::IDENTITY,
                sensor,
                range(),
                0,
            )
            .unwrap();
            slot.set(live);
        };
        let marked = |slot: &mut GridSlot| {
            let grid = slot.grid_mut().unwrap().occupancy().unwrap();
            let crossing = grid.geometry().cell_of([0.77, 0.025]).unwrap();
            grid.cost(crossing) == LETHAL
        };
        mark(&mut slot);
        assert!(marked(&mut slot));
        slot.refresh();
        assert!(marked(&mut slot));
        assert!(!slot.grid_mut().unwrap().read_since_refresh());
        slot.clear();
        assert!(!marked(&mut slot));
        mark(&mut slot);
        slot.start_odometry(SystemTime::UNIX_EPOCH, SystemTime::UNIX_EPOCH);
        assert!(slot.grid_mut().is_none());
    }
}
