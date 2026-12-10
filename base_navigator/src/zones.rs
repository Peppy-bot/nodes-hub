//! The zones of room_map's loaded map, as a goal in map holds them: Nav2's
//! keepout filter and speed filter in its absolute mode
//! (navigation_core::filters), each reading its mask of the zones drawn on the
//! plan's lattice in map, as Nav2's vector object server draws its shapes
//! (navigation_core::mask).
//!
//! - A plan in map runs on its composed grid with the keepout filter over it,
//!   as Nav2's layered cost map runs its filters after every layer, inflation
//!   included (nav2_costmap_2d src/layered_costmap.cpp:203-250), the override
//!   decided from where the robot frame's origin stands at the plan
//!   ([`LatticeKeepout`]).
//! - A goal in map follows, turns and backs up on a filtered copy of the grid
//!   of the floor ([`RunZones`]): each cell's center placed in map by the
//!   newest map_poses, as the keepout filter places the cells of a cost map in
//!   another frame than its mask's (keepout_filter.cpp:274-276, :366-373). The
//!   copy and the speed limit are rebuilt at a step when the grid of the floor,
//!   the zones or the plan's lattice changed since the copy was built, as
//!   Nav2's filters run at each update of their cost map; the grid of the
//!   floor itself, which the stop reads, holds no zone.
//! - The speed filter takes each path the goal takes from its plans, as Nav2's
//!   speed filter takes each path its planner server publishes
//!   (speed_filter.cpp:240-249), and the measured speed of drive_states
//!   averaged over 0.3 s, as Nav2's odometry smoother gives it
//!   (speed_filter.cpp:143-144). The controller's speed is the limit, at most
//!   the goal's own speed ([`limited_speed`]).

use std::sync::Arc;

use control_core::planar_pose::PlanarPose;
use control_core::positive_finite::PositiveFinite;
use navigation_core::filters::keepout::{KeepoutFilter, KeepoutParams, MaskFrame};
use navigation_core::filters::speed::{PathLookahead, SpeedFilter};
use navigation_core::grid::{CostGrid, GridGeometry};
use navigation_core::mask::{Mask, OccupancyValue, SpeedMaskValue, keepout_mask, speed_mask};
use navigation_core::zones::{Zone, ZoneKind};

/// The keepout mask of `zones` on `lattice`, or why it is none.
pub(crate) fn keepout_mask_on(
    lattice: GridGeometry,
    zones: &[Zone],
) -> Result<Mask<OccupancyValue>, String> {
    keepout_mask(lattice, zones).map_err(|e| format!("the loaded map's zones: {e}"))
}

/// Whether `zones` hold a keepout zone.
fn holds_keepout(zones: &[Zone]) -> bool {
    zones.iter().any(|zone| zone.kind == ZoneKind::Keepout)
}

/// Whether `zones` hold a speed zone.
fn holds_speed(zones: &[Zone]) -> bool {
    zones
        .iter()
        .any(|zone| matches!(zone.kind, ZoneKind::Speed { .. }))
}

/// `grid` with `filter` run over every cell, its `mask` placed by `frame` and
/// the robot frame's origin at `robot` in the grid's frame.
fn filtered_with(
    filter: &KeepoutFilter,
    grid: &CostGrid,
    mask: &Mask<OccupancyValue>,
    frame: &MaskFrame,
    robot: [f64; 2],
) -> CostGrid {
    let mut filtered = grid.clone();
    filter.process(&mut filtered, mask, frame, robot);
    filtered
}

/// The keepout filter over a grid on the plan's lattice in map: its mask, and
/// where the robot frame's origin stands in map, which decides the override.
#[derive(Clone, Debug)]
pub struct LatticeKeepout {
    filter: KeepoutFilter,
    mask: Arc<Mask<OccupancyValue>>,
    robot_in_map: [f64; 2],
    /// How many grids the filter ran over, which the tests count.
    #[cfg(test)]
    pub(crate) runs: Arc<std::sync::atomic::AtomicUsize>,
}

impl LatticeKeepout {
    /// The keepout filter of `params` over the keepout mask of `zones` on
    /// `lattice`, the robot frame's origin at `robot_in_map`; none while the
    /// zones hold no keepout zone.
    pub fn of(
        params: KeepoutParams,
        lattice: GridGeometry,
        zones: &[Zone],
        robot_in_map: [f64; 2],
    ) -> Result<Option<Self>, String> {
        if !holds_keepout(zones) {
            return Ok(None);
        }
        Ok(Some(Self {
            filter: KeepoutFilter::new(params),
            mask: Arc::new(keepout_mask_on(lattice, zones)?),
            robot_in_map,
            #[cfg(test)]
            runs: Arc::default(),
        }))
    }

    /// `grid`, a grid in map, with the keepout filter run over every cell.
    pub fn filtered(&self, grid: &CostGrid) -> CostGrid {
        #[cfg(test)]
        self.runs.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        filtered_with(
            &self.filter,
            grid,
            &self.mask,
            &MaskFrame::Grid,
            self.robot_in_map,
        )
    }
}

/// What a step of a goal in map reads of its zones: the keepout filter of the
/// newest zones on the plan's lattice, which judges a kept path's poses off
/// the grid of the floor, none while they hold no keepout zone; and the speed
/// limit of the newest rebuild, none for no limit.
#[derive(Clone, Debug)]
pub struct StepZones {
    pub keepout: Option<LatticeKeepout>,
    pub speed_limit: Option<PositiveFinite>,
}

/// The controller's speed under `limit`, a speed zone's, for a goal whose own
/// speed is `speed`: the lower of the two, as base_navigation states; none
/// with no limit, which restores the goal's own.
pub fn limited_speed(
    limit: Option<PositiveFinite>,
    speed: PositiveFinite,
) -> Option<PositiveFinite> {
    limit.map(|limit| {
        if limit.get() < speed.get() {
            limit
        } else {
            speed
        }
    })
}

/// The masks of one generation of the zones on one lattice, each none while
/// the zones hold no zone of its kind.
struct Masks {
    generation: u64,
    lattice: GridGeometry,
    keepout: Option<Arc<Mask<OccupancyValue>>>,
    speed: Option<Mask<SpeedMaskValue>>,
}

/// What a step of a goal in map gives its zones: the grid of the floor, the
/// placement of odom in map, the plan's lattice, the zones and their
/// generation, where the robot frame stands in odom, and the measured speed.
pub struct ZoneInputs<'a> {
    pub floor: &'a Arc<CostGrid>,
    pub map_from_odom: PlanarPose,
    pub lattice: GridGeometry,
    pub zones: &'a [Zone],
    pub generation: u64,
    pub robot_in_odom: PlanarPose,
    pub speed_m_s: f64,
}

/// The zones of one goal in map: the masks of their newest generation, the
/// filtered copy of the grid of the floor and the grid it was built from, and
/// the speed filter with the limit of its newest run.
pub struct RunZones {
    keepout: KeepoutFilter,
    masks: Option<Masks>,
    built_from: Option<Arc<CostGrid>>,
    filtered: Option<Arc<CostGrid>>,
    speed: SpeedFilter,
    limit: Option<PositiveFinite>,
}

impl RunZones {
    /// The zones of a goal in map with `keepout`'s override and `lookahead`,
    /// the speed filter's path lookahead, none when it is off.
    pub fn new(keepout: KeepoutParams, lookahead: Option<PathLookahead>) -> Self {
        Self {
            keepout: KeepoutFilter::new(keepout),
            masks: None,
            built_from: None,
            filtered: None,
            speed: SpeedFilter::new(lookahead),
            limit: None,
        }
    }

    /// The speed filter looks along `path`, in map, from now on.
    pub fn take_path(&mut self, path: Vec<PlanarPose>) {
        self.speed.take_path(path);
    }

    /// The grid of the floor the step at `inputs` reads, its keepout cells
    /// written in, and what it reads of the zones. The filtered copy and the
    /// speed limit are rebuilt when the grid of the floor differs from the one
    /// of the newest rebuild, and when the masks are drawn again, at a new
    /// generation of the zones.
    pub fn step(&mut self, inputs: &ZoneInputs) -> Result<(Arc<CostGrid>, StepZones), String> {
        let redrawn = self.draw_masks(inputs)?;
        let masks = self.masks.as_ref().expect("the masks are drawn");
        let robot_in_map = inputs
            .map_from_odom
            .compose(inputs.robot_in_odom)
            .map_err(|e| format!("the base in map: {e}"))?;
        let stale = redrawn
            || self
                .built_from
                .as_ref()
                .is_none_or(|floor| !Arc::ptr_eq(floor, inputs.floor));
        if stale {
            let in_map = MaskFrame::Other {
                mask_from_grid: inputs.map_from_odom.to_transform(),
            };
            let robot_in_odom = [inputs.robot_in_odom.x(), inputs.robot_in_odom.y()];
            self.filtered = masks.keepout.as_ref().map(|mask| {
                Arc::new(filtered_with(
                    &self.keepout,
                    inputs.floor,
                    mask,
                    &in_map,
                    robot_in_odom,
                ))
            });
            self.limit = masks
                .speed
                .as_ref()
                .and_then(|speed| self.speed.process(speed, robot_in_map, inputs.speed_m_s));
            self.built_from = Some(Arc::clone(inputs.floor));
        }
        let grid = self
            .filtered
            .clone()
            .unwrap_or_else(|| Arc::clone(inputs.floor));
        let keepout = masks.keepout.as_ref().map(|mask| LatticeKeepout {
            filter: self.keepout,
            mask: Arc::clone(mask),
            robot_in_map: [robot_in_map.x(), robot_in_map.y()],
            #[cfg(test)]
            runs: Arc::default(),
        });
        Ok((
            grid,
            StepZones {
                keepout,
                speed_limit: self.limit,
            },
        ))
    }

    /// Draws the masks of `inputs`' zones on its lattice at a new generation
    /// or lattice: whether it drew them.
    fn draw_masks(&mut self, inputs: &ZoneInputs) -> Result<bool, String> {
        let current = self.masks.as_ref().is_some_and(|masks| {
            masks.generation == inputs.generation && masks.lattice == inputs.lattice
        });
        if current {
            return Ok(false);
        }
        let keepout = holds_keepout(inputs.zones)
            .then(|| keepout_mask_on(inputs.lattice, inputs.zones).map(Arc::new))
            .transpose()?;
        let speed = holds_speed(inputs.zones)
            .then(|| {
                speed_mask(inputs.lattice, inputs.zones)
                    .map_err(|e| format!("the loaded map's zones: {e}"))
            })
            .transpose()?;
        self.masks = Some(Masks {
            generation: inputs.generation,
            lattice: inputs.lattice,
            keepout,
            speed,
        });
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use navigation_core::filters::keepout::NonObstacleCost;
    use navigation_core::grid::{FREE, LETHAL};
    use navigation_core::zones::ZonePolygon;

    fn positive(value: f64) -> PositiveFinite {
        PositiveFinite::parse(value).expect("a positive number")
    }

    fn pose(x: f64, y: f64) -> PlanarPose {
        PlanarPose::new(x, y, 0.0).expect("a finite pose")
    }

    /// A lattice in map of 40 by 40 cells of 0.1 m from map's origin.
    fn lattice() -> GridGeometry {
        GridGeometry::new(40, 40, positive(0.1), [0.0, 0.0]).expect("a lattice")
    }

    /// The zone `name` of `kind` over the square from `min` of side `side`.
    fn square(name: &str, kind: ZoneKind, [x, y]: [f64; 2], side: f64) -> Zone {
        Zone {
            name: name.to_owned(),
            kind,
            polygon: ZonePolygon::parse(&[
                [x, y],
                [x + side, y],
                [x + side, y + side],
                [x, y + side],
            ])
            .expect("a square"),
        }
    }

    fn keepout_params(override_lethal_cost: bool) -> KeepoutParams {
        KeepoutParams {
            override_lethal_cost,
            lethal_override_cost: NonObstacleCost::parse(200).expect("a cost"),
        }
    }

    /// A free grid of the floor in odom of 20 by 20 cells of 0.1 m from odom's
    /// origin.
    fn floor() -> Arc<CostGrid> {
        let geometry = GridGeometry::new(20, 20, positive(0.1), [0.0, 0.0]).expect("a grid");
        Arc::new(CostGrid::filled(geometry, FREE))
    }

    /// odom placed 1 m along map's x and 1 m along its y.
    fn map_from_odom() -> PlanarPose {
        pose(1.0, 1.0)
    }

    fn inputs<'a>(
        floor: &'a Arc<CostGrid>,
        zones: &'a [Zone],
        generation: u64,
        robot_in_odom: PlanarPose,
    ) -> ZoneInputs<'a> {
        ZoneInputs {
            floor,
            map_from_odom: map_from_odom(),
            lattice: lattice(),
            zones,
            generation,
            robot_in_odom,
            speed_m_s: 0.0,
        }
    }

    // The copy of the grid of the floor holds the keepout zone's cells lethal
    // where their centers, placed in map, lie in the zone; the grid of the
    // floor itself stays free.
    #[test]
    fn the_floors_copy_takes_the_keepout_cells_placed_in_map() {
        let zones = [square("box", ZoneKind::Keepout, [1.5, 1.5], 0.5)];
        let floor = floor();
        let mut run = RunZones::new(keepout_params(true), None);
        let (grid, step) = run
            .step(&inputs(&floor, &zones, 1, pose(0.05, 0.05)))
            .expect("a step");
        let at = |grid: &CostGrid, point: [f64; 2]| {
            grid.cost(grid.geometry().cell_of(point).expect("a cell of the floor"))
        };
        assert_eq!(at(&grid, [0.75, 0.75]), LETHAL, "map (1.75, 1.75)");
        assert_eq!(at(&grid, [0.25, 0.25]), FREE, "map (1.25, 1.25)");
        assert_eq!(
            at(&floor, [0.75, 0.75]),
            FREE,
            "the floor itself holds no zone"
        );
        let keepout = step.keepout.expect("a keepout zone");
        assert_eq!(
            keepout.robot_in_map,
            [1.05, 1.05],
            "a kept path's override reads where the origin stands in map"
        );
        assert!(step.speed_limit.is_none());
    }

    // While the override holds, the robot frame's origin in a keepout cell, the
    // zone's cells hold the lethal override cost; outside them, lethal.
    #[test]
    fn the_override_holds_while_the_origin_stands_in_a_keepout_cell() {
        let zones = [square("box", ZoneKind::Keepout, [1.0, 1.0], 0.5)];
        let floor = floor();
        let cost_in_the_zone = |params, robot_in_odom| {
            let mut run = RunZones::new(params, None);
            let (grid, _) = run
                .step(&inputs(&floor, &zones, 1, robot_in_odom))
                .expect("a step");
            grid.cost(grid.geometry().cell_of([0.25, 0.25]).expect("a cell"))
        };
        assert_eq!(
            cost_in_the_zone(keepout_params(true), pose(0.25, 0.25)),
            200
        );
        assert_eq!(
            cost_in_the_zone(keepout_params(true), pose(1.5, 1.5)),
            LETHAL
        );
        assert_eq!(
            cost_in_the_zone(keepout_params(false), pose(0.25, 0.25)),
            LETHAL
        );
    }

    // Zones that hold no speed zone draw no speed mask, and give no limit.
    #[test]
    fn zones_with_no_speed_zone_draw_no_speed_mask() {
        let zones = [square("box", ZoneKind::Keepout, [1.5, 1.5], 0.5)];
        let floor = floor();
        let mut run = RunZones::new(keepout_params(true), None);
        let (_, step) = run
            .step(&inputs(&floor, &zones, 1, pose(0.05, 0.05)))
            .expect("a step");
        let masks = run.masks.as_ref().expect("the masks are drawn");
        assert!(masks.speed.is_none() && masks.keepout.is_some());
        assert_eq!(step.speed_limit, None);
    }

    // The copy and the limit are rebuilt when the grid of the floor or the
    // zones' generation changes, and stand between: a base that enters a speed
    // zone takes its limit at the next rebuild, as Nav2's filters run at each
    // update of their cost map.
    #[test]
    fn the_copy_and_the_limit_are_rebuilt_on_a_new_floor_or_a_new_generation() {
        let zones = [square(
            "slow",
            ZoneKind::Speed {
                max_speed_m_s: positive(0.2),
            },
            [2.0, 2.0],
            1.0,
        )];
        let floor = floor();
        let mut run = RunZones::new(keepout_params(true), None);
        let outside = pose(0.5, 0.5);
        let inside = pose(1.5, 1.5);
        let limit = |run: &mut RunZones, floor: &Arc<CostGrid>, generation, robot| {
            run.step(&inputs(floor, &zones, generation, robot))
                .expect("a step")
                .1
                .speed_limit
                .map(PositiveFinite::get)
        };
        assert_eq!(limit(&mut run, &floor, 1, outside), None);
        assert_eq!(limit(&mut run, &floor, 1, inside), None, "no rebuild yet");
        let readings = Arc::new(CostGrid::clone(&floor));
        assert_eq!(
            limit(&mut run, &readings, 1, inside),
            Some(0.2),
            "a new floor"
        );
        assert_eq!(
            limit(&mut run, &readings, 1, outside),
            Some(0.2),
            "no rebuild"
        );
        assert_eq!(
            limit(&mut run, &readings, 2, outside),
            None,
            "a new generation"
        );
    }

    // A speed zone's limit lowers the controller's speed, and none, or a limit
    // above the goal's own speed, leaves the goal's.
    #[test]
    fn the_controller_takes_the_lower_of_the_limit_and_the_goals_speed() {
        let speed = positive(0.4);
        assert_eq!(limited_speed(None, speed), None);
        assert_eq!(
            limited_speed(Some(positive(0.1)), speed),
            Some(positive(0.1))
        );
        assert_eq!(limited_speed(Some(positive(0.9)), speed), Some(speed));
    }

    // With the path lookahead, the limit is the lowest along the path taken
    // ahead of the base within the lookahead.
    #[test]
    fn with_the_lookahead_the_limit_reads_the_path_ahead() {
        let zones = [square(
            "slow",
            ZoneKind::Speed {
                max_speed_m_s: positive(0.2),
            },
            [1.5, 1.0],
            1.0,
        )];
        let floor = floor();
        let lookahead = PathLookahead::parse(-0.5, 0.3, 5.0).expect("a lookahead");
        let mut run = RunZones::new(keepout_params(true), Some(lookahead));
        run.take_path(
            (0..=30)
                .map(|i| pose(1.0 + 0.1 * f64::from(i), 1.5))
                .collect(),
        );
        let mut moving = inputs(&floor, &zones, 1, pose(0.0, 0.5));
        moving.speed_m_s = 1.0;
        let (_, step) = run.step(&moving).expect("a step");
        assert_eq!(step.speed_limit.map(PositiveFinite::get), Some(0.2));
    }

    // The keepout filter over a grid on the lattice writes the zone's cells
    // lethal, and the zones with no keepout zone give no filter.
    #[test]
    fn a_grid_on_the_lattice_takes_the_keepout_cells() {
        let zones = [square("box", ZoneKind::Keepout, [1.0, 1.0], 0.5)];
        let keepout = LatticeKeepout::of(keepout_params(true), lattice(), &zones, [3.0, 3.0])
            .expect("a mask")
            .expect("a keepout zone");
        let filtered = keepout.filtered(&CostGrid::filled(lattice(), FREE));
        let at = |point| filtered.cost(lattice().cell_of(point).expect("a cell"));
        assert_eq!((at([1.25, 1.25]), at([0.5, 0.5])), (LETHAL, FREE));
        let slow = [square(
            "slow",
            ZoneKind::Speed {
                max_speed_m_s: positive(0.2),
            },
            [1.0, 1.0],
            0.5,
        )];
        assert!(
            LatticeKeepout::of(keepout_params(true), lattice(), &slow, [0.0, 0.0])
                .expect("no mask")
                .is_none()
        );
    }
}
