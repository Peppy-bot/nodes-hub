//! The map a plan or a check runs on when space the depth camera has not seen counts as
//! occupied (`unseen_space` "occupied"): a copy of the map in which each voxel of the map's
//! box that no ray has reached counts, by the first rule that takes it:
//!
//! 1. free within the margin of a body of the robot measured there: the robot's fixed body,
//!    and each arm's links, fingers and attached objects, swept between the positions
//!    measured since the map was last cleared ([`ArmSweep`]);
//! 2. occupied below a voxel the camera has seen occupied in its column: a seen surface
//!    stands solid down to the floor;
//! 3. free within the margin of an arm moved along a configured known-free joint path, its
//!    fingers at every opening ([`add_joint_path`]), in a configured known-free box, or up
//!    to a configured height above the highest voxel the camera has seen in its column,
//!    where it saw that voxel free, or occupied more than a voxel below the camera: a top
//!    face it looked down on;
//! 4. in a column the camera has not seen down to a surface, free up to that height above
//!    a top face it looked down on, the highest voxel it saw occupied in a column: the
//!    highest such face of the first column a configured distance or less ahead along its
//!    forward direction that shows a surface and of the columns on either side of that one,
//!    where the column lies under the camera's view at the face's height, a voxel or more
//!    inside the picture's side edges ([`View::under`]): the face continued back toward the
//!    robot, below the edge of the picture. It frees nothing below the face, which stays
//!    occupied unless an earlier rule frees it;
//! 5. occupied elsewhere.
//!
//! A voxel a ray has reached keeps what it holds. The margin is the clearance plus half a
//! voxel ([`margin`]), from a body to a voxel's box, as the clearance check measures it.
//! Every state of a repeat of a measured motion, or of a run along a known-free path as a
//! joint path plays it, its corners rounded, lies within a quarter of a voxel of a state
//! taken, so it keeps the clearance plus a quarter of a voxel from every voxel the map counts
//! occupied, more than the spare a plan keeps above the clearance.

use std::time::{Duration, SystemTime};

use chain_kinematics::nalgebra::{Isometry3, Point3, Vector3};
use collision_geometry::gjk::Support;
use control_core::path_timing::RoundedPath;
use motion_planning_core::{Arm, Body};
use occupancy_map::{Bounds, Key, VoxelMap};

/// How much past a whole number of voxels a height divided by the voxel size may lie and
/// still count as that number: the rounding of the division, some 1e-16 of it.
const ROUNDING: f64 = 1e-9;

/// The margin within which a body of the robot frees a voxel no ray has reached:
/// `world_clearance_m`, the configured world clearance, plus half of `voxel_m`:
/// a quarter of a voxel for a state within a quarter of a voxel of a state taken, and a
/// quarter of a voxel to spare.
pub fn margin(world_clearance_m: f64, voxel_m: f64) -> f64 {
    world_clearance_m + voxel_m / 2.0
}

/// The voxels of a map's box, as a set of them indexes them: x slowest and z fastest, as the
/// map holds them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoxelGrid {
    lo: [i32; 3],
    dims: [usize; 3],
    size: f64,
}

impl VoxelGrid {
    /// The voxels of `map`, which holds `bounds`: from the voxel holding the lowest corner to
    /// the one holding the highest.
    ///
    /// # Panics
    ///
    /// When `map` does not hold the corners of `bounds`.
    pub fn of(map: &VoxelMap, bounds: &Bounds) -> Self {
        let corner = |point| {
            map.key(point)
                .expect("a map holds the voxels of its bounds' corners")
                .0
        };
        let (lo, hi) = (corner(bounds.min), corner(bounds.max));
        Self {
            lo,
            dims: std::array::from_fn(|i| (hi[i] - lo[i]) as usize + 1),
            size: map.voxel_size(),
        }
    }

    pub fn len(&self) -> usize {
        self.dims.iter().product()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Where voxel `key` lies among the grid's voxels, when the grid holds it.
    pub fn index(&self, key: Key) -> Option<usize> {
        (0..3).try_fold(0, |index, i| {
            let offset = i64::from(key.0[i]) - i64::from(self.lo[i]);
            (0..self.dims[i] as i64)
                .contains(&offset)
                .then(|| index * self.dims[i] + offset as usize)
        })
    }

    /// The column of the grid that holds the point at `x`, `y`, when it holds one, as a
    /// planning map counts its columns.
    fn column_at(&self, x: f64, y: f64) -> Option<usize> {
        let offset = |coordinate: f64, axis: usize| {
            let key = (coordinate / self.size).floor() as i64 - i64::from(self.lo[axis]);
            (0..self.dims[axis] as i64)
                .contains(&key)
                .then_some(key as usize)
        };
        Some(offset(x, 0)? * self.dims[1] + offset(y, 1)?)
    }

    /// The center of the voxel `z` of `column`, as a planning map counts them.
    fn column_center(&self, column: usize, z: f64) -> Point3<f64> {
        let at = |axis: usize, offset: usize| {
            (f64::from(self.lo[axis]) + offset as f64 + 0.5) * self.size
        };
        Point3::new(
            at(0, column / self.dims[1]),
            at(1, column % self.dims[1]),
            at(2, 0) + z * self.size,
        )
    }

    /// The center of the voxel of key `key` along each axis.
    fn center(&self, key: [i64; 3]) -> Point3<f64> {
        Point3::from(key.map(|k| (k as f64 + 0.5) * self.size))
    }

    /// The voxel keys along `axis` whose boxes may meet the span from `min` to `max`, held
    /// to the grid.
    fn span(&self, axis: usize, min: f64, max: f64) -> std::ops::RangeInclusive<i64> {
        let lo = i64::from(self.lo[axis]);
        let hi = lo + self.dims[axis] as i64 - 1;
        let key = |coordinate: f64| (coordinate / self.size).floor() as i64;
        key(min).max(lo)..=key(max).min(hi)
    }

    /// The index and the center of each voxel of the grid whose box may meet the box from
    /// `min` to `max`.
    fn voxels_within(
        &self,
        min: [f64; 3],
        max: [f64; 3],
    ) -> impl Iterator<Item = (usize, Point3<f64>)> + '_ {
        let [xs, ys, zs] = std::array::from_fn(|i| self.span(i, min[i], max[i]));
        xs.flat_map(move |x| {
            let zs = zs.clone();
            ys.clone()
                .flat_map(move |y| zs.clone().map(move |z| [x, y, z]))
        })
        .map(|key| {
            let index = (key[0] - i64::from(self.lo[0])) as usize * self.dims[1] * self.dims[2]
                + (key[1] - i64::from(self.lo[1])) as usize * self.dims[2]
                + (key[2] - i64::from(self.lo[2])) as usize;
            (index, self.center(key))
        })
    }
}

/// Each body of `arm` at `q` that comes nearer than `within` to a voxel `map` holds
/// occupied: its name, how near, and the center of the nearest such voxel.
#[cfg(test)]
pub(crate) fn nearest_occupied<const N: usize>(
    arm: &Arm<N>,
    q: &[f64; N],
    map: &VoxelMap,
    within: f64,
) -> Vec<(String, f64, [f64; 3])> {
    let half = map.voxel_size() / 2.0;
    let occupied: Vec<Point3<f64>> = map
        .occupied()
        .map(|key| Point3::from(map.center(key)))
        .collect();
    let mut nearest = Vec::new();
    for (name, body) in arm.bodies(q) {
        let (center, radius) = body.bounding_sphere();
        let mut found: Option<(f64, Point3<f64>)> = None;
        for voxel in &occupied {
            if (voxel - center).norm() > radius + within + 2.0 * half {
                continue;
            }
            let cube = VoxelCube {
                center: *voxel,
                half,
            };
            let distance = body.distance_to_convex(&cube, cube.bounding_sphere());
            if distance < within && found.is_none_or(|(least, _)| distance < least) {
                found = Some((distance, *voxel));
            }
        }
        if let Some((distance, voxel)) = found {
            nearest.push((name.to_string(), distance, voxel.coords.into()));
        }
    }
    nearest
}

/// The box of one voxel, as the clearance check measures a body against it: the map's
/// `VoxelBox`.
struct VoxelCube {
    center: Point3<f64>,
    half: f64,
}

impl VoxelCube {
    fn bounding_sphere(&self) -> (Point3<f64>, f64) {
        (self.center, self.half * 3.0_f64.sqrt())
    }
}

impl Support for VoxelCube {
    fn core_support(&self, dir: &Vector3<f64>) -> Point3<f64> {
        self.center + dir.map(|d| if d < 0.0 { -self.half } else { self.half })
    }
}

/// A set of a grid's voxels.
#[derive(Debug, Clone, PartialEq)]
pub struct VoxelSet(Vec<bool>);

impl VoxelSet {
    /// The set of none of `grid`'s voxels.
    pub fn empty(grid: &VoxelGrid) -> Self {
        Self(vec![false; grid.len()])
    }

    pub fn contains(&self, index: usize) -> bool {
        self.0[index]
    }

    /// Adds every voxel of `other`, a set of the same grid's.
    pub fn add_set(&mut self, other: &VoxelSet) {
        for (held, added) in self.0.iter_mut().zip(&other.0) {
            *held |= *added;
        }
    }

    /// How many voxels the set holds.
    pub fn count(&self) -> usize {
        self.0.iter().filter(|held| **held).count()
    }

    /// Adds each voxel of `grid` whose center lies in the box from `min` to `max`.
    pub fn add_box(&mut self, grid: &VoxelGrid, min: [f64; 3], max: [f64; 3]) {
        for (index, center) in grid.voxels_within(min, max) {
            if (0..3).all(|axis| (min[axis]..=max[axis]).contains(&center[axis])) {
                self.0[index] = true;
            }
        }
    }

    /// Adds each voxel of `grid` whose box lies within `margin` of `body`.
    pub fn add_body(&mut self, grid: &VoxelGrid, body: &Body, margin: f64) {
        let (min, max) = body_bounds(body);
        let (sphere_center, sphere_radius) = body.bounding_sphere();
        let half = grid.size / 2.0;
        let half_diagonal = half * 3.0_f64.sqrt();
        let grown = |corner: Point3<f64>, by: f64| corner.coords.map(|c| c + by).into();
        for (index, center) in grid.voxels_within(grown(min, -margin), grown(max, margin)) {
            if self.0[index]
                || (center - sphere_center).norm() - sphere_radius - half_diagonal > margin
            {
                continue;
            }
            let reach = margin + body_radius(body) + half_diagonal;
            self.0[index] = match beyond_core(body, &center, reach) {
                Some(beyond) if beyond <= 0.0 => true,
                Some(beyond) if beyond > reach => false,
                _ => {
                    let cube = VoxelCube { center, half };
                    body.distance_to_convex(&cube, cube.bounding_sphere()) <= margin
                }
            };
        }
    }

    /// Adds every body of `bodies`.
    pub fn add_bodies<'b>(
        &mut self,
        grid: &VoxelGrid,
        bodies: impl IntoIterator<Item = Body<'b>>,
        margin: f64,
    ) {
        for body in bodies {
            self.add_body(grid, &body, margin);
        }
    }
}

/// The box from the lowest to the highest corner that holds `body`.
fn body_bounds(body: &Body) -> (Point3<f64>, Point3<f64>) {
    match body {
        Body::Piece(piece) => {
            let radius = piece.radius();
            let extent = |sign: f64| {
                Point3::from(std::array::from_fn(|axis| {
                    let mut dir = Vector3::zeros();
                    dir[axis] = sign;
                    piece.core_support(&dir)[axis] + sign * radius
                }))
            };
            (extent(-1.0), extent(1.0))
        }
        Body::Shape(shape) => shape.bounds(),
    }
}

/// How far `point` lies beyond the plane of the core's faces it lies farthest beyond, for
/// `body` a piece whose hull is a solid: a bound below its distance to the core where it is
/// positive, and a point inside the core where it is not; or how far it lies beyond the
/// first plane it lies more than `reach` beyond. None for a shape, or a hull whose faces all
/// lie in one plane, which bounds nothing.
fn beyond_core(body: &Body, point: &Point3<f64>, reach: f64) -> Option<f64> {
    let Body::Piece(piece) = body else {
        return None;
    };
    let planes = piece.hull().planes();
    let (first, _) = planes.first()?;
    if planes
        .iter()
        .all(|(normal, _)| normal.cross(first).norm() < 1e-6)
    {
        return None;
    }
    let local = piece.pose().inverse_transform_point(point);
    let mut farthest = f64::NEG_INFINITY;
    for (normal, offset) in planes {
        farthest = farthest.max(normal.dot(&local.coords) - offset);
        if farthest > reach {
            break;
        }
    }
    Some(farthest)
}

/// The radius swept around the core of `body`, a piece's.
fn body_radius(body: &Body) -> f64 {
    match body {
        Body::Piece(piece) => piece.radius(),
        Body::Shape(_) => 0.0,
    }
}

/// The states after `from` along the straight joint motion from `from` to `to` that a sweep
/// takes: no two in a row, `from` first, farther apart than `step_m` as
/// [`Arm::displacement`] bounds how far any point of the arm moves, `to` the last.
pub fn steps<const N: usize>(
    arm: &Arm<N>,
    from: &[f64; N],
    to: &[f64; N],
    step_m: f64,
) -> impl Iterator<Item = [f64; N]> {
    let count = (arm.displacement(from, to) / step_m).ceil().max(1.0) as usize;
    let (from, to) = (*from, *to);
    (1..=count).map(move |k| {
        let s = k as f64 / count as f64;
        std::array::from_fn(|i| {
            if k == count {
                to[i]
            } else {
                from[i] + (to[i] - from[i]) * s
            }
        })
    })
}

/// The largest step between two states a sweep takes: a quarter of a voxel of `voxel_m`. A
/// point of the arm on the motion between them lies within an eighth of a voxel of the same
/// point at one of them.
pub fn sweep_step(voxel_m: f64) -> f64 {
    voxel_m / 4.0
}

/// How near a new measured state may stand to the last one a sweep took and be passed over:
/// an eighth of a voxel of `voxel_m`. With [`sweep_step`], every state the arm passed through
/// lies within a quarter of a voxel of a state the sweep took.
fn passed_over(voxel_m: f64) -> f64 {
    voxel_m / 8.0
}

/// The states of `arm` a sweep of the joint path through `positions` takes, as a joint path
/// plays it in either direction: the first position, then along each straight motion
/// between two positions that follow each other, and along each arc that rounds a corner,
/// no two in a row farther apart than `step_m` as [`Arm::displacement`] and
/// [`Arm::lever_along`] bound how far any point of the arm moves.
pub fn joint_path_states<const N: usize>(
    arm: &Arm<N>,
    positions: &[[f64; N]],
    step_m: f64,
) -> Vec<[f64; N]> {
    let Some((first, rest)) = positions.split_first() else {
        return Vec::new();
    };
    let mut states = vec![*first];
    let mut at = first;
    for next in rest {
        states.extend(steps(arm, at, next, step_m));
        at = next;
    }
    let reversed: Vec<[f64; N]> = positions.iter().rev().copied().collect();
    for waypoints in [positions, &reversed] {
        let vectors: Vec<Vec<f64>> = waypoints.iter().map(|q| q.to_vec()).collect();
        let path = RoundedPath::joint_path(&vectors);
        let state =
            |s: f64| -> [f64; N] { path.at(s).try_into().expect("a state of the arm's joints") };
        for (_, from, to) in path.corner_arcs() {
            let share: [f64; N] = path
                .max_abs_tangent(from, to)
                .try_into()
                .expect("a share of the tangent per joint");
            let count = ((to - from) * arm.lever_along(&share) / step_m)
                .ceil()
                .max(1.0) as usize;
            states.extend((0..=count).map(|k| state(from + (to - from) * k as f64 / count as f64)));
        }
    }
    states
}

/// How many equal steps of a gripper's opening, from shut to fully open, move no point of a
/// body of the arm more than `step_m`: `shut` and `open` the arm riding its fingers shut and
/// fully open, `q` any state of its joints. A finger slides or turns on its joint linearly in
/// the opening, so each step moves a point a share of the whole opening's motion.
pub fn opening_steps<const N: usize>(
    shut: &Arm<N>,
    open: &Arm<N>,
    q: &[f64; N],
    step_m: f64,
) -> usize {
    let moved = shut
        .bodies(q)
        .iter()
        .zip(open.bodies(q).iter())
        .map(|((_, from), (_, to))| moved_at_most(from, to))
        .fold(0.0, f64::max);
    (moved / step_m).ceil().max(1.0) as usize
}

/// How far, at most, a point of `from` moves per unit of the motion that takes it to `to`,
/// along a slide or a turn about a fixed axis: its pose's origin along the arc whose chord it
/// moves, and every point by the turn times its distance from that origin.
fn moved_at_most(from: &Body, to: &Body) -> f64 {
    let pose = |body: &Body| -> Isometry3<f64> {
        match body {
            Body::Piece(piece) => *piece.pose(),
            Body::Shape(shape) => *shape.pose(),
        }
    };
    let (start, end) = (pose(from), pose(to));
    let chord = (end.translation.vector - start.translation.vector).norm();
    let turn = (end.rotation * start.rotation.inverse()).angle();
    let arc = if turn > 1e-9 {
        chord * turn / (2.0 * (turn / 2.0).sin())
    } else {
        chord
    };
    let (center, radius) = from.bounding_sphere();
    arc + turn * ((center.coords - start.translation.vector).norm() + radius)
}

/// Adds to `set` the bodies of `arms` at each of `states`: `arms` the arm riding its fingers
/// at each opening of its gripper a sweep takes, the arm's links added once. The states are
/// shared among up to [`SWEEP_THREADS`] threads.
pub fn add_joint_path<const N: usize>(
    set: &mut VoxelSet,
    grid: &VoxelGrid,
    arms: &[Arm<N>],
    states: &[[f64; N]],
    margin: f64,
) {
    let Some((first, others)) = arms.split_first() else {
        return;
    };
    let Some(q) = states.first() else {
        return;
    };
    let links: Vec<&str> = Arm::new(first.name(), first.geometry())
        .bodies(q)
        .into_iter()
        .map(|(name, _)| name)
        .collect();
    let sweep = |part: &[[f64; N]]| {
        let mut swept = VoxelSet::empty(grid);
        for q in part {
            swept.add_bodies(grid, first.bodies(q).into_iter().map(|(_, b)| b), margin);
            for arm in others {
                let riders = arm
                    .bodies(q)
                    .into_iter()
                    .filter(|(name, _)| !links.contains(name));
                swept.add_bodies(grid, riders.map(|(_, b)| b), margin);
            }
        }
        swept
    };
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(SWEEP_THREADS));
    let parts = states.chunks(states.len().div_ceil(threads));
    let swept: Vec<VoxelSet> = std::thread::scope(|scope| {
        let running: Vec<_> = parts.map(|part| scope.spawn(move || sweep(part))).collect();
        running
            .into_iter()
            .map(|thread| thread.join().expect("a sweep's thread ends"))
            .collect()
    });
    for part in &swept {
        set.add_set(part);
    }
}

/// The most threads a sweep of a known-free joint path takes at start.
pub const SWEEP_THREADS: usize = 8;

/// What an arm's links carry at a measured state: its gripper's opening, and the names of
/// the bodies they carry, its fingers and the objects attached to its grasp link.
#[derive(Debug, Clone, PartialEq)]
pub struct Carrying {
    pub opening: f64,
    pub bodies: Vec<String>,
}

impl Carrying {
    /// What the links of `arm` carry at `q`, its gripper at `opening`.
    pub fn of<const N: usize>(arm: &Arm<N>, q: &[f64; N], opening: f64) -> Self {
        Self {
            opening,
            bodies: arm
                .bodies(q)
                .into_iter()
                .map(|(name, _)| name.to_string())
                .collect(),
        }
    }
}

/// The longest time between two measurements of an arm across which a sweep joins them by
/// a straight joint motion: a measurement that comes later than this after the arm was last
/// measured standing where the sweep took it last is taken alone, as after a pause in the
/// measurements or a jump of the measured state. Five times the interval at which a task
/// takes the newest measurement.
pub const MAX_JOINED_GAP: Duration = Duration::from_millis(250);

/// One arm's sweep of its measured states: the state it took last, and what the arm's links
/// carried then, and the newest time the arm was measured standing there.
#[derive(Debug, Clone, PartialEq)]
pub struct ArmSweep<const N: usize> {
    last: Option<([f64; N], Carrying)>,
    stood_at: Option<SystemTime>,
}

impl<const N: usize> Default for ArmSweep<N> {
    fn default() -> Self {
        Self {
            last: None,
            stood_at: None,
        }
    }
}

impl<const N: usize> ArmSweep<N> {
    /// Whether the sweep took the arm last at `q`, its gripper at `opening`.
    pub fn took(&self, q: &[f64; N], opening: f64) -> bool {
        self.last
            .as_ref()
            .is_some_and(|(last, carrying)| last == q && carrying.opening == opening)
    }

    /// Notes that the arm was measured at `at` standing where the sweep took it last.
    pub fn stood_at(&mut self, at: SystemTime) {
        self.stood_at = Some(at);
    }

    /// Takes the state `q` of `arm`, measured at `at`, its links carrying `carrying`, into
    /// `set`: the straight motion from the state taken last, in steps of [`sweep_step`], when
    /// the arm has moved past [`passed_over`] since, within [`MAX_JOINED_GAP`] of its last
    /// measurement there; `q` alone after nothing taken, after a longer gap or none known,
    /// or when what the links carry changed; nothing otherwise. Returns how many states it
    /// added.
    pub fn take(
        &mut self,
        set: &mut VoxelSet,
        grid: &VoxelGrid,
        arm: &Arm<N>,
        (q, at): (&[f64; N], Option<SystemTime>),
        carrying: &Carrying,
        margin: f64,
    ) -> usize {
        let joined = match (self.stood_at, at) {
            (Some(stood_at), Some(at)) => at
                .duration_since(stood_at)
                .is_ok_and(|gap| gap <= MAX_JOINED_GAP),
            _ => false,
        };
        let states: Vec<[f64; N]> = match &self.last {
            Some((last, carried)) => {
                if arm.displacement(last, q) >= passed_over(grid.size) {
                    if joined {
                        steps(arm, last, q, sweep_step(grid.size)).collect()
                    } else {
                        vec![*q]
                    }
                } else if carried != carrying {
                    vec![*q]
                } else {
                    Vec::new()
                }
            }
            None => vec![*q],
        };
        for state in &states {
            set.add_bodies(grid, arm.bodies(state).into_iter().map(|(_, b)| b), margin);
        }
        if !states.is_empty() {
            self.last = Some((*q, carrying.clone()));
        }
        self.stood_at = at;
        states.len()
    }
}

/// What a planning map counted of the voxels no ray has reached: how many it counted
/// occupied and how many free.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Counted {
    pub occupied: usize,
    pub freed: usize,
}

/// What a voxel of the map holds, as the planning map reads it.
#[derive(Clone, Copy, PartialEq)]
enum Seen {
    Unknown,
    Free,
    Occupied,
}

/// Where the camera stood when the map took its newest depth frame, in the robot frame: its
/// origin, its optical axis, and the planes through its origin and the edges of its image.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct View {
    origin: Point3<f64>,
    axis: Vector3<f64>,
    /// The unit normal of each plane through the origin and an edge of the image, toward
    /// the image.
    edges: [Vector3<f64>; 4],
}

impl View {
    /// The view of a camera whose optical frame, +z along its view, stands at `pose` in the
    /// robot frame, and whose image's corners, in order around it, lie on the rays through
    /// (x, y, 1) for each (x, y) of `corners`.
    pub fn of(pose: &Isometry3<f64>, corners: [[f64; 2]; 4]) -> Self {
        let rays = corners.map(|[x, y]| Vector3::new(x, y, 1.0));
        let inside: Vector3<f64> = rays.iter().sum();
        let edges = std::array::from_fn(|k| {
            let normal = rays[k].cross(&rays[(k + 1) % 4]);
            let toward = if normal.dot(&inside) < 0.0 {
                -normal
            } else {
                normal
            };
            pose.rotation * toward.normalize()
        });
        Self {
            origin: Point3::from(pose.translation.vector),
            axis: pose.rotation * Vector3::z(),
            edges,
        }
    }

    /// The height of the camera's origin.
    pub fn height(&self) -> f64 {
        self.origin.z
    }

    /// Whether `point` lies under the view: in front of the camera, past an edge of the image
    /// that the point straight below the camera lies past, and `margin` or more inside each
    /// of its other edges: below the edge nearest the camera's own feet, not beside the
    /// image.
    pub fn under(&self, point: &Point3<f64>, margin: f64) -> bool {
        let to = point - self.origin;
        if to.dot(&self.axis) <= 0.0 {
            return false;
        }
        let mut past = false;
        for edge in &self.edges {
            let inside = to.dot(edge);
            if edge.z > 0.0 {
                past |= inside < 0.0;
            } else if inside < margin {
                return false;
            }
        }
        past
    }

    /// Whether anything can lie under the view: the point straight below the camera lies
    /// past an edge of its image, and the camera looks ahead along the floor.
    pub fn leaves_out_below(&self) -> bool {
        self.forward().is_some() && self.edges.iter().any(|edge| edge.z > 0.0)
    }

    /// The camera's forward direction along the floor, a unit vector of x and y; none for a
    /// camera that looks straight down or up.
    fn forward(&self) -> Option<[f64; 2]> {
        let length = self.axis.x.hypot(self.axis.y);
        (length > 1e-6).then(|| [self.axis.x / length, self.axis.y / length])
    }
}

/// What a column of the map shows to a column behind it the camera has not seen down to a
/// surface: by its highest voxel seen occupied, a top face, by the voxel just above it;
/// nothing, as no ray has reached it; space seen free above space no ray has reached, cut
/// off by the edge of the image or hidden; or else some other surface, or space seen free
/// at the map's floor, which ends the search.
#[derive(Clone, Copy, PartialEq)]
enum Shows {
    Top(usize),
    Nothing,
    CutOff,
    Other,
}

/// What the planner counts free of the space no ray has reached, besides what the robot's
/// measured bodies sweep: the robot's fixed body, the arms along the known-free joint paths,
/// the band above the highest voxel seen in each column, where it was seen free or is a top
/// face the camera looked down on, and the band above such a face continued back under the
/// camera's view.
#[derive(Debug, Clone)]
pub struct KnownFree {
    pub grid: VoxelGrid,
    /// The margin within which a body frees a voxel ([`margin`]).
    pub margin: f64,
    /// The voxels within the margin of the robot's fixed body, which every measured state
    /// holds.
    pub body: VoxelSet,
    /// The voxels within the margin of the arms along the known-free joint paths, and those
    /// in the known-free boxes.
    pub assumed: VoxelSet,
    /// How far above the highest voxel seen in its column, where it was seen free or is a top
    /// face the camera looked down on, a voxel counts free (m).
    pub free_above_seen_m: f64,
    /// How far (m), along the camera's forward direction, a column the camera has not seen
    /// down to a surface looks ahead for a top face whose band it takes, where it lies under
    /// the camera's view at the face's height: 0 for none.
    pub top_under_view_m: f64,
}

impl KnownFree {
    /// The map a plan runs on: `map` with each voxel no ray has reached counted by the rules
    /// of the module, `measured` holding the voxels the robot's measured bodies swept, the
    /// fixed body's among them, and `view` the camera's view when the map took its newest
    /// frame, none before any; and what it counted.
    pub fn planning_map(
        &self,
        map: &VoxelMap,
        measured: &VoxelSet,
        view: Option<&View>,
    ) -> (VoxelMap, Counted) {
        let grid = &self.grid;
        let mut seen = vec![Seen::Unknown; grid.len()];
        let index = |key: Key| grid.index(key).expect("a voxel of the map's grid");
        for key in map.known() {
            seen[index(key)] = Seen::Free;
        }
        for key in map.occupied() {
            seen[index(key)] = Seen::Occupied;
        }
        let band = (self.free_above_seen_m / grid.size + ROUNDING).floor() as usize;
        let height = grid.dims[2];
        let mut occupy = vec![false; grid.len()];
        let mut counted = Counted {
            occupied: 0,
            freed: 0,
        };
        let looked_down_on = |z: usize| {
            let center = (f64::from(grid.lo[2]) + z as f64 + 0.5) * grid.size;
            view.is_some_and(|view| center < view.height() - grid.size)
        };
        let continued = view.and_then(|view| self.under_view(&seen, view, band, &looked_down_on));
        for (column, voxels) in seen.chunks_exact(height).enumerate() {
            let top_seen = voxels
                .iter()
                .rposition(|voxel| *voxel != Seen::Unknown)
                .filter(|top| voxels[*top] == Seen::Free || looked_down_on(*top));
            let mut seen_occupied_above = false;
            for z in (0..height).rev() {
                match voxels[z] {
                    Seen::Occupied => seen_occupied_above = true,
                    Seen::Free => {}
                    Seen::Unknown => {
                        let at = column * height + z;
                        let in_band = top_seen.is_some_and(|top| z > top && z - top <= band);
                        let free = measured.contains(at)
                            || (!seen_occupied_above
                                && (self.assumed.contains(at)
                                    || in_band
                                    || continued.as_ref().is_some_and(|free| free[at])));
                        if free {
                            counted.freed += 1;
                        } else {
                            occupy[at] = true;
                            counted.occupied += 1;
                        }
                    }
                }
            }
        }
        let mut planning = map.clone();
        planning.occupy_unknown(|key| occupy[index(key)]);
        (planning, counted)
    }

    /// The voxels of the grid that rule 4 of the module frees, by `seen`, what each holds;
    /// none for a view under which nothing can lie ([`View::leaves_out_below`]), or with no
    /// distance to look ahead or no band. A voxel seen occupied tops a face where
    /// `looked_down_on` holds of it.
    fn under_view(
        &self,
        seen: &[Seen],
        view: &View,
        band: usize,
        looked_down_on: &dyn Fn(usize) -> bool,
    ) -> Option<Vec<bool>> {
        let grid = &self.grid;
        let steps = (self.top_under_view_m / grid.size + ROUNDING).floor() as usize;
        let forward = view
            .forward()
            .filter(|_| steps > 0 && band > 0 && view.leaves_out_below())?;
        let height = grid.dims[2];
        let shows: Vec<Shows> = seen
            .chunks_exact(height)
            .map(|voxels| {
                if voxels.iter().all(|voxel| *voxel == Seen::Unknown) {
                    return Shows::Nothing;
                }
                match voxels.iter().rposition(|voxel| *voxel == Seen::Occupied) {
                    Some(z) if looked_down_on(z) => Shows::Top(z + 1),
                    None if voxels[0] == Seen::Unknown => Shows::CutOff,
                    _ => Shows::Other,
                }
            })
            .collect();
        let mut free = vec![false; seen.len()];
        for (column, shown) in shows.iter().enumerate() {
            if !matches!(shown, Shows::Nothing | Shows::CutOff) {
                continue;
            }
            let from = grid.column_center(column, 0.0);
            let at = |ahead: f64, aside: f64| {
                grid.column_at(
                    from.x + ahead * forward[0] - aside * forward[1],
                    from.y + ahead * forward[1] + aside * forward[0],
                )
            };
            for k in 1..=steps {
                let ahead = k as f64 * grid.size;
                let Some(other) = at(ahead, 0.0) else {
                    break;
                };
                if matches!(shows[other], Shows::Nothing | Shows::CutOff) {
                    continue;
                }
                let face = [0.0, -grid.size, grid.size]
                    .into_iter()
                    .filter_map(|aside| at(ahead, aside))
                    .try_fold(0, |face, other| match shows[other] {
                        Shows::Top(above) => Some(face.max(above)),
                        Shows::Nothing | Shows::CutOff => Some(face),
                        Shows::Other => None,
                    });
                if let Some(above) = face
                    && view.under(&grid.column_center(column, above as f64 - 0.5), grid.size)
                {
                    let first = column * height + above;
                    free[first..column * height + (above + band).min(height)].fill(true);
                }
                break;
            }
        }
        Some(free)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::time::Instant;

    use chain_kinematics::nalgebra::{Translation3, UnitQuaternion as Rotation};
    use collision_geometry::chain::Rider;
    use control_core::positive_finite::PositiveFinite;
    use frame_tree::{FrameName, Transform, UnitQuaternion};
    use motion_planning_core::{
        Arms, CheckRequest, Clearances, Objects, PathFault, Scene, StartFault, check_path,
    };
    use occupancy_map::{DistanceField, Scan, Voxel};
    use robot_description::PerArm;

    use crate::robot::tests::{ARM_DOF, LEFT, OPENARM_V2, ready};

    /// The launcher's map of 2 cm voxels about OpenArm v2, and its box.
    fn launcher_map() -> (VoxelMap, Bounds) {
        let bounds = Bounds {
            min: [-0.66, -0.82, 0.04],
            max: [0.66, 0.82, 1.36],
        };
        (map_over(bounds), bounds)
    }

    fn map_over(bounds: Bounds) -> VoxelMap {
        let size = PositiveFinite::parse(0.02).expect("positive");
        VoxelMap::new(FrameName::parse("base").expect("a frame"), size, bounds).expect("a map")
    }

    /// `map` with the ray from `sensor` to each of `points`, given from the sensor, taken in.
    fn scanned(map: &mut VoxelMap, sensor: [f64; 3], points: &[[f32; 3]]) {
        let frame = FrameName::parse("base").expect("a frame");
        map.insert(
            &Scan {
                frame: &frame,
                sensor: Transform::new(sensor, UnitQuaternion::IDENTITY).expect("a pose"),
                points,
                max_range_m: PositiveFinite::parse(10.0).expect("positive"),
            },
            None,
        )
        .expect("the map's frame");
    }

    /// The left arm of OpenArm v2 carrying its fingers at the opening the model was built
    /// with.
    fn left_arm<'a>(fingers: &'a [Rider<'static>]) -> Arm<'a, ARM_DOF> {
        let model = &OPENARM_V2.arms[LEFT];
        Arm::new(&model.name, &model.geometry)
            .riding(fingers)
            .expect("the fingers ride the arm")
    }

    fn fingers() -> Vec<Rider<'static>> {
        OPENARM_V2
            .own
            .fingers(LEFT, &OPENARM_V2.arms[LEFT].geometry)
            .expect("the left arm's fingers")
    }

    fn known_free(grid: VoxelGrid, assumed: VoxelSet, free_above_seen_m: f64) -> KnownFree {
        KnownFree {
            body: VoxelSet::empty(&grid),
            grid,
            margin: margin(0.02, 0.02),
            assumed,
            free_above_seen_m,
            top_under_view_m: 0.0,
        }
    }

    /// The view of a camera at `origin` that looks straight down, its picture 90 degrees
    /// across.
    fn looking_down_from(origin: [f64; 3]) -> View {
        let down = Rotation::from_axis_angle(&Vector3::x_axis(), std::f64::consts::PI);
        let pose = Isometry3::from_parts(Translation3::from(Vector3::from(origin)), down);
        View::of(&pose, [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
    }

    /// The left arm at Ready with its elbow at `angle`.
    fn elbow_at(angle: f64) -> [f64; ARM_DOF] {
        let mut q = ready(LEFT);
        q[3] = angle;
        q
    }

    /// The check of the left arm's path from `start` through `waypoints` on `map`, each
    /// state keeping 2 cm from it.
    fn checked(
        arm: Arm<'_, ARM_DOF>,
        map: &VoxelMap,
        start: [f64; ARM_DOF],
        waypoints: &[[f64; ARM_DOF]],
    ) -> Option<PathFault> {
        let field = DistanceField::of(map);
        let scene = Scene {
            map,
            field: &field,
            stamp: 0,
            objects: Objects::none(),
        };
        check_path(
            &Arms::<ARM_DOF, ARM_DOF>::new(vec![arm], None),
            &scene,
            &CheckRequest {
                start,
                start_tolerance: [0.0; ARM_DOF],
                waypoints,
                clearances: Clearances::uniform(0.02),
                deadline: Instant::now() + std::time::Duration::from_secs(60),
            },
        )
        .expect("the check answers")
        .fault
    }

    // The margin is the planner's clearance and half a voxel.
    #[test]
    fn the_margin_is_the_clearance_and_half_a_voxel() {
        assert_eq!(margin(0.02, 0.02), 0.03);
        assert_eq!(margin(0.0, 0.05), 0.025);
    }

    // A voxel a ray has reached keeps what it holds, free or occupied; every voxel no ray
    // has reached counts occupied where nothing shows it clear.
    #[test]
    fn seen_voxels_keep_their_state_and_unseen_ones_count_occupied() {
        let bounds = Bounds {
            min: [-0.1, -0.1, 0.0],
            max: [0.1, 0.1, 1.0],
        };
        let mut map = map_over(bounds);
        scanned(
            &mut map,
            [0.01, 0.01, 0.9],
            &[[0.0, 0.0, -0.59], [0.05, 0.03, -0.5]],
        );
        let grid = VoxelGrid::of(&map, &bounds);
        assert_eq!(
            grid.index(map.key(bounds.max).expect("the corner")),
            Some(grid.len() - 1)
        );
        let (planning, counted) = known_free(grid, VoxelSet::empty(&grid), 0.0).planning_map(
            &map,
            &VoxelSet::empty(&grid),
            None,
        );
        let seen: Vec<Key> = map.known().collect();
        assert!(
            seen.len() > 30 && map.occupied().count() == 2,
            "{}",
            seen.len()
        );
        for key in &seen {
            assert_eq!(planning.voxel(*key), map.voxel(*key));
        }
        assert_eq!(counted.freed, 0);
        assert_eq!(counted.occupied, grid.len() - seen.len());
        assert_eq!(planning.occupied().count(), counted.occupied + 2);
        assert_eq!(planning.known().count(), grid.len());
    }

    // In the column of a voxel seen occupied 30 to 32 cm up, a voxel below it counts
    // occupied though a known-free path holds it, and free where the robot's measured bodies
    // swept it; one beside the column that a known-free path holds counts free.
    #[test]
    fn a_seen_surface_stands_solid_below_it_but_where_the_robot_was_measured() {
        let bounds = Bounds {
            min: [-0.1, -0.1, 0.0],
            max: [0.1, 0.1, 1.0],
        };
        let mut map = map_over(bounds);
        scanned(&mut map, [0.01, 0.01, 0.9], &[[0.0, 0.0, -0.59]]);
        let grid = VoxelGrid::of(&map, &bounds);
        let at = |point: [f64; 3]| {
            grid.index(map.key(point).expect("a voxel of the map"))
                .expect("a voxel of the grid")
        };
        let surface = map.key([0.01, 0.01, 0.31]).expect("a voxel of the map");
        assert!(matches!(map.voxel(surface), Voxel::Occupied(_)));
        let (assumed_below, measured_below, beside) = (
            at([0.01, 0.01, 0.21]),
            at([0.01, 0.01, 0.11]),
            at([0.05, 0.01, 0.21]),
        );
        let mut assumed = VoxelSet::empty(&grid);
        assumed.0[assumed_below] = true;
        assumed.0[measured_below] = true;
        assumed.0[beside] = true;
        let mut measured = VoxelSet::empty(&grid);
        measured.0[measured_below] = true;
        let (planning, counted) =
            known_free(grid, assumed, 0.0).planning_map(&map, &measured, None);
        let voxel = |point: [f64; 3]| planning.voxel(planning.key(point).expect("a voxel"));
        assert!(matches!(voxel([0.01, 0.01, 0.21]), Voxel::Occupied(_)));
        assert!(matches!(voxel([0.01, 0.01, 0.25]), Voxel::Occupied(_)));
        assert_eq!(voxel([0.01, 0.01, 0.11]), Voxel::Unknown);
        assert_eq!(voxel([0.05, 0.01, 0.21]), Voxel::Unknown);
        assert_eq!(counted.freed, 2);
    }

    // `free_above_seen_m` of 5 cm frees the two voxels above the highest voxel seen in a
    // column, and not the third; a column no ray has reached gets no band.
    #[test]
    fn unseen_space_counts_free_a_band_above_the_highest_seen_voxel() {
        let bounds = Bounds {
            min: [-0.1, -0.1, 0.0],
            max: [0.1, 0.1, 1.0],
        };
        let mut map = map_over(bounds);
        scanned(&mut map, [0.01, 0.01, 0.6], &[[0.0, 0.0, -0.29]]);
        let grid = VoxelGrid::of(&map, &bounds);
        let top = (0..50)
            .rev()
            .find(|z| map.voxel(Key([0, 0, *z])) != Voxel::Unknown)
            .expect("a seen voxel in the column");
        let empty = VoxelSet::empty(&grid);
        let (planning, counted) =
            known_free(grid, VoxelSet::empty(&grid), 0.05).planning_map(&map, &empty, None);
        assert_eq!(planning.voxel(Key([0, 0, top + 1])), Voxel::Unknown);
        assert_eq!(planning.voxel(Key([0, 0, top + 2])), Voxel::Unknown);
        assert!(matches!(
            planning.voxel(Key([0, 0, top + 3])),
            Voxel::Occupied(_)
        ));
        assert!(matches!(
            planning.voxel(Key([3, 3, top + 1])),
            Voxel::Occupied(_)
        ));
        assert_eq!(counted.freed, 2);
        let (_, none) =
            known_free(grid, VoxelSet::empty(&grid), 0.0).planning_map(&map, &empty, None);
        assert_eq!(none.freed, 0);
    }

    // A known-free box frees each voxel no ray has reached whose center lies in it, as a
    // known-free path does: a voxel the camera has seen keeps what it holds, and below a
    // voxel seen occupied the column stays occupied.
    #[test]
    fn a_known_free_box_frees_the_unseen_voxels_in_it() {
        let bounds = Bounds {
            min: [-0.1, -0.1, 0.0],
            max: [0.1, 0.1, 1.0],
        };
        let mut map = map_over(bounds);
        scanned(&mut map, [0.09, 0.01, 0.51], &[[-0.08, 0.0, 0.0]]);
        let grid = VoxelGrid::of(&map, &bounds);
        let mut boxed = VoxelSet::empty(&grid);
        boxed.add_box(&grid, [-0.04, -0.04, 0.4], [0.04, 0.04, 0.6]);
        let inside = |key: Key| {
            let center = map.center(key);
            (0..3).all(|axis| {
                let (lo, hi) = ([-0.04, -0.04, 0.4][axis], [0.04, 0.04, 0.6][axis]);
                (lo..=hi).contains(&center[axis])
            })
        };
        let keys: Vec<Key> = (0..grid.len())
            .map(|index| {
                let [_, ny, nz] = grid.dims;
                let [x, y, z] = [index / (ny * nz), index / nz % ny, index % nz];
                Key(std::array::from_fn(|axis| {
                    grid.lo[axis] + [x, y, z][axis] as i32
                }))
            })
            .collect();
        assert_eq!(
            keys.iter()
                .filter(|key| boxed.contains(grid.index(**key).expect("a voxel of the grid")))
                .count(),
            keys.iter().filter(|key| inside(**key)).count()
        );
        assert!(keys.iter().all(|key| {
            boxed.contains(grid.index(*key).expect("a voxel of the grid")) == inside(*key)
        }));
        let (planning, _) =
            known_free(grid, boxed, 0.0).planning_map(&map, &VoxelSet::empty(&grid), None);
        let hit = map.key([0.01, 0.01, 0.51]).expect("inside the map");
        let below = Key([hit.0[0], hit.0[1], hit.0[2] - 2]);
        let beside = Key([hit.0[0] + 1, hit.0[1], hit.0[2]]);
        let unseen = Key([hit.0[0] - 1, hit.0[1] - 1, hit.0[2] + 2]);
        let outside = Key([hit.0[0] + 4, hit.0[1], hit.0[2]]);
        assert!(inside(below) && inside(beside) && inside(unseen) && !inside(outside));
        assert!(matches!(planning.voxel(hit), Voxel::Occupied(_)));
        assert!(matches!(planning.voxel(below), Voxel::Occupied(_)));
        assert!(matches!(planning.voxel(beside), Voxel::Free(_)));
        assert_eq!(planning.voxel(unseen), Voxel::Unknown);
        assert!(matches!(
            planning.voxel(Key([outside.0[0], outside.0[1], outside.0[2] + 3])),
            Voxel::Occupied(_)
        ));
    }

    // The band stands only above a column's highest seen voxel that the camera saw free: a
    // column whose highest seen voxel it saw occupied, as an underside seen from below or
    // a surface at the far rim of the view, keeps the unseen voxels above it occupied.
    #[test]
    fn no_band_stands_above_a_voxel_seen_occupied() {
        let bounds = Bounds {
            min: [-0.1, -0.1, 0.0],
            max: [0.1, 0.1, 1.0],
        };
        let mut map = map_over(bounds);
        scanned(&mut map, [0.09, 0.01, 0.51], &[[-0.08, 0.0, 0.0]]);
        let grid = VoxelGrid::of(&map, &bounds);
        let hit = map.key([0.01, 0.01, 0.51]).expect("inside the map");
        let beside = Key([hit.0[0] + 1, hit.0[1], hit.0[2]]);
        assert!(matches!(map.voxel(hit), Voxel::Occupied(_)));
        assert!(matches!(map.voxel(beside), Voxel::Free(_)));
        let above = |key: Key| Key([key.0[0], key.0[1], key.0[2] + 1]);
        assert_eq!(map.voxel(above(hit)), Voxel::Unknown);
        let empty = VoxelSet::empty(&grid);
        let (planning, _) =
            known_free(grid, VoxelSet::empty(&grid), 0.05).planning_map(&map, &empty, None);
        assert!(matches!(planning.voxel(above(hit)), Voxel::Occupied(_)));
        assert_eq!(planning.voxel(above(beside)), Voxel::Unknown);
    }

    /// `ms` milliseconds into the measurements of a test.
    fn at(ms: u64) -> Option<SystemTime> {
        Some(SystemTime::UNIX_EPOCH + Duration::from_millis(ms))
    }

    // A column whose highest seen voxel the camera saw occupied more than a voxel below its
    // origin, a top face it looked down on past the edge of what it saw above, takes the
    // band too; one it saw at its own height or looked up at, an underside, does not, nor
    // any before the map has taken a frame.
    #[test]
    fn a_band_stands_above_a_top_the_camera_looked_down_on() {
        let bounds = Bounds {
            min: [-0.1, -0.1, 0.0],
            max: [0.1, 0.1, 1.0],
        };
        let above = |key: Key| Key([key.0[0], key.0[1], key.0[2] + 1]);
        let banded = |sensor_z: f64, told: Option<f64>| {
            let mut map = map_over(bounds);
            let offset = 0.51 - sensor_z;
            scanned(
                &mut map,
                [0.09, 0.01, sensor_z],
                &[[-0.08, 0.0, offset as f32]],
            );
            let hit = map.key([0.01, 0.01, 0.51]).expect("inside the map");
            assert!(matches!(map.voxel(hit), Voxel::Occupied(_)));
            assert_eq!(map.voxel(above(hit)), Voxel::Unknown);
            let grid = VoxelGrid::of(&map, &bounds);
            let empty = VoxelSet::empty(&grid);
            let view = told.map(|z| looking_down_from([0.09, 0.01, z]));
            let (planning, _) = known_free(grid, VoxelSet::empty(&grid), 0.05).planning_map(
                &map,
                &empty,
                view.as_ref(),
            );
            planning.voxel(above(hit)) == Voxel::Unknown
        };
        assert!(banded(0.55, Some(0.55)), "a top face looked down on");
        assert!(!banded(0.55, None), "before any frame");
        assert!(!banded(0.51, Some(0.51)), "a voxel at the camera's height");
        assert!(!banded(0.47, Some(0.47)), "an underside looked up at");
    }

    /// A camera at `origin` that looks ahead along +x and down, its optical axis 30 degrees
    /// off the vertical, its picture 26 degrees each way from the axis up and down and 0.4
    /// each way across per unit of depth: the edge of its picture nearest its feet stands 4
    /// degrees ahead of the vertical.
    fn looking_ahead_from(origin: [f64; 3]) -> View {
        let tilt =
            Rotation::from_euler_angles(-150.0_f64.to_radians(), 0.0, -std::f64::consts::FRAC_PI_2);
        let pose = Isometry3::from_parts(Translation3::from(Vector3::from(origin)), tilt);
        let (across, down) = (0.4, 26.0_f64.to_radians().tan());
        View::of(
            &pose,
            [
                [-across, -down],
                [across, -down],
                [across, down],
                [-across, down],
            ],
        )
    }

    // Under the view of a camera that looks ahead and down lies what the edge of its picture
    // nearest its feet leaves out: the point straight below it, and one a little behind
    // that; not a point in its picture, nor one beside it, behind the camera or above it.
    // Within the margin inside a side edge a point counts as beside the picture. Nothing
    // lies under the view of a camera that looks straight down.
    #[test]
    fn under_the_view_lies_what_the_picture_leaves_out_below_the_camera() {
        let view = looking_ahead_from(STRIP_CAMERA);
        assert!(view.leaves_out_below());
        let under = |point: [f64; 3]| view.under(&Point3::from(point), 0.02);
        assert!(under([0.09, 0.01, 0.31]));
        assert!(under([0.05, 0.01, 0.31]));
        assert!(!under([0.30, 0.01, 0.31]), "in the picture");
        assert!(!under([0.05, 0.30, 0.31]), "beside the picture");
        assert!(!under([-0.60, 0.01, 0.75]), "behind the camera");
        assert!(!under([0.09, 0.01, 0.95]), "above the camera");
        // Below the camera, 0.5 m down, the side edge stands 0.4 * 0.433 m across; a point
        // 1 cm inside it, measured square to the edge's plane, is within the margin.
        let edge = 0.4 * 0.5 * 30.0_f64.to_radians().cos();
        let inside = |by: f64| [0.09, 0.01 + edge - by * 1.16_f64.sqrt(), 0.31];
        assert!(view.under(&Point3::from(inside(0.01)), 0.0));
        assert!(!under(inside(0.01)), "within the margin");
        assert!(under(inside(0.03)));
        let straight_down = looking_down_from(STRIP_CAMERA);
        assert!(!straight_down.leaves_out_below());
        assert!(!straight_down.under(&Point3::new(0.09, 0.01, 0.31), 0.0));
        assert!(!straight_down.under(&Point3::new(0.09, 0.95, 0.31), 0.0));
    }

    /// Where the camera of the strip's tests stands.
    const STRIP_CAMERA: [f64; 3] = [0.09, 0.01, 0.81];

    /// A map of the camera at `STRIP_CAMERA` that saw a surface at the height `surface(x, y)`
    /// for x from 0.13 m to 0.45 m and y within 0.21 m, every 2 cm, and each of `more`; and
    /// its bounds, from 0 m up.
    fn strip_seen(surface: impl Fn(f64, f64) -> f64, more: &[[f64; 3]]) -> (VoxelMap, Bounds) {
        let bounds = Bounds {
            min: [-0.1, -0.3, 0.0],
            max: [0.5, 0.3, 1.0],
        };
        let mut map = map_over(bounds);
        let points: Vec<[f32; 3]> = (0..17)
            .flat_map(|i| (0..22).map(move |j| (i, j)))
            .map(|(i, j)| {
                let (x, y) = (0.13 + 0.02 * f64::from(i), -0.21 + 0.02 * f64::from(j));
                [x, y, surface(x, y)]
            })
            .chain(more.iter().copied())
            .map(|point| std::array::from_fn(|k| (point[k] - STRIP_CAMERA[k]) as f32))
            .collect();
        scanned(&mut map, STRIP_CAMERA, &points);
        (map, bounds)
    }

    /// The planning map of `seen` under `view`, with `top_under_view_m` of `reach` and a band
    /// of 0.1 m.
    fn strip_planned(seen: &(VoxelMap, Bounds), reach: f64, view: Option<&View>) -> VoxelMap {
        let (map, bounds) = seen;
        let grid = VoxelGrid::of(map, bounds);
        let known = KnownFree {
            top_under_view_m: reach,
            ..known_free(grid, VoxelSet::empty(&grid), 0.1)
        };
        known.planning_map(map, &VoxelSet::empty(&grid), view).0
    }

    fn free_at(map: &VoxelMap, point: [f64; 3]) -> bool {
        !map.is_occupied(map.key(point).expect("a voxel of the map"))
    }

    // The camera sees a top at 0.31 m from 0.13 m ahead on, where the edge of its picture
    // meets the top, and nothing behind 0.08 m. With `top_under_view_m` of 8 cm, a column it
    // has not seen down to a surface takes the band above the top face seen at most 8 cm
    // ahead of it, past the columns the picture's edge cut off, where it lies under the view
    // at the face's height: free above the face for the band, occupied below the face and
    // above the band. A column beside the picture at the face's height, one farther back
    // than 8 cm, and every column with the setting at 0 or before any view keep it occupied.
    #[test]
    fn a_top_seen_ahead_continues_back_under_the_view() {
        let seen = strip_seen(|_, _| 0.31, &[]);
        let view = looking_ahead_from(STRIP_CAMERA);
        let continued = strip_planned(&seen, 0.08, Some(&view));
        assert!(
            free_at(&continued, [0.05, 0.01, 0.33]),
            "just above the face"
        );
        assert!(
            free_at(&continued, [0.07, 0.01, 0.41]),
            "the top of the band"
        );
        assert!(!free_at(&continued, [0.05, 0.01, 0.43]), "above the band");
        assert!(!free_at(&continued, [0.05, 0.01, 0.29]), "below the face");
        assert!(
            !free_at(&continued, [0.07, 0.21, 0.33]),
            "beside the picture"
        );
        assert!(
            !free_at(&continued, [0.03, 0.01, 0.33]),
            "farther back than 8 cm"
        );
        assert!(free_at(&continued, [0.13, 0.01, 0.33]), "seen free");
        let off = strip_planned(&seen, 0.0, Some(&view));
        assert!(!free_at(&off, [0.05, 0.01, 0.33]));
        assert!(!free_at(
            &strip_planned(&seen, 0.08, None),
            [0.05, 0.01, 0.33]
        ));
    }

    // A column beside the first column ahead that shows a surface shows a higher top: the
    // strip takes the higher face, occupied below it and free above it.
    #[test]
    fn a_higher_top_beside_the_first_column_ahead_wins() {
        let raised = |x: f64, y: f64| (0.12..0.18).contains(&x) && (0.02..0.04).contains(&y);
        let seen = strip_seen(|x, y| if raised(x, y) { 0.39 } else { 0.31 }, &[]);
        assert!(
            seen.0
                .is_occupied(seen.0.key([0.13, 0.03, 0.39]).expect("in the map"))
        );
        let continued = strip_planned(&seen, 0.08, Some(&looking_ahead_from(STRIP_CAMERA)));
        assert!(
            !free_at(&continued, [0.05, 0.01, 0.33]),
            "below the higher face"
        );
        assert!(
            !free_at(&continued, [0.05, 0.01, 0.39]),
            "below the higher face"
        );
        assert!(
            free_at(&continued, [0.05, 0.01, 0.41]),
            "above the higher face"
        );
        assert!(
            free_at(&continued, [0.05, -0.05, 0.33]),
            "beside it, the lower face"
        );
    }

    // A column ahead whose highest voxel seen occupied stands at the camera's height, so it
    // is no top face the camera looked down on, ends the walk: the strip behind it stays
    // occupied, and beside it the top continues back.
    #[test]
    fn a_surface_that_is_no_top_ends_the_walk() {
        let seen = strip_seen(|_, _| 0.31, &[[0.11, 0.01, 0.80]]);
        let continued = strip_planned(&seen, 0.08, Some(&looking_ahead_from(STRIP_CAMERA)));
        assert!(!free_at(&continued, [0.05, 0.01, 0.33]));
        assert!(free_at(&continued, [0.05, -0.07, 0.33]));
    }

    // Space seen free down to the map's floor ahead does not continue back: with the floor
    // below the map, the strip stays occupied.
    #[test]
    fn the_floor_seen_ahead_does_not_continue_back() {
        let seen = strip_seen(|_, _| -0.05, &[]);
        assert!(
            !seen
                .0
                .is_occupied(seen.0.key([0.15, 0.01, 0.01]).expect("in the map"))
        );
        assert_ne!(
            seen.0
                .voxel(seen.0.key([0.15, 0.01, 0.01]).expect("in the map")),
            Voxel::Unknown
        );
        let continued = strip_planned(&seen, 0.08, Some(&looking_ahead_from(STRIP_CAMERA)));
        for z in [0.05, 0.21, 0.39] {
            assert!(!free_at(&continued, [0.05, 0.01, z]), "at {z}");
        }
    }

    // A sweep takes nothing while the arm stands, or moves less than an eighth of a voxel,
    // takes the state alone when what its links carry changes, and takes the motion from
    // its last state in steps of at most a quarter of a voxel.
    #[test]
    fn a_sweep_takes_the_measured_motion_in_steps_of_a_quarter_voxel() {
        let (map, bounds) = launcher_map();
        let grid = VoxelGrid::of(&map, &bounds);
        let fingers = fingers();
        let arm = left_arm(&fingers);
        let mut set = VoxelSet::empty(&grid);
        let mut sweep = ArmSweep::default();
        let open = Carrying {
            opening: 1.0,
            bodies: vec!["finger".to_string()],
        };
        let margin = margin(0.02, 0.02);
        let start = ready(LEFT);
        assert_eq!(
            sweep.take(&mut set, &grid, &arm, (&start, at(0)), &open, margin),
            1
        );
        let held = set.count();
        assert!(held > 1000, "{held}");
        assert_eq!(
            sweep.take(&mut set, &grid, &arm, (&start, at(50)), &open, margin),
            0
        );
        let mut nudged = start;
        nudged[6] += 0.001;
        assert!(arm.displacement(&start, &nudged) < 0.0025);
        assert_eq!(
            sweep.take(&mut set, &grid, &arm, (&nudged, at(100)), &open, margin),
            0
        );
        let shut = Carrying {
            opening: 0.0,
            ..open.clone()
        };
        assert_eq!(
            sweep.take(&mut set, &grid, &arm, (&nudged, at(150)), &shut, margin),
            1
        );
        let bent = elbow_at(start[3] + 0.4);
        let expected = (arm.displacement(&start, &bent) / 0.005).ceil() as usize;
        assert_eq!(
            sweep.take(&mut set, &grid, &arm, (&bent, at(200)), &shut, margin),
            expected
        );
        assert!(set.count() > held);
    }

    // A measured state that comes more than MAX_JOINED_GAP after the arm was last measured
    // where the sweep took it is taken alone, the motion between them not swept, as is one
    // with no time; a stand measured in between keeps the next motion joined.
    #[test]
    fn a_sweep_takes_a_state_after_a_gap_in_the_measurements_alone() {
        let (map, bounds) = launcher_map();
        let grid = VoxelGrid::of(&map, &bounds);
        let fingers = fingers();
        let arm = left_arm(&fingers);
        let carrying = Carrying {
            opening: 1.0,
            bodies: Vec::new(),
        };
        let margin = margin(0.02, 0.02);
        let start = ready(LEFT);
        let bent = elbow_at(start[3] + 0.4);
        let gap = MAX_JOINED_GAP.as_millis() as u64;
        let taken = |times: [Option<SystemTime>; 3]| {
            let mut set = VoxelSet::empty(&grid);
            let mut sweep = ArmSweep::default();
            sweep.take(&mut set, &grid, &arm, (&start, times[0]), &carrying, margin);
            sweep.take(&mut set, &grid, &arm, (&start, times[1]), &carrying, margin);
            sweep.take(&mut set, &grid, &arm, (&bent, times[2]), &carrying, margin)
        };
        assert_eq!(taken([at(0), at(0), at(gap + 1)]), 1);
        assert_eq!(taken([at(0), at(0), None]), 1);
        assert!(taken([at(0), at(0), at(gap)]) > 1);
        assert!(taken([at(0), at(gap), at(2 * gap)]) > 1);
    }

    // On a map no ray has reached, the left arm's bend from Ready that the sweep took,
    // through the states measured on it, passes a check at the planner's 2 cm clearance; a
    // bend past them does not, nor a start the sweep did not take; on the plain map the
    // bend past them passes.
    #[test]
    fn a_repeat_of_a_swept_motion_keeps_its_clearance() {
        let (map, bounds) = launcher_map();
        let grid = VoxelGrid::of(&map, &bounds);
        let fingers = fingers();
        let arm = left_arm(&fingers);
        let carrying = Carrying {
            opening: 1.0,
            bodies: Vec::new(),
        };
        let start = ready(LEFT);
        let measured_on: Vec<[f64; ARM_DOF]> = (1..=6)
            .map(|k| elbow_at(start[3] - 0.1 * k as f64))
            .collect();
        let mut set = VoxelSet::empty(&grid);
        let mut sweep = ArmSweep::default();
        let margin = margin(0.02, 0.02);
        for q in std::iter::once(&start).chain(&measured_on) {
            sweep.take(&mut set, &grid, &arm, (q, at(0)), &carrying, margin);
        }
        let (planning, counted) =
            known_free(grid, VoxelSet::empty(&grid), 0.0).planning_map(&map, &set, None);
        assert_eq!(counted.freed, set.count());
        assert_eq!(
            checked(left_arm(&fingers), &planning, start, &measured_on),
            None
        );
        let past = [elbow_at(start[3] - 0.9)];
        let fault = checked(left_arm(&fingers), &planning, start, &past);
        assert!(
            matches!(&fault, Some(PathFault::Clearance { .. })),
            "{fault:?}"
        );
        assert_eq!(checked(left_arm(&fingers), &map, start, &past), None);
        let moved_start = elbow_at(start[3] + 0.5);
        assert!(matches!(
            checked(left_arm(&fingers), &planning, moved_start, &[start]),
            Some(PathFault::Start(
                StartFault::InCollision(_) | StartFault::InsideClearance { .. }
            ))
        ));
    }

    // A known-free joint path frees what the arm sweeps along it: on a map no ray has
    // reached, the bend along it passes its check, and a state off it does not.
    #[test]
    fn a_known_free_joint_path_frees_the_arm_along_it() {
        let (map, bounds) = launcher_map();
        let grid = VoxelGrid::of(&map, &bounds);
        let fingers = fingers();
        let arm = left_arm(&fingers);
        let start = ready(LEFT);
        let bent = elbow_at(start[3] - 0.6);
        let mut assumed = VoxelSet::empty(&grid);
        let states = joint_path_states(&arm, &[start, bent], sweep_step(0.02));
        add_joint_path(
            &mut assumed,
            &grid,
            std::slice::from_ref(&arm),
            &states,
            margin(0.02, 0.02),
        );
        let known = known_free(grid, assumed, 0.0);
        let (planning, counted) = known.planning_map(&map, &VoxelSet::empty(&grid), None);
        assert_eq!(counted.freed, known.assumed.count());
        assert_eq!(checked(left_arm(&fingers), &planning, start, &[bent]), None);
        let past = [elbow_at(start[3] - 0.9)];
        let fault = checked(left_arm(&fingers), &planning, start, &past);
        assert!(
            matches!(&fault, Some(PathFault::Clearance { .. })),
            "{fault:?}"
        );
    }

    // The states a sweep of a joint path takes run along its legs and around the arcs that
    // round its corners, either way: each state of the path as a joint path plays it, in
    // either direction, lies within half a step of one, by the bound of how far a point of
    // the arm moves.
    #[test]
    fn a_joint_path_is_swept_along_its_legs_and_around_its_corners() {
        let fingers = fingers();
        let arm = left_arm(&fingers);
        let start = ready(LEFT);
        let mut side = start;
        side[0] += 0.6;
        let mut down = side;
        down[3] -= 0.8;
        let positions = [start, side, down];
        let step = sweep_step(0.02);
        let states = joint_path_states(&arm, &positions, step);
        let vectors = |waypoints: &[[f64; ARM_DOF]]| -> Vec<Vec<f64>> {
            waypoints.iter().map(|q| q.to_vec()).collect()
        };
        let reversed: Vec<[f64; ARM_DOF]> = positions.iter().rev().copied().collect();
        for waypoints in [positions.to_vec(), reversed] {
            let path = RoundedPath::joint_path(&vectors(&waypoints));
            let samples = 2000;
            for k in 0..=samples {
                let s = path.length() * f64::from(k) / f64::from(samples);
                let q: [f64; ARM_DOF] = path.at(s).try_into().expect("a state");
                let nearest = states
                    .iter()
                    .map(|taken| arm.displacement(taken, &q))
                    .fold(f64::INFINITY, f64::min);
                assert!(
                    nearest <= step / 2.0 + 1e-9,
                    "{nearest} at {s} of {waypoints:?}"
                );
            }
        }
        let on_the_legs = 1 + positions
            .windows(2)
            .map(|leg| steps(&arm, &leg[0], &leg[1], step).count())
            .sum::<usize>();
        assert!(states.len() > on_the_legs, "states on the arcs too");
    }

    // The fingers of OpenArm v2 move between shut and fully open in steps of a quarter of a
    // voxel, no point of them farther than that between two openings that follow each
    // other; an arm whose fingers stand still takes one step.
    #[test]
    fn a_gripper_opens_in_steps_no_point_moves_past() {
        let at = |opening: f64| {
            let mut own = OPENARM_V2.own.clone();
            own.set_openings(&PerArm::from_fn(|_| opening));
            own.fingers(LEFT, &OPENARM_V2.arms[LEFT].geometry)
                .expect("the left arm's fingers")
        };
        let (shut, open) = (at(0.0), at(1.0));
        let start = ready(LEFT);
        let step = sweep_step(0.02);
        let count = opening_steps(&left_arm(&shut), &left_arm(&open), &start, step);
        assert!(count > 1, "{count}");
        assert_eq!(
            opening_steps(&left_arm(&shut), &left_arm(&shut), &start, step),
            1
        );
        let fingers: Vec<Vec<Rider<'static>>> =
            (0..=count).map(|k| at(k as f64 / count as f64)).collect();
        for pair in fingers.windows(2) {
            let (from, to) = (left_arm(&pair[0]), left_arm(&pair[1]));
            for ((_, a), (_, b)) in from.bodies(&start).iter().zip(to.bodies(&start).iter()) {
                assert!(moved_at_most(a, b) <= step + 1e-12);
            }
        }
    }

    // The time to build the planning map and its distance field on the launcher's map,
    // and to sweep the left arm's bend: printed, for the record.
    #[test]
    #[ignore = "a timing: run with --ignored --nocapture"]
    fn the_planning_map_builds_in_tens_of_milliseconds() {
        let (mut map, bounds) = launcher_map();
        let points: Vec<[f32; 3]> = (0..2000)
            .map(|k| {
                let (x, y) = ((k % 50) as f32 * 0.02 - 0.5, (k / 50) as f32 * 0.04 - 0.8);
                [x, y, -0.8]
            })
            .collect();
        scanned(&mut map, [0.1, 0.0, 1.3], &points);
        let grid = VoxelGrid::of(&map, &bounds);
        let fingers = fingers();
        let arm = left_arm(&fingers);
        let carrying = Carrying {
            opening: 1.0,
            bodies: Vec::new(),
        };
        let mut set = VoxelSet::empty(&grid);
        let mut sweep = ArmSweep::default();
        let start = ready(LEFT);
        let measured: Vec<[f64; ARM_DOF]> = (0..=10)
            .map(|k| elbow_at(start[3] - 0.1 * f64::from(k)))
            .collect();
        let swept = Instant::now();
        let states: usize = measured
            .iter()
            .map(|q| sweep.take(&mut set, &grid, &arm, (q, at(0)), &carrying, 0.03))
            .sum();
        let swept = swept.elapsed();
        let known = known_free(grid, VoxelSet::empty(&grid), 0.1);
        let built = Instant::now();
        let (planning, counted) = known.planning_map(&map, &set, None);
        let planned = built.elapsed();
        let field = Instant::now();
        let _ = DistanceField::of(&planning);
        let field = field.elapsed();
        eprintln!(
            "{} voxels, {} seen, {counted:?}; planning map {planned:?}, its field {field:?}; \
             {states} swept states in {swept:?}",
            grid.len(),
            map.known().count(),
        );
    }
}
