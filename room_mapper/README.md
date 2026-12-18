# room_mapper

The node that maps the rooms a robot's mobile base drives in with the base's 2-D lidar,
saves each map under a name, loads a saved map, and keeps the base localized in the loaded
map. It implements `room_map:v1` on `mapping_core` of public-peppy-libs, which ports
slam_toolbox 2.10.0's mapping and localization and Nav2 1.5.2's AMCL global localization,
and it publishes `map` to `odom` on `transforms:v1`. It is GPL-3.0-or-later, as
`mapping_core` is, and it is the only node that links `mapping_core`.

Its links:

| Link | Contract | What the node does with it |
|---|---|---|
| `room_map` | `room_map:v1` (implements) | serves its thirteen services; publishes `map_poses` and `map_grids` |
| `transforms` | `transforms:v1` (implements) | publishes `map` to `odom`; nothing on `static_transforms` |
| `lidar` | `lidar_2d:v1` | reads `scan_stream` |
| `base` | `base_state:v1` | reads `base_states`; calls `describe_base` at each odometry start |
| `sensor_mounts` | `sensor_mounts:v1` | checks once per lidar frame that it names the lidar fixed to the base, of that frame |
| `transform_lookup` | `transform_lookup:v1` | looks the lidar's frame up in `base_footprint` |

## Configuration

`peppy.json5` gives each parameter with its meaning. None has a default; the launcher's
fragment gives each value with its derivation. `mapping`, `localization` and `amcl` take
slam_toolbox's and AMCL's parameters by their own names, `localization` the running buffer,
loop chains and travel check that slam_toolbox's localization mode takes in place of
mapping's; `matching_limits` and `search_limits` are `room_map`'s limits;
`footprint_padding_m` pads `describe_base`'s footprint for the rays the node leaves out;
`source_timeout_s` is `room_map`'s source timeout; `maps_directory` is bound into the
container at its own path. A parameter the node does not take stops it at its start, the
error naming the parameter.

## The lidar and the odometry

The node maps and localizes with one 2-D lidar of `lidar_2d` fixed to the base, and stops at
its first scan from a lidar that a part carries, naming that lidar, while slam_toolbox and
AMCL read a laser's pose once and go on. The lidar's name is the id that the node's copy
wrote for the instance its `lidar` link binds, or that instance's id outside a copy; an
instance id that names no lidar of the node's copy fails the node's start. At the first scan
of a frame, `describe_sensors` must name the lidar a `lidar_2d` sensor whose `carried_by` is
empty, of that frame, or the node stops naming the lidar; then `lookup_transform` places the
frame in `base_footprint`, asked again at each scan until it succeeds. Until then, the
node takes no scan. A lookup left unanswered fails after 2 s on the machine's clock. During
the first lookup of a frame, `start_mapping` answers `resource_unavailable` and says the
lookup is in progress. If it fails, the node records the failure before logging it.
Refusals name the latest failure for that frame even while the next lookup runs. For
`start_mapping`, the newest lidar scan's ray 0 timestamp and its arrival on the node's
clock must both be within `source_timeout_s`. The lidar and mapper share a clock.
For `start_mapping` and `set_initial_pose`, the newest accepted `base_states` pose must
be measured and received within 0.5 s on that clock. The simulation clock arrives on
a separate topic. Poses up to 0.5 s ahead wait for their ticks in timestamp order.
A new report for an earlier time supersedes later pending poses. The mapper drops
reports more than 0.5 s ahead. Duplicate and out-of-order reports leave the accepted
pose's age intact.

The node keeps `base_states` for the current odometry start and the one before it, back
10 s from the newest, tf2's default cache time. It takes a scan once two measurements of
one start enclose its whole sweep, its earliest ray to its latest, a clockwise sweep's last
ray before its timestamp, and places each ray where the base stood at the ray's time,
interpolated as `transforms` interpolates. A ray that ends within `describe_base`'s
footprint grown by `footprint_padding_m` is read as unmeasured. Scans wait in arrival order
for their odometry. The node drops and logs a scan that no odometry start can enclose.
A scan waiting for odometry can reach 10 s into the past. Both ends of its sweep
may lead the node clock by at most 0.5 s, the lead allowed for pending base poses.
The worker drops sweeps outside these limits so current scans can advance. A late
scan that retained odometry already encloses needs no wait.
The queue has no count limit when the clock pauses or the inputs are overloaded.

For a horizontal lidar mounted upside down, the mapper reverses the ranges and the
sensor poses at the ends of the sweep. Each ray keeps its measurement time. The scan
timestamp and the base pose refer to the original ray 0.

When the odometry starts over, the estimate goes on in the frame it began in: the base
counts as still between the newest scan before the new start and the first scan after it,
and each later scan's odometry is carried into that frame. `map` to `odom` is published in
the odometry of the scan it places, stamped at that scan.

## The room

The loaded map is the map being built while mapping runs, and otherwise the map that
`load_map` or `finish_mapping` loaded last, until `remove_map` removes it. A new map's map
frame is the odometry frame where mapping started. Maps are saved by name in
`maps_directory` through `mapping_core`'s `MapStore`, each save and removal whole.

- A call takes the scans that arrive at the node after it, as slam_toolbox and AMCL take
  the next scan they receive.
- Mapping runs slam_toolbox's synchronous mapping on each scan after `start_mapping`; the
  base is localized while it runs. `remove_map` of the map being built ends mapping and
  discards that map, leaving no map loaded, as slam_toolbox's reset discards the map it
  builds (slam_toolbox 2.10.0 src/slam_toolbox_common.cpp:1380-1400).
- `set_initial_pose` waits for the first scan after the call in the odometry it was called
  in, carries the target from its timestamp, or from the call, by that odometry, and starts
  slam_toolbox's localization at the match within the search. A second call waits for the
  first to answer.
- The deviations of `set_initial_pose`'s match and of each update of the localization are
  those of the scan's match against the loaded map's own scans near its pose
  (`mapping_core`'s `Localization`), and localization requires deviations within
  `matching_limits`. slam_toolbox publishes the covariance of karto's sequential match
  against its running buffer, which after a start holds the map's scan nearest the start
  alone (lib/karto_sdk/src/Mapper.cpp:2820-2829).
- In a room where a pose within `set_initial_pose`'s search, turned or moved from the robot
  frame's, fits much of the scan within `matching_limits`, the call answers with that pose,
  as slam_toolbox's matcher takes such a match; `mapping_core`'s tests pin one such
  L-shaped room.
- `mapping_core` compares consecutive scans in the estimate's frame through
  `PlacedScan::contradicts_motion`, including
  across an odometry restart and between matcher updates. It discounts changes
  within the matching position limit plus sensor travel and the arc length of
  the farther hit during the turn. Paired readings must cover at least 90 degrees
  after removing missing, masked and maximum-range returns from both scans.
  Even a 360-degree fan can fall short. The mapper counts one fewer angular
  step than the number of paired rays. It marks the estimate unlocalized
  if longer and shorter readings each cover at least 45 degrees by the same
  measure, or if more than half the rays in the fan change.
  Wheel odometry carries the estimate until `set_initial_pose` matches or a
  global search finds the base again. A large moving screen can also trigger
  this check. A limited view or a symmetric room can conceal a move.
  Keep the base stopped during relocation. After a lift or tow, call `load_map` with
  the saved map's name. A successful reload clears the estimate even for the same name.
  Check that `get_map_state` reports `localized` as false and a new
  `map_load_timestamp`.
  Call `set_initial_pose` with the known pose or `reinitialize_global_localization`
  to search the map. Verify the new pose against the room before resuming navigation.
- `reinitialize_global_localization` runs AMCL's global localization on the node's one
  drand48 stream, seeded once with `amcl.random_seed`, as AMCL's node seeds its stream.
  Set `amcl.max_particles` to at least 2 and `amcl.z_hit` above zero. A scan that
  gives all particles of positive weight equal likelihood leaves the search unchanged.
  Each scan starts the source timeout when it arrives, even if the lidar stamps it
  ahead of the clock. With each update, the global
  search hands the pose to the localization once its deviations lie within the search
  limits, and ends when no scan arrives within the source timeout.
- Each accepted scan publishes the updated pose or the newest estimate carried by
  odometry on `map_poses`. Each pose carries the `odometry_start_timestamp` of the
  measurements that enclose the scan and the `map_from_odometry` transform published
  on `transforms` for that scan. The pose, `map_grids` and the loaded map in
  `get_map_state` share a `map_load_timestamp`. Compare the odometry start with
  `base_states` and the map load with `map_grids` by equality. The base and mapper
  stamp these identifiers on their own wall clocks. The scan timestamp uses the
  clock of `transforms`.
  A scan the mapper refuses, such as a scan with different range limits during
  localization, refreshes neither `map_poses` nor the transform
  from `map` to `odom`. The transform starts over at the first answer after a
  `load_map` or a `start_mapping`, and at each answer whose scan's odometry start differs from
  the one before.
- `map_grids` carries the loaded map's grid at once at each `load_map`, `start_mapping`
  and `finish_mapping`, as Nav2's map server publishes a map at once when it loads one, and
  while mapping runs at most once per `mapping.map_update_interval` once its scans changed.
  The grid of a new map before its first scan has no extent and no cell. Each grid's
  `map_load_timestamp` is the wall clock's time of its map's load: `load_map` and
  `start_mapping` each give a new one, strictly after every stamp before it, a load of the
  loaded map among them, and `finish_mapping` keeps its mapping's. It is on the wall clock
  of the machine that runs room_mapper. Nav2's map server stamps map_load_time on its
  node's clock.
- Each saved map holds its keepout and speed zones in `zones.json` in its directory, written
  whole through `mapping_core`'s `MapStore` and removed with the map; a map with no zones has
  no file. `add_zones`, `get_zones`, `remove_zones` and `clear_zones` change and give them as
  Nav2's vector object server's AddShapes, GetShapes and RemoveShapes, by name and with
  `all_objects`, change and give its shapes (nav2_map_server
  src/vo_server/vector_object_server.cpp:379-569), under the room's lock, so they run in order
  with the saves and removals of maps. `add_zones` refuses a whole call for a map that no saved
  map names, the map being built among them, and for an outline in a frame other than `map`;
  then it takes each zone on its own, keepout zones before speed zones, a list left out holding
  no zone: a name the map holds replaces that zone, of either kind, in its place, and a new
  name comes after the map's zones. A call that holds no zone changes nothing and succeeds, as
  AddShapes with no shape does. It refuses a zone whose name does not follow the rule of a map
  name, whose outline has fewer than 3 points, a number that is not finite, a z farther than
  1e-9 m from 0 or a point outside the map's extent, its closed rectangle, as
  `set_initial_pose` takes a target, and a speed zone whose speed is not above 0; the error
  reply names each refused zone by its list and place, after the zones it took are saved.
  `remove_zones` removes, in order, the zone of each name the map holds then, so a name given
  twice removes its zone once and is named at its second place, and names in its error reply
  each name it found no zone of. `clear_zones` removes the map's zones file, read or not. A
  zones file that does not read fails `add_zones`, `get_zones`, `remove_zones` and `load_map`
  with `attempt_failed`, naming the file and `clear_zones`.
- `map_grids` carries the loaded map's zones, none while mapping runs, and a change of them
  publishes the grid again at once with the timestamp and the `map_load_timestamp` of the message
  before. A change of a map that is not loaded publishes nothing.
- `get_map` gives a saved map's grid as `load_map` rebuilds it from its pose graph, which
  `mapping_core` checks equal to `map.pgm` and `map.yaml`, in `map_grids`' cell values.

The members refuse in `room_map`'s order: `start_mapping`, `set_initial_pose` and
`reinitialize_global_localization` first wait for the read of `describe_base` at the
newest odometry start, then refuse `rejected`, `precondition_failed` and
`resource_unavailable` in turn, each message naming its cause and what to do.

## License

GPL-3.0-or-later, `COPYING`. `NOTICE` names what the image ships beside the binary:
`COPYING`, `NOTICE`, `mapping_core`'s `NOTICE` as `MAPPING_CORE_NOTICE`, the BSD notices
of the code `mapping_core` translates, and Qhull's license as `QHULL_COPYING.txt`, which
`navigation_core` links through `collision_geometry`.

## Build

```sh
peppy node sync
peppy node build
```

## Tests

`cargo test` runs the unit tests and the harness tests: `tests/room_map.rs` (a map built while
a mock base drives a drawn room, saved, listed and loaded; `start_mapping`'s refusals;
commanded odometry; start_mapping before the lidar's place is known; a lookup of the lidar's
place left unanswered; a new map's grid with no cell until its first scan; each grid's
`map_load_timestamp` across loads, a mapping and a `remove_map`; a mapping that `remove_map`
ends; a lidar that a part carries; `describe_base` asked again until it answers),
`tests/refusals.rs` (each member's refusals: no map, targets no member takes, a
waiting set_initial_pose, mapping running, commanded odometry, a silent base, a
`describe_base` that does not answer after the odometry starts over, and a `describe_base`
answer the node refuses) and `tests/localization.rs` (`set_initial_pose`'s match and refusals,
a second call, no scan within the source timeout, `get_map_state`'s flags, a late scan
from the previous odometry, the pose and transform across a restart and a reload of the
same map, and a node whose timeouts lie past its clock's range) and
`tests/zones.rs` (zones added to a saved map given again after a restart and a `load_map`,
carried on `map_grids` with the timestamps of the message before, and gone with `remove_map`;
each zone `add_zones` refuses named while it takes the others; a whole call refused for a map
no saved map names, the map being built among them, and for an outline in `odom`; a zone
replaced in its place, by a later zone of its name in the same call among them; a list left
out, each alone and both, as no zone; `remove_zones` naming the names it holds no zone of;
`clear_zones` on `map_grids` and over a zones file that does not read, which fails `get_zones`
and `load_map`; and `get_map`'s cells equal to the saved `map.pgm`), on the rig of
`tests/common`.

`tests/recorded_drives.rs` runs on a developer's machine alone (`cargo test -- --ignored`):
it replays a lidar recording of Waldo's from ros_reference's recording cache through the
node's topics: the map of a loop through two rooms places the walls of the lap's last scan
within a cell of their true place, and after a restart, `load_map` and a `set_initial_pose`
0.3 m and 0.3 rad off the true pose match within a cell.
