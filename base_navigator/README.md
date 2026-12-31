# base_navigator

Drives a robot's mobile base to a pose, or through poses in their order, around what its 2-D lidars
and depth cameras see, follows a path a caller gives, plans the path of a navigation with nothing
moved, turns the base in place, and drives it straight ahead or back clear of the same, as Nav2
1.5.2's NavigateToPose, NavigateThroughPoses, FollowPath, ComputePathToPose,
ComputePathThroughPoses, Spin, DriveOnHeading and BackUp do, on navigation_core's ports of Nav2. It
implements `base_navigation` and drives the base as the writer of `drive_link`.

```text
   base_navigation: navigate_to_pose, navigate_through_poses, follow_path, compute_path,
                 |  spin, drive_on_heading, back_up, clear_grid, get_grid
                 v
   depth_stream (each camera) --> frame intake, placed by the robot's tree
   scan_stream (each lidar)   --> scan intake, placed by the robot's tree
   transforms, static_transforms --> the robot's tree        |
   drive_states (drive_link) --> odometry, mode, follow_state |
   describe_base (base_state) --> limits, footprint           v
                                            grid of the floor in odom: one occupancy
   map_grids, map_poses (room_map) --> the loaded map's grids and zones, map placed in odom
   get_map_state (room_map)        --> asked at each goal in map
          +---------------------------------------------------------------+
          |  control loop, a step every controller period on the node's   |
          |  clock: the shared endings, the goal's step, the stop, the    |
          |  release burst                     planner: a task of its own |
          +---------------------------------------------------------------+
                 |
                 v   drive_setpoints
   base (drive_link, its writer while linked): the robot's backbone
```

## What it reads

- `base_state`'s `describe_base`, read each time `drive_states` reports a new
  `odometry_start_timestamp`, the first included: the base's name, its odometry source, the
  limits along x and of the turn, and its footprint, padded by `footprint_padding_m` and inflated
  by `inflation_radius_m` and `cost_scaling_factor`. Each read logs the stop's horizons.
- `drive_link`'s `drive_states` on the `base` link: where the odometry places the robot frame in
  odom, its velocity, mode, `parts_within_footprint`, `follow_state` and `motion_epoch`.
  The report expires when either its measurement or its arrival is more than 0.5 s old
  on the node's clock. Within one motion epoch, an older report cannot replace a newer
  measurement. At the same timestamp a hold or footprint warning takes precedence.
  Each accepted goal keeps the first hold's state, pose and timestamp and remembers
  any footprint warning, even when the base resumes following and more than 0.5 s pass.
  The navigator checks reports again after publishing feedback, before it streams a command.
- Whether it has the write access to the base (`access.rs`). It comes with the link to the base
  and stays until the base's node ends or an operator frees the base with `peppy node free`.
- The sensors of the grid, one or more between two slots: the depth cameras of the `cameras`
  slot, each bound with its `camera_geometry` under the same name in the `geometry` slot, and the
  2-D lidars of the `lidars` slot. Each runs under the name its copy's fragment wrote (its instance
  id outside a copy), and no two share a name. The setup refuses slots that bind no sensor, naming
  both slots and what to bind.
- The optional `sensor_streams` link holds every simulated depth camera at its live rate
  while the navigator runs. On the first hold and after a gap, navigation waits for a
  new frame from each camera. Losing the hold ends active motion. The navigator
  releases its hold at shutdown. Cameras without this link run at their own rate.
- `sensor_mounts`' `describe_sensors`, asked until it answers: each camera must be a sensor of
  `rgbd_camera` and each lidar a sensor of `lidar_2d`, fixed to the base, its `carried_by` empty
  (camera_core's `DescribedSensors::fixed_to_the_base`). Another sensor is refused, naming why. A
  lidar is described by the frame `describe_sensors` gives it.
- Each camera's `get_depth_intrinsics`, `get_depth_to_color_extrinsics` (the `geometry` slot,
  paired by name) and `depth_stream_info`, read by camera_core's depth camera reader, asked again
  until they answer. The camera reports its `min_depth_m` and `max_depth_m`.
- `transforms` and `static_transforms` of every publisher bound to the `transforms` slot, taken
  into the robot's tree (control_core's `RobotTree`, `cache_window_s` long).
- `room_map`'s `map_grids`, `map_poses` and `get_map_state` on the `room_map` slot (`zero_or_one`),
  for a navigation, a follow_path or a compute_path whose poses are in `map` (`room_map.rs`). Each
  grid in `map` is of a load of the loaded map, its map's name and its `map_load_timestamp`; the
  newest grid is kept, the first of each load logged. A grid whose extent holds its `columns` by
  `rows` cells becomes navigation_core's saved grid; a new map's grid before its first scan, with no
  extent and no cell, builds none. A grid in another frame, with a cell off 0, 100 and 255, whose
  extent does not hold its cells, or with cells and no extent is dropped and logged. Its keepout
  and speed zones are the loaded map's zones: a zone whose outline is in another frame, has fewer
  than 3 points, a point not finite or outside the grid's closed extent, a speed zone whose speed is
  not above 0, and a zone on a grid with no extent drop the grid. A grid whose zones differ from the
  grid before it is a new generation of the zones. Each map_poses carries the map load,
  the odometry start and the transform `map_from_odometry` for that scan. The navigator checks
  that the pose and the transform from `odom` into `map` are planar and in the expected frames.
  It drops and logs invalid messages. With the slot vacant, no map is loaded.

## The grid of the floor

The grid is navigation_core's live obstacles, kept in odom: a square of `grid.side_m`, from
`grid.min_z_m` up to `max_obstacle_height_m`, in voxels of `grid.voxel_size_m`. Each depth frame
of a camera is held to the camera's alignment and frame, then placed by the tree at its header's
timestamp: the camera's frame in the robot frame, and the robot frame in odom. Each scan of a
lidar must name the frame `describe_sensors` gives the lidar, and is placed by the tree: the robot
frame in odom at the scan's first ray, its timestamp, and at its last ray, before the first for a
lidar that sweeps clockwise, and the lidar's frame in the robot frame; navigation_core places each
ray where the lidar stood at the ray's time, and the scan's own `max_range_m` bounds its rays.
Each lookup waits up to `lookup_timeout_s`. A reading the tree cannot place, and a scan naming
another frame, are dropped and logged, a lookup's with its failure kind. The grid drops each
return within the base's outline at the return's time, clears the cells under the padded
footprint where the base stood at the reading's time (a scan's first ray), and, from the returns
within `obstacle_max_range_m` of the sensor along the floor, marks a voxel between the two
obstacle heights and a drop where rays pass through the floor and reach below
`max_step_down_m`. At least three such crossings in one frame must outnumber short rays
and returns in the cell at or above the step limit combined. Deep returns through a
confirmed crossing also mark the wall or bottom they hit. An upper wall below a
visible rim can mark an opening when the camera sees no landing. This can also
stop the base at a shallow trench with a hidden bottom. The grid follows the wall
through adjacent cells with measured support. The navigation_core README gives
the voting rules. A level lidar sees no drop. A camera needs a view of the floor
beyond the bumper.

A forward camera can lose sight of a low obstacle as it approaches. The grid retains
obstacles below the camera within one voxel of its minimum depth when three adjacent
columns each see them in at least three of the bottom five rows. A strip cut off by a
side of the image gets one voxel of margin on that side. If a strip of visible
floor or low obstacle a voxel across loses depth readings, forward motion stops with
`blocked`. The base can still detour around a low obstacle that disappears at the
near limit while the grid retains it and the image still supplies points.
After a stop, check the path and the camera, then send a new goal once the view clears.
An empty first image gives no evidence of a lost surface. The camera must cover the
moving footprint, including the corners as the base turns.

Check the smallest opening the camera can see. On a straight approach to a trench, a
ray angled down by θ travels `max_step_down_m / tan(θ)` along the floor to descend
from floor height to the step limit. A nearer wall cuts the ray short. On level ground,
the Botshare simulation's 640 by 400 base camera points 10 degrees up. Its lowest row
looks about 22 degrees down. At the 0.15 m limit, a trench 0.30 m across can hide
its bottom at every distance. Verify coverage and stopping distance with the actual
sensor geometry, including the blind area below each camera.

The grid answers one occupancy query, the cost grid of what the sensors have seen, inflated for
the padded footprint, built once per change: the planner, the collision test, the sweeps and the
slowing read it. Before checking a command, the navigator scales its linear and angular speeds
together to fit the velocity limits in `describe_base`. This keeps the turn radius the controller
checked. The stop (navigation_core's port of Nav2's collision monitor) slows every command
over the larger of `time_before_collision_s` and the sum of `source_timeout_s` and the time the
base takes to rest from its fastest velocity, checking the padded footprint at each projected
step against each sensor's newest points, as Nav2's collision monitor checks a source's points,
and against the cost grid along its outline, a corner off the grid counting as occupied, as Nav2's
controller costs a footprint. A sensor is silent until a reading enters the grid. Its newest
reading expires when either its header timestamp or its arrival is older than
`source_timeout_s` on the node's clock. A scan's timestamp belongs to ray 0 in either
sweep direction. Within one odometry run each sensor's timestamp must advance before
its reading can change the grid or the stop's points. The tree must place a reading before
it enters the grid. The navigator records the odometry start when a reading arrives
and checks it again at insertion. Each lookup of the robot pose needs the direct
`odom` to `base_footprint` transform with that start, including both ends of a scan.
The frame and every ray of a scan must be at or after the first `drive_states`
measurement the navigator receives for that start.

The grid empties when the odometry starts over and is built again around odom's origin for the
footprint read then. An explicit clear_grid removes confirmed drops and retained near obstacles.
A false drop or a moved obstacle can require a manual clear. While a goal runs, and while the release burst after it
streams, the grid rolls with the base, as Nav2's local costmap rolls: it centers on the base when
the goal is accepted and with each reading, on where the base stood at the reading's time (a scan's
first ray), keeping what the square still holds. A goal that runs in odom has its end, and each
pose of its request, inside the grid centered on the base when it is accepted.

## A goal

The navigator checks a goal in base_navigation's order (`admission.rs`). It waits up to
`source_timeout_s` for describe_base's read of the newest odometry start. If the drive_states
used to admit a goal, compute_path or get_grid report a different start from that read, the
navigator refuses it with `resource_unavailable`. Send it again to use the new odometry.

The navigator checks the goal's values, including an empty list of poses. A navigate_to_pose has
one pose, its target. The navigator refuses poses in `map` with `not_localized` while the
`room_map` slot is vacant and while get_map_state gives no answer within `source_timeout_s` on the
node's clock, as base_navigation reads no node serving room_map as no map loaded; with `rejected`
for a pose outside the loaded map's extent or on a map with no extent yet; with `not_localized`
while no map is loaded or the base is not localized; with `precondition_failed` while room_map's
set_initial_pose waits; and with `not_localized` when, within `source_timeout_s` of get_map_state's
answer, there is no matching grid or no fresh map_poses reporting the base localized in the current
odometry after get_map_state was asked. Both must match the map name and `map_load_timestamp` in
that answer. The pose's timestamp and arrival must each be within `source_timeout_s` at admission
and while the goal runs. A localized pose that arrives early waits for its timestamp. The navigator
holds only the next such pose and drops it when a current pose supersedes it or the clock steps
back. A pose more than `source_timeout_s` ahead expires before it can be used. A report of lost
localization takes effect immediately, even if its timestamp is ahead. An observed loss of
localization, silence beyond the timeout, change of map load or backward step of the clock
interrupts a map request. Even if the mapper recovers before the next control step or the planner
returns, that request fails with `not_localized`. A new request can use the recovered placement. An
early loss counts at arrival. Recovery requires a later measurement in the same map load. A
localized pose cannot replace a newer measurement in that odometry. Each `not_localized` names
load_map, then set_initial_pose or reinitialize_global_localization. Poses in another frame are
placed in odom by the tree at the goal's timestamp, refused with the lookup's kind, then with
`rejected` for a pose outside the grid of the floor centered on the base. Then expiry of
drive_states, base_silence and each silent sensor; the write access to the base; base_mode,
parts_within_footprint, fleet_hold, robot_stop and follower_goal. When `parts_within_footprint` is false,
call `robot.move_to_home` and wait for `drive_states` to report containment before retrying.
A goal refused for fleet_hold
says that the stack is halted, or the base's node has no fleet listing: `peppy stack list` tells
which. A check that several poses fail names the first of them, `poses[i]` by its place in the list
as sent. A compute_path is a request and moves no base: it is checked in the same order up to and
including the silences, and the write access, base_mode, parts_within_footprint, fleet_hold,
robot_stop and follower_goal do not refuse it.

A motion goal requires a clear fleet listing from the daemon's `robot_leases.changes` and
a nonzero `motion_epoch` from the base. A halt, loss of the listing or change of epoch during
admission refuses the goal. Once admitted, the goal ends on any of these events, even if the
fleet clears between two reports or a delayed report repeats the previous epoch. A new
odometry start still fails the goal with `resource_unavailable`. A new goal is required after
a halt. Every velocity carries the epoch of the report used to decide it.
A backward tick wakes the control loop. When the clock crosses a step boundary
backward, the loop runs on the new timeline and restarts any release burst there.

A new goal replaces the goal in flight, which ends cancelled at once: by its caller's cancel when
one came, its result where the newest drive_states placed the robot frame, and otherwise with its
result where the robot frame stood at the newest drive_states when the new goal was accepted. Each
step ends the goal in flight by the first of its endings (`control.rs`'s `Cause`), in this order:
the caller's cancel, its result where the newest drive_states placed the robot frame; a
follow_state other than following, fleet_hold, robot_stop and follower_goal cancelling it with the
result where drive_states first reported it, base_mode and base_silence failing it; the odometry
starting over; an expired drive_states report; the loss of the write access to the base; a silent
sensor; a limb outside the footprint; the passing of the goal's `timeout_s`; the `not_localized` of
a navigation or a follow_path in `map`, its map changed (the newest map_grids is of another map or
another load, a load_map or a start_mapping, or the newest map_poses of its odometry names another
load), its base not localized in it, or no map_poses of its odometry within `source_timeout_s`, as
after a remove_map, which publishes no grid; the goal's completion at its end, its result where the
newest drive_states placed the robot frame; then every other failure. After each ending, completed,
cancelled or failed, while the navigator's stream is live and the base follows it, the navigator
streams its release burst, zero velocity for 0.25 s and at least 3 setpoints (control_core's
`release_burst`), then nothing. A hold ends the burst even if the base resumes following between
steps. The next goal's first setpoint also ends the burst.

### A navigation

A navigation runs in tries (`drive.rs`). A try plans with Smac 2D on its own task (`planning.rs`),
so a plan still running delays no controller step, or keeps the path it has, and follows it
(`following.rs`), planning again at `replan_rate_hz`. It keeps the path as Nav2's trees keep theirs
(navigation_core's `kept_path`: IsGoalNearby, TruncatePathLocal and ValidatePath): while the path
from its pose nearest the base, searched within `near_goal_search_distance_m` along the path from
the pose found at the decision before, or from the first pose of a new path, is shorter than
`near_goal_distance_m`, and no pose from the path's pose nearest the base over the whole path, the
last of equally near poses, to the goal is in collision or has a blocked padded outline.

For a requested goal heading, the planner and the kept path check sample the turn from
the approach direction. They take that direction from the last path pose at least one
padded footprint radius from the goal. When the grid covers a blocked turn, the planner
looks for a clear approach with room to turn earlier. It checks the straights and turns
against the grid and keeps the original path if it finds no such approach.

Before sending a nonzero follow command, the navigator checks the next path poses within
one padded footprint diameter of the base. A lethal cell at a pose center stops the command
and triggers a replan. Within that distance of the goal it also checks for a blocked final
turn once the single-goal planning period has elapsed. The controller can issue its checked command on the
step that requests a new approach. It commands zero while the plan is still pending and
the turn remains blocked.

The feedback's `distance_remaining_m` runs along the path from the first pose of its segment nearest the
base, searched within `feedback_search_window_m` along the path from the segment found before, as
Nav2's navigators measure it (navigation_core's `PathProgress`); with no path it is the straight
distance to the goal, where Nav2's navigators give none. Both searches take a distance of 0 or more,
as every distance of the navigator does, where Nav2 reads a negative `max_robot_pose_search_dist` as
a search of the whole path at each tick and a negative `search_window` as a search that stops before
its first segment. The follow is navigation_core's `controller_server::Follow`, whose cycle runs in
Nav2's controller server's order: the path handler, the goal checker, the progress checker, then
regulated pure pursuit (nav2_controller src/controller_server.cpp:565-575, :738-791). A follow fails
when the base makes no progress, and when the controller gives no valid command: with a
`failure_tolerance_s` of 0 at the first step with none, and above 0 once none has been valid for
longer than the tolerance; until then a step with none commands zero velocity. The grid that judges
a pose is the live floor grid. For a path in map, an outline extending past that grid is checked
on the plan's map with the latest zones. The visible part of the outline's bounding box is also
checked for lethal cells on the live grid. Nav2's ValidatePath judges the path left on
the planner's global costmap, whose static layer takes each new map at its next update
(nav2_costmap_2d plugins/static_layer.cpp:301-316, :380-382); the navigator judges on a newer grid
in map once a plan that finds a path has run on it. A plan the planner refuses leaves the navigation
no path to keep, as Nav2's ComputePathToPose leaves an empty path. A refresh keeps the
existing grid. A retry waits for a fresh reading from each sensor. A ray through a
vacated cell can clear it. Turning away from a box leaves its cells occupied.
The refresh recovery checks the path on the next step. A valid path near the
goal can still be followed. A new plan waits for the readings.
Initial planning sends no command. A step that leaves a follow or a turn for a refresh or
a plan commands zero velocity unless the next motion supplies a command on that step.
A plan that finds no path and a follow that fails each get one retry after fresh readings. While a
follow's retry waits, its replanning runs on, as Nav2's ComputePathToPose runs on while FollowPath
retries: a path a plan finds becomes the retry's, and after a refusal the retry has none and fails,
as Nav2's controller server refuses an empty path. A failed follow or a plan that finds no path
can start recovery. A planner that cannot run ends navigation with `attempt_failed`. The recoveries run
(`recovery.rs`): a refresh, a turn of `recoveries.turn_angle_rad`, a wait of `recoveries.wait_s`
streaming zero velocity, and a back-up of `recoveries.back_up_distance_m`, each once; after the
back-up the navigation fails, `blocked` or `no_path`. The navigation completes at the step the goal
checker finds the goal reached.

A navigate_through_poses is the same navigation with one pose or more (navigation_core's `Goals`),
the last its goal. Each plan passes the poses left in their order (navigation_core's
`plan_through`): a leg from the base to the first and a leg from each to the next, joined as Nav2's
planner server joins them, and a plan that fails names the pose of its leg, `poses[i]`. At each step
at which it asks for a plan and at each step while that plan runs, the navigation drops the first
pose while it lies within `through_poses.passed_radius_m` of the base and a pose after it is left,
and stops at the first that lies farther, as Nav2's through-poses tree ticks RemovePassedGoals ahead
of ComputePathThroughPoses. A dropped pose makes the navigation plan at its next decision whether to
plan, whatever the path left, as the tree's GlobalUpdatedGoal fails its keep rule, and the
navigation plans again at `through_poses.replan_rate_hz`. While the navigation keeps its path it
asks for no plan and drops no pose: a pose the base passes then stays in the goal, the next plan
leads to it, and the feedback's `poses_remaining` counts the poses left at the newest drop. A
navigate_to_pose is the navigation of one pose, which no step drops.

### A path

A compute_path (`compute.rs`) is checked as a navigate_through_poses is, up to and including the
silences, its `start`, when given, as one more pose, and is planned on a task of its own, beside the
goal in flight, which it does not replace. One request plans at a time and one waits, as Nav2's
planner server holds the goals of its action (nav2_ros_common
include/nav2_ros_common/simple_action_server.hpp:221-257, `handle_accepted`, and :288-294, `work`):
a request accepted while another plans waits, and plans once the plan of the one before it has ended
(nav2_planner src/planner_server.cpp:386); one accepted while another waits replaces the waiting
one, which ends cancelled, with a path of no pose and a reason that names the newer request, as a
goal that a new goal replaces ends, where Nav2 terminates the replaced goal
(simple_action_server.hpp:229-234), aborting it with an empty result (:646). It plans with the
navigation's planner (`planning.rs`), from its `start`, or with none from where the base stood at
the drive_states of the acceptance, through its poses, on a copy of what the grid of the floor holds
on the square of `grid.side_m` centered on the base there as its plan starts; a request in `map`
plans as a navigation in map does, with that copy's obstacles. It moves no base and leaves the grid
where it stands. Its result is the path's poses in the frame it runs in, `map` or `odom`, and the
path's length. A plan the planner refuses fails the request with the plan's kind, naming the pose.
Before it answers, a request fails with `resource_unavailable` when the base's odometry started
over, and one in `map` with `not_localized` when the base stopped being localized or the loaded map
changed. A cancel ends it cancelled at once, with a path of no pose; the search of a cancelled
request that plans ends at its next check of the cancel, once every
`planner.terminal_checking_interval` iterations (Smac 2D's, nav2_smac_planner
include/nav2_smac_planner/a_star_impl.hpp:386-387), and the waiting request then plans. A cancel
ends only the request it names, where Nav2's planner server, while a goal waits, reads that goal's
cancel as the running goal's (simple_action_server.hpp:473-489). A navigation's plan that its
navigation forgets as it ends is cancelled the same way, as Nav2's tree halts
ComputePathThroughPoses when its navigation ends, which cancels the node's goal (nav2_behavior_tree
include/nav2_behavior_tree/bt_action_node.hpp:398-399); where a new navigation replaces a running
one, Nav2's tree, preempted, lets the running plan's search run on and takes its path, and here the
new navigation plans afresh.

A follow_path follows its poses as its path (`following.rs`'s `PathFollow`) with the navigation's
follow, in Nav2's controller server's order, and with no plan, no retry and no recovery, as Nav2's
controller server holds none. A follow that fails ends the goal `blocked`; where the follow steered
in a gap between two poses wider than the pose spacing, the smaller of
`controller.min_lookahead_dist_m` and `path_length_tolerance_m`, the message names the two poses and
the gap: from the pose the path handler found nearest the base to the next. Its feedback's
`distance_remaining_m` is the `remaining_path_length` of the tracking feedback of Nav2's controller
server (nav2_controller src/controller_server.cpp:798 and :812-843): the path's length from the
first pose of its segment nearest the base, searched within `search_window_m`, the server's
`search_window`, along the path from the segment found before, and 0 on a path of one pose, for
which the server gives no tracking feedback. `search_window_m` takes 0 or more, as `feedback_search_window_m` does. A path
whose pose nearest the base, among the poses within the path handler's search distance along the
path, lies outside the grid of the floor at the first step fails `attempt_failed`, as Nav2's
FollowPath aborts with INVALID_PATH at its first cycle (nav2_controller
plugins/feasible_path_handler.cpp:250, src/controller_server.cpp:629-636), and so does a base or a
path that leaves the grid at a later step. The goal completes at the step the goal checker finds its
last pose reached. A goal in `map` steps as a navigation in map does: on the grid of the floor,
which holds what the sensors see alone, its feedback and its result in `map`.

A navigation whose target is in `map` runs in `map`: its target, its path and its feedback and
result are in `map`, where the newest map_poses of the base's odometry places map in odom at each
step. Each plan runs, as Nav2's global cost map composes its layers, on the loaded map's newest grid
padded with unknown cells out to the extent the goal was admitted against, a point on the extent's
far edge in its last cell, the grid of the floor's obstacles projected onto it, inflated, composed
on the planner's task; while the map's newest grid has no cell, the static layer is unknown. It
follows, stops and turns on the grid of the floor, which holds what the sensors see alone, as Nav2's
local costmap holds no static layer (nav2_bringup params/nav2_params.yaml:251) where its global
costmap holds one (:305), and places its path in odom where it reads that grid; the plans after
clear_grid and the refresh recovery keep the map's cells.

### The zones

A goal in `map`, a navigation, a navigate_through_poses or a follow_path, and a compute_path in
`map` hold the loaded map's zones (`zones.rs`), as Nav2's keepout filter and speed filter in its
absolute mode hold their masks (navigation_core's `filters`). Each zone is drawn on the plan's
lattice in map, as Nav2's vector object server fills a polygon: a cell is the zone's when its
center lies inside the outline; the lattice holds the closed extent, so a point on the extent's far
edge stays on the mask.

- A plan in map composes its layers, then runs the keepout filter over every cell, as Nav2's layered
  cost map runs its filters after the inflation (nav2_costmap_2d src/layered_costmap.cpp:203-250): a
  keepout cell takes the lethal cost where that cost is higher than its own, or the lethal override
  cost while `keepout_filter.override_lethal_cost` holds and the robot frame's origin stands in a
  keepout cell. So a goal in a zone fails `unreachable`, a base in one `start_in_collision` with the
  override off, and with it on the base plans its way out.
- A goal in map follows, turns and backs up on a copy of the grid of the floor with the keepout
  cells written in, each cell's center placed in map by the newest map_poses, as the keepout filter
  places a cost map in another frame (keepout_filter.cpp:274-276, :366-373). The copy, the override
  and the speed limit are rebuilt at a step when the grid of the floor changed (a reading, a
  recentering or a clearing), the zones' generation did or the plan's lattice did, as Nav2's filters
  run at each update of their cost map. The grid of the floor itself, which the stop reads, holds no
  zone, and clear_grid leaves the zones.
- A kept path's poses past the grid of the floor are judged on the grid its plan composed, with the
  newest zones' keepout filter run over it, as Nav2's ValidatePath reads the live global cost map.
- The speed filter gives the limit of the speed zone under the robot frame's origin, none outside
  every zone, and with `speed_filter.enable_path_lookahead` the lowest along the path ahead within
  the distance in which `max_decel_m_s2` stops the base from its measured speed, held within
  `min_lookahead_m` and `max_lookahead_m` (speed_filter.cpp:251-471). It looks along each path the
  navigation takes from its plans, as Nav2's filter takes each path its planner server publishes; a
  follow_path, which plans nothing, reads the limit under the origin. The measured speed is the
  magnitude of drive_states' linear velocity along x averaged over the drive_states of the newest
  0.3 s, as Nav2's speed filter reads its odometry smoother. The controller's fastest forward speed
  is the limit, at most the goal's own speed, as regulated pure pursuit's `setSpeedLimit` takes an
  absolute limit; the back-up of a recovery keeps to the goal's max_speed_m_s alone.

A goal or a compute_path in odom or the robot frame, a spin, a drive_on_heading and a back_up hold
no zone. The two filters' values, refused at the setup when out of range where Nav2 warns and
clamps, are `keepout_filter` and `speed_filter` in `peppy.json5`.

### get_grid

get_grid gives the cost grid a plan in its frame reads at the time of the answer, stamped on the
node's clock with that time, as Nav2's GetCostmap stamps its cost map (src/costmap_2d_publisher.cpp:
292-301). In `map`, after the checks of a navigation in map with no pose, the plan's lattice with
the loaded map's cells, the grid of the floor's obstacles, the inflation and the keepout cells; in
any other frame, placed in odom at the latest time or refused with the lookup's kind, the grid of
the floor on the square centered on the base, as a compute_path in odom plans on it. The grid is
built on the service's task, off the control loop. A grid the navigator cannot build gets an error
reply with `attempt_failed`, the message naming the cause.

### The moves

A spin, drive_on_heading and back_up share the rate and speed laws of Nav2's Spin and
DriveOnHeading with the navigation recoveries (`moves.rs`, `recovery.rs`). A turn
commands the rate from which describe_base's angular deceleration brings the base to rest at the
end of the turn, between the slowest turn rate and the base's limit. A straight drive commands its
speed held within one step's change by describe_base's acceleration and deceleration along x of
its last command, slowed to the speed from which that deceleration brings the base to rest at its
distance, raised to the slowest speed, and at most the base's limit. Each step sweeps the padded
footprint ahead up to `simulate_ahead_time_s`. A sweep that meets an occupied cell fails the move
with `blocked`, and `timeout_s` passing first with `timeout`. The move completes at the step the
odometry measures the whole turn or distance in the requested direction. Motion against that
direction reduces progress. For a straight drive, progress is the displacement along the
requested axis at the start. Sideways motion contributes nothing. Straight-drive feedback
reports zero while progress is negative.

Before any turn in place, including a path follower's turn toward a goal or path, the
navigator commands zero until measured translation is within describe_base's rest thresholds.
A straight drive that starts while the base is turning commands zero first. Once the measured
turn rate reaches its rest threshold, the drive takes its starting pose and checks its end
against the grid again. An end outside that square fails the drive with `rejected`.
The timeout includes braking.

## Clocks

Every time the node reads is its instance's bound clock, the simulation clock in a simulation
(control_core's `NodeClock`): the steps of the control loop, the arrivals of drive_states and of
each sensor's readings, the waits of the tree's lookups and of the admission, and every timeout.
The navigator stamps each setpoint it streams on `drive_link` with its step's time on that
clock, the clock of transforms. Each nonzero command expires 0.5 s after that step. The
base counts the 0.5 s of the stream from receipt.

## Parameters

Each parameter is described in `peppy.json5`. `tests/parameters.json` holds the values the unit
tests and the harness tests run; the launcher's fragment holds Nav2's defaults, each cited.

## Tests

Each module's unit tests run on simulated clocks or on times they set: the admission's order of
checks, the first pose of a list that fails a check, a compute_path's admission under the holds and
its refusals' words, the shared endings and the release burst, the tries and recoveries of a
navigation with plans run in the test, the kept path's checked poses and its near-goal search on a
path out and back, the feedback along the path, the search window each route's feedback reads, a
follow_path of one pose, the drop of passed poses and the plan it forces, the follow of a caller's
path and each of its endings, the words of a plan's failures for a goal and for a request, the copy
of the grid a compute_path plans on and each of its endings, the compute_path that runs, the one
that waits and the one that replaces it, a plan that is cancelled, the gated planner, the lockstep's
start gate and the order of its reports, the turns, the straight drives and the moves, the follow,
the grid's marks, clearing and centering, the sensors' pairing and refusals, a depth frame and a
scan placed by the tree (a scan swept while the base turns, clockwise and counterclockwise),
describe_base's parse and wait, a map's grids and zones and their generations, the placement of
map_poses across odometry restarts, clock resets and map reloads, the plan's lattice,
the map checks over drawn states, the filtered copy of the grid of the floor, its override and its rebuilds,
the speed limit under the base and along the path ahead, the measured speed, the stamps it keeps and
its clearing at a start of the odometry, the kept path's map with the zones built once and only for
a pose off the floor, get_grid's failure kinds and its costs cell for cell with the planner's, and
the filters' values refused at the setup.

The harness tests (`tests/navigator.rs`) boot the node in-process through `setup_with` on a
simulated clock the test ticks, against a mock base of drive_link that commands each setpoint
through base_state's limiter and reports drive_states with the transform odom to base_footprint, the
robot's sensors and their fixed frames, describe_base, depth cameras that render boxes, tables,
drops and the base's own deck, from a body that can rest tilted, and 2-D lidars, bound when a test
asks, whose rays each render the boxes from where the base stood at the ray's time. The rig steps in
lock with the node through the node's lockstep: each step publishes the step's drive_states, frames
and scans, waits until the node took each and until each plan the node asked for ended, ticks the
clock, and waits until the node's control loop ran that step and, when the step streams a setpoint,
until that setpoint arrived. The step after the one that asked for a plan so takes the plan's
outcome; a plan a test holds is waited for once the test released it. A goal the node accepts starts
at the rig's next step once the rig has seen the acceptance; while a goal runs, the rig reads the
goal's feedback of that step or the end of its feedback, and it keeps each setpoint by its stamp. A
reading placed by a transform the rig has not published yet lands on whichever step it lands on, and
each test asserts what holds either way. They cover the refusals in base_navigation's order, the
drives around what the cameras see, a grid read from a lidar alone, its silence, its dropped scans
and its refusal when a part carries it, the marks of a tilted base beside a drop, the recoveries, a
plan held while the controller and the stop step, the replacement, the cancels and the holds, the
release burst, the order of endings within a step, the silences, the odometry's start-over, the
rolling grid, the moves, a clock that lags the messages or leaps, and, against a fake room_map that
gives maps of boxes, a map_poses after each report of the base and get_map_state's answer as the
test sets them, the navigations in map: their refusals, drives to places in a map turned in the
world, past the grid of the floor, around a wall only the map holds and a box only the lidar sees,
the stop and a recovery turn on map-only cells, a start in collision with a map cell, a goal
admitted on a late map_poses and after an odometry restart, and the endings of a load_map, a load of
the loaded map, a start_mapping, a remove_map and scans that stop matching, and the finish_mapping
that leaves the navigation running. For navigate_through_poses, compute_path and follow_path they
cover a follow of a computed path that measures as a navigation's first path, to the bit, for one
pose and for several; a computed path's start, end, frame, timestamp and length, its answer beside a
running navigation and a robot stop, a second request that waits for the first plan's end, a third
that replaces the waiting one, a cancel of the running one whose search ends at the cancel and that
hands its turn on, its plan failures, its refusals and its endings before it answers; the poses a
navigation through poses drops and counts, its failures naming a pose by its place, its retries and
recoveries, its speed cap and its rest at the last pose alone, and the out-and-back route, out to a
pose and back, where the base turns back short of the far pose as Nav2's path handler does; a
follow_path to its last pose, from the pose nearest the base, at the pose spacing and past it, into
a box and from a base in collision, in map, and its endings; and each member's refusals of an empty
list, a pose off the grid, a pose that is not finite and poses in map with no map loaded. For the
zones they cover a goal in a keepout zone, a navigation through poses with a pose in one and a plan
through poses around one, a base in one with the override on and off, a zone added during a
navigation, one removed during a navigation and one removed before a compute_path, clear_grid that
leaves them, a navigation in odom and one in the robot frame across a zone's place, a follow_path in
map through a zone, a kept path the newest zones block past the grid of the floor, a waiting
compute_path that decides the override where the base stands at its plan, a speed zone's limit on
the setpoints of a navigation and of a follow_path, the base slowed before a speed zone with the
path lookahead on, and get_grid in map and in odom and its refusals.
