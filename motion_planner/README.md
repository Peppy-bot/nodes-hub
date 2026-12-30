# motion_planner

Plans joint paths for the arms of a robot, one or together, around what its depth camera sees
and the objects of its planning scene. The node keeps a voxel map of the camera's depth
frames in the robot frame and a planning scene of collision objects, objects attached to
an arm's grasp link and pairs allowed to touch, as MoveIt's planning scene holds them; it
plans the arms' path with OMPL, keeping a clearance from the map, the objects, the
robot's own body and between the arms, computes straight lines of a link by inverse
kinematics, and checks paths from other sources the same way. Space the camera has not
seen counts free, or, as an option, occupied but where the robot itself shows it clear
(Unseen space).
It implements `motion_planning:v1` and moves nothing: a caller runs a plan with
limb_motion's `execute_joint_path`, passing every arm of the answer and each arm's
`start_joint_positions` as its `expected_start_joint_positions`.

```text
 backbone: limb_states ---------> joint history ---+--> cut-out of the robot
 tree: transforms                     (2 s)        |    and of the objects
   --> the frame each depth frame names, at its stamp
 camera:   depth_stream, geometry --> depth points +--> voxel map (robot frame)
 apply_collision_objects, apply_attached_collision_object,  |
 set_allowed_collision --> planning scene ------------------+
                                                          |
 tree: transforms --> each goal, request and object, at its timestamp
 plan_joint_path --> start --> OMPL, goal samples (IK) -----> rounded path check
 plan_cartesian_path --> start --> a step at a time (IK) ---> rounded path check
 check_joint_path --> start, waypoints ----------------------> rounded path check
                                                          |
                          <-- waypoints and grasp poses, or clear, map_stamp
```

## The robot

The node plans for the robot its identity describes: it asks `robot_identity` of the
instance its `identity` slot binds for the model's name (`get_identity`, waiting up to 5 s)
and its description (`get_description`: the URDF, the SRDF and the collision meshes, waiting
up to 10 s) until both answer, the next ask a second after a failure, since the robot's
initializer may start after it, and then starts and serves. The description gives:

- each arm: an SRDF group of one chain whose tip is an end effector's parent link, by the
  group's name, its limb name; its gripper, the end effector's group, by its name; and its
  joints in limb_state's order, with the URDF's limits, which limb_motion enforces;
- the grasp point's pose, at the end of the arm's chain from its base link to the grasp
  link, where limb_state reports it;
- the links: every link the arm's first joint moves, its gripper's included; the
  gripper's links, which a held object may touch: every link the arm's last joint moves
  that has collision geometry; the grasp link and its frame's axes: the approach axis is
  the grasp link's `+z`, and the closing axis the axis a sliding finger moves along, or
  the approach axis crossed with the axis a turning finger turns on, as the positive axis
  of the grasp frame it lies along;
- the body around the arms, the links with collision geometry that fixed joints alone join
  to the URDF's root, and the robot's self-collision model, which checks every pair of
  bodies but those whose collisions the SRDF disables.

The planner's libraries fix an arm's joint count and the robot's arm count when they
compile: it plans for one or two arms of five, six or seven joints. A description it cannot
read or plan for, or collision meshes it cannot write, ends the node with an error that
names the cause: a URDF or SRDF that does not parse, no arm, arms of different joint
counts, a shape outside those, an arm whose base a moving joint carries, a gripper finger
that carries another moving link, a gripper that moves no finger, or a gripper that closes
along no axis of its grasp frame.

At the OpenArm launcher's 20 mm self clearance, both OpenArm models can plan from Home
to Ready and back with their grippers open or closed.

An SO-101 has one arm, folded onto itself as it rests: its links touch in its self model, so
a plan from there is refused, `start_in_collision`, the message saying to move the arms to
the home posture with `move_to_home`, which stands out of contact, and plan from there.
Its launchers leave `camera` and `geometry` vacant and bind `transforms` to the initializer
and backbone.

Five joints hold few orientations at a position, so a goal of the grasp point, or of a link
every joint moves, on an arm of fewer than six joints is sampled by these options:

- A goal of a position alone descends on the position alone, as MoveIt's KDL solver does under
  its `position_only_ik` option.
- A goal of an orientation alone descends on the orientation alone, and the goal's
  constraints decide on each end it offers.
- A goal of a position and an orientation departs from MoveIt, whose sampler offers converged
  ends alone: a descent weighs the orientation's rows at 0.01, and the goal's constraints
  decide on each end it offers. On 100 goals at 1 mm in `motion_planning_core`'s
  `five_joints` tests, it meets all 100 tilted 0.05 rad and held within 0.1 rad,
  and all 100 held at 0.02 rad. Of 100 goals turned 0.8 rad about the x axis held
  within 0.1 rad, it meets all 100 with that axis free and 6 with no axis free.
- A Cartesian path solves each step as on any chain: it ends where five joints cannot keep
  the precision, a line across the arm's plane holding an orientation among them.

A pose `move_arm` refuses for its orientation plans here, with the slack named in
`tolerance_rad` or `free_axis`.

`describe_arms` answers all of it.

## The map

- The node holds the robot's tree from the `transforms` and `static_transforms` of every
  publisher bound to its `transforms` slot, each moving transform's stamps within
  `cache_window_s`, and places each depth frame by the frame its header names, the
  camera's color optical frame, at the frame's stamp, as Nav2's costmap layers and
  MoveIt's octomap updater place a cloud by the frame of its header: the camera's depth
  optical frame stands where the lookup puts that frame in the robot frame, the root link
  of the robot's description, moved by the camera's own
  `get_depth_to_color_extrinsics`. A camera on the body and one an arm carries are placed
  alike. The depth frames, the lens and the depth model come from the camera the launcher
  binds to the `camera` and `geometry` slots. A frame whose header names another frame
  than the one `get_depth_to_color_extrinsics` gives, or another alignment than the
  geometry describes, is skipped, and the camera is asked to describe itself again.
- A frame waits up to `lookup_timeout_s` on the planner's clock, the simulation clock in
  a simulation, for the tree to place its frame at its stamp, as tf2's message filter
  holds a message; a newer frame that arrives while it waits takes its place, and a frame
  whose wait runs out is skipped and logged with the lookup's failure kind, such as
  `unknown_frame` for a frame the tree does not hold, the refusal of a plan or a check
  naming it. A clock that goes back drops the stamps of every moving transform of the
  tree.
- The robot and the planning scene's objects are drawn into the camera's image at each
  frame, as MoveIt's mesh filter draws them for its depth image updater: each arm's
  collision meshes at the joint positions, and its fingers' at the gripper's opening, it
  stood at when the camera took it, read from a history of `limb_states` that spans 2 s
  and interpolated at the frame's stamp, and the body's fixed around them; each object an
  arm holds where its grasp link stood at the frame's stamp, and every other object where
  it stood in the robot frame at that stamp, placed from the root of its frame's chain,
  where the node holds it (a frame whose objects the tree cannot place then is skipped).
  Each vertex of each mesh moves out along its normal by `padding_offset_m` plus
  `padding_scale` times 0.125 / (525 * 0.075) times the square of its depth (m), so a
  box's faces move out by that over the square root of 3. The filter draws each mesh
  both padded and unpadded, using the triangles that face the camera. A convex mesh
  that holds the camera shows it no face. The near plane is `min_depth_m` minus
  `padding_offset_m`, at least 1 cm from the lens. Both drawings project faces from
  1% of that distance to the far plane, `max_depth_m`, and hold depths closer than
  the near plane at that plane.
- Each pixel keeps padding close to the lens separate. A padded face counts as close
  where its depth before clamping is strictly below the near plane plus the smaller
  of `padding_offset_m` and `shadow_threshold_m`. Its cutout extends from its clamped
  depth through `shadow_threshold_m` behind it. These intervals overlap, so the filter
  keeps their combined span. The nearest other face, including any unpadded face,
  sets the depth that casts a shadow. With no such face that depth is the far plane.
- The filter caps each reading at the far plane and applies these rules in order.
  - A reading at or short of the near plane, or more than `shadow_threshold_m` behind
    the face that casts a shadow, marks and clears nothing.
  - For any remaining reading beyond `max_range_m` from the sensor, the ray clears
    up to that range and marks nothing. This applies to both cutouts and hits.
  - A reading in the close padding's span, on or behind that face, or at the far
    plane is cut out. Its voxel takes the lowest log-odds and reads free even if
    another reading of the same frame hits it. Its ray clears the space before it.
  - Any other reading marks its voxel occupied and its ray clears the space before it.
- Adding, moving or attaching an object clears every voxel it intersects where it then
  stands: a call of `apply_collision_objects` clears where it leaves each object it adds
  or moves, and nothing for one it then removes. With `unseen_space` "occupied", it first
  makes unknown again the voxels each object it removes, moves or replaces cleared where
  it stood ([Unseen space](#unseen-space)).
- A frame waits for the joint positions at its stamp. At most two frames wait.
  Of these the map takes the latest capture whose stamp `limb_states` has reached.
  A delayed arrival cannot displace a newer capture whose joints are ready or
  interrupt its transform lookup. A stamp ahead of the joints lets an earlier
  usable capture through. While a frame waits, a refusal names it and how far
  `limb_states` lags it. A frame older than the joint history is skipped.
- The planner takes measured joint positions and gripper openings together. A
  `limb_states` sample must name each arm and gripper once and give the expected
  number of finite joint positions and one finite opening per gripper.
- A `limb_states` message stamped before the newest, as after a clock that steps back,
  restarts the history and clears the map at its stamp: the map waits on its next
  frame, a frame stamped at or before the restart marks nothing, and the frames that
  wait for joint positions on the clock before it are dropped.
- The deprojection, the history and the cut-out are `motion_planning_core`'s
  (`DepthCamera`, `JointHistory`, `RobotMeshes`, `insert_cut_out`, and the planning
  scene's `PlanningScene::riders` and `PlanningScene::standing_shapes`), so a replay of
  recorded frames, joint positions and scenes through them gives the map of each frame
  the node takes. Which frames the map takes (the rate, the wait for the joint
  positions, the cut-off of a clear) and where the fingers hang at each frame's
  openings are the node's.
- Each frame must be at least `1 / max_update_rate_hz` seconds newer than the last
  frame that updated the map. A clear or a joint clock restart resets this comparison.
  A restart also discards frames already received, including those being placed.
- A frame advances `map_stamp` only when at least one measurement updates a voxel
  in the map. A ray that only clears space counts, even at the lowest log-odds.
  All-zero frames, ignored readings and rays entirely outside the map leave the stamp
  unchanged. With a camera bound, the node refuses collision checks and plans
  that check collisions until an update after startup or a clear. If the camera
  stops, the last map remains available without an age limit. Use the result's
  `map_stamp` to tell when the camera captured the last frame the map used.
- The lens, `depth_stream_info` and each image must agree on width and height.
  A mismatch triggers a new camera description. The stream must describe `z16`
  samples with a finite positive `depth_unit` in meters.
- A frame's `align_mode` is the one the camera's `get_depth_intrinsics` and
  `get_depth_to_color_extrinsics` describe. A frame with another is skipped and the
  node asks the camera again; so does a pair of answers that name different ones. A
  frame encoded other than `z16` is skipped.
- Space the camera has not seen holds nothing. A table's underside, or what stands
  behind an object, is free to a plan.
- `clear_occupancy_map` empties the map; the planning scene stays. The frames after it
  fill it again: a frame
  the camera took at or before the newest joint positions measured at the clear marks
  nothing, however late it arrives.
- The camera slots bind as one: with `camera` and `geometry` bound, the map reads the
  camera, and `transforms` is bound too. With `camera` and `geometry` vacant the map
  stays empty, whether `transforms` is bound or not, as on a robot without a camera rig: plans and checks keep the clearance from the objects and
  the robot's own body, and answer no `map_stamp`. Any other binding leaves the map
  waiting on a camera it cannot read, and every plan and check is refused, the message
  naming the slots to bind or leave vacant.
- While the map holds no frame, a refused plan or check names what the map waits on:
  the camera's description and the call that failed or the answer that gives no lens,
  no depth model, or a `min_depth_m` below 0 or at or past `max_depth_m`, or a
  `max_depth_m` at or short of the near plane, naming its values, or a frame skipped and
  why.
- `occupancy_map` publishes the map at once, in a simulation at the clock's first tick, and
  then `occupancy_map_rate_hz` times a second on the machine's clock, whether or not it
  changed: the center of each occupied voxel in `frame`, the robot frame, the side of the
  voxels, and, while the map holds no frame of a camera it reads, what it waits on, each
  message at `timestamp`, the time of the robot frame's newest place in the robot's tree
  when the node read the map, or, where no moving transform places the robot frame, the
  time the node read it on its clock. A read waits on a frame's intake, which holds the map.

The cut-out step by step beside MoveIt's depth image updater (moveit2 2.15.2, paths
under `moveit_ros/perception`; geometric_shapes 2.3.4), and the parameters that set each
step here:

| Step | MoveIt | Here |
|---|---|---|
| Padding | Each vertex moves along its normal, weighted by the angles of its triangles, by `padding_offset` plus `padding_scale` times 0.125 / (525 * 0.075) times its depth squared (`mesh_filter/src/stereo_camera_model.cpp`, lines 51, 111 and 122-124; `mesh_filter/src/mesh_filter_base.cpp`, lines 326-328; geometric_shapes `src/shapes.cpp`, lines 511-559). A shape is drawn as its mesh, a box of 8 corners (`depth_image_octomap_updater/src/depth_image_octomap_updater.cpp`, lines 205-217; geometric_shapes `src/mesh_operations.cpp`, lines 393-438). | The same; `padding_offset_m`, `padding_scale`. |
| Drawing | The triangles that face the camera, between the near and the far clipping plane, the nearest at each pixel (`mesh_filter_base.cpp`, lines 314-337; `depth_image_octomap_updater.cpp`, line 145): each triangle clipped at the near plane (`mesh_filter/src/gl_renderer.cpp`, line 121), the faces that face away from the camera culled (`mesh_filter_base.cpp`, lines 320-321). | Both drawings use the faces toward the camera, with the parts closer than the near plane drawn on that plane. Padded depths strictly below `near + min(padding_offset_m, shadow_threshold_m)` before clamping form a separate span at each pixel. |
| Pixel | The filter labels each pixel of the depth image in place: the drawing is sampled at the pixel's center, half a pixel past its index along each axis, where the frustum's edges put it (`mesh_filter/src/gl_renderer.cpp`, lines 112-127), and the pixel's point stands on the ray of its index (`depth_image_octomap_updater.cpp`, lines 446-450). | Rectified images use MoveIt's pixel centers. With distortion, each measurement samples the drawing along the ray given by its lens. |
| Near | The near plane, the updater's `near_clipping_plane_distance` (`depth_image_octomap_updater.cpp`, line 100), "The minimum distance before lack of visibility" (MoveIt's perception tutorial, https://moveit.picknik.ai/main/doc/examples/perception_pipeline/perception_pipeline_tutorial.html). A depth no deeper than it: `NEAR_CLIP`, skipped (`stereo_camera_model.cpp`, lines 159-163; `mesh_filter_base.cpp`, lines 362-380; `mesh_filter/include/moveit/mesh_filter/mesh_filter_base.hpp`, line 76). | The near plane lies `padding_offset_m` short of the least depth the camera's depth stream reports, camera_geometry:v1's `min_depth_m`, at least 1 cm from the lens. A depth no deeper than it marks and clears nothing. |
| In front | In front of the drawn depth, short of the far plane: `BACKGROUND`, an occupied cell (`stereo_camera_model.cpp`, lines 168-170; `mesh_filter_base.hpp`, line 74; `depth_image_octomap_updater.cpp`, lines 551-558). | A reading in front of the nearest face that casts a shadow and outside the close padding's span is a hit. |
| Shadow | More than `shadow_threshold` behind the drawn depth: `SHADOW`, skipped (`stereo_camera_model.cpp`, lines 171-173; `mesh_filter_base.hpp`, line 75). | Only the nearest face outside the close padding casts a shadow. A reading more than `shadow_threshold_m` behind that face marks and clears nothing. |
| Far | The far plane, the updater's `far_clipping_plane_distance` (`depth_image_octomap_updater.cpp`, line 101), "The maximum distance before lack of visibility" (the same tutorial). At or past it, the depth taken at it (`mesh_filter_base.cpp`, lines 362-380): `FAR_CLIP`, a model cell (`stereo_camera_model.cpp`, lines 174-176; `mesh_filter_base.hpp`, line 77). | The far plane is the most depth the camera's depth stream reports, camera_geometry:v1's `max_depth_m`. A reading at or beyond it is cut out unless the shadow rule ignores it. |
| Seen | Else the label of the mesh drawn at the pixel, a model cell (`stereo_camera_model.cpp`, lines 177-179; `depth_image_octomap_updater.cpp`, lines 561-569). | Cut out, including readings in the close padding's span outside any shadow. |
| Model cells | Kept out of the occupied cells, set to the lowest log-odds, and their rays cleared (`depth_image_octomap_updater.cpp`, lines 613-615; `lazy_free_space_updater/src/lazy_free_space_updater.cpp`, lines 152-161 and 186-188). | Within `max_range_m` the same. Beyond that range both hits and cutouts clear their rays up to the range and mark nothing. |
| Values | Near 0.3 m, far 5.0 m, shadow 0.04 m, padding scale 0.0 and offset 0.02 m by default (`depth_image_octomap_updater.cpp`, lines 68-72); the near plane above 0 and nearer than the far one (`mesh_filter/src/sensor_model.cpp`, lines 59-68). | The launchers give MoveIt's padding scale. OpenArm v2's padding offset is 0.06 m, since the arm's external cables read up to 7 cm off its collision model. The guide in launchers-hub's `openarm/README.md` says how to route them. SO-101's is 0. The launchers set `shadow_threshold_m` to 0.1 m on OpenArm v2 and 0.04 m on SO-101. MoveIt's perception tutorial pairs the depth image updater with a shadow threshold of 0.2 m (moveit2_tutorials 2cdf9511, `doc/examples/perception_pipeline/config/sensors_3d.yaml`, line 19). A camera whose `min_depth_m` lies below 0 or at or past its `max_depth_m`, or whose `max_depth_m` lies at or short of the near plane, is described again a second later, and a refused plan or check names its values. |

## Unseen space

- By default (`unseen_space` "free") a voxel no ray of the camera has reached counts free,
  as MoveIt's octomap counts an unknown cell. With `unseen_space` "occupied", plans and
  checks run on a copy of the map in which such a voxel counts, by the first rule that
  takes it:
  1. free within the margin of a body of the robot measured there: its fixed body, and
     each arm's links, its fingers at the measured openings and the objects attached to
     its grasp link, through the states measured since the map was last cleared;
  2. occupied below a voxel the camera has seen occupied in its column: a seen surface
     stands solid down to the floor;
  3. free within the margin of an arm moved along its path of `known_free_joint_paths`,
     with its center in a box of `known_free_boxes`, or up to `free_above_seen_m` above the
     highest voxel the camera has seen in its column, where it saw that voxel free, or
     occupied with its center more than a voxel below the camera's origin at the newest
     frame the map took (a top face the camera looked down on, or the side of a body where
     the picture's edge cuts it off: the columns behind such a side stay unseen, so a body
     thinner than a voxel or two that rays pass around is the case this rule does not
     cover);
  4. in a column the camera has not seen down to a surface, free up to `free_above_seen_m`
     above a top face the camera looked down on, the highest voxel it saw occupied in a
     column: the highest such face of the first column within `top_under_view_m` ahead
     along the camera's forward direction that shows a surface, and of the columns on
     either side of that one, where the column lies under the camera's view at the face's
     height: past the edge of the picture nearest the point straight below the camera, and
     a voxel or more inside its other edges. The face continues back toward the robot below
     the edge of the picture. Rule 4 frees nothing below the face, which stays occupied
     unless an earlier rule frees it, such as a known-free box or path. A column beside the
     picture takes nothing, and neither does one whose first column ahead to show a
     surface, or a column beside that one, shows a surface that is no such top, or space
     seen free down to the map's floor;
  5. occupied elsewhere.

  A voxel a ray has reached keeps what it holds. The published map and
  `get_planning_scene` hold the map as the camera saw it. The band assumes open space
  above what the camera saw: over a surface at the far edge of its view, something hanging
  above the surface outside the view is not known. An underside the camera looked up at
  takes no band, and neither does an occupied top before the map has taken a frame.
  Rule 4 assumes that nothing unseen stands above the continued face in the strip it
  frees: up to `top_under_view_m` deep behind the first column that shows the face, as
  wide as the picture at the face's height less a voxel on each side, and
  `free_above_seen_m` high. It can still free wrongly something that stands wholly inside
  the strip and lower than the picture's bottom edge there, such as an object set down
  against the robot's body or a lip along a near edge, and a thin bar or pillar that the
  walk straight ahead, with the columns beside it, does not meet. Set `top_under_view_m`
  to the strip's depth in front of the robot's body, from the camera's pose and the
  bottom edge of its picture. The rule reads the view of the newest frame only, so it is
  for a camera fixed in the robot frame. It frees nothing when the point straight below
  the camera lies in its picture, which the node logs once.
- The margin is `world_clearance_m` plus half of `voxel_size_m`, from a body to a voxel's
  box, as the clearance check measures them. A task takes each arm's newest measured state
  every 50 ms, and each plan and check takes the newest one: the straight joint motion
  from the state taken before, in steps that move no point of the arm more than a quarter
  of a voxel, a state less than an eighth of a voxel from the one taken before passed
  over. A state measured more than 0.25 s after the arm was last measured where the sweep
  took it, after a pause in the measurements, is taken alone. A known-free path is swept
  as a joint path runs it, along its legs and around the arcs that round its corners, from
  either end, in the same steps, with the fingers at every opening of the gripper in steps
  that move no point of them more than a quarter of a voxel. Every state of a run through the states taken lies within a quarter of a voxel
  of one, so a repeat of a measured motion, or a run along a known-free path, keeps
  `world_clearance_m` plus a quarter of a voxel from every voxel counted occupied.
  A request's `link_clearances` never change the sweep. Clearing the map or restarting
  the history after a clock moves back restarts the sweep from the fixed body when
  every arm stands within
  `start_tolerance_rad` of the first position of its known-free path, or has none, at the
  next state taken; when an arm stands elsewhere, the sweep stays, so the arm can go back
  the way it came.
- `known_free_joint_paths` and `known_free_boxes` are taken on trust: they state space
  that the robot's placement keeps clear, in the robot frame, such as the space about its
  shoulders where its own camera cannot see. A box asserts that nothing stands in it that
  the camera has not seen: a work top, shelf or wall that reaches into a box outside the
  camera's view counts free there, so a box leaves out every place where the robot may be
  set beside such a surface. A malformed box, or one with a minimum above its maximum,
  stops the node naming the parameter.
- An object that `apply_collision_objects` removes, moves or replaces leaves the voxels it
  cleared unknown, as no ray had reached them: they count occupied again until the camera
  sees them or the robot shows them clear. An attach leaves them cleared, the object going
  with the hand, which sweeps its space.
- An object allowed to touch `occupancy_map` (`set_allowed_collision`) is exempt from the
  voxels the camera saw occupied, and keeps `world_clearance_m` from those counted occupied
  because no ray has reached them.
- A refusal whose request passes on the map as the camera saw it says that space the
  camera has not seen is the cause: a check that gets further there, a start refused only
  here, and a plan with no goal or no path that plans there within 1 s. A Cartesian path
  that unseen space stops short logs it at info, its result carrying no message.
- A search for a path rarely finds one that must stay within the margin of a measured
  motion or a known-free path alone; `check_joint_path` checks a run along it.
- Plans and checks share the map they count and its distance field until the voxels, the
  camera's view or the swept space change. Each map counted anew is logged at info: how
  many voxels it counts occupied and free, and the time that took.

## Frames

Each record of a goal or a request names its frame and its timestamp: each constraint, a
Cartesian path's waypoints and each collision object. A record that names no frame lies in
the robot frame. The node places it by the robot's tree at its timestamp, or at the latest
time for a record that leaves it out, waiting up to `lookup_timeout_s`, as `control_core`'s
`RobotTree::place` does: a record at a time is placed where its frame stood then, through the
root of its frame's chain, so a pose in the robot frame read before a base move names the
same place on the floor after it, as Nav2 places a goal at its stamp. A record the tree cannot place is refused with the lookup's
failure kind, `unknown_frame`, `no_chain`, `extrapolation` or `broken_tree`, its message
naming the cause as `transform_lookup`'s does, before anything is planned. With `transforms`
vacant no publisher fills the tree, and a lookup does not wait: a record in the robot frame
is placed at once, and one in any other frame is refused with `unknown_frame` at once, its
message saying to give the goal or the object in the robot frame or leave frame out, or to
bind `transforms`.

A constraint in a link of an arm the plan moves, or in a link fixed to one, is held against
that link at each state, as MoveIt holds a constraint whose frame is a link of the robot
(moveit2 2.15.2, kinematic_constraint.cpp, `mobile_frame_`): a goal constraint is met where
the link stands in the path's last state, and a path orientation where it stands in each
state (`motion_planning_core`'s `Reference`). The goal sampling draws a goal in such a
frame where the state the sample has reached puts the frame, and decides it where the
configuration it finds puts it, as MoveIt's `IKConstraintSampler` draws at its reference
state and validates at the found state. A plan of both arms holds the arms' joints in the
robot's order, and `motion_planning_core` samples an arm after each arm in whose frames its
goal lies, as MoveIt's `OrderSamplers` orders the samplers of a group's arms
(union_constraint_sampler.cpp). A path orientation of an arm the plan
leaves where it starts, in a frame of an arm the plan moves, is held at each state against
where that frame stands, the standing arm's link where its start puts it, as MoveIt judges a
constraint on a link outside its planning group with every joint outside the group at the
start state's (moveit_planners/ompl state_validity_checker.cpp:58, :102-107).

The waypoints of a Cartesian path in a link of its arm are placed where that link stands at
the path's start, as MoveIt's Cartesian path places a target in its link's frame; in any
other frame the tree places them.

An orientation whose squared norm lies 0.01 or more from 1, the tolerance of tf2's buffer, is
refused with `rejected` by `control_core`'s one parse, which normalizes each orientation it
takes. A Cartesian path's waypoints share one frame and one time, and one lookup of the tree
places them all.

The node plans in the robot frame. A plan's and a Cartesian path's grasp-point poses are in
`frame`, the robot frame; they follow from the joint positions alone, so the result holds no
timestamp.
`get_planning_scene` answers the objects no link carries in `frame`, the robot frame, placed
there at the latest time, at `timestamp`, the time of the robot frame's place in the tree's
answer that placed them (the oldest of the answers, for objects in several roots), or of the
robot frame's newest place in the tree where the scene holds no such object, or, where no
moving transform places the robot frame, the time the node read the scene on its clock; and
each attached object in `frame`, the link that carries it. In a simulation the node serves
`get_planning_scene` from the clock's first tick on.

## Clearances

`world_clearance_m` sets the gap a link keeps from occupied voxels and scene obstacles.
`self_clearance_m` sets the gap between links the robot's self-collision model checks,
including links of different arms. Zero keeps contact checks active.

`plan_joint_path`, `plan_cartesian_path` and `check_joint_path` accept an optional
`link_clearances` list. For example, to approach a table with the left fingers of an
OpenArm v2, add this field to the request.

```json5
link_clearances: [
  { link_name: "openarm_left_ee_link1", clearance_m: 0.005 },
  { link_name: "openarm_left_ee_link2", clearance_m: 0.005 },
]
```

The 5 mm setting is experimental. For a finger 10 mm above the table, the default
OpenArm check requires 21 mm at a sampled goal. The example requires 6 mm there,
including the same 1 mm sampling margin. A zero gap requirement still rejects a
finger touching an occupied voxel.
Other links and held objects keep the configured world clearance. The robot's self
clearance, the backbone's guard and the shared map stay unchanged. Send the same list
with `check_joint_path` to check the plan under the same conditions. An empty or omitted
list uses the configured clearances. A plan or check validates entries for every
requested arm and applies them to the arms it moves. If every arm stays at its start,
`check_joint_path` applies the list to all requested arms.

Use `describe_arms` to find the names of the requested arms' links. Name each link once. Send a
finite distance of zero or more in meters. A Cartesian path with a nonempty list needs
`avoid_collisions: true`. The node refuses invalid entries with `rejected`.

## A plan

- `arms` holds one arm or each of them, each once. Each arm's path starts at its `start_joint_positions`, or, when
  it is absent, at the arm's last measured joint positions; an empty one is refused with
  `rejected`, the message saying to leave it out. An arm `arms` does not name
  stands where it was last measured, and the grippers at their measured openings: a
  planned arm's fingers move with its hand.
- Each constraint goes to the named arm whose joint or link it names; one that names
  none of theirs is refused with `rejected`, listing each named arm's. An arm's goal is
  joint constraints alone, or position and orientation constraints alone, and the two
  arms may take different kinds. A position or orientation constraint names any link of
  its arm: its grasp link, the link of one of its joints or a link fixed below it, or a
  finger where it hangs at the gripper's opening; an arm's position and orientation
  constraints name one link, and an arm whose constraints name two is refused with
  `rejected`, naming both. An arm named with no constraint stays where it starts: the
  plan moves the others, it stands among the parts of the robot they keep clear of, and
  the answer gives its start as each of its waypoints, as MoveIt never moves an arm
  outside its planning group. A plan of both arms plans them as one group, the left
  arm's joints then the right's (`motion_planning_core::Arms<7, 14>`), checked against
  every pair of the self-collision model. This departs from MoveIt, whose
  `ConstraintSamplerManager::selectDefaultSampler` (moveit_core, constraint_samplers,
  MoveIt 2.15.2) keeps one IK sampler, for the link whose constraints leave the least
  sampling volume, and accepts a goal sample only when the other links' constraints hold
  by chance. Goals are sampled as MoveIt's `ConstrainedGoalSampler` samples them: each
  sample sets out from the last goal found, from the start for the first, through
  motion_planning_core's inverse kinematics. A stalled descent restarts with a new
  pose and configuration. Its best point must meet the original constraints and pass
  the clearance check. Each attempt keeps up to `goal_samples` goals within its time.
  A sample of both arms samples each arm in turn, in `motion_planning_core`'s order (the section on frames), as MoveIt's
  `UnionConstraintSampler` samples a group, each arm's configurations checked with the
  arm sampled first at its sampled joints and the other arm at the last goal's, from the
  start for the first: the whole state from a start that keeps every pair's clearance, as
  MoveIt checks it; from a start nearer than that, which the plan starts from as the
  start rule says, the first arm's turn its pairs without the other arm, and the second
  arm's turn its pairs with the first, so an arm that starts nearer than the clearance
  holds back no goal.
- The planner checks each pair's clearance along the path, including the rounded corners
  that `execute_joint_path` runs from the plan's start. An object attached to a planned
  arm's grasp link moves with its hand as the fingers do. It keeps the world clearance
  from the map and stationary obstacles and the self clearance from the other planned arm
  and the objects it carries. An attached object keeps out of contact with the links
  on its own arm outside its touch links. Objects one arm carries are never checked against each
  other, as MoveIt checks no two bodies attached to one link. An object attached to the
  grasp link of an arm the plan does not move stands where that arm stands, and the
  planned arms keep the clearance from it but for that arm's grasp link and touch links.
  The link that carries an object and its touch links are never checked against it, and
  nor is a pair that `set_allowed_collision` allows. A mesh is checked by its triangles,
  and a link wholly inside a closed mesh collides with it. The planner checks states at
  the plan's clearance, 1 mm above the applicable world clearance and 2 mm above the
  self clearance or the zero clearance between an attached object and its arm.
  Conservative advancement limits each step to the spare above each pair's clearance
  and at most 1.5 cm of motion of any point. This keeps the required gap between
  checked states, including when the requested gap is zero.
  A failed check names the limiting pair, its distance and the plan's required clearance.
  When every sampled goal falls short of clearance, `unreachable` reports the pair for
  the candidate that falls short least.
- A start nearer than its world clearance to the map or to an object no arm holds is
  refused with `start_in_collision`. The message names the limiting pair, the distance
  and the required clearance. Any other start closer than the plan's clearance is valid
  when, until that clearance is reached, none of its shortfalls, from the map and the
  objects, within the robot's own body, and between an attached object and the arm that
  carries it, grows at a checked
  state, each on its own, to the rounding of the arithmetic (1e-9 m); between two
  checked states each comes at most half its distance nearer. A start below the pair's
  required clearance sets the floor at zero. Otherwise the floor is the smaller of the
  required clearance and the start's distance less 0.2 mm (map and objects) or 0.4 mm
  (own body, and an attached object against its arm). Between two checked states each dips by
  at most half its room, its farthest checked distance above that floor, so a start
  nearer than the clearance asked stays above half its distance, a start just above it
  comes at most 0.1 mm (map and objects) or 0.2 mm (own body) below it, an attached
  object against its arm, whose clearance is 0, never below 0, and a motion ends where
  its step falls under 0.1 mm. The rule walks the runs on the straight line from the
  start; any other run is walked from its first state by its spare, and fails at a first
  state short of the plan's clearance. A start outside a joint limit by no more than
  `start_tolerance_rad` is moved onto the limit.
- The backbone runs a path from where the arm stands, which its expected-start check
  allows up to its own `start_tolerance_rad` from the plan's start in each joint. Run
  from there, the path comes nearer anything near its start by at most the sum over the
  joints of that tolerance times the joint's reach, the bound `motion_planning_core`
  walks by, as MoveIt's execution starts within its `allowed_start_tolerance` and
  checks nothing more.
- A plan runs on what its admission took: the planning scene, the map, the arms'
  measured joint positions and the grippers' openings, and the self-collision model at
  them. A frame, a clear, a change of the scene or a message of limb_states after
  acceptance changes nothing of it.
- `planner` names the planner, as MoveIt's `pipeline_id` and `planner_id` do, and
  `refiner` what refines its path, as a MoveIt pipeline chains a refining planner after
  its planner. Each planner plans in the joints' space measured as MoveIt measures it, by
  the sum of the joints' changes. With `rrt_connect`, MoveIt's pipeline `ompl` with
  `planner_id` `RRTConnectkConfigDefault`, the node plans with RRTConnect, which answers
  the first path it finds within `max_iterations`, and simplifies it in the time left. With
  `rrt_star`, `planner_id` `RRTstarkConfigDefault`, it plans with RRT*, which shortens its
  path's length in that measure until the plan's time ends, with no iteration bound, and
  simplifies it once. With `refiner` `chomp`, it then refines the planner's path with
  MoveIt's CHOMP, from that path as the robot runs it, every one of its iterations, as
  `motion_planning_core` describes (CHOMP), and answers the refined path, CHOMP's 101
  points as a plan answers any path, less each that barely moves from the one kept before
  it, with the waypoints a repaired corner adds, when it passes the plan's checks and costs less than the planner's path in
  CHOMP's cost, and the planner's path otherwise; with `none` it answers the planner's
  path. A goal of another planner or refiner is refused, the message naming each the node
  takes.
- A plan's time follows MoveIt's allowed planning time, as `motion_planning_core`
  implements it, with no share kept for any part: the attempts take
  `allowed_planning_time_s`, which a request gives above 0 and at most 60, from when the
  node takes the goal, and the simplifier what they leave. Each attempt plans under the
  whole of it, and samples up to `goal_samples` goals as its planner asks for them,
  ending at the deadline; the simplifier takes at most 1000 iterations of what they
  leave, and its first pass runs to its end past the deadline, as MoveIt's does. The
  check of the rounded path runs to its end after the deadline, so a plan answers after
  its deadline by the time the simplifier's first pass, when the attempts leave it none
  of the time, and that check take. With more than 1 attempt, the hybrid of the attempts'
  paths and its checks also run after the deadline, and with `refiner` `chomp`, CHOMP's
  iterations and the checks of its trajectories.
- The planner makes `planning_attempts` attempts, each from its own seed: four at once,
  MoveIt's default `max_planning_threads`, and each further four once the four before
  them have ended, while the time lasts; a single attempt plans on the plan's own
  thread. Their paths join into their hybrid by OMPL's path hybridization, as MoveIt's
  `ModelBasedPlanningContext::solve` joins the attempts of a request whose
  `num_planning_attempts` is above 1 (`ompl_bridge`'s README, Attempts). The plan
  keeps one copy of the self-collision model for each attempt that runs at once, at most
  `ompl_bridge::PLANNING_THREADS` (4), and each check of the robot's own body runs on a
  copy no other check holds.
- Goal sampling draws from the request seed independently of the map stamp. The map
  still decides clearance. The stamp joins the seed for OMPL's path search and CHOMP,
  so the same request on the same stamped scene repeats when it finishes in time.
- A cancel stops the plan at any part of it, and the goal ends cancelled, whatever the
  plan answers after it.

The answer is the arm's `start_joint_positions`, where its path starts, and its
`waypoints` after the start, the last meeting the goal, each with the grasp point's
`position` and `orientation` there; and `map_stamp`, the stamp of the newest depth
frame in the map.

`path_orientation_constraints` lists orientations held along the whole path, such as a
carried cup kept upright: each names a link of a named arm, with `orientation`, `tolerance_rad`
and `free_axis` as a goal's. Every state of the path from the plan's start, its rounded corners
included, holds each, and their order carries no meaning (`motion_planning_core`'s "Path
orientations"). Run from within `limb_motion`'s start tolerance of that start, a link turns from
where the path holds it by at most the sum of its joints' differences from the start. A goal that names a
position of a link and no orientation takes the orientation of that link's constraint. An arm named
with no goal holds its constraints when its start lies within `tolerance_rad`. A start more than
0.99 of `tolerance_rad` from an orientation fails with `no_path`, and so does a goal farther from it
than 0.9 of `tolerance_rad` or the start's own angle from it, whichever is more.

## A Cartesian path

`plan_cartesian_path` follows a link of one arm along straight lines through `waypoints`,
as `motion_planning_core::cartesian_path` computes them after MoveIt's
`compute_cartesian_path`, at MoveIt's precision, 1 mm and 0.01 rad, in steps of 0.01 m and
0.035 rad.

- `arm_name` names the arm. Its path starts at `start_joint_positions`, or, when that is
  absent, at its last measured joint positions, and the other arm stands where it was last
  measured.
- `link_name` is its grasp link or a link fixed to it. Any other link, an inner link or a
  finger, is refused with `rejected`, the message naming the grasp link. So are no `waypoints`
  and a pose that `control_core`'s parse refuses. The waypoints are in `frame`, the robot frame
  when it is left out, at `timestamp`, placed as the section on frames says.
- With `avoid_collisions` true the path keeps clear of the snapshot its admission took, as a
  plan does: refused with `precondition_failed` before the camera's depth frame, a start in
  contact fails with `start_in_collision`, and `map_stamp` is the frame's stamp. With it false,
  nothing is checked, no frame is needed, and the answer has no `map_stamp`.
- It is refused with `precondition_failed` before the arms are measured and for a start
  outside a joint limit by more than `start_tolerance_rad`.
- A cancel ends it, at any part of it, and the goal ends cancelled.

The result gives `start_joint_positions`; `waypoints`, each with the grasp point's `position`
and `orientation` there, as much of the path as is valid; and `fraction`, the share of the
lines covered. A path whose lines stand still has its last state as its one waypoint, and one
whose first step fails has none.

## A check

`check_joint_path` checks the path of one arm or both from their starts (absent: the
arm's last measured joint positions) through their waypoints, as many for each arm, on
the planning scene and the map as they stand, with the checks of a plan's answer
(`motion_planning_core::check_path`). An arm whose every waypoint is its start, inside
its joint limits, stands still where it starts, as a plan holds an arm it does not move,
and the check moves the others; when every arm stands still, it moves them all. The
checks: the start inside its limits by
`start_tolerance_rad` and out of contact, each waypoint inside the joint limits and,
after the start, at the plan's clearance, each run between them walked as a plan walks
it, the first from the start by the start rule, and each arc of the rounded path. A plan
ends with this check of its answer, so a planned path passes it. `clear` is true when the whole path passes. `clear_waypoints`
counts the waypoints, from the first, up to the first fault: a fault on the run from a
waypoint, or on the corner rounded at it, leaves the waypoints up to that one, and the
path to them, every arm run together through them with the last of them as its end,
passes. A start in contact or outside a joint limit by
more than `start_tolerance_rad`, or a fault on the run from the start, leaves 0.
`reason` names the fault and how near the path comes. A walk of a run or of an arc
starts only within 10 s of the request, and a check with a walk left at 10 s fails with
`timeout`, the message saying to send a path of fewer waypoints: under the 15 s the
robot's MCP endpoint waits on `check_joint_path`. A check whose objects the robot's tree
cannot place in the robot frame is refused with the failure kind of the placement, the
message naming the objects by their ids and the cause: `unknown_frame`, `no_chain`,
`extrapolation` or `broken_tree` for a lookup, and `rejected` for a place past the finite
numbers.

A plan's refusals come at the goal's admission, before the node takes the goal; its
failures come after.

## The planning scene

The scene holds, as MoveIt's planning scene does besides its octomap, the collision
objects other nodes add, the objects attached to an arm's grasp link that move with it,
and the pairs of names allowed to touch. `motion_planning_core`'s `PlanningScene`
decides every rule of it (`motion_planning_core`'s README, The planning scene); the node
serves its four members on the scene as it stands:

- `apply_collision_objects` applies its objects in order, all or none, and an empty list
  changes nothing. "add" places an object of boxes, spheres, cylinders and closed
  meshes, each shape posed relative to the object, in place of one of the same id, whose
  allowed pairs it keeps; "move" reads the id and the pose; "remove" reads the id alone and
  drops every pair that names the object. A box, a sphere and a cylinder read `dimensions`,
  and a mesh `mesh_vertices` and `mesh_triangles`. A field that an operation or a shape's
  kind does not read is refused, the message naming the object and the shape by their
  places and each field to leave out. The robot's tree places each object's pose in the
  root of its frame's chain at its timestamp, the frame that holds still across a move of
  the robot (odom or map on a mobile base, the robot frame on a fixed one), and the node
  holds it there, as MoveIt holds a collision object in its planning frame; each plan,
  Cartesian path, check, attach and `get_planning_scene` places it in the robot frame at the
  latest time, and each depth frame at the frame's stamp, the objects of one root by one
  answer of the tree. With `transforms` vacant the tree holds no transform, and an object
  in the robot frame stands in the robot frame, the root of its own chain, while one in any
  other frame is refused with `unknown_frame` at once; with `transforms` bound, an object in
  the robot frame waits for the tree to place the robot frame, as an object in any other
  frame does.
- `apply_attached_collision_object` attaches an object to an arm's grasp link where both
  stand, the link where the arms' last measured joint positions put it, with touch links
  it may touch besides that link, `[]` for none; a detach, which reads the id alone, leaves
  the object in the scene where it stands, held from then on in the root of the robot
  frame's chain. Its allowed pairs stay through both.
- `set_allowed_collision` lets an object, attached or not, touch links of the robot,
  other objects, or `"occupancy_map"`, the voxel map, or stops it. To set a held item
  down on a table, pair the item with the table. A gripper link that comes close to
  the table can use a smaller `link_clearances` entry. For contact, pair that link
  with the table too. A robot link cannot be paired directly with the voxel map.
- `get_planning_scene` answers the objects no link carries, in the robot frame, and the
  attached objects, each in its grasp link's frame, each list in the order of the ids; each allowed
  pair once, its names in order, the pairs in the order of their names. The response
  includes the configured `world_clearance_m`, `self_clearance_m` and `voxel_size_m`.

| Refusal | When |
|---|---|
| `rejected` | An object's id is empty, or names a link or `"occupancy_map"`; an add has no shape, its shapes left out or empty, a shape leaves out a field its kind reads, or a shape cannot be built, an open mesh among them; an operation, a shape's kind or a detach gives a field it does not read; an attach leaves out `link_name` or `touch_links`; an add or a move has no position or orientation, a pose whose position is not finite or whose orientation has a squared norm 0.01 or more from 1, an empty frame, or a pose the tree places past the finite numbers; "move" or "remove" names an unknown object; the tree places an object the scene holds past the finite numbers for an attach or for `get_planning_scene`; an operation names an attached object; an operation is none of the member's; an attach names an object the scene does not hold, a link that is no arm's grasp link, a touch link that is no link of the robot, an object's id among them, or an attached object; a detach names an object the scene does not hold or one no link carries; `set_allowed_collision`'s `name` is no object of the scene, or `other_names` holds a name that is no link, no object and not `"occupancy_map"`, or the object itself. The message names what to send, and the call changes nothing. |
| `precondition_failed` | An attach before the arms' joint positions are measured. |
| `unknown_frame`, `no_chain`, `extrapolation`, `broken_tree` | The robot's tree cannot place an object of `apply_collision_objects` at its timestamp, a held object in the robot frame for an attach or for `get_planning_scene`, or a detached object in the root of the robot frame's chain; the message names the objects by their ids, then the cause. |

Where the scene departs from MoveIt, each a choice a caller sees, against moveit2 2.15.2
(`PlanningScene`, `moveit_core/planning_scene/src/planning_scene.cpp`, unless named) and
geometric_shapes 2.3.4:

- The link: an object attaches to an arm's grasp link alone, which a call names as
  describe_arms names it. `processAttachedCollisionObjectMsg` attaches one to any link of
  the robot (lines 1542-1547).
- The link's contact: an attached object is never checked against the link that carries
  it. MoveIt's FCL check exempts a link only when the object's touch links name it
  (`collision_detection_fcl/src/collision_common.cpp`, lines 131-156), as
  `MoveGroupInterface::attachObject` names it when it is given no touch links
  (`move_group_interface.cpp`, line 955).
- Ids: an empty id is refused, where MoveIt's `processCollisionObjectRemove` removes every
  object for a remove of an empty id (lines 1939-1941). An add whose id names a link of
  the robot, or an attached object, is refused.
  `processCollisionObjectAdd` adds a world object of any id but its octomap's, an
  attached object's among them, beside the attached object (lines 1893-1935).
- A detach reads the object's id alone, and one that gives `link_name` or `touch_links` is
  refused. MoveIt refuses one whose `link_name` names a link other than the one that
  carries the object (lines 1720-1727).
- Pairs: a pair names an object of the scene. MoveIt's allowed collision matrix holds
  any two names, two links among them.
- Touch links name links of the robot, and an object's id among them is refused. MoveIt
  exempts an attached body that another names among its touch links
  (`collision_detection_fcl/src/collision_common.cpp`, lines 167-173).
- Meshes: a mesh is a closed solid, and an open one is refused; MoveIt takes the
  triangles it is given (geometric_shapes `createMeshFromVertices`,
  `src/mesh_operations.cpp`, line 112). A link wholly inside a closed mesh collides with
  it (`motion_planning_core`'s README, A valid state).
- The map at an add: adding, moving or attaching an object clears every voxel it
  intersects. MoveIt's `PlanningSceneMonitor::excludeWorldObjectFromOctree` adds the
  object to the shapes its octomap updaters cut out of the scans to come, and its
  octomap keeps each voxel until a scan updates it
  (`planning_scene_monitor/src/planning_scene_monitor.cpp`, lines 1038-1059).

## Departures from MoveIt

Each is a choice a caller sees; the launchers' values are OpenArm v2's. SO-101's goal
sampling, which departs too, is in "The robot".

- Path orientations: MoveIt projects onto one orientation path constraint, and with two or more
  plans in pose space through inverse kinematics; on a group of two arms its Jacobian is refused
  (`RobotState::getJacobian`, moveit2 2.15.2 robot_state.cpp:1516). Here every constraint is
  projected, on one arm and on two. MoveIt judges a rotation vector's components against each
  tolerance, about the axes of the constraint's frame, at the states along each motion and at the
  waypoints of its answer. Here `tolerance_rad` bounds the angle itself, or with `free_axis` the
  angle of the held axis, at every state of the rounded path, and the plan corrects its states to
  0.9 of it, which leaves the last tenth for what lies between them.
- A Cartesian path: MoveIt checks each state for collisions, not its start and not the motion
  between two, and each interval's midpoint for the precision. Here the rounded path the
  move runs is checked for both, a start in contact or nearer than the clearance to the map
  or an object fails with `start_in_collision`, and a start nearer than the clearance within
  the robot's own body departs by the start rule in one run. MoveIt judges each
  state alone, so a first state still nearer than its padding ends its path there. Any link
  but the grasp link and those fixed to it is refused with `rejected`, where MoveIt's inverse
  kinematics fails and its fraction is 0. At a clearance of 0.04 m a line among obstacles ends
  before MoveIt's at the same padding: over the 27 drawn cases where it does, MoveIt's last state
  stood 0 to 39 mm from the obstacle, 21 mm at the median, and no state here after the start comes
  nearer than the clearance.
- MoveIt limits depth updates by the time the callback runs and looks up the
  transform at the image stamp (moveit2 2.15.2,
  `moveit_ros/perception/depth_image_octomap_updater/src/depth_image_octomap_updater.cpp`,
  lines 262-268 and 319-320). Here both use capture time. The rate limit counts
  only frames that update the map.
- MoveIt's joint monitor rejects mismatched names and positions and reads known
  joints individually (moveit2 2.15.2,
  `moveit_ros/planning/planning_scene_monitor/src/current_state_monitor.cpp`,
  lines 326-351). Here a single `limb_states` message supplies all arms and grippers
  at the same stamp, so the history keeps only complete samples.
- The depth frame's points: MoveIt places each point of a depth image by `fx`, `fy`, `cx`
  and `cy` alone (moveit2 2.15.2, `moveit_ros/perception`,
  `depth_image_octomap_updater/src/depth_image_octomap_updater.cpp`, lines 421-450 and
  551-558), as it draws the robot (`mesh_filter/src/stereo_camera_model.cpp`, line 106).
  Here a rectified image uses the same grid. With lens distortion, each depth
  point and the mesh filter use the same deprojected ray. The ZED's depth stream
  is rectified.
- The near clipping plane: MoveIt's depth image updater takes it as one parameter,
  `near_clipping_plane_distance` (`depth_image_octomap_updater.cpp`, line 100), set in
  practice shorter than the camera's minimum range. Here it is the camera's
  `min_depth_m` less `padding_offset_m`, at least 1 cm from the lens. On a RealSense
  whose `min_depth_m` is one depth step of 1 mm, the near plane lies at 1 cm and
  readings at that distance or closer mark and clear nothing.
- A part of the robot or an object nearer than the near plane: MoveIt clips each
  triangle at the near plane (`mesh_filter/src/gl_renderer.cpp`, line 121) and culls the
  faces that face away from the camera (`mesh_filter/src/mesh_filter_base.cpp`, lines
  320-321), so a pixel that only such a part covers holds no mesh, and a reading there
  past the near plane is `BACKGROUND`, an occupied cell
  (`mesh_filter/src/stereo_camera_model.cpp`, line 168). Here the filter draws both
  the padded and the unpadded mesh on the near plane where they come closer.
  An unpadded face there covers the pixel at every depth the camera reads.
  On the physical OpenArm v2 after a drop, the right forearm stood 13 to 19 cm
  from the chest ZED. The camera read it at 0.200 to 0.202 m. With MoveIt's clipping,
  those readings marked 5 voxels within the plan's clearance of 0.02 m, one 0.0226 m
  into `openarm_right_link5`.
- Padding near the lens can cover a large part of the image. On OpenArm v2 in Waldo,
  the near plane lies at 40 mm. The padded upper arm projects at 34 to 35 mm on rays
  where the camera sees the arm at 100 to 105 mm. Drawing that padding at 40 mm cuts
  out the arm. At the desk corner the padded right base projects at 53 to 60 mm
  and the camera reads 545 mm. The desk lies more than the 100 mm shadow threshold
  behind the padding. The unpadded base leaves the ray clear, so the desk marks a voxel.
- A mirrored mesh: a `<collision>` element whose scale has a negative determinant, as
  OpenArm v2's left arm's (`scale="1 -1 1"`), has its triangles rewound to face outward,
  so its padding moves it out and the camera sees its near faces. geometric_shapes
  scales the vertices and keeps each triangle in the file's order (geometric_shapes
  2.3.4 `src/mesh_operations.cpp`, lines 319-340), and takes each triangle's normal from
  that order (`src/shapes.cpp`, lines 488-509): MoveIt draws a mirrored mesh inside out,
  its normals pointing in.
- The depth frame's insert: MoveIt's depth image updater skips a border of 4 rows and 6
  columns of the image (`depth_image_octomap_updater.cpp`, lines 74-75 and 539-548),
  casts one ray from the camera to each cell a frame marks or cuts out and counts a miss
  in a cell for each ray that crosses it
  (`lazy_free_space_updater/src/lazy_free_space_updater.cpp`, lines 141-160 and 190-194),
  and bounds no ray by a range. Here the map inserts the labeled points by the rules of
  MoveIt's point cloud updater (`occupancy_map`'s README): every pixel is read, each
  voxel takes one update per frame, and a ray past `max_range_m` clears up to that range.
- MoveIt checks contact alone by default (`default_robot_padding` 0.0, moveit2 2.15.2
  `planning_scene_monitor.cpp:1672`) and pads links against the world only
  (`pad_self_collisions` false, `collision_common.hpp:157`). The node defaults to zero
  for both clearances. It adds 1 mm at checked states for world pairs and 2 mm for
  self pairs to bound motion between states. MoveIt pads
  no object an arm holds, since it pads only links with collision geometry and the grasp
  point has none, which it pads by 0 (moveit2 2.15.2 collision_env.cpp:127-133 and
  :166-176, collision_env_fcl.cpp:195-196): here a held object keeps `world_clearance_m`
  from the map and the objects. MoveIt pads a link's mesh along its vertex normals
  (geometric_shapes 2.3.4 shapes.cpp:402-404), so a face beside a right-angled edge moves
  out 2.8 cm at a 4 cm padding; here the clearance holds all round. MoveIt checks the
  robot's own links unpadded, so a goal nearer than the clearance between them fails
  `unreachable` here where MoveIt reaches it; the parity tally of both arms at a
  clearance above 0 draws goals that keep it.
- Motion check: MoveIt's OMPL checks the states of a motion 0.01 of the state space's
  extent apart (`longest_valid_segment_fraction`, moveit2 2.15.2
  `ModelBasedPlanningContext`) and nothing between them. Here every state between two
  checked ones keeps each pair's clearance, the steps at most 1.5 cm of any point.
- The start: MoveIt refuses a start in collision (`START_STATE_IN_COLLISION`,
  `CheckStartStateCollision`), its links padded against the world, and plans from any
  other. Here a start in contact, or nearer than its world clearance to the map or an object,
  fails `start_in_collision`, and a start nearer than the plan's clearance within the
  robot's own body, which MoveIt does not pad, plans by the start rule above: between
  checked states it comes at most half its distance nearer.
- A start outside a joint limit: MoveIt refuses it (`START_STATE_INVALID`). Here a start
  within `start_tolerance_rad` (0.05 rad) of the limit moves onto it.
- The answer: MoveIt checks the simplified path alone and answers `INVALID_MOTION_PLAN`
  when it fails. Here the path the robot runs, its corners rounded, is checked, with
  waypoints added within a quarter of a corner's runs where a corner falls short, and
  the planned path is answered when only it passes.
- The goal: MoveIt samples goals while it plans (`ConstrainedGoalSampler`, OMPL's
  `GoalLazySamples`), and for a goal on several links samples the one whose constraints
  leave the least volume, accepting a sample that meets the others by chance. Here each
  attempt samples up to `goal_samples` (10) goals as its planner asks, and an arm's goal
  names one of its links. For a link the last joint does not move, and for a finger of the arm, a part
  its hand carries that hangs on a joint of its own (`Frame::Part`, `Frame::from` its
  rider), MoveIt builds no inverse kinematics and keeps the states it samples that meet
  the goal by chance; here the goal sampling descends toward what the goal names and takes
  the descents' approximate ends, the goal's constraints deciding (motion_planning_core's
  README, "The goal").
- The time: the check of the rounded path runs to its end after the deadline.
- Self pairs: MoveIt's OpenArm v2 SRDF (enactic/openarm_ros2,
  `openarm_v2.0/openarm_bimanual.srdf`) disables adjacent links alone, and checks each
  upper arm against the torso and against its own arm's base. The SRDF of
  robot_description disables those pairs too, as `Never`: within the joint limits they
  stay 12.9 mm and 18.5 mm apart.
- Attempts: as MoveIt's, but for the departures `ompl_bridge`'s README lists under
  Attempts.
- Goal sampling repeats its draws across map stamps. OMPL and CHOMP take the stamp
  into account. MoveIt's samplers draw from the process's seed generator.

| Refusal or failure | When |
|---|---|
| `rejected` | The request names no arm, an arm twice, an arm, joint or link the named arms do not have, a name twice in one list of constraints, or a number outside its range; a record names an empty frame, or an orientation whose squared norm lies 0.01 or more from 1, or the tree places it past the finite numbers; an arm's constraints mix joint and pose constraints, or its position and orientation constraints name more than one of its links; or a check's arms hold different numbers of waypoints. The message names what to send. |
| `unknown_frame`, `no_chain`, `extrapolation`, `broken_tree` | The robot's tree cannot place a constraint or a waypoint at its timestamp, or an object of the planning scene in the robot frame; the message names the cause, after the objects by their ids for objects of the planning scene. |
| `precondition_failed` | The camera is linked and the map has taken in no depth frame since the node started or the map was cleared, the message naming what the map waits on; or no joint positions have been measured; or a plan's start lies outside a joint limit by more than `start_tolerance_rad`, the message naming the joint. |
| `start_in_collision` | A plan's start touches the map, an object of the planning scene or the robot's own body, or stands nearer than its world clearance to the map or an object no arm holds. The message names the pair, how far apart it stands, and what to do. |
| `unreachable` | No configuration meets the goal before sampling ends or within the time allowed. A pose search ends after 48 empty samples per attempt. A candidate for the last arm or a rejection on any arm restores MoveIt's usual 1000 limit less the goals found so far. For a plan of both arms, the message names the first arm that met its goal in no sample. If every candidate came nearer than the plan's clearance, the message gives the count and the nearest pair for the candidate that fell short least. The message says so when the deadline ended the sampling, and that more time may find a goal. |
| `no_path` | The planner finds no path within the time and the iterations allowed, or the start rule leaves no motion from the start; a planned waypoint falls short of the plan's clearance, or a corner's rounding does however near it the added waypoints lie; the planned path fails its check, simplified and as planned; the time allowed ends before the plan answers; or a start or a goal breaks a path orientation, or no configuration that meets the goal keeps them. The message names the plan's clearance where it falls short, and the link where a path orientation breaks. |
| `timeout` | A check has a walk of a run or an arc left at 10 s. |
| `attempt_failed` | The planner fails on its own: OMPL reports an error, or the plan's task ends without an answer. |

## Parameters and links

See `peppy.json5` for the commented list. Every parameter but `cache_window_s` (10 s by
default), `occupancy_map_rate_hz` (1.0), `unseen_space` ("free"), `known_free_joint_paths`
and `known_free_boxes` (none), `free_above_seen_m`, `top_under_view_m`, `world_clearance_m`
and `self_clearance_m` (0) is required. A parameter outside its range stops the node
with a message that names it.

The SO-101 launcher uses the zero defaults. OpenArm sets both clearances to 20 mm.
The world gap leaves room for tracking error, measured at up to 2.9 mm between corners
at full speed on physical OpenArm v2. All three
[physical cube-to-bowl runs](https://github.com/Peppy-bot/launchers-hub/commit/31af3dad6dd8fb3cbd5857786cae3a9a5025550b)
at 20 mm completed. The self clearance matches the backbone's
`d_safe_m`, below which its guard limits the closing speed.

The node reads `identity` (`robot_identity:v1`) from the robot's initializer, `limb_state`
from the backbone, `transforms` from every publisher of the robot's tree (the initializer
and the backbone), and `camera` (`rgbd_camera:v1`) and `geometry` (`camera_geometry:v1`)
from the depth camera. The geometry's `get_depth_intrinsics` gives the lens and the depth
range that sets the clipping planes. The camera slots are optional and bind as the map
section says.
Without a publisher bound to `transforms`, the tree is empty and places the robot frame
alone, and a value in any other frame is refused with `unknown_frame` at once.

## Build, run, test

```sh
# Build into the node stack:
peppy node add /path/to/nodes-hub/motion_planner -sb

# The unit tests and the harness tests; the build needs the packages apptainer.def
# installs (Boost serialization, Eigen, pkg-config, libclang):
cargo test
```
