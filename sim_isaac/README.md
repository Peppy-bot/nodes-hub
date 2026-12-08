# sim_isaac

The Isaac Sim 6.2.0 simulation node. It opens an empty stage and stands every
robot that attaches to it, of any model it has an entry for, side by side: an
OpenArm v1, an OpenArm v2, an SO-101, a botshare base and botshare's
OpenArm-ready platform share one stage, one physics scene and the same seven
pairing slots. It runs headless with WebRTC streaming, renders each robot's
own cameras, sweeps its own 2-D lidars, and serves runtime scene and object
editing.

## Features

- Isaac Sim 6.2.0, from the container image `6.2.0.1`
- Any number of robots on one stage, each of its own model: `openarm_v1`,
  `openarm_v2`, `so101`, `botshare_base`, `botshare_openarm_v2`
- One entry per model under `engine/models/`, beside the entry
  `sim_robot_core` shares with every engine
- Peppy runtime integration over seven pairing slots that name no robot
- A rolling robot, the botshare base, each wheel run as its driver runs it
  in profile velocity mode
- botshare's OpenArm-ready platform, which rolls on the base's wheels and
  carries two OpenArm arms on the slide of its lift
- Headless WebRTC streaming
- Runtime TCP commander on port `5556`
- Whole-robot root repositioning
- Runtime USD spawn / move / remove
- Detailed OpenArm v2 visual meshes with their embedded materials
- The OpenArm v2 head camera, the ZED Mini on its bracket under the head cover,
  from Enactic's CAD

## Requirements

Recommended host setup:

- Ubuntu 24.04 LTS
- NVIDIA GPU with the proprietary driver, 595.58.03 or newer
- Peppy
- 32 GB RAM recommended

Isaac Sim base image:

```text
nvcr.io/nvidia/isaac-sim:6.2.0.1
```

The node builds on `peppybot/sim-isaac`, which
`sim_base_images/build_base_images.sh` produces from that image with the robot
assets, the NGX core library, `sim_robot_core` and `control_core_py` baked in. The robot assets
sit one directory per robot under `/opt/robot_assets` (`openarm/`, `so101/`,
`botshare_base/`, `botshare_openarm_v2/`),
which is the default of `PEPPY_ROBOT_ASSETS_DIR`.

Systems with less RAM may require additional swap during image build or startup.

## Layout

```text
sim_isaac/
  peppy.json5          the node: its contracts, its seven slots, its parameters
  apptainer.def        the node image, on peppybot/sim-isaac
  engine/              the engine, copied to /opt/sim_isaac/engine
    launch.py          the entry point
    models/            one entry per model this engine stands
    isaac_models.py    parses them, strictly, at node setup
    config/sim_isaac.kit
  scripts/             CPU-only tools: maintenance of the OpenArm bundle, and
                       runtime_command.py, a client of the runtime command port
  tests/               GPU-free suites, their own uv project
```

## The seven slots

The engine declares one slot per kind of pair, each `zero_or_more`:

| Slot | Pairing | Role | A pair names |
|---|---|---|---|
| `arms` | `joint_link` | follower | an arm of a robot |
| `grippers` | `gripper_link` | follower | a gripper of a robot |
| `bases` | `joint_link` | follower | the base of a rolling robot |
| `rgb_cameras` | `sim_rgb_camera_link` | camera | a colour camera of a robot |
| `rgbd_cameras` | `sim_rgbd_camera_link` | camera | a colour and depth camera of a robot |
| `lidars` | `sim_lidar_2d_link` | lidar | a 2-D lidar of a robot |
| `lifts` | `joint_link` | follower | the lift of a robot: the slide it moves on |

Nothing in a slot's name says which robot, limb, base, camera, lidar or lift a
pair is, so every pair is read for it through `sim_robot_core.pairs`:

- a pair's robot is the copy it carries, which is the name the robot attached
  under. A pair with no copy belongs to the only robot on the stage;
- a limb pair's limb is the link the pair comes from on the robot's side, so a
  backbone names its downstream links after its limbs: `left_arm`, `right_arm`,
  `left_gripper`, `right_gripper` on an OpenArm, `arm` and `gripper` on an
  SO-101. Those are the names the robot answers to in `limb_motion` and
  `limb_state`, the names `attach` answers with, and the names the engine logs;
- a base pair's base is the link it comes from on the robot's side too,
  `base`, the one name a robot answers to for its base in `base_state`;
- a lift pair's lift is the link its backbone pairs it from, the name of the
  lift group of the robot's description, the name the robot answers to for
  its lift in `lift_state`: `lift` on botshare's OpenArm-ready platform;
- a camera pair's camera and a lidar pair's lidar is its relay's name in the
  copy (`wrist_left`, `wrist`, `lidar`): the relay's instance id without the
  copy's prefix.

A robot's pair grace time (`robot_pair_grace_ms`) starts again only while its
pairs are its model's: every limb, the base and the lift of its model, and
nothing its model lacks. A camera or a lidar its model carries may go unpaired,
since a camera nobody views is not rendered and a lidar nobody views is not
swept. When the pair grace time runs out the engine takes the robot out and
fails its goal with `resource_unavailable`, saying either that the robot held
no pair or naming both lists: what its pairs name and what its model has. A
robot is ready once it stands and holds a pair for every limb, the base and the
lift of its model, so an SO-101 is ready with its one arm and its one gripper,
a botshare base with its base, and botshare's OpenArm-ready platform with its
two arms, its two grippers, its base and its lift. Each robot on the stage is
held to its own model.

An arm's, a base's or a lift's setpoint is taken as `sim_robot_core.setpoints`
parses it: one position per joint, and no velocities or one per joint, each a
number no further from 0 than the largest a simulation holds, a base's with one
velocity per wheel and a lift's with the one position of its slide. Any other
is dropped with a warning naming the robot, the part and why, once until one of
that part's setpoints fits. A base's wheels follow the velocities of its latest
setpoint, as the base's driver runs them in profile velocity mode, and the
positions go unread. They follow as `joint_link`'s follower of a velocity-mode
device follows: from each setpoint that arrives until more than 0.5 s pass with
no setpoint, on the engine clock, and then they are held where they stand, the
integral of each wheel's loop cleared, at rate 0. The setpoint also belongs to
the pair it came on: once a state tick reads the base's pairs without that
pair, the log says so, naming the pair's leader, the wheels are held the same
way, and a pair that comes back drives nothing until its leader sends. A lift's
slide follows its latest setpoint, and holds it once its leader stops sending,
as an arm does (see [Lifts](#lifts)). A robot that leaves takes its setpoints
with it, so a copy that joins again under its name drives nothing until its own
leaders send.

An `attach` goal's `placement` is a pose in `world`, the one frame of the
simulation, which a placement with no frame names, whose orientation turns
about +z alone; its timestamp, given or left out, places it in `world` at any
time. The goal is refused with `unknown_frame` for a placement in another
frame, with `rejected` for a model with no entry, a name the stage cannot
stand a robot under, or a placement that the shared parse of
`control_core_py.geometry` refuses or that turns about another axis, with
`busy` for the robot of the caller while it still joins,
and with `precondition_failed` for a name or a spot another robot holds, a
second robot of the same caller, or another model for the robot the caller
stands. A goal refused with `busy` takes the robot over once it stands, so
`robot_initializer` sends it again; any other refusal stays until someone
changes the stage. A robot that leaves gives its name back as soon as its stay
ends, before the stage lets it go, so a copy that joins straight back is never
refused for it.
A cancel of its caller takes the robot out and ends the goal cancelled. The
sender grace of `attach` is the pair grace time: when the process that sent
the goal is gone, the robot stays for that time, and then peppy cancels the
goal and the robot leaves. A caller that comes back within it attaches the
robot that still stands, and the goal that held the robot ends cancelled,
saying that another goal of the same caller holds the robot now. The engine
fails the goal with `resource_unavailable` when it takes the robot out
itself: the pair grace time ran out, the caller could not be told that the
robot stands, or the simulation stops. A stage that cannot stand the robot
fails the goal with `attempt_failed`.

## Lifts

A robot's lift is the slide of its description's lift group, a prismatic
joint along +z of the robot's root link, run as the lift's drive runs it in
position mode on the linear drive its stage authors: the stiffness, the
damping and the maximum force of the position servo its MuJoCo model runs the
slide with, which the engine keeps as authored. Each step the engine moves the
drive's target toward the latest setpoint's position, held within the slide's
travel, from the target of the step before by at most the lift's top speed
times the engine time since that step; the first step after the robot's views
are taken sets the target where the slide stands, whatever engine time taking
them spanned (`sim_robot_core.setpoints.lift_command`). The engine writes the
setpoint's velocity as the drive's target velocity. A lift no setpoint reached
holds where its drive stands. Its `joint_states` carry the slide's measured
position and velocity back on the state rate, with no efforts.

The slide carries the weight of what it lifts as a joint effort, written each
step: the mass of the body the slide moves and of every body that hangs from
it, as the stage gives each body's mass and the engine reads them as the robot
stands, under the gravity the stage's physics scene authors, down -z of
`world`, taken along the slide's axis as the robot's root stands tilted. The
drive then carries none of that weight, and the reaction stands on the body
the slide hangs from, which the wheels carry. A slide the stage lacks, one
that moves no body, one its stage drives with no position drive capped at the
slide's effort limit in the description (a linear drive with a positive
stiffness, a damping of 0 or more and that limit as its maximum force, the
servo the MuJoCo node holds the slide to), or a carried body whose mass is no
positive number, is refused as the robot stands, naming the slide or the
bodies. An entry that compensates the gravity of a robot with a lift is
refused at `attach`, naming `gravity_compensation`: the slide holds what it
carries against the stage's gravity.

## Models

What a robot of a model is made of comes from the description its attach goal
carries, its URDF and SRDF, through `sim_robot_core`'s entry of that model,
shared with the MuJoCo node: its limbs under the names the robot answers to,
the joints each limb moves, where the gripper's closed and open states put each
finger, the wheels of its base, left then right, its lift under the name of its
lift group with the joint it moves and that joint's limit, its cameras at their
optical frames, its 2-D lidars at their frames with the ranges each measures,
and the posture it starts in, every arm at its home state with its gripper
closed. A robot whose description gives a differential base rolls.
`sim_robot_core`, `robot_description_py` and `control_core_py` are installed in
the base image (`sim_base_images/requirements.isaac.txt`), pinned to one
commit. An attach whose description the engine's entry for the model does not
fit is refused with `rejected`.

What Isaac Sim alone knows about a model is `engine/models/<model>.json5`,
parsed strictly at node setup by `engine/isaac_models.py`:

| Key | What it says |
|---|---|
| `stage` | The model's USD, relative to `PEPPY_ROBOT_ASSETS_DIR` |
| `articulation_root` | Where the stage keeps its articulation root, relative to the robot's prim; `"."` for a stage whose default prim carries it |
| `link_prims` | URDF link name to the prim that is that link, where they differ |
| `arm_gains` | `kp` and `kd`, one per joint of an arm, applied to every arm. An OpenArm's `kp` and `kd` are the real arm's, the defaults of `openarm/arm/peppy.json5`, which the MuJoCo node and Waldo run too, and `tests/test_isaac_models.py` holds them equal. Each drive is capped at the effort limit the description gives its joint |
| `gripper_gains` | `kp` and `kd`, one per finger of a gripper that moves of its own, applied to every gripper, each drive capped as an arm's is. A finger the description gives a mimic has no drive: it follows the finger it mimics |
| `gravity_compensation` | Whether gravity is taken off the robot's own links; `false` on a robot that rolls or has a lift |
| `head_camera` | Whether the robot draws the OpenArm v2 head camera pack |

The engine's entries and `sim_robot_core`'s camera renders and lidar sweeps
are read once at node setup: an entry that does not read, an unknown key, a
gain that is negative or not finite, `kp` and `kd` of different lengths, or
a stage outside the baked assets stops the node, naming the file and the key.
What depends on the robot's description is checked at `attach`, which refuses
with `rejected` gains whose length is not the number of joints of each arm or
of fingers that move of their own of each gripper of the description, an
effort limit of the description that is not positive on a joint whose drive it
caps, a camera the description has and no render names, or the reverse, a
lidar the description has and no sweep names, or the reverse, and gravity
compensation on a robot that rolls or has a lift. A model with no entry is
refused at `attach` naming the models the engine stands, and none falls back
to another's entry.

Everything downstream of `attach` takes the robot's own model:

- the stage referenced under `/World/<robot>`;
- the posture the robot starts in, authored on each joint's PhysX state and on
  the target of each joint's drive as the robot joins, so the arm stands still
  until its first setpoint;
- each finger the description gives a mimic, bound to the finger it follows
  with PhysX's mimic joint as the robot joins: the mimic's position =
  multiplier * followed position + offset is the joint's gearing, -multiplier,
  and offset, -offset in the stage's unit, so one drive moves the pair;
- gravity compensation, authored on the rigid-body links under the robot's own
  prim;
- one actuator controller per limb, with the model's gains, each drive capped
  at its joint's effort limit in the description; a gripper's controller
  drives its fingers that move of their own. Gains are what the articulation
  view takes: per radian on a revolute joint, per metre on a prismatic one. A
  drive's damping is raised to critical where `kd` falls short of it;
- the gripper opening, mapped onto each driven finger's span from where the
  description's `closed` state puts it to where its `open` state does, and
  read back as the mean over every finger;
- the camera rig, which is the cameras of the robot's own model, each defined
  under the prim its parent link is on that robot. With `cameras_enabled` a rig
  is mounted on each robot holding a camera pair, and a model with no camera
  renders none. Each picture's header names the camera's frame, the optical
  frame the robot's description gives the camera's name (the link
  `<name>_optical_frame`, which sensor_mounts gives for it), its capture time
  and its `capture_index`, which a colour and a depth picture of one capture
  share; an rgbd camera's geometry gives `depth_to_color`, the identity in the
  camera's frame with no timestamp, since it holds at every time;
- the sweep of each lidar of the robot's own model that the robot holds a
  pair for, whatever `cameras_enabled` says. Its frame is the prim of its
  parent link on that robot, placed in the rigid body that carries that
  prim, turned and moved by the frame's pose in the link. The lidar turns as
  `sim_robot_core.lidars`' `LidarSweeper` sweeps it, on the engine clock:
  after each step every ray due since the step before is cast with PhysX's
  scene query from the frame's pose at the ray's own time, linear in
  position and spherical in orientation between the two steps, and a scan
  starts only while a pair views the lidar. A ray passes the colliders of
  the body that carries the lidar and meets every other collider of the
  scene, the robot's other bodies included; geometry with no collider is not
  met. Each
  scan's header names the lidar's frame, the frame the robot's description
  gives the lidar (`lidar_frame` on a botshare base, which sensor_mounts
  gives for it), the time of its ray 0 and its `capture_index`; its ranges
  are in lidar_2d's marks, 0 for a surface nearer than its nearest range and
  10000 for none within its farthest, and it carries no intensities. A scan
  that an edit of the stage, a pair that goes or a step that does not move
  the engine clock forward interrupts is dropped, and the sweep starts again
  at the next scan. The capture index counts on across them for as long as
  the robot stands;
- the head camera pack, which is the business of the models whose entry says
  `head_camera: true`. The node reads no pack when no model draws it;
- for a robot with a lift, the mass its slide carries, read off its stage as
  it stands, and the slide's drive, as [Lifts](#lifts) says;
- for a robot that rolls, its stance: it stands free on the floor, its
  wheels carrying it. The stage's floor is a plane collider at z 0 of
  `world`. It is taken up while the runtime scene's own floor lies within
  1 mm of z 0 under every robot standing, or under the origin while none
  stands, as a downward ray from 5 cm above z 0 finds it, the stage's floor
  and the robots left out; it is laid otherwise. A load, a clear, a join
  and a move each lay it at once where it is not, and each of them and a
  leave have it judged again after the next update. Each step the
  engine reads its robot frame, the description's root link and the root of
  its articulation: `object_state` takes its pose, tilted as its body is, with
  its velocities there, and its placement, that position facing the heading
  its wheels turned it to, is what `get_robots_list` and the spacing of
  robots take. Before a stand or a leave
  stops the timeline, which sets every body back on its prim, the engine
  stands its prim where it rolled, so it stays there. `move_robot` sets it
  down at rest where it names: its root and its joints still, the integral of
  each wheel's loop cleared and its base's setpoint dropped;
- for a robot that rolls, the rate loop of each wheel (`engine/wheel_loop.py`),
  as its driver runs the wheel in profile velocity mode. Its stage authors
  the loop: a velocity drive with no stiffness, the proportional gain as its
  damping and the motor's torque as its maximum force, which PhysX applies
  as authored, and the integral gain as the joint's
  `peppy:rateLoop:integralGain`. The engine reads the three as the robot
  stands (`RateLoopGains`), refusing a wheel whose drive has a stiffness or
  whose three are no positive numbers. PhysX drives a joint as a PD
  controller, implicit over the step, capped at its maximum force, and each
  step the engine sets the drive's target velocity to the rate plus the
  integral gain over the proportional gain times the integral of the rate's
  error, so the drive's torque is the proportional gain times the rate's
  error plus the integral gain times that integral, capped together. The
  integral is the angle the target rates carry the wheel to less the angle
  it turned, summed each step from the angles the articulation reads and
  clamped at the torque over the integral gain either way. PhysX wraps the
  angle of a joint without limits at a full turn, so the loop counts each
  step's turn less whole turns: the angle a wheel reports on its pair runs
  on without a jump, a stand or a leave of another robot included.

### What a model's USD carries

The engine references the stage under a prim of the robot's own name and reads
it through PhysX articulation views, so the USD:

- is authored z-up in metres and names a default prim, which becomes the
  robot's prim. The robot's base sits at that prim's origin;
- carries `PhysicsArticulationRootAPI` where `articulation_root` says, and a
  base fixed to the world, or, for a robot that rolls, no joint to the world,
  its articulation rooted at the rigid body of its robot frame;
- has one prim per link, named after the URDF link or mapped by `link_prims`,
  with `PhysicsRigidBodyAPI`, and a `PhysicsMassAPI` mass on each link the
  slide of a lift carries, which the slide's load is read from. A camera is
  defined, and a lidar's frame placed, under the prim of its parent link, so
  that name is unique under the robot's prim. The prim of a lidar's parent link
  is a rigid body, or hangs from one, which carries the lidar;
- has one joint prim per joint of the shared entry, named after it, since PhysX
  names a dof after its joint prim. Each is a `PhysicsRevoluteJoint` or a
  `PhysicsPrismaticJoint` with finite limits, which a gripper's span is read
  from, or a wheel's `PhysicsRevoluteJoint` without limits, and a
  `PhysicsDriveAPI`, which the gains and the start posture are written to,
  which a wheel's rate loop is read from with the joint's
  `peppy:rateLoop:integralGain`, and which a lift's slide runs as authored;
- keeps links and joints out of instanceable prims; visual and collision
  geometry below a link may be instanceable;
- carries no physics scene of its own: the stage's one scene runs the CPU
  pipeline the articulation views read and write on;
- uses collision approximations PhysX simulates on a dynamic body on the CPU,
  such as convex hulls.

### Adding a model

1. Ship the model's description in `robot_description`, and, when it carries
   a camera or a lidar, its camera renders and lidar sweeps in
   `sim_robot_core` (`models/<model>.json5`).
   Move the pins in `sim_base_images/requirements.isaac.txt` and
   `tests/pyproject.toml` to the commit that carries them.
2. Publish the model's USD bundle, pin its key and SHA-256 in
   `sim_base_images/isaac_assets.env`, and add it to the bundles
   `sim_base_images/download_assets.sh` stages, which the image bakes under
   `/opt/robot_assets/<robot>/`. Bump `ISAAC_IMAGE_REV` and run
   `sim_base_images/build_base_images.sh`.
3. Write `engine/models/<model>.json5`.
4. Cover it in `tests/test_isaac_models.py`.

[`sim_robot_core`'s README](https://github.com/Peppy-bot/public-peppy-libs/tree/main/sim_robot_core#adding-a-robot)
lists the steps of both engines.

`peppy.json5` stays as it is: a model changes no slot.

## Build

From the repository root:

```bash
cd sim_isaac

peppy node sync .

peppy node add . \
  -sb \
  --force \
  --idle-timeout 18000
```

## WebRTC Streaming

Host IP is intentionally not hard-coded.

Set it before starting node:

```bash
export PEPPY_ISAAC_PUBLIC_IP=<YOUR_HOST_IP>
```

Optional port overrides:

```bash
export PEPPY_ISAAC_SIGNAL_PORT=49100
export PEPPY_ISAAC_STREAM_PORT=47998
```

## Run

```bash
peppy node run \
  -i simulation_inst \
  --idle-timeout 1800 \
  --max-timeout 7200 \
  sim_isaac:v1 \
  cameras_enabled=false \
  state_rate_hz=50 \
  headless=true
```

A robot names its model on its own initializer when it joins.

The node's setup ends only once Isaac Sim takes robots: after Isaac Sim has
booted, warmed up and started its timeline. Only then does the node report
healthy, and does the daemon go on to start the next instance, so the stand
budget of a robot that joins at launch covers its stand only, not the boot.
A robot that attaches during the boot waits in a queue, and stands once
Isaac Sim takes robots. The manifest declares a setup budget of 540 s
(`execution.setup_timeout_secs`), which covers the boot on a cold Kit cache;
a boot that takes longer fails the start of the node. A boot that fails ends
the setup at once with its error, and a stop during the boot ends the setup.

## Runtime and Performance

Both headless and windowed launches use the packaged
`engine/config/sim_isaac.kit` experience with physics, USD/RTX rendering
and viewport controls. Headless mode enables WebRTC; a robot that pairs a
camera has its model's rig rendered for it through Replicator. Extensions
resolve from the Isaac Sim installation, with settings persistence and
extension-registry lookup disabled. Runtime scenes and props use
`isaacsim.storage.native`'s default Isaac 6.2 asset root;
`PEPPY_ROBOT_ASSETS_DIR` selects the directory the robots' USDs are baked
under.

The node targets 60 Hz using wall-monotonic absolute deadlines. Each due iteration
runs one Isaac update, one bridge step, queued runtime and scene commands, then
force expiry and arm targets. All that work counts toward the frame period;
waiting is interruptible by shutdown and long stalls resynchronize the schedule
without unbounded catch-up. Kit's main limiter and global sync-to-present are
disabled so the Python loop owns pacing in both headless and windowed modes.
The streamer can re-enable the main limiter at startup or on connection and
reconnection. Before each due update, the loop checks that setting and clears it
only if enabled, preventing an extra app-only wait that excludes bridge work.
`state_rate_hz` only limits state and clock publications, not physics or bridge
stepping.

The node renders with RTX Real-Time 2.0 (`RealTimePathTracing`), DLSS
(`anti_aliasing=3`) and an initial viewport render resolution of 1280x720. That
renderer denoises only through DLSS Ray Reconstruction, which runs on the NGX
core library shipped with the NVIDIA driver, and Peppy's `--nv` GPU binding does
not carry the host's copy into the container. The base image therefore carries
the core itself: `sim_base_images/Dockerfile.isaac` takes
`libnvidia-ngx.so.1` from the driver Isaac Sim 6.2 was tested with, 595.58.03,
pinned by version and checksum. The core reads the running driver through NVML
and the DLSS snippets check that version against their own minimum, so the host
needs a driver at least that new, not that exact version. Kit falls back to TAA
without a word when the core is missing and streams raw path-tracing noise, so
after the warmup the launcher reads the effective `/rtx/rendermode` and
`/rtx/post/aa/op` and refuses to run on anything but the requested profile.
WebRTC captures
the app window, not just the viewport, and allows dynamic resizing; the encoded
stream resolution can therefore differ from 1280x720. WebRTC targets 60 fps. DLSS
frame generation stays explicitly disabled with `/rtx-transient/dlssg/enabled=false`
so displayed frames represent real rendered output, not generated intermediate
frames.

Fixed timeline stepping and synchronous rendering keep camera reads aligned with
engine updates. The focused experience limits extension overhead, but 60 Hz is a
target, not a guarantee: scene loading, camera capture and moving-view rendering
can exceed the frame budget and reduce state cadence and the
simulation-time/wall-time ratio. Slow-loop logs measure work only, excluding
deliberate pacing waits.

## Runtime Commander

The TCP commander on port `5556` takes one JSON command per line. A robot
is moved by the name it joined under, to a position in metres facing a `yaw`
in radians about +Z:

```json
{"command": "move_robot_root", "robot": "alpha", "position": [1.5, 0.0, 0.0], "yaw": 1.57}
```

A robot's limbs are driven through its own backbone over the limb pairings;
the scene commander's `move_robot` moves the robot the same way, to a
`target` in `world`.

## Runtime USD Loading

Spawn a USD asset, move it, remove it, over the TCP commander:

```json
{"command": "spawn_usd", "name": "MyObject", "path": "/absolute/path/to/object.usd", "position": [1.0, 0.0, 0.8], "yaw": 0.5, "scale": 1.0}
{"command": "move_object", "name": "MyObject", "position": [1.2, 0.2, 0.8]}
{"command": "remove", "name": "MyObject"}
```

The USD path must be accessible from the running Isaac Sim container. `yaw`
turns the object about +Z in radians; a spawn that names none stands as
authored.

Objects spawned through scene_manipulation (`obj_...` ids) belong to it: the
commander refuses to `spawn`, `spawn-isaac` or `remove` one of those names, and
the node logs the refusal as a failed runtime command. Remove or replace them
through scene_manipulation, which keeps their object state; `move` stays allowed.

## Isaac Sim Environments

The stage opens empty. scene_manipulation's `load_scene` references a built-in
Isaac Sim environment under `/World/RuntimeScene` by its asset id, replacing
the one loaded before it; `get_assets_list` lists them, among them:

```text
scene/simple_room
scene/warehouse_multiple_shelves
scene/office
```

The scene ids and the Isaac Sim paths behind them are in
`engine/_launcher.py`. Robots stand beside the runtime scene, not inside it,
so loading one leaves them where they are; `load_scene` and `clear_scene`
remove every object scene_manipulation spawned. `get_scene` names the scene
loaded last and its scale, and an empty asset id while the stage stands
empty. `get_assets_list` narrows the catalogue by the `kind`, `category`
and `query` its request sets, and `get_asset_categories` counts it per
category. `get_asset` gives the full entry of one asset: Isaac keeps no
landmark, work surface or wall of an asset, so it is the entry that
`get_assets_list` gives, and an asset id that names no asset is rejected.
`get_objects_list` lists every object scene_manipulation spawned with its
name and its pose as of the latest capture, each in its asset's
category and with the source `spawned`: an environment places no object of
its own and places no riser, so the sources `scene` and `riser` list
nothing. `get_object` answers one of
those objects from the same capture: its name, its pose and its scale, as
`get_objects_list` lists them. Isaac keeps no landmark and simulates no
state of an object, so `landmarks` is empty and no state field is present.
An object id that names no spawned object gets an error reply with
`rejected`, and before the first capture `get_object` answers as
`get_objects_list` and `get_object_states` do: an error reply with
`precondition_failed` and the reason. A `spawn_object` goal takes a `name`,
lowercase letters, digits and `_`, and the object stands under it; a name of
another form, or one a spawned object holds, is refused with `rejected`, and
nothing is spawned. A goal that gives no name, or an empty one, is named
after the last segment of its asset id: that segment lowercased, with each
character other than a lowercase letter, a digit or `_` made `_`, or
`object` when it is empty. So `props/blocks/red_block` gives `red_block`,
numbered `red_block_2`, `red_block_3` while that name is taken. The result
reports the name with the object id. A `feeder` of another form is refused
the same way, and an empty one names no feeder; Isaac keeps no setup record,
so a `feeder` that is a name changes nothing. A `spawn_object` or
`move_object` goal names its `target`, the pose of the object's origin in
`world`: an orientation, a unit quaternion `[x, y, z, w]`, turns the object
to it, and a target with no orientation stands a spawned object as authored
and keeps the orientation a moved object has.
Isaac keeps no landmark, so a `spawn_object` or `move_object` goal that
carries a `snap_to` is refused, naming the target to give instead, and
nothing is spawned or moved. A goal that gives neither a `target` nor a
`snap_to` is refused with `rejected`, saying to give it a target.

Every position, orientation and force of the scene is in `world`, the one
frame of the simulation. `get_objects_list`, `get_object`, `get_robots_list`,
`get_object_states` and the `object_states` stream give `frame` `world` and
`timestamp`, the simulated instant of their values, on the clock the joint
states are stamped with; `get_robots_list` gives each robot's `orientation`, a
turn about +z, and stamps the robots at the start of the engine clock while the
engine publishes a clock domain and has not stepped yet. A `spawn_object`,
`move_object`, `move_robot` or `apply_force` goal with no frame is in `world`,
one in another frame is refused with `unknown_frame` as it arrives, before
anything changes, and its timestamp, given or left out, places its value in
`world` at any time. `get_object_states` and the `object_states` stream give
a record for each robot the engine stands, from the feedback of its attach
goal that reports it standing: its record is its placement, the pose of its
robot frame, with the velocities there as of the step the snapshot is stamped
with, zero for a robot fixed to the world, and for a robot that rolls where
its wheels carried it and how fast they move it.
An orientation whose squared norm lies 0.01 or more from 1 is refused with
`rejected`, and each one taken is normalized; a `move_robot` target turns
about +z alone, and a target with no orientation keeps the heading the base
has.

Each scene goal is checked as it arrives. A goal that names an asset or an
object the stage does not hold, or a value it does not take, is refused with
`rejected`. A `move_robot` goal for a robot that does not stand on the stage
is refused with `resource_unavailable`, and a goal that arrives before the
asset catalogue is discovered is refused with `precondition_failed`. The
Isaac main thread checks the goal again when its command runs, since a
command queued before it can remove its object, and its robot can leave the
stage meanwhile: a check that fails there fails the goal with the same kind,
and a command that Isaac does not carry out fails it with `attempt_failed`.
Isaac serves `spawn_object` goals one at a time, so a spawn's name is
checked as its goal arrives, after every earlier spawn has ended.

Isaac holds no template, the kind of asset that scene_manipulation's `load_template` lays out anew at each seed. `get_assets_list` takes the kind `template` and lists no asset for it, `get_asset_categories` counts no category of that kind, and `get_asset` refuses a `template/<id>` with `rejected`, as it refuses each id that names no asset. Each `load_template` goal is refused with `rejected` as it arrives, also before the asset catalogue is discovered, and changes nothing on the stage.

Isaac gives an object its size when it spawns it, from the `scale` of its `spawn_object` goal, and changes no size after that. Each `resize_object` goal of scene_manipulation is refused with `rejected` as it arrives, also before the asset catalogue is discovered and for an `object_id` that names no object, and changes nothing on the stage. The refusal says what to do: remove the object and spawn it at another scale.

### Progress of a load or a spawn

A `load_scene` or `spawn_object` goal reports its progress on its feedback
in two messages. The first, sent as the goal is accepted and before its
command is queued, has `bytes_fetched` 0, `files_ready` 0 and `building`
false. The second, with `building` true, is sent once the Isaac main thread
starts the command. Isaac fetches no file itself, so both counts stay 0, and
the goal sends no other progress message.

So the goal is silent while its command waits for the main thread behind
the commands queued before it, and while USD resolves the scene or the
object from Isaac's asset root, a remote root included. A caller that bounds
the silence since the last message, as the scene commander does, bounds that
step too: a resolve that stays silent for longer than the caller's window is
reported as stalled, and the caller cancels the goal. A cancel does not stop
a command: the scene or the object still loads, and the goal completes with
the command's result.

Each message waits at most 5 s to be sent. When one is not sent in that
time, the goal sends no more progress messages, and the command runs and
completes the goal as usual.

## Robot asset bundles

The Isaac base image downloads one complete, prepared bundle per robot from the
`isaac-sim-assets` R2 bucket and bakes each under `/opt/robot_assets/<robot>/`:
the OpenArm bundle under `openarm/`, the SO-101's under `so101/`, the botshare
base's under `botshare_base/` and the platform's under `botshare_openarm_v2/`.
Their immutable versioned keys and SHA-256s are pinned in
`sim_base_images/isaac_assets.env`, with the SHA-256 of the stage each of the
SO-101's, the botshare base's and the platform's bundles holds. The Docker
build copies that file before downloading, so a pin change invalidates the
asset layer's cache. It checks every pin, downloads and verifies every archive,
checks the stage of the SO-101's, the botshare base's and the platform's
bundle, and only then extracts them, never falling back to a mutable asset
directory. Robot startup uses only the baked files and the head camera pack
below, with no GitHub access, asset conversion or conversion dependencies.

### OpenArm visual assets

The OpenArm bundle contains:

- `openarm_bimanual_v2.usd`, with its repaired visual references.
- `openarm_v2_visuals.usdc`, referenced through relative paths by all 21 v2 links.
- `openarm_bimanual.usd` and its three `configuration/` layers for v1.
- `openarm_visual_sources.json`, with the upstream revision, input checksums and
  original robot image digest.
- `openarm_description.LICENSE.txt`, the upstream Apache-2.0 license.
- `bundle_manifest.json`, with output checksums, tool versions, converter script
  hashes and validation results.

Each material-bearing mesh region keeps its source color, triangle topology,
normals and scene transform. The body scale, mirrored left-arm frames and gripper
offsets are retained. Link poses, joints, drives, masses and collision geometry
are unchanged. Robot stage dependencies resolve within the bundle; the
`OmniPBR.mdl` shader module is supplied locally by Isaac Sim.

### Head camera

The bundle is upstream's robot, which has no head camera. The ZED Mini on its
bracket under the head cover, as Enactic's `OpenArm_2.0_w_Head_Camera` CAD
assembly seats it on the pedestal, comes from the pack Waldo's
`tools/openarm_head_camera` (private-nodes-hub) derives from that CAD and
publishes to the public `waldo-assets` store: three OBJ meshes and one convex
collision hull in the frame of the CAD mount's origin, the stereo rig read off
the lens barrels, and provenance. A pack is immutable, keyed by the SHA-256 of
its inventory, and `engine/head_camera.py` pins that digest. The
`apptainer.def` stages the pack at image build into
`engine/assets/head_camera`, the index checked against the
digest and every file against the index, and node setup checks it again and
reads its meshes at every start, for the models whose entry says
`head_camera: true`. Each robot of such a model gets the meshes
under its own `openarm_body_link0`, the chest camera's parent, in the same
matte black as the arm links, with the hull as that link's collider. The
chest camera of each of those models' shared entry must sit at the pack's left
lens front, the eye the real ZED's rectified stream comes from, and the node
refuses to start otherwise. An OpenArm v1 and an SO-101 have no head camera.

A native run stages the pack by hand:

```bash
python3 sim_isaac/engine/head_camera.py fetch \
  sim_isaac/engine/assets/head_camera
```

A new derivation is a new pack: pin its digest in `head_camera.py`, move the
chest camera of `sim_robot_core`'s `openarm_v2` entry to the rig it prints,
and restage the node with `peppy node add sim_isaac -sb --force`.

### Asset maintenance

`scripts/build_visuals.py` and `scripts/prepare_assets.py` are CPU-only maintenance
tools, not image-build steps. Preparation verifies every source stage, COLLADA
mesh and the license, converts only the v2 visuals, and checks USD composition,
material bindings, unchanged nonvisual specs and all attachment transforms.
Archives have sorted entries and fixed timestamps, ownership and permissions.
Preparation refuses to overwrite an existing output.

From the repository root, extract the source stages from the image digest
pinned in `scripts/visual_sources.json`, at the directory that file names in
it. Creating the source container does not run Isaac or require a GPU:

```bash
source_image=$(python3 -c 'import json; print(json.load(open("sim_isaac/scripts/visual_sources.json"))["robot"]["image"])')
source_directory=$(python3 -c 'import json; print(json.load(open("sim_isaac/scripts/visual_sources.json"))["robot"]["directory"])')
source_container=$(docker create --platform linux/amd64 "$source_image")
mkdir -p /tmp/openarm-isaac-source
docker cp "$source_container:$source_directory/." /tmp/openarm-isaac-source/
docker rm "$source_container"

uv run --no-project --python 3.11 --with usd-core==26.11 \
  --with-requirements sim_isaac/scripts/requirements-visuals.txt \
  python sim_isaac/scripts/prepare_assets.py \
  --source-dir /tmp/openarm-isaac-source \
  --output /tmp/openarm-isaac-assets.tar.gz
```

The tool downloads checksum-pinned DAEs from the immutable upstream revision.
`--mesh-source-dir <directory>` instead accepts an offline directory containing
`<mesh-name>.dae` files and verifies the same checksums. Only the five pinned
source stages are copied; backup files are not bundled.

Publish the complete archive, not the visual library alone. Assign a bundle
version and retain the archive's checksum in its object key. Conditional creation
prevents overwriting an existing object:

```bash
bundle=/tmp/openarm-isaac-assets.tar.gz
version=2
checksum=$(sha256sum "$bundle" | cut -d ' ' -f 1)
key="openarm/${version}/${checksum}.tar.gz"
AWS_ACCESS_KEY_ID="$WALDO_R2_ACCESS_KEY_ID" \
AWS_SECRET_ACCESS_KEY="$WALDO_R2_SECRET_ACCESS_KEY" \
aws --endpoint-url "$WALDO_R2_JURISDICTION_ENDPOINT" s3api put-object \
  --bucket isaac-sim-assets --key "$key" --body "$bundle" \
  --if-none-match '*' --content-type application/gzip \
  --cache-control 'public, max-age=31536000, immutable'
```

Download the published object and verify its SHA-256 before setting
`ISAAC_ASSETS_KEY` and `ISAAC_ASSETS_SHA256` in `isaac_assets.env`. Bump
`ISAAC_IMAGE_REV` in `build_base_images.sh`, then use an authenticated Docker
builder to publish the base image. The build reads the bundles from R2 with
`WALDO_R2_ACCESS_KEY_ID` and `WALDO_R2_SECRET_ACCESS_KEY`:

```bash
bash sim_base_images/build_base_images.sh --isaac-only
```

The publisher stamps the node's `From:` tag. Commit the pin and tag together,
then restage the node with `peppy node add sim_isaac -sb --force`.

### The SO-101 stage

SO-101's description carries a URDF of the arm's joints and its links'
collision meshes, with no visual mesh and no inertia, so the SO-101's stage is
built from its MuJoCo model: the one in the release of Waldo's catalogue that
`sim_base_images/waldo_catalogue.py` pins, MuJoCo Menagerie's
`robotstudio_so101` (Apache-2.0) with the files Waldo lays over it. The MuJoCo
node bakes the same model and Waldo loads it, so the three engines stand the
same robot. `scripts/build_so101.py` compiles that MJCF
with MuJoCo and writes the stage from the compiled model: one link prim per
URDF link, with its mass, visual meshes and collision shapes, one revolute
joint per hinge with a position drive, the base fixed to the world by the
articulation's root joint, and the `gripper_frame_link` tool frame. Where
the model and the description differ the description wins: each joint's
limits are the URDF's, and `tests/test_so101_stage.py` holds the stage to it,
tool frame included. CPU only, no Isaac Sim. From the repository root, on
Linux x86_64 (the platform of the Isaac image), with the release staged by
`python3 sim_base_images/waldo_catalogue.py fetch /tmp/so101-release --robot so101`:

```bash
uv run --project sim_isaac/tests --locked --group dev \
  python sim_isaac/scripts/build_so101.py \
  --release /tmp/so101-release \
  --output /tmp/so101-isaac-assets \
  --date "$(date -I)" \
  --archive /tmp/so101-isaac-assets.tar.gz
```

The command runs the builder on the `mujoco`, `usd-core`, `numpy`,
`robot_description_py` and `control_core_py` that `sim_isaac/tests/uv.lock`
pins, the tools `tests/test_so101_stage.py` builds the stage with. The
description is the SO-101's model that `robot_description_py` bundles, its
URDF and its SRDF, whose arm's grasp link places the tool frame at the pose
its fixed transform gives.

The archive is published under its own SHA-256, as the OpenArm bundle is, at
`so101/<version>/<sha256>.tar.gz`, and pinned as `SO101_ASSETS_KEY` and
`SO101_ASSETS_SHA256` in `isaac_assets.env`, with the SHA-256 of its
`so101.usd` as `SO101_STAGE_SHA256`; the image build then follows the OpenArm
recipe above. The archive holds the stage, the model's `LICENSE`,
`MODIFICATIONS.md`, which says how the stage changes upstream's files, by
whom and on the `--date` of the build, and `bundle_manifest.json`, which
records the release and the tree the model came from, the digests of the
builder and of `scripts/mujoco_usd.py`, the digest `robot_description_py`
gives the SO-101's model (its URDF, its SRDF and its collision meshes), the
date, and the versions of the tools. An archive built again thus differs from
the pinned one when one of those differs, also when its stage is the same,
and a build of the same release on the same date packs to the same bytes. The
stage is what the tree is held to: on Linux x86_64 the same model, limits,
tool frame, builder and tools give the same `so101.usd` byte for byte, and
MuJoCo rounds what it compiles differently on another architecture.

`tests/test_so101_stage.py` builds the stage from the pinned release, which
it stages itself over the network, and the description `robot_description_py`
bundles, and on Linux x86_64 holds its SHA-256 to `SO101_STAGE_SHA256`.
`download_assets.sh` refuses a bundle whose stage is another. So a change of
the builder, of the release, of the description or of the `mujoco` pin that
moves the stage fails the suite until the bundle is built and pinned again:

```bash
uv run --project sim_isaac/tests --locked --group dev pytest sim_isaac/tests/test_so101_stage.py
```

`SO101_RELEASE` names the directory the pinned release is staged in; without
it the suite stages the pinned release. Where `PEPPY_ROBOT_ASSETS_DIR` holds a
baked stage, as in the image, the suite reads that stage.

### The botshare base's stage

The botshare base's stage is built from its MuJoCo model, as the SO-101's is:
the one in the release of Waldo's catalogue, which Waldo's
`tools/botshare` writes from the base's URDF, `robot_description`'s, so
the URDF is the one source of its geometry, and which the MuJoCo node bakes
and Waldo loads. `scripts/build_botshare_base.py` compiles that MJCF with its
mount body free and each body no joint moves fused into the body it hangs
from, MuJoCo's `fusestatic`, and writes the stage from the compiled model:
the mount body is the robot frame, `base_footprint`, with the sum of the
inertials of every link fixed to it, and each wheel a body of its own. The
MJCF's `lidar_link`, which carries the lidar's housing and its scan site,
hangs from the mount with no joint, so it is part of the mount: its mass adds
to the mount's, its inertia combines with the mount's about the mount's
frame, and its geoms stand on the mount at their place. Each link the URDF
fixes to a body stands under it as a prim of its name, so the depth camera
stands under `base_camera_link` and the lidar sweeps from `lidar_frame` under
`lidar_link`, on the mount, whose colliders its rays pass.
Each wheel turns on a revolute joint without limits
that carries the rate loop the MJCF runs it with: a velocity drive with no
stiffness, the `<velocity>` actuator's `kv` as its damping and the joint's
`actuatorfrcrange` as its maximum force, the `<intvelocity>` actuator's `kp`
as the joint's `peppy:rateLoop:integralGain` (N m/rad), and the joint's
armature. The engine reads the three back as the loop it runs. A collider
that takes no friction in the MJCF, a caster's sphere, takes none on the
stage, and each tire grips with the friction the MJCF gives it, in a material
named by that friction. Each mesh is drawn in a material named after it, of
its MJCF colour. The robot's prim roots the articulation with no joint to the
world. From the repository root, CPU only, with the release staged by
`python3 sim_base_images/waldo_catalogue.py fetch /tmp/botshare-release
--robot botshare_base`:

```bash
uv run --project sim_isaac/tests --locked --group dev \
  python sim_isaac/scripts/build_botshare_base.py \
  --release /tmp/botshare-release \
  --output /tmp/botshare-base-isaac-assets \
  --date "$(date -I)" \
  --archive /tmp/botshare-base-isaac-assets.tar.gz
```

The archive holds the stage, the `LICENSE`, `LICENSING.md` and `NOTICE.md` of
botshare's repository, the `PROVENANCE.yaml` of its meshes, whose licence
block gives their licences, `MODIFICATIONS.md`, which says how the stage
changes the meshes, by whom and on the `--date` of the build, and
`bundle_manifest.json`, and is published as the SO-101's is, at
`botshare_base/<version>/<sha256>.tar.gz`, and pinned as
`BOTSHARE_BASE_ASSETS_KEY` and `BOTSHARE_BASE_ASSETS_SHA256` in
`isaac_assets.env`, with the SHA-256 of its `botshare_base.usd` as
`BOTSHARE_BASE_STAGE_SHA256`, for the image to bake under
`/opt/robot_assets/botshare_base/`. `tests/test_botshare_base_stage.py` holds
the stage to the description, its bodies and their masses, the place of every
link and the wheels' joints, to the model, the mount's mass, center of mass
and inertia, the place of every geom, the rate loop of each wheel, the
contact of the tires and the casters and the color of each mesh, and to what
the engine reads off it, each wheel's loop and the lidar's mount, and on
Linux x86_64 holds its SHA-256 to `BOTSHARE_BASE_STAGE_SHA256`.
`download_assets.sh` refuses a bundle whose stage is another. So a change of
the builder, of the release, of the description or of the `mujoco` pin that
moves the stage fails the suite until the bundle is built and pinned again.
`BOTSHARE_RELEASE` names the directory the pinned release is staged in;
without it the suite stages the pinned release. Where
`PEPPY_ROBOT_ASSETS_DIR` holds a baked stage, as in the image, the suite
reads that stage.

### The stage of botshare's OpenArm-ready platform

The stage of botshare's OpenArm-ready platform, `botshare_openarm_v2`, is
built from its MuJoCo model as the botshare base's is: the one in the release
of Waldo's catalogue, which Waldo's `tools/botshare` writes from the
platform's URDF, with the arms' collision meshes from Enactic's
`openarm_description` and their drawn meshes from Enactic's `openarm_mujoco`.
`scripts/build_botshare_openarm_v2.py` writes the bodies, the colliders and
the wheels with their rate loops as `scripts/build_botshare_base.py` does
(`scripts/mujoco_usd.py`), and the lift's slide as a prismatic joint over the
description's travel whose linear drive is the MJCF's position servo on it:
its `kp` as the stiffness, its `kv` as the damping and its force cap, the
URDF's effort, as the maximum force. Each arm and finger joint a servo drives
is a revolute joint with that servo's drive, per degree, and each finger that
follows another has no drive: the engine binds it to the finger it follows as
the robot joins. From the repository root, CPU only, with the release staged
by `python3 sim_base_images/waldo_catalogue.py fetch /tmp/platform-release
--robot botshare_openarm_v2`:

```bash
uv run --project sim_isaac/tests --locked --group dev \
  python sim_isaac/scripts/build_botshare_openarm_v2.py \
  --release /tmp/platform-release \
  --output /tmp/botshare-openarm-v2-isaac-assets \
  --date "$(date -I)" \
  --archive /tmp/botshare-openarm-v2-isaac-assets.tar.gz
```

The archive holds the stage, the `LICENSE`, `LICENSING.md` and `NOTICE.md` of
each of botshare's two repositories, the license of each of Enactic's two,
the `PROVENANCE.yaml` of the base's meshes, `MODIFICATIONS.md` and
`bundle_manifest.json`, and is published at
`botshare_openarm_v2/<version>/<sha256>.tar.gz` and pinned as
`BOTSHARE_OPENARM_V2_ASSETS_KEY` and `BOTSHARE_OPENARM_V2_ASSETS_SHA256` in
`isaac_assets.env`, with the SHA-256 of its `botshare_openarm_v2.usd` as
`BOTSHARE_OPENARM_V2_STAGE_SHA256`. `tests/test_botshare_openarm_v2_stage.py`
holds the stage to the description, to the model and to what the engine reads
off it, the mass the lift's slide carries among it, and on Linux x86_64 holds
its SHA-256 to `BOTSHARE_OPENARM_V2_STAGE_SHA256`.
`BOTSHARE_OPENARM_V2_RELEASE` names the directory the pinned release is
staged in; without it the suite stages the pinned release.

## Tests

Run the GPU-free regression suites from the repository root:

```bash
uv run --project sim_isaac/tests --locked --group dev \
  pytest sim_isaac/tests
```

On Linux ARM64, PyPI has no `usd-core` distribution. The USD-specific tests
are skipped there; the installer, camera, lidar, startup and timing suites
still run.
A native OpenUSD installation from conda-forge supports asset preparation and
the USD tests on ARM64 without Isaac Sim or a GPU.

## Troubleshooting

Check that the runtime commander is listening:

```bash
ss -lntp | grep 5556
```

Inspect a Peppy run log:

```bash
grep -E \
'Isaac Sim takes robots|Isaac Sim did not boot|Runtime commander|Scene loaded|Runtime command failed|ERROR|Traceback' \
~/.peppy/logs/run/<RUN_ID>.log \
| tail -n 100
```

## Known Limitations

- Runtime task primitives may still need explicit collision, rigid-body and mass configuration for contact-rich manipulation.
- Converted OBJ assets may not preserve source materials or textures automatically.
- Runtime USD paths must be visible inside the Isaac Sim container.
- WebRTC requires the correct host IP to be supplied through `PEPPY_ISAAC_PUBLIC_IP`.
- Isaac Sim can require substantial RAM, swap, disk space and GPU memory.
- Isaac Sim holds no template, so it refuses each `load_template` goal with `rejected`.
- Isaac Sim resizes no object where it stands, so it refuses each `resize_object` goal with `rejected`.
- A robot that rolls stands with gravity on every link
  (`gravity_compensation: false`, and `attach` refuses `true`): the engine's
  compensation takes gravity off every rigid body under a robot's prim, the
  base and the wheels among them, and a robot that rolls grips the floor by
  its weight. The arms of botshare's OpenArm-ready platform hold against
  gravity on their servos alone.
- A stand or a leave of any robot stops the timeline, which sets every joint
  back on its stage, a lift's slide among them: the slide moves back to its
  setpoint from there at its lift's top speed.

## Feedback

Useful reports include:

- installation or image-build failures
- WebRTC connection problems
- GPU or memory issues
- articulation or joint-order issues of any model
- runtime commander failures
- scene placement or reachability problems
- additional manipulation-scene ideas
- Isaac Sim 6 compatibility issues

When reporting an issue, please include:

```bash
peppy --version
nvidia-smi
git rev-parse --short HEAD
```

and the relevant Peppy run log.
