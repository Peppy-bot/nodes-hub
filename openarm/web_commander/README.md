# openarm_web_commander

The browser control panel for the OpenArm (either model). It serves a page on
port 8765 by default, with one card per arm and one per gripper, each titled
with the name the wire carries (`left_arm`, `left_gripper`, ...), and three
interaction modes:

- **Streaming**: deadman-gated live control. Enabling an arm streams its joint
  and gripper setpoints continuously on its joint_link / gripper_link slots,
  whose writer the panel is for as long as it is linked. Per-arm controls:
  seven joint sliders, toward which the joint
  target ramps under the jog's speed and acceleration limits, and the gripper
  slider. The x/y/z sliders and the orientation arcball read the pose of the
  joint target here, in the robot frame, the root link of the robot's
  description.
- **Actions**: compose a target, either on the joint sliders or as a
  robot-frame pose on the x/y/z sliders and the arcball, then **Execute** fires
  a discrete governed move on the `limb_motion` contract slot
  (`move_arm_joints` for a joint target, `move_arm` for a pose, `move_gripper`
  for the jaw; the backbone serves them), with **Home Pose** / **Ready Pose**
  presets. A `move_arm` target names the robot frame with no timestamp, at the
  latest time, so the backbone places it where the robot frame stands when it
  accepts the goal; a
  pose whose orientation is no unit quaternion does not fire, and the status
  line says what to send. In Actions mode
  each arm card shows its per-move inputs: **move time (s)** and **settle
  timeout (s)**; below them the **joint move** group, the **angle tolerance
  (rad)** every joint settles within; and below that the **pose move** group,
  the grasp point's **position tolerance (m)** and **angle tolerance (rad)**.
  The group the next Execute does not fire dims. The backbone completes an arm
  move once the measured arm stands within the tolerance of the target at or
  after the planned end, and fails it with `timeout` and the remaining error
  once the timeout runs out. A panel move asks for no contact check (it
  leaves `contact_gap_m` out), so its settle alone ends it. The inputs are prefilled with 2 s, 2 s, 0.1 rad,
  20 mm and 0.15 rad, and send what the operator types; the backbone refuses a
  value out of its range with `rejected`. The status line shows each refusal
  and failure as its failure kind and message, such as `backbone refused the
  goal: leader_streaming: ...` or `move_arm (left_arm) failed: unreachable: ...`,
  and a cancelled move with its reason. The gripper card's **settle timeout
  (s)**, prefilled 2 s, is the longest the backbone waits after the commanded
  travel for the jaws to stand still. The move then reports where the jaws
  stand, and the status line says when they had not stood still by the
  timeout.
- **Gestures**: one button per baked choreography (wave, spiral, figure eight,
  shrug, clap) plus **Stop**. Gestures are
  authored in `src/gestures.rs` as joint keyframes or Cartesian curves, resolved
  to dense joint trajectories at bringup (reachability, joint limits, and
  velocity budgets are asserted there), and streamed through the same governed
  wire as live jogs. Playback starts with a smooth lead-in from the held
  target, and every gesture ends back at each arm's ready posture; while a
  gesture holds an arm, that arm cannot be enabled or fired.

The jog, the gestures and the setpoint streams step once per command period
(`command_rate_hz`) of the instance's clock: bound to a simulation, the jog and
the gestures move at their speeds in simulated time, and while the simulation's
time stands still they hold and no setpoint streams. When that clock goes back,
as when a simulation starts over, every deadman drops and a playing gesture
ends; each arm's target is then its next measured pose, and enabling the arm or
playing a gesture moves it again. The panel's view refreshes every 100 ms of the
machine's clock.

The governor row streams the operator's collision-avoidance toggle, distance
band, and EE speed cap to the backbone on `governor_control`, and the proximity
readout mirrors the backbone's closest-pair report, until 500 ms of the
instance's clock pass without one. Slider ranges, the Home Pose
and Ready Pose presets and the gestures' anchors come from the description of
the robot's model, which the panel asks the robot's initializer for on its
`robot_identity` link: the arm limits are the URDF's, the presets are the
SRDF's `home` and `ready` states, and the gripper axis is the opening fraction
(0 closed, 1 open). The panel binds its page during setup and serves it once
the initializer has named the model, asking again each second until it
answers, since the initializer may start after the panel. A model whose arms
are not the panel's ends the node with an error that names the served model
and the models of the panel's shape. The UI won't let you ask for an
angle the arm can't physically reach, and closing the page drops every deadman
and stops any playing gesture.

The status line shows the halt of the stack. The panel follows the fleet
listing on its `fleet` target, robot_leases' `changes`, and while the stack is
halted it shows `the stack is halted by <client> until peppy stack clear-halt`
on a line of its own above the status. The backbone holds the robot while the
stack is halted and while the backbone has no fleet listing (`peppy stack list`
tells which): it ignores the panel's streamed setpoints and refuses its moves,
each refusal showing on the status line as the move's failure, `halted`
during a halt. Once the halt ends (`peppy stack clear-halt`) and the backbone
reads the fleet, the halt line goes and the arms follow the panel again. While
the panel has no fleet listing, from its start until the daemon answers and
after it loses the follow until the daemon answers again, the line above the
status says `the panel has no fleet listing to tell whether the stack is
halted: run peppy stack list`. After a restart of the coordinator's daemon, the
panel has no fleet listing until a launch on the coordinator places the robot
on its machine again (`peppy stack launch LAUNCHER --place NAME@CORE_NODE`, or
`--join OPTION:NAME@CORE_NODE` for a robot that joined).

## Build

```sh
peppy node add /path/to/ws/nodes-hub/openarm/web_commander -sb --idle-timeout 1800
```

Re-run with `--force` after code changes. The node shows up at `Stage: Ready` in
`peppy stack list` once built.

## Run

It needs a running backbone, so the usual way is through a launcher; the
[openarm README](../README.md) has the complete sequence:

```sh
peppy stack launch openarm_simulation --with mujoco
```

You can also run it against a manually assembled stack: link the
`robot_identity` slot to the robot's initializer, the `limb_motion` and
`collision_status` slots to the backbone instance (the discrete moves and the
proximity feed), and each `observed_` slot to the driver of that arm or
gripper, or to its endpoint of a simulation (`simulation_inst/arms/left_arm`).
The panel reads the measured states there, so it shows them whoever drives the
arms. It drives each arm and each gripper on the slot of its name: write that
slot vacant (`--vacant-link 'left_arm=<why>'`) for a limb the panel only shows.
The `fleet` target takes no link: the daemon binds it to itself. The required
parameters have no defaults, so they are supplied too:

```sh
peppy node run openarm_web_commander:v1 \
    command_rate_hz=100 max_stream_ee_velocity_m_s=0.5 \
    joint_jog_acceleration_rad_s2=10.0 joint_jog_velocity_rad_s=1.0 \
    collision_governor_enabled=true d_stop=0.005 d_safe=0.02 \
    --link robot_identity@init_inst \
    --link limb_motion@backbone_inst \
    --link collision_status@backbone_inst \
    --link left_arm@backbone_inst/leader_left_arm \
    --link right_arm@backbone_inst/leader_right_arm \
    --link left_gripper@backbone_inst/leader_left_gripper \
    --link right_gripper@backbone_inst/leader_right_gripper \
    --link observed_left_arm@left_arm_inst \
    --link observed_right_arm@right_arm_inst \
    --link observed_left_gripper@left_gripper_inst \
    --link observed_right_gripper@right_gripper_inst
```

Then open the panel at one of the URLs the command prints under `Web pages:`
(`peppy stack list` shows them again under `Instance endpoints`). `http_port`
is the port the panel prefers: when another process already holds it, as a
second copy of this commander on one host does, the panel takes a port from
the operating system, and the printed URLs carry that port. `http_host` is a
literal IP address; set it to `127.0.0.1` to restrict the panel to loopback.
The page reconnects automatically if the node restarts on the same port, and
shows `disconnected` if it came back on another one (see **The panel is not
on port 8765**).

A gripper that reports effort control (v2's POS_FORCE force cap)
adds a **max effort** slider under its opening
slider, bounded by the gripper's reported ceiling and applied to both streamed
openings and discrete moves; grippers without effort control (v1, the sims)
hide it.

## Troubleshooting

**The page loads but nothing moves**
Backbone isn't up or isn't healthy. Check `peppy stack list`, then
`peppy node info openarm_backbone:v1`.

**The status line says the stack is halted**
A client halted the stack (`peppy stack halt` is one), and the line names it.
The backbone holds the arms until `peppy stack clear-halt`; `peppy stack list`
shows the halt.

**The arms hold while the status line shows no halt**
The backbone holds the arms while the stack is halted and while the backbone
has no fleet listing, and refuses each move then with ``the backbone has no
fleet listing: it holds the robot until the daemon answers; after a restart of
the coordinator's daemon, launch the robot on its machine again from the
coordinator (`peppy stack launch LAUNCHER --place NAME@CORE_NODE`, or
`--join OPTION:NAME@CORE_NODE` for a robot that joined); `peppy stack list`
tells whether the stack is halted or the backbone has no fleet listing``. With
the stack not halted, the backbone has no listing, and its hold ends once it
reads the fleet.

**The status line says the panel has no fleet listing**
The panel cannot read the fleet from its daemon, so it cannot tell whether the
stack is halted. `peppy stack list` shows whether it is. The panel follows the
fleet again a second after each loss, and the line goes at the first listing.
After a restart of the coordinator's daemon, the line stays until a launch on
the coordinator places the robot on its machine again (`peppy stack launch
LAUNCHER --place NAME@CORE_NODE`, or `--join OPTION:NAME@CORE_NODE` for a robot
that joined).

**The status line says a move or gesture is still in flight**
Each arm takes one discrete move at a time and one gesture plays at a time; wait
for the badge to flip back to idle (or press Stop) before firing again.

**A gesture refuses to start**
Its arms must be disabled, idle, and measured: turn off streaming for the
involved arms and wait for state feedback to arrive.

**The panel is not on port 8765**
Another process holds it, so the panel took one from the operating system. The
URLs the launch printed carry the port it took, and so do `peppy stack list`
and `peppy node info`:

```bash
peppy node info openarm_web_commander:v1     # lists each instance's panel URLs
```

To put it back on a fixed port, find whatever holds 8765 (`peppy stack list`
for another instance, and `peppy node stop <instance_id>` to stop it) or launch
this instance with a different `http_port`.
