# openarm_web_commander

The browser control panel of a robot with two OpenArm arms: the OpenArm (either
model) on its table, or botshare's platform on its mobile base
(`botshare_openarm_v2`). It serves a page on port 8765 by default, with one card
per arm and one per gripper, each titled with the name the wire carries
(`left_arm`, `left_gripper`, ...), a card for the base and one for the lift on a
robot that stands on a base, and three interaction modes:

- **Streaming**: deadman-gated live control. Enabling an arm streams its joint
  and gripper setpoints continuously on its joint_link / gripper_link pairing
  slots. Per-arm controls: seven joint sliders, toward which the joint
  target ramps under the jog's speed and acceleration limits, and the gripper
  slider. The x/y/z sliders and the orientation arcball read the pose of the
  joint target here, in the robot frame, the root link of the robot's
  description, with the arm's base where it stands (**The lift**).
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
  once the timeout runs out. A panel move asks for no contact check
  (`contact_gap_m` 0), so its settle alone ends it. The inputs are prefilled with 2 s, 2 s, 0.1 rad,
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

The governor row streams the operator's collision-avoidance toggle, distance
band, and EE speed cap to the backbone on `governor_control`, and the proximity
readout mirrors the backbone's closest-pair report. Slider ranges, the Home Pose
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

### Drive controls

On a robot whose model stands on a mobile base (a differential base: two
wheels, the continuous joints that no group of its SRDF holds), the **base**
card drives the base over `drive_link`, as its leader on the `base` slot,
through the robot's backbone. A robot with no base has no card, and the panel
sends nothing on the slot.

- **The stick.** Held with the pointer, up and down drive forward and back,
  left and right turn; let go, it rests. On a base that drives sideways, a
  second stick drives left and right.
- **The arrow keys**, from anywhere on the page but a field, a slider or a
  menu: up and down drive forward and back, left and right turn. With Shift
  held, left and right drive sideways on a base that drives sideways.
- **A gamepad** of the standard mapping drives while its right shoulder
  button is held: the left stick forward, back and sideways, the right
  stick's left and right the turn, and its up and down the steps of the lift
  (**The lift**).

A stick rests while it lies within 0.05 of its center, control_core's rest
band, which the node sends the page in each snapshot; past it, the
deflection beyond 0.05 is scaled so that a full deflection gives 1. A full
deflection asks for the base's limit in its direction, as its newest
`drive_states` gives it (base_state's `describe_base` limits), and a partial
one that fraction; on each axis the controls together give the deflection of
the largest magnitude. While the base follows, the node sends it the setpoint
every 0.05 s on its clock, in the robot frame at the latest time. When the
controls rest, the page goes silent for 0.25 s, the page's socket closes or the
base stops following, the node sends the release burst, zeros every 0.05 s for
0.25 s and at least 3 of them, then nothing, and the base comes to rest.

The card's line says whether the base follows, or why not: its
`drive_states` cannot be read, it does not report, or its `follow_state` holds
it (its mode, a silence of its motion sensing, a robot stop, a goal of its base
node). A page that loses focus or hides, a closed socket, the Motors tab and
each change of the base's pair rest every control, and a control held through
a rest drives again only from a new press. control_core's `drive_controls`
maps the controls to setpoints, as it does for Waldo's drive controls.

### The lift

On a robot whose arms ride a lift, botshare's platform among them, the panel
reads the lift's position from `lift_states` on its `lift_state` slot, which
the robot's backbone serves. Each arm's poses, its x/y/z sliders' reach among
them, read with its base where the lift's newest measured position puts it:
the lift moves every point it carries along +Z of the robot frame, so the
reach is the arm's reach with the lift at its lower limit, raised by the
lift's travel from there. Until the first `lift_states` the arms take no
place: their pose readouts show `---`, the x/y/z sliders take no input, and a
pose move does not fire, the status line saying why. A lift that falls silent
leaves its newest position standing. A joint move and a gesture play in joint
space, the same at any position of the lift. A robot with no lift reads no
`lift_states`.

The **lift** card steps the lift, as `lift_motion`'s leader on the
`lift_motion` slot, which the robot's backbone serves. The node asks the
lift's `describe_lift` once, and again at a press of a step after a call
that failed. A step goes while it is held: the card's **Step up** or **Step
down** button held with the pointer, PageUp or PageDown from where the arrow
keys drive, or the gamepad's right stick's up or down while its right
shoulder button is held. The right stick, and the turn and the lift of the
controls together, register one axis at a time: the axis that leaves its rest
first, the turn or the lift, holds until both rest, and the other counts as at
rest meanwhile; when both leave their rest at once, the larger takes it, the
turn on a tie. So a diagonal push turns the base or steps the lift, never
both.

While a step is held, the node sends `move_lift` goals, one at a time. On a
lift with named states, each goes to the nearest named state more than 0.002 m
above the lift's newest measured position for a step up, or below it for a
step down, and settles within 0.002 m of it. On a lift with none, each goes to
the newest measured position plus `describe_lift`'s `step_length` for a step
up, or minus it for a step down, within the lift's limits, and settles within
half its travel; a step of less than 0.001 m sends no goal. Each asks
`duration_s` 0, the fastest the lift's limits allow, and `settle_timeout_s`
the time its travel takes at `max_velocity`, at most 60. When a goal completes
and the step is still held, the next goes from the new measured position. When
the step is released, when the page goes silent for 0.25 s, and when its
socket closes, the node cancels the running goal. The lift's node refuses a
`move_lift` while a leader of `drive_link` streams to the base, until 0.5 s
pass after its last setpoint arrives. So a step held while this panel drives
the base, or within 0.5 s and one step of the node's drive loop of its last
setpoint, a zero of its release burst included, waits, and its goal goes once
those pass while the step is still held: the step of the loop covers the
setpoint's way to the base. A goal the lift's node refuses (`leader_streaming`
while another leader drives the base, `precondition_failed` while the base
moves), one that fails, one that another caller ends, such as a robot stop, one
that reaches the last step in its direction, and a press with no step left
that way stop the held step: nothing more goes until it is released.

The card's line says how the steps go: the target of the goal that runs,
that the lift stops, that it stands at its highest or lowest step, each
refusal, failure and end with why, until the next press, and, while a step is
held and no goal goes, that the panel reaches no lift (its `lift_state` or
`lift_motion` slot vacant), that it reads the lift's description, that the
description cannot be read, with why, that the lift does not report (no
`lift_states` within 0.5 s, `lift_state`'s bound of silence), or that the step
waits for 0.5 s to pass after this panel's last setpoint to the base.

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

You can also run it against a manually assembled stack. Every declared slot
must be linked at start: the `robot_identity` slot to the robot's initializer,
the `limb_motion` and `collision_status` slots to the backbone instance (the
discrete moves and the proximity feed), and each per-arm
state slot to that arm's or gripper's instance (sim followers here, the
drivers on real hardware). The required parameters have no defaults, so they
are supplied too:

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
    --link observed_right_gripper@right_gripper_inst \
    --vacant-link 'base=the OpenArm on its table has no mobile base' \
    --vacant-link 'lift_state=the OpenArm on its table has no lift' \
    --vacant-link 'lift_motion=the OpenArm on its table has no lift'
```

On botshare's platform, the `base` slot pairs with the backbone's leader slot
of the base, and the `lift_state` and `lift_motion` slots link the backbone:
`--link base@backbone_inst/leader_base --link lift_state@backbone_inst
--link lift_motion@backbone_inst`.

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
