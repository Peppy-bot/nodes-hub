# xr_commander

A robot-agnostic teleoperation leader driven from a WebXR headset.

It serves a WebXR page the headset's browser opens, reads the operator's
controller poses, buttons and thumbsticks off that session, and streams a
Cartesian setpoint per hand plus a gripper opening per hand, and a velocity to
the robot's mobile base. Any bound camera is relayed back into the headset as a
named WebRTC track.

The node carries no kinematics and names no robot. It reads where each
end-effector is and writes where it should be; solving that pose into joints, and
bounding what the joints may do to reach it, are the follower's business. The
base's node limits how fast the base's velocity changes.

## Making a robot drivable from a headset

One headset serves the whole stack. The arms, the grippers and the mobile base
of every robot that should be drivable from it are linked to the headset's
slots, an arm and a gripper per hand. The controllers drive one robot at a
time: the one chosen on the headset's page. Implement these on the robot's
side and link them in a launcher. No code here changes.

| Interface | Kind | Your robot's side | Slots on this node |
|---|---|---|---|
| `pose_link/v1` | contract | implementer | `left_arm`, `right_arm` (any number of robots; the headset writes to the chosen robot's while a person drives it) |
| `gripper_link/v1` | contract | implementer | `left_gripper`, `right_gripper` (any number of robots; the headset writes to the chosen robot's while a person drives it) |
| `drive_link/v1` | contract | implementer | `base` (any number of robots; the headset writes to the chosen robot's while a person drives it) |
| `rgb_camera/v1` | contract | implementer | `color_cameras` (any number) |
| `rgbd_camera/v1` | contract | implementer | `rgbd_cameras` (any number, colour half only) |
| `postures/v1` | contract | implementer | `postures` (any number; the chosen robot's takes the face buttons) |
| `robot_stop/v1` | contract | implementer | `robot_stop` (any number; a squeeze stops the moves in flight on the robot it takes) |
| `episode_recording/v1` | contract | implementer | `recorder` (any number; the chosen robot's takes the left face buttons) |

The three links are defined in `contracts-hub` (`robot/pose_link.json5`,
`robot/gripper_link.json5`, `robot/drive_link.json5`). On the wire:
positions are metres, orientations are unit quaternions `[x, y, z, w]`
(scalar last), each `pose_states` message names the follower's robot frame
in `frame`, and each setpoint of an arm names the frame
of the measured pose its hand anchored on, and in `timestamp` the time of its
tick on the instance's clock, the clock of transforms, so a follower drops by
its age a setpoint that a stall held back.
A measured pose in another frame than that anchor re-anchors the hand on the
arm where it is measured, as a measured pose that jumps does. A gripper opening
is a fraction of full travel, 0 closed to 1 fully open; `max_effort` 0 means
the follower's configured ceiling. A base's setpoint omits `frame` to command
the robot frame. It gives `linear_velocity` as `[x, y, 0]` (m/s) and
`angular_velocity` as `[0, 0, turn]` (rad/s), each within
the limits that the base's newest `drive_states` gives, as base_state's
`describe_base` gives them.

Every slot is optional. A robot is named by the copy its backbone runs in,
or, outside any copy, by its backbone's instance id. The headset drives only
the robots of the fleet listing, the copies of the stack: a robot that a
launcher deploys outside any copy shows on the page, and a squeeze on it
does nothing. The launcher links the headset to the parts that the robot has:
the right side for a single-arm robot, and no gripper for a robot without
one. It does so under the option that selects the robot, with the robot's
postures, robot_stop, recorder and cameras, so a robot that joins later brings
them with it:

```json5
{
  target: "headset_inst",
  add_links: {
    left_arm: ["backbone_inst/leader_left_arm_pose"],
    right_arm: ["backbone_inst/leader_right_arm_pose"],
    left_gripper: ["backbone_inst/leader_left_gripper"],
    right_gripper: ["backbone_inst/leader_right_gripper"],
    postures: ["backbone_inst"],
    robot_stop: ["backbone_inst"],
    rgbd_cameras: ["chest"],
  },
}
```

For a mobile base, the launcher links its backbone, and the backbone's
robot_stop for the squeeze:
`add_links: { base: ["backbone_inst"], robot_stop: ["backbone_inst"] }`.
The page's **Robot** card lists the robots with a linked arm, gripper or base
in name order and picks the one to drive; it works from a laptop's browser as
well as the headset's. Until a robot is chosen, or while the
chosen one is away, the controllers keep the robot they are driving; if that
robot leaves, they fall back to the first robot in the slots. When the chosen
robot returns, it takes over again.

The headset shows the chosen robot's cameras, one panel per camera role,
where the role is the camera's instance id in the robot's fragment
(`wrist_left`, `chest`). The roles `wrist_left` and `wrist_right` are
special: those panels anchor to the controllers instead of floating. A robot
with one linked arm, such as the SO-101, shows its one `wrist` camera on the
wrist panel of the hand that drives it. `status` is reserved for the status
panel while it is on. When another robot is chosen, the hands and the panels
switch to it at once: the page drops the panels the new robot has no camera
for and adds its own. Every panel is fed the chosen robot's newest frame 30
times a second, the rate the headset's video tracks play at, and a camera
that stops delivering reads NO SIGNAL.

## The write access of an arm, a gripper and a base

One node at a time writes to each arm, each gripper and each base: the daemon
gives the write access of a device to one writer and refuses every other one
at once. The headset declares its arm, gripper and base slots with
`write_access: "on_demand"`: being linked to a device drives nothing and
excludes nobody, so a headset, a console and a program that declare the same
can be linked to one robot and drive it in turn.

- **Taking it.** A squeeze takes the arm and the gripper of its hand, both or
  neither, and one for the base takes the base. Each takes the robot's lease
  first, or takes the robot over, then the write access, then stops the planned
  moves in flight, and only then streams.
- **A device that another node drives.** The squeeze is refused at once, and
  the row of the hand or of the base names the node: `squeeze refused:
  policy_inst drives the right arm`, or `squeeze refused: navigator_inst
  drives the base`. A hand that got one of its arm and its gripper gives it
  back at once and drives neither. The headset stops no move of the robot and
  gives back the lease when nothing else holds it. What the other hand and the
  thumbsticks drive goes on under the lease, and so does a posture move.
- **Giving it back.** A hand keeps its write access while its grip is held,
  and the base's stays while either grip is held on the base, the sticks at
  rest or not. After the let-go, the headset ends the release burst, gives the
  write access back, and the lease or the take-over last. A write access whose answer
  comes after the grip was released goes back at once, and nothing moves.
- **An end from outside.** When the device's node stops, or an operator frees
  the device (`peppy node free`), the headset lets go of what it drove with
  that device alone, and the row says so. An arm and a base get no release
  burst then; an arm whose gripper is freed gets its burst, then goes back.
  The held grip drives that hand, or the base, no more until it is released
  and squeezed again; the rest goes on.

## Robot leases

The headset holds the robot lease of the robot a person drives, so a program
that asks the stack before it moves a robot never takes that robot from a
person, and a person never drives a robot that a program holds. Its daemon
target `fleet` (`robot_leases:v1`) needs a scope with `changes` and `lease`; the
launcher gives it on the instance, which runs on the coordinator machine,
outside any copy:

```json5
{ instance_id: "headset_inst", daemon_scopes: { fleet: { members: ["changes", "lease"] } } }
```

- **The lease follows the grip.** A squeeze on a robot that the headset does
  not drive yet takes the robot's lease under the name `driven from the
  headset`, takes the write access of what it drives, stops the planned moves
  in flight on the robot (`stop` of `robot_stop`, with that name as the
  reason), and only then streams. The headset releases the lease once no hand
  drives the robot's arms or its base, after the release burst of the last of
  them and the return of every write access on the robot, and no posture move
  of its own runs.
- **A held robot.** While another client holds the lease, a squeeze does
  nothing and the hand's row names the holder and the lease name. The other
  clients see the lease in the fleet listing under the holder
  `headset_inst`, and each of their refusals names it.
- **Take-over.** While the holder opened its lease for a take-over, such as a
  suspended run, a squeeze or a posture press takes the robot over
  (`take_over`) in place of the lease, then takes the write access, stops the
  moves in flight and drives. The take-over goes back (`end_take_over`) where
  the lease would. When the holder closes the lease, the headset lets go.
- **One person per robot.** The daemon lets one commander at a time take a
  robot over. So while another commander, such as Waldo's hands and stick,
  drives one arm of the robot, a squeeze for the other arm or for the base does
  nothing, a posture press starts no move, and the row names that commander. It
  is refused before the headset asks for a write access or a stop, so the other
  commander drives on. Once that commander has let go of everything on the robot,
  a new squeeze takes it over.
- **The halt.** At `peppy stack halt` the lease ends, and the headset lets go
  as at a grip release: the release burst holds the arm where it is
  measured. Each squeeze and press then does nothing, and its row says why.
  After `peppy stack clear-halt` nothing starts by itself: a squeeze held
  through the halt drives nothing until it is released, and a new squeeze
  takes the lease again.
- **Letting go.** The headset also lets go when its lease ends, and at once
  when its `changes` or `lease` goal ends. The lease feedback names the
  robot of each lease that ends: the headset asks the daemon (`check_move`)
  whether it may still move that robot, and lets go unless a fleet listing
  as recent as a yes names it as the holder. A squeeze held through a let-go
  of the chosen robot, a refused lease, a change of robot or the loss of the
  robot's arm, gripper or base drives nothing until it is released, on every
  grip it drives: its hand's arm and gripper, and the base. A squeeze or a press
  still waiting when the headset lets go of its robot is dropped, and its
  row says why, so nothing started before a let-go runs after it. While the
  headset asks the daemon whether a lease of the robot ended, a squeeze
  waits for the answer. The headset starts the goals again as soon as its
  daemon answers; while the daemon does not answer, each squeeze and press
  does nothing. When the daemon refuses a goal, nothing drives until the
  next launch, except for a `lease` goal refused while the daemon still
  ends the last one, which the headset asks for again.
- **Lost answers.** The headset releases the lease of a take whose answer
  does not come; the daemon refuses that release when the take never
  reached it. The headset numbers its take-overs of each robot, and ends the
  newest one by its number, whether its answer came or not: the daemon then
  refuses that take-over and each one before it, however late it reads them.
  The daemon keeps this while the headset's `lease` goal runs, so the headset
  ends the newest one again once a new goal runs. When the fleet listing names
  the headset as the holder of a robot it neither holds nor works on, such as
  a take the daemon served after that release, the headset releases that lease
  too. A posture move whose goal send or result is lost on the robot's backbone
  is stopped before its lease is released. After a let-go, such as at a halt,
  it is stopped too, unless another client holds the robot by then.

The headset's streams end with their write access, which goes back before the
lease: a program that takes the lease finds no stream of the headset on the
robot, and the backbone refuses none of its goals with `leader_streaming`.
After a let-go at once, such as at a lost lease, these refusals can last until
the headset sees the change, then for the release burst.

## Operating it

Open the URL the node prints at startup in the headset's browser and press
**Start**, or **Start Passthrough** to see the room around the panels. The
page is teleop_xr's; it holds the **Robot** card, which lists each linked
robot with who holds it, read from this node's `/robot` route and kept
current by its `/robot/events` stream, and the camera feeds, which list the
headset's panels from the first load. Without a bound camera only the
status panel shows (nothing at all with it disabled); the robot view is
whatever camera you bind.

- **Grip button**: the deadman and clutch, per hand. Squeeze to engage that
  hand: the headset takes the robot first (see Robot leases), and a refused
  squeeze says why on the hand's row for three seconds; the grip drives
  nothing until it is released. Release to let go. Letting go streams the
  measured pose for a quarter second and at least three setpoints, so the
  follower stops where it is, and then that hand's slots fall silent until
  the next squeeze. A squeeze on a robot whose arm has no fresh measured
  pose says `squeeze refused: no measured pose` on the hand's row for three
  seconds.
- **Motion**: relative to the squeeze. The hand starts from the pose the arm
  measures once the robot is taken and its planned moves are stopped, so an
  arm that another client moved since the last release stays where it is; with
  no fresh measured pose then, the hand sends nothing until one comes. The
  commanded pose is that start, displaced by your hand's motion since,
  scaled by `motion_scale` (orientation is never scaled). Release, reposition,
  and squeeze again to re-centre.
- **Trigger**: the gripper, analog. Released rests at `gripper_open_fraction`
  of full travel, fully pulled is closed. Streamed only while that hand's grip
  is held, so releasing the grip freezes the grasp; match the trigger to the
  held opening before re-engaging, or the gripper springs back open.
- **Face buttons** (right controller): **A** (the lower button) fires the
  chosen robot's whole-robot `move_to_home` action, which closes the
  grippers before the arms move, **B** fires `move_to_ready`, which sends
  the grippers no command; each is a planned move that runs to completion on
  its own.
  A press takes the robot as a squeeze does and keeps it for the move. A
  squeeze stops the move in flight and takes manual control back. A press
  does nothing while a grip is held, just after a grip is released, while a
  posture move runs, or while the chosen robot has no postures action.
- **Face buttons** (left controller): the chosen robot's dataset recorder.
  **X** starts an episode under the current task label; the next press stops
  and saves it, and the panel row shows `saving...` until the recorder's
  result lands. The row then shows `saved episode <n>`, with the count of
  video frames missing when the videos of the episode miss frames: do not
  train on such an episode. Holding **Y** for a second finishes the session:
  the dataset finalizes and a fresh one opens in place. If the robot changes
  during an episode, the episode keeps its row and X still stops it. With no
  episode in flight, the buttons do nothing while the chosen robot has no
  recorder.
- **Thumbsticks**: the base, while either grip is held on a robot that has
  one. The squeeze takes the robot as it does for an arm, and the write access
  of its base. The base drives once a `drive_states` that reports that the
  base follows arrives more than 0.5 s after the stop's answer, counted on the
  instance's clock. The left thumbstick drives forward and back, and sideways on a base whose limits give
  a y range other than 0 to 0; the right thumbstick's left and right turn the
  base. A full deflection drives at the limit in that direction that the
  base's newest `drive_states` gives, a partial one at that fraction, so a
  `drive_states` with other limits scales the next setpoint. A stick rests
  when the velocity it commands on this base is zero: a sideways deflection on
  a base whose y range is 0 to 0 rests, and so does any deflection within 0.05
  of rest, as joy's `deadzone` does. The headset streams only while the sticks
  command a velocity other than zero. When every stick rests, or the grip is
  released, the base gets zero velocity for a quarter second and at least
  three setpoints, then nothing, and the base's node brings it to rest.
  While the base does not follow (the fleet hold, while the stack is halted or
  the base's node has no fleet listing, which `peppy stack list` tells apart;
  or its mode, a silence of its sensing, a robot stop or a goal of the base's
  node holds it), the headset streams it nothing but that burst, and once it
  follows again with a nonzero `motion_epoch`, a stick still held drives
  at once. Each movement echoes the `motion_epoch` and `timestamp` of the
  base report used to scale it. The base uses them to reject delayed motion.
  When a floating-point timestamp spans multiple nanoseconds, the headset
  sends the preceding representable time to account for rounding. Release
  zeros omit `timestamp`. To cover a delayed report arriving as the stick
  rests, they cycle through the last movement's epoch, the previous distinct
  epoch used for movement within 0.5 s, and the newest report's epoch.
  A missing or zero epoch in this cycle defaults to the last movement's
  epoch. After a robot stop the headset sends, the base drives only from
  a `drive_states` that arrives more than 0.5 s after the stop's answer
  or refusal.
- **Changing the robot**: choosing another robot releases both hands and the base. The previous robot stops where it is, and the next squeeze engages the new one. A grip held through the change drives nothing until it is released; the status panel says so.

The mapping assumes you share the robot's facing (natural once your view is
the robot's camera). Motion is relative to the squeeze, so standing elsewhere
mostly costs intuition, not correctness.

### The status panel

A headset has no console, so a floating `status` panel carries the state
that decides whether a hand can drive: whether the headset link is live, the
chosen robot and who holds it, and per hand whether it has a controller, a
held grip, a fresh measurement from its follower, and an engagement. While
the chosen robot has a base, the `BASE` row says why the base does not
follow, by its newest `drive_states`, or that the base does not report once
0.5 s of the instance's clock pass with none; else whether a grip drives it,
and while a stop of the robot holds it, "waiting for the base". The
`ROBOT` row gives the chosen robot's state with the Robot card's words, why
the headset let go of it for three seconds, or why the headset cannot ask
the fleet: the daemon is lost, or refused the fleet. It answers "why is
nothing moving" without taking the headset off. It floats above the middle
of the row of camera panels (above the chest camera's panel when that is the
only floating one) and moves like a camera panel. It is on by default; `status_panel_enabled:
false` hides it. The right hand's row (the only row, on a one-armed robot)
reports the posture buttons: "moving to home..." while the move runs, then
"move to home completed", "move to home cancelled", "move to home failed:
<cause>" or "move to home refused: <cause>" for three seconds. A press that
does nothing says why for three seconds: "move to home ignored: release the
grip first", "move to home ignored: the grip was just released", "move to
home ignored: still moving to ready", "move to home: bravo has no postures",
and a second press while a move starts says "still moving to" at once. A
refused squeeze says why on its hand's row for three seconds: "squeeze
refused: <cause>", and on the `BASE` row when it asked for the base. A
squeeze on a robot whose base does not report says `squeeze refused: the
base does not report` there. A `drive_states` whose `follow_state` or limits
`drive_link` does not allow is dropped and logged once, and the `BASE` row
names the value until the base sends one the headset keeps.

While the chosen robot has a recorder it also carries the task line: what
the next episode records as, so the label is visible without taking the
headset off. Its alert and motor sections appear only while something is
wired to them.

### Where the page is and how far the headset is, on the wire

The node implements the `headset/v1` contract for someone who is not wearing
the headset. The Waldo simulation's `headset_teleop` panel reads its two
topics: it offers the link that opens the page in the headset, and shows the
headset's state beside it.

The `page` topic says where the page is. Its message carries
`urls`: the page's URLs, one per address of this machine, the outbound
route first (empty when `https_host` is a loopback address or the machine
has no network address). It goes out once the page is up, and the topic
retains it, so a consumer that subscribes later reads it at once.

The `state` topic says how far the headset is. It goes out once the page is up
and at each change, and the topic retains the newest:

| `state` | Meaning |
| --- | --- |
| `waiting` | No browser has the page open. |
| `page_open` | A browser has the page open, and no headset session runs on it. |
| `driving` | A headset session runs: its newest frame is at most `stale_timeout_s` old. |

`page_open` does not say that a headset is there: a laptop that opens the page
gives the same state, since no request tells the two apart for every headset.
`driving` does not say that the robot moves: a hand drives only while its grip
is held. The press on Start is not a session yet, since the browser may still
ask for a permission: the state changes once the session gives the head or a
controller a pose. A page is open while it holds one of the connections that it
keeps to the node, so one of two open pages that closes changes nothing. A
headset that is switched off closes nothing: the node ends its connections once
they have answered nothing for 25 s.

### The chosen robot's sensors in a simulation

A simulation streams each camera of a robot at 1 Hz until a holder holds it
over `sim_sensor_streams:v1`, and at the camera's own rate while one does.
While a headset page is in session (it sent an XR frame in the last 5 s),
the headset holds every sensor of the chosen robot under the holder name
`headset`, so that its panels show that robot's cameras at their own rate.
Without a session it holds nothing: a launcher deploys the headset beside a
simulation whether or not someone wears it, and the chosen robot falls back
to the first robot linked, which would keep that robot's cameras live for
nobody. The headset renews the hold a third of the way through each hold
length (`hold_ms`) that the simulation answers with. When another robot is
chosen, no robot is linked or the session ends, it releases its hold on the robot it held
before, and it releases its hold when the node stops. A hold that gets an error reply, or whose call fails, is logged once and
tried again a second later; until then the cameras stream at 1 Hz. The
launcher binds the simulation to the `sensor_streams` slot. On a physical
stack the slot is vacant, and the headset holds nothing.

### Naming the task

Every recorded frame carries a task label, which LeRobot stores once per
distinct string and policies read back as their language instruction. It
should name what is being demonstrated ("pick up the red block and place it in
the bin"), not the setup.

The operator sets it, and nothing else does: no launch argument, no default.
A session starts with no label, and anything recorded before one is set goes
down as `unnamed teleop task` rather than being refused, since a lost
demonstration cannot be recovered while a uniform placeholder is one string to
correct afterwards. The panel's task line reads `NOT SET (unnamed)` until then
so an unnamed session is obvious in the headset, and the startup log names the
placeholder and points at the page.

`/task` on the same origin is that page: a plain form, so the headset's
browser can set it before you press Start, or a second person can set it from
a laptop while the session runs. A change applies to the next episode; the one
recording keeps the label it started with. Blank, over-long, and control
characters are refused, and a refusal leaves the previous label in place, so a
bad edit cannot unset a label episodes are already recording under.

The page is always served; the task line shows only while the chosen robot has
a recorder.

## Reaching it from the headset

WebXR is only available in a secure context. Public CAs do not issue
certificates for LAN addresses, so the node generates a self-signed
certificate on first boot (kept in `~/.xr_commander/tls/` and reused, so the
browser's one-time acceptance sticks across restarts) and always serves HTTPS.
Two ways in, shown for the default `https_port` of 4443:

- **Over the network**: open the page URL the node prints at startup (the
  launch prints it under `Web pages:`, and `peppy stack list` under
  `Instance endpoints`) in the headset and click through the browser warning
  once. In Waldo, the `headset_teleop` panel's **Send to headset** button sends the page to the headset through Meta's Web Launch; the browser must be signed in to the headset's Meta account.
- **Over USB** (lowest latency). Needs `adb` on this machine and the headset
  in developer mode (free Meta developer account, toggled in the Meta
  Horizon phone app; accept the in-headset USB-debugging prompt). Then `adb
  reverse tcp:4443 tcp:4443` and open `https://localhost:4443`.

The WebSocket carries unauthenticated motion control, exactly as the browser
control panels in this ecosystem do. Trusted networks only.

## What it does not do

Solve IK, hold a robot model, enforce collision safety, or rate-limit motion.
All of it belongs to the follower, the only thing that knows the mechanism;
commands here are best effort. teleop_xr ships an IK stack, deliberately not
installed.

## Parameters

`command_rate_hz` sets the setpoint stream rate, at least 3 Hz: the base's
stream sends a setpoint at each tick, and `drive_link` asks its writer for one
more often than every 0.5 s. The feel knobs are `motion_scale` (hand-to-EE
travel scale) and `gripper_open_fraction` (where a released trigger rests).
`stale_timeout_s` is the deadman on a frozen or disconnected headset, at most
0.5 s: the base drives on a frozen headset's last thumbsticks until its frames
are that old, and `drive_link` brings a silent writer's base to rest after
0.5 s. A follower's measured pose stays fresh for as long on the instance's
clock, simulated time in a simulation. `view_max_width` bounds what the
headset encoder is fed, and `status_panel_enabled: false` hides the status
panel. See `peppy.json5` for the full list and defaults.

## Development

`__main__` alone imports the generated modules of the slots and hands them to
the others. `drive` takes the refusals of a write access from peppylib, and
`sensor_hold` its error; the other modules use only the clock, the node runner
and `ProducerRef` of peppy, or nothing. The tests drive the generated modules
through the peppygen harness, so the full suite needs the synced environment
(and nothing served):

```bash
peppy node sync   # resolves the peppygen/peppylib path dependencies uv needs
uv run pytest
```

Built on Peppy's [fork of teleop_xr](https://github.com/Peppy-bot/teleop_xr)
(Apache-2.0), which supplies the page, the WebSocket session, and the WebRTC
video path; the fork's README lists what it changes from
[upstream](https://github.com/qrafty-ai/teleop_xr).
