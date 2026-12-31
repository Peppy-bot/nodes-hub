# robot_initializer

The node that brings one robot into being, says who it is, publishes the
transforms of its fixed joints, says where it carries its sensors and says
when it is ready. It serves a robot of any model: the launcher names the model
in the `model` parameter, `openarm_v2` for an OpenArm or `so101` for an
SO-101, and the rest of the node is the same for every robot. The model is one
of the models of `robot_description` in public-peppy-libs, whose URDF and SRDF
hold every fact of the robot the node serves; the node refuses to start on a
model it holds no description of, naming the models it holds.

## Joining a simulation

A robot whose launcher binds a simulation to this node's `simulation` slot
joins it before it does anything else. It attaches as the copy it runs as,
naming its `model` verbatim, the id the simulation's catalogue knows the robot
by, the placement it was given, or none for a free spot of the engine's
choosing, and the model's URDF and SRDF, from which the engine maps the
robot's arms, grippers and cameras. A simulation refuses a model it does not
stand, naming the ones it does, and a description its entry for the model does
not fit. The goal stays open for as long as the robot is in the scene, and
shutting the node down takes the robot out, within peppy's shutdown grace.
When the process of the node dies without shutting down, the engine keeps the
robot for its pair grace time, which is the sender grace of the attach goal,
and then takes the robot out. A node of the same copy that comes back within
that time attaches the robot that still stands, and the goal of the node that
died ends cancelled. A `placement` names where the robot's base stands, at x,
y, z turned yaw about the vertical, which the node sends as a pose in the
simulation's `world` with no timestamp; the default lets the engine choose a free
spot on the lattice it parks robots on.

The node starts only once the robot stands. Its setup waits for the engine to
accept the robot and then to say that the robot stands, so `peppy stack join`
of the copy ends only when the robot stands in the simulation. The two waits
share the stand budget: the setup budget that the manifest declares
(`execution.setup_timeout_secs`, 180 s) less 5.5 s that the node keeps to
leave the simulation, so 174.5 s. While the node waits, it logs:

```text
'alpha' was admitted to the simulation as openarm_v2; it starts once the simulation stands it, within 174.4 s
'alpha' does not stand yet: 10 s of 174.5 s
```

It logs the second line every 10 s, and the caller of the join gets each line
as progress. A robot that the simulation does not stand within the budget
leaves the simulation, and the node fails. A node that stops before its robot
stands takes the robot out.

The engine refuses the robot with `busy` while a robot in its way still joins
or leaves the scene: the robot of the copy that `peppy stack remove` took out
and that the engine has not taken out yet, or the robot that an instance of
the copy attached and that does not stand yet. The same goal can succeed once
that robot is out or stands, so the node sends it again 1 s later, for as
long as the stand budget lasts, and logs each wait:

```text
the simulation cannot take 'alpha' yet (busy: 'alpha' is leaving the world; attach again once it is out); it attaches again in 1 s
```

So a copy removed and joined straight back stands once its old robot is out,
and an instance that comes back while its robot still joins takes the robot
over once it stands. Any other refusal fails the setup at once. A node that
stops while it waits to attach again sends nothing more.

The node can cancel a goal only once the engine has answered it. When the
node stops, or its stand budget runs out, before the engine answers, the
node goes on waiting for the answer for at most 4.5 s, inside peppy's
shutdown grace, and cancels a goal that the engine accepts in that time.
Then the node's process ends, so a goal that the engine accepts later gets
no cancel from this node.

Once the robot stands, the engine offers each of its parts, one per limb and
one for both wheels of a mobile base, as a named endpoint of the engine's
slots, which the robot's backbone links to. The engine tells one robot's parts
from another's by the copy in the name of the endpoint, which is the name this
node attached under. Every simulation stands as many robots as its machine can
run.

A robot that drives its own hardware leaves the `simulation` slot vacant: it
joins no simulation and starts at once, and its `model` names the
description that `get_identity` and `get_description` answer.

## The readiness gate

The node exposes the robot-level `is_ready` service the backbone gates on,
true only once everything that answers for the robot reports ready. On a
real robot the launcher binds on `limbs` whatever drivers answer for it: one
per limb on an OpenArm, the single `so101_follower` on an SO-101. Each poll
first tells a driver the robot's model (`set_model`), then asks whether it is
ready (`is_ready`): a driver configures itself for the model it is told first,
answers ready only once it is configured, and refuses a model it does not
drive with an error reply that names the models it drives. A driver whose poll
fails, with an error reply or no reply, is
logged naming the driver and the reply, once for each run of one reply. On a
simulated one the simulation bound on `simulation` answers for
the whole robot: standing, and holding a pair for every limb its description
names and, on a mobile base, for its wheels. One initializer serves the real
robot and every simulation. An answer that dies or becomes unreachable flips
the robot back to not-ready on the next poll, and a launcher that binds
neither slot is refused at start.

Readiness comes after the robot stands: a robot that the simulation refused
or did not stand never serves `is_ready` at all, so the backbone never gates
on a readiness the scene cannot back.

## Who the robot is

The node exposes `get_identity`, which answers the name the robot stands
under, the model it is and the core node hosting it. The name is the copy the
launch put the robot in, or the node's own instance id for a robot launched
outside one, and the model is its `model` parameter as the launcher wrote it.
It is the name and the model the node attaches under, so the
entry a simulation lists for this robot carries the same `robot`. The answer
is fixed when the node starts and is served from then on, before the robot
joins a scene and whether or not it is ready.

The node exposes `get_description` too, which answers the description of the
robot's model: its URDF, its SRDF, each collision mesh the URDF names by its
file name, and the digest of them all, as `robot_description` holds them.
The robot's backbone compares the digest with the one of the description it
was built with, and does not start on another. The answer is fixed when the
node starts.

## The robot's capabilities

The node exposes `get_capabilities` of the `robot_capabilities` contract:
locomotion, arms, and sensors computed from the model's bundled
`<id>.capabilities.json5` and its URDF/SRDF description. The answer is fixed
when the node starts and served whether or not the robot is ready.

## The robot's guide

The node exposes `get_guide` of the `robot_guide` contract: the `park` state
of each arm group of the SRDF of the robot's description, in the
description's arm order. The park poses belong to the robot's model, so a
caller that drives robots of many models, such as a chat agent, asks each
robot. A description that gives no arm a park state answers empty arrays.
The answer is fixed when the node starts and served whether or not the robot
is ready.

## The robot's frames

The node implements `transforms` for the fixed joints of the robot's model:
once it holds the model, before it joins a scene, it publishes one
`static_transforms` message with the transform record of every fixed joint
of the URDF, each from the joint's parent link (`frame`) to its child link
(`child_frame`) at the joint's origin, in the URDF's order of joints, with no
timestamp since each holds at every time. The topic retains the message, so a
node that subscribes later receives it too, for as long as this node runs.
These transforms are the robot's design: exact in a simulation and nominal on
hardware. A fixed joint whose transform the contract does not take, such as
one at an origin that is not finite, refuses the node, naming its links. The
node publishes nothing on `transforms`: the robot's backbone publishes the
joints it measures there.

The node exposes `describe_sensors` of the `sensor_mounts` contract, from the
model alone. It answers the robot frame, the root link of the URDF
(`base_link` on an OpenArm and on an SO-101), each camera of the model, then
each 2-D lidar, each in the URDF's order. A camera is its name, `rgbd_camera`
for a camera the URDF gives a depth sensor and `rgb_camera` for one that gives
color alone, and its frame, the link `<camera>_optical_frame`. A 2-D lidar is
the name of its `gpu_lidar` sensor, `lidar_2d`, and its frame, the link its
sensor references.

The `carried_by` field of `describe_sensors` and the `mounted_on` field of
`get_capabilities` name the nearest arm or lift that moves the sensor frame.
Both give `""` for a sensor fixed to the base. On `openamrobot_v2`,
`lift` carries `head_camera`, each arm carries its wrist camera, and
`base_camera` and `lidar` are fixed to the base. A lookup in the robot's
transform tree places each frame. A model with no camera and no lidar
answers empty arrays. The answer is fixed when the node starts.

## Build

```sh
peppy node add /path/to/ws/nodes-hub/robot_initializer -sb
```

Rebuild after code changes by re-running with `--force`. When the build
finishes, `peppy stack list` shows the node at `Stage: Ready`.

## Run

Every declared slot must be bound when an instance starts, so the node starts
through a launcher, which names the drivers of its limbs on a real robot and
the simulation it joins on a simulated one. The OpenArm fragments in
[launchers-hub](https://github.com/Peppy-bot/launchers-hub/tree/main/openarm/fragments)
do exactly that for an OpenArm; the [OpenArm README](../openarm/README.md)
walks through the whole sequence:

```sh
peppy stack launch openarm_simulation
```

Watch it come up with:

```sh
peppy node info robot_initializer:v1
```

## Troubleshooting

**`is_ready` never becomes true**
Something answering for the robot is not reporting ready, and an unreachable
answer counts as not ready. On a real robot that is one of the limb drivers;
in a simulation it is the simulation, which reports the robot ready as soon as
it stands, before anything drives it. This node reports the aggregate, and logs
a limb driver whose poll fails with the reply it gave; find a holdout that
answers not ready in the drivers' own logs (`peppy node info <node>:v1` per
limb node) or the simulation's.

**the node fails at start, saying the simulation refused it or did not stand it**
The message gives the engine's failure kind and its reason. The engine
refuses at once what it can know before it admits the robot: with `rejected`
a model its catalogue does not carry or that it cannot stand, a name that
breaks the engine's name rule, or a `placement` that it does not take; and
with `precondition_failed` a name that another robot holds, or no spot that
it can promise the robot (a `placement` within reach of a robot that stands
or that is on its way in, or no free spot left). The message then says "the
simulation refused this robot". A refusal with `busy` is no failure: the
node waits and attaches again, as above. What fails after the admission fails the goal before
the robot stands: with `attempt_failed` when the robot's files could not be
fetched or its model could not be built into the world, with
`precondition_failed` when the scene covers a named `placement` by then, and
with `resource_unavailable` when the engine took the robot out because it
could not say that the robot stands. The message then says "the simulation
did not stand this robot" with the engine's failure kind and reason. A
robot that the simulation does not stand within the stand budget leaves the
simulation, and the message says "the simulation did not stand this robot
within 174.5 s". When the engine still refused the robot with `busy` then,
the message goes on with "until then it refused this robot with busy: " and
the engine's last reason: the robot in its way did not leave or stand in all
that time, and the engine's own log says why. In each case the start of the
copy fails: `peppy stack join` undoes the copy, and a launch that names the
copy fails. Fix what the reason names (the robot's `model`, its name or its
`placement`), or make room in the world, then `peppy stack join` the copy
again.

**the node stops right after it starts, saying `model` names the robot's model**
The launcher left `model` empty. Give it the id the simulation's catalogue
names the robot by, `openarm_v2` or `so101` for example.

**the robot left the scene and its node stopped**
A stay ends when the engine takes the robot out or its limbs hold no pair
for the engine's pair grace time, and the node stops with it: a robot that is
not in the scene has no readiness to serve. `peppy stack list` reports the
instance finished, with the engine's own account of why in the node's run log:
"the simulation took 'alpha' out of the scene: resource_unavailable: " and
the engine's reason. A stay also ends when another node of the same copy
attaches the robot: the robot stays in the scene for that node, and the run
log says "the stay of 'alpha' in the simulation ended: another goal of the
same caller holds the robot now". Nothing brings the copy back on its own:
`peppy stack join` it again.
