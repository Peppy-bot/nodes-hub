# botshare_backbone

The robot's backbone of a differential mobile base alone: a base on two driven
wheels, left and right. One node sits between whatever drives the base (its
writer on drive_link, or a client of base_motion) and the wheels, and every
velocity that reaches the wheels has passed through base_state's limiter at
describe_base's limits. The node opens no device: it is the writer of its
`base` link, whatever implements joint_link for the wheels, an endpoint of the
simulation's `bases` slot in simulation, and the launcher decides what it links
to there.

The node asks the robot's initializer for the robot's model on
robot_identity's `get_identity`, and for the digest of the description it
serves on `get_description`, as openarm_backbone does (`identity.rs`): the
model's URDF in robot_description gives the base (`model.rs`), and the node
holds the served digest to the one of the bundled description it was built
with. It answers `describe_base` from then, and runs its goals, its streams
and the robot stop once the follow of the fleet has given its first listing
(see "The fleet hold") and the initializer reports the robot ready on
robot_ready's `is_ready` (`startup.rs`). The URDF's root link is the robot
frame, base_footprint. The wheels are the URDF's two continuous joints, each
on a link that fixed joints alone join to its root link, each turning about
+y, so a positive turn rolls the base forward; the wheel separation is the
distance between the two joints' origins, on one axle whose midpoint stands at
the root link's origin, and a wheel's radius is the radius of its link's one
collision cylinder about the joint's axis. The outline is the rectangle on the
floor that holds every collision element of every link. Only the two wheel
joints may move. The node refuses models with other movable joints, including
a lift or arm, since it measures only the wheels. A model whose URDF
gives no such base, or whose root link is not base_footprint, ends the node
naming why, and so does another description of the model than the bundled one.
The node senses no state of the base's drives, so its mode is standing or
moving whenever the wheels report, both modes that take velocity.

## The robot's tree

The node holds the robot's tree (control_core's `RobotTree`, `cache_window_s`
long): the messages of the publishers bound to its `other_transforms` link,
the robot's initializer with the model's fixed joints, and the transforms it
publishes itself, odom to base_footprint and its wheel joints, each taken into
the tree as it publishes them (`follow.rs` follows the others, and
`control.rs` takes its own). Each goal and each setpoint is placed by the
tree, waiting up to `lookup_timeout_s` on the node's clock for it
(control_core's `Placer`): a move_base target in odom and in the robot frame,
where its frame stands at the latest time or, at a timestamp, where it stood
then, through the root of its frame's chain; a drive_base velocity and each
drive_link setpoint in the robot frame, by the place of their frame there at
their own time, so a velocity in the robot frame stands in it at any time.

```text
   fleet (robot_leases): changes in, check_move asked: the fleet hold
   drive_link, one writer at a time                       base_motion: drive_base, move_base
   drive_setpoints in, drive_states out                   robot_stop: stop
                 |                                                  |
                 v                                                  v
          +--------------------------------------------------------+ --> base_states (base_state)
          |  control loop: follower, then control_core's           | --> describe_base
          |  limiter -> differential mix ->                        | --> transforms (transforms)
          |  wheel setpoint, and the odometry                      |
          +--------------------------------------------------------+
                 |                                        ^
                 v   joint_setpoints [left, right]        |   joint_states [left, right]
   base (joint_link, writer while linked): the wheels, an endpoint of the simulation's `bases` slot in simulation
```

## The step

`control::run` owns the loop. It takes every event in arrival order: a wheel
measurement, a writer's setpoint, an accepted goal and a robot stop. After
each, at each tick of the simulation's clock and at each step of
`1 / smoothing_frequency_hz` on the node's clock, it reads the node's clock
(`peppygen::clock`, the simulation's clock in a simulation) and runs every step
that is due. Steps fall on whole multiples of `1 / smoothing_frequency_hz` of
that clock, so a slow or paused simulation steps on its own time, and a loop
that catches up several steps runs each at its own time. Each step, in order:

1. **The wheels**: the step uses the newest measurement its time has
   reached for steering and wheel angles. The wheels are silent without
   one or when it is older than base_state's 0.5 s. A late measurement
   ages from capture. An early one ages from receipt (the first clock
   reading if the clock has yet to tick), unless the clock reaches its
   stamp before another step runs. Then it ages from that stamp. A
   measurement counts only while the base has the write access of the wheels,
   so wheels it cannot command are silent.
2. **The setpoint**: while the wheels report, a goal in flight hands the
   limiter the velocity it wants this step, and a goal that has its ending
   hands it zero. While they are silent, a goal in flight fails at once with
   `resource_unavailable`, and the limiter takes a zero setpoint already past
   drive_link's 0.5 s, so the writer drives no base whose wheels are silent.
   While the fleet hold holds the base, the goal in flight ends cancelled for
   the hold's reason, and the limiter takes such a zero setpoint too.
3. **The limiter**: control_core's `Limiter` moves the executed
   velocity toward the setpoint by at most an acceleration limit over the
   step, the axes scaled together so the base keeps the curvature it was asked
   for, and brings it to rest at the deceleration limits once the newest
   setpoint is more than 0.5 s old. A writer's nonzero setpoint ages from
   its timestamp. Once the base rests with no live setpoint, the limiter gives
   nothing, and the step sends nothing.
4. **The wheel setpoint**: control_core's differential mix turns the
   velocity into the two wheel rates, and its `WheelSetpoint::next` gives
   each wheel's setpoint on the measured angles, its anchor bound one step of
   travel at the fastest wheel rate the base's limits allow: a base held by a
   wall winds up no more than that travel, and a base on a slope comes to
   rest. During a silence the setpoints keep coming, each continuing from the
   last, and bring the base to rest at its deceleration limits. The first
   setpoint of an odometry epoch, and the first after a silence, take the
   measured angles. Each epoch starts at rest with a zero-rate hold at
   the measured angles. Before the first clock tick the node sends that
   hold at the first reading to stop any motion from a previous node.
   A goal or the writer's next setpoint accelerates from rest.
5. **The reports**: see below.
6. **The goal's end**: a goal that completes or is cancelled ends once the
   base rests: nothing is commanded and base_state's rest holds. A goal past
   its settle fails at once with `timeout`, and the limiter brings the base to
   rest.

A clock rewind starts the base's timing over, even between limiter steps.
The motion epoch changes and a goal in flight fails
with `resource_unavailable`, its message `the base's clock went back`, the
steps fall on the grid of the new time, the limiter brings the base to rest
from its last command, the writer's newest setpoint and the robot stop, when
they came after the new time, take it as their time, so the stream and the
hold last on from it. The node discards queued wheel samples received
before the rewind. Silent wheels need a new measurement. The odometry
epoch ends if samples were pending or its last stamp is after the new time.
A goal admitted at a later time than the clock reads when it reaches the
loop fails the same way. A goal placed before an odometry restart, including
one pending within a limiter step of admission, fails with the message
`the base's odometry started over`.

## The writer

The node implements drive_link, whose `drive_setpoints` its consumers emit.
The daemon gives one of them at a time a turn: the node takes the setpoints of
that turn and no other. It needs no writer to run, and any node can read
`drive_states`. Goals and `drive_states` go on across a change of writer.

A setpoint can wait for a transform or for the control loop while its turn
ends, so the loop takes each one under a permit of its turn
(`Turn::try_apply`): the next turn starts after every permit is closed, and a
setpoint of an ended turn changes no velocity, extends no stream and refuses
no goal. The base comes to rest at the end of a turn by itself, since the last
zero of a writer can be lost. A robot stop and a fleet hold outlive the turn.

A nonzero drive_link setpoint needs a timestamp on the base's clock.
The base drops motion dated in the future or more than 0.5 s ago. It checks
at receipt and again after placement and queuing. The limiter starts braking
once the timestamp is more than 0.5 s old. A zero can omit its timestamp and
stops the base even if the timestamp is old. A fresh setpoint can drive again
immediately while the base follows the writer.

The writer owns the stream for 0.5 s after each valid arrival (`follower.rs`).
The end of its turn ends the stream at once. A hold drops a valid setpoint and
counts it toward this window. Its arrival time determines whether a pause has
elapsed, even when the next report goes out before the transform arrives. A setpoint waiting
for a transform or the control loop expires if a fleet hold, a base goal,
a wheel silence, a wheel reset or a clock rewind intervenes.

The node starts with a random nonzero `motion_epoch` and changes it on
a fleet hold, wheel reset or clock rewind. During a fleet hold it reports
zero. Once clear, it drops commands with any other epoch than its current
one before they can drive the wheels or extend the writer's stream.

Four holds keep the base from the writer, and `drive_states` names the first that
holds in its `follow_state`:

- `fleet_hold`: robot_stop's fleet hold, while the stack is halted, or the
  base's node has no fleet listing: `peppy stack list` tells which. It ends
  with no pause. A manual writer may drive from the next report's epoch.
  An autonomous writer requires a new goal.
- `base_silence`: the wheels' silence, during which the base comes to rest. When
  the writer streamed as the silence started, the hold lasts on after it ends
  until more than 0.5 s pass with no setpoint.
- `robot_stop`: a robot stop, from the stop until more than 0.5 s pass, from
  the stop on, with no setpoint, whichever writer sends it.
- `follower_goal`: a base_motion goal while it runs, from its admission to
  its end.

`following` otherwise. A setpoint is dropped before any of this, and counts
for no rule, when a value is not finite, when the robot's tree cannot place
it, and when, placed in the robot frame, its linear_velocity's z or its
angular_velocity's x or y lies farther than 1e-9 from 0, as drive_link counts
such a setpoint as no setpoint (`streams.rs`).

## The robot stop

robot_stop's `stop` is the robot stop. The node announces each one on
robot_stop's `stops`, with its reason, empty for a request that gives none,
and the instance that sent it, as it takes it and before the loop carries it
out, also one that ends nothing; an announcement that fails is
logged, and the stop runs all the same. It cancels the goal in flight with the
reason `stopped: <reason>` (`stopped` for a request with no reason or an empty
one), holds the base against the writer, and brings the base to rest. The
robot stop answers `["base"]` when it changed how a goal ends or the writer
streamed, and an empty list otherwise; a goal that a cancel ended before keeps
that cancel's reason. A goal admitted but not yet in the loop when the robot
stop arrives ends cancelled for it as it arrives. A robot stop that the loop
does not take and answer within `stop_answer_timeout_s`, or that finds the
loop gone, gives an error reply with `attempt_failed`.

## The fleet hold

The node follows the fleet from its start with robot_leases' `changes` on its
`fleet` target, and folds the listing that starts each follow and each change
after it into control_core's halt gate (`fleet.rs`). The gate holds the base
in robot_stop's fleet hold while the newest listing says the stack is halted
(`peppy stack halt`), and while the node has no fleet listing: before the
first, and from each end of a follow until the listing of the next. The node
follows again a second after a follow ends, and every second while a start
fails. Until the first listing the node serves nothing: it runs its goals,
its streams and the robot stop from then on
(`control_core::halt::serve_once_listed`, run in `node.rs`).

The control loop remembers a hold that starts and ends between steps. It
cancels the goal in flight and expires the writer's last setpoint. A goal
admitted after the clear or a setpoint using the new epoch can drive again.

While the gate holds the base, each step cancels the goal in flight for the
hold's reason, `the stack is halted by <client> until peppy stack clear-halt`
or ``the backbone has no fleet listing: it holds the robot until the daemon
answers; after a restart of the coordinator's daemon, launch the robot on its
machine again from the coordinator (`peppy stack launch LAUNCHER --place
NAME@CORE_NODE`, or `--join OPTION:NAME@CORE_NODE` for a robot that joined);
`peppy stack list` tells whether the stack is halted or the backbone has no
fleet listing``, and brings the base to rest at its deceleration limits; the
follower drops the writer's setpoints, and `drive_states` reports
`fleet_hold`; and each goal is refused, with
`halted` while the stack is halted and with `resource_unavailable` while the
node has no fleet listing, the message the hold's reason. Before a handler
refuses a goal with `halted`, it asks the daemon whether the node's instance
may move (`check_move`): an answer that allows the move, or that refuses it
for a lease, reads the stack clear at the answer's revision, so a goal sent
after a `peppy stack clear-halt` that the follow has not given yet is
admitted, and a halt that the follow gives at that revision or earlier ends
nothing. A check with no answer keeps the refusal. The hold ends once the
stack is not halted and the node reads the fleet: the follower follows the
writer's next setpoint, and goals are admitted, at once.

## The odometry and the reports

The odometry is control_core's `Odometry` over the measured wheel angles,
integrated over the time between the wheels' own stamps, a silence included: a
measurement after a silence takes in the motion the wheels measured across it.
The clock must reach each sample before the base integrates it. A sample
replaces queued readings at or after its stamp. A reading more than 0.5 s
beyond the earliest sample waiting for a tick leaves that sample in place.

The odometry runs in epochs. The first measurement starts one, and so does a
measurement stamped before the epoch's last, or one with a wheel farther from
its last angle than a wheel turns in the time between them at the fastest wheel
rate the base's limits allow, with the anchor bound and one limiter step of
travel of lag on top (`BaseConfig::wheel_reach_rad`): the odometry starts at the
origin, `odometry_start_timestamp` takes the wall clock's time then, raised 1 ns
past the last epoch's when the wall clock reads no later, so each epoch's value
is new, and a goal in flight fails with `resource_unavailable`, its message `the
base's odometry started over`. A measurement stamped less than a microsecond
after the last one is dropped.

`base_states`, and `drive_states` to the writer with the base's limits and
its `follow_state`, report, once the node's clock reads a measurement's stamp,
the newest measurement whose stamp the clock has reached as an odometry
record, stamped with it: the pose of base_footprint in odom and its twist in
base_footprint; an older one the clock reached with it goes unreported. The
node queues measurements while they wait for the clock, up to 0.5 s before the
newest. A report's `mode` is `standing` while the base rests by the rule below
as of the report, and `moving` otherwise; its `parts_within_footprint` is
true, since the base carries no limb. While the wheels report and the clock
reaches no new measurement, a step that would leave 0.1 s without a report
publishes the last one again, its stamp included, while it is at most 0.5 s
old. While they are silent, the node publishes neither.

The base rests while the wheels report and each axis of every `base_states`
whose stamp lies within 0.2 s of the newest lies within its rest bound,
`linear_limits.rest_velocity`, 0 along y, and for the turn rate twice
`linear_limits.rest_velocity` over the wheel separation, the turn of the two
wheels each at `linear_limits.rest_velocity` as the odometry reads it
(`config.rs`'s `RestBounds`, `rest.rs`).

The node publishes the transforms it measures on `transforms`, each set in a
message of its own (`transforms.rs`). Before each `base_states` goes the
transform odom to base_footprint at the pose the state reports, under the
state's stamp and started at its `odometry_start_timestamp`, so it starts over
with each epoch. The robot's tree takes it first, and the goals are placed by
that odometry from then: a goal sent on a `base_states` is placed by the
odometry it reports, and a goal placed by an odometry before a start-over
fails as the loop takes it. At each wheel measurement the node sends the
transforms of the two wheel joints, each wheel's link at its joint's origin
turned about its axle by its measured angle, under the measurement's stamp and
started when the node started, so an epoch that starts over leaves their
start. The model's fixed joints are the robot initializer's: the node
publishes nothing on `static_transforms`.

## Goals

The handlers check each goal in base_motion's order (`goal.rs`, `actions.rs`):
they refuse a value the base does not take with `rejected`; place the goal by
the robot's tree, refusing one the tree cannot place with the kind of the
lookup, `unknown_frame`, `no_chain`, `extrapolation` or `broken_tree`; refuse
with `rejected` a target that, placed in odom, lies off the floor plane or
tilts, a velocity that, placed in the robot frame, moves along z or y or turns
about x or y, each past 1e-9 of 0, and a velocity outside describe_base's
limits, each message naming the value as placed and what to send; then admit
it, claiming the base's move slot (control_core's `MoveSlot`):

- `halted` while the stack is halted, and `resource_unavailable` while the
  node has no fleet listing (see "The fleet hold");
- `resource_unavailable` while the wheels are silent, and before
  `base_states` reports their odometry;
- `leader_streaming` while the writer streams, followed or held;
- `precondition_failed` while another goal holds the slot: while it runs, and
  while the base still comes to rest from it.

base_motion's refusal while the mode is neither standing nor moving never
comes from this node, whose mode is one of the two while the wheels report.

`drive_base` takes a velocity whose linear_velocity, placed in the robot
frame, lies within the `linear_limits` range along x and within 1e-9 of 0
along y, a y the base takes as 0, as it takes z, and whose angular_velocity's
z lies within the `angular_limits` range, a hold_duration_s above 0 and at
most 60 s, and a settle timeout from 0 to 60 s. The base ramps to the
velocity, holds it for the hold duration from the step at which the command
reached it, and comes to rest. The drive completes once the base rests, and
fails with `timeout` when it does not by the settle timeout after the command
reached 0, its message giving the base's velocity then.

`move_base` takes a target, which it places in odom at acceptance and steers
to there, settle tolerances no finer than the base takes, and a duration and a
settle timeout from 0 to 60 s (`move_control.rs`). The plan times, from where
the robot frame stands at acceptance, the turn toward the target, the drive
ahead and the turn to the target's heading, each turn the shorter way, as the
fastest moves describe_base's limits allow at the speed of the way each leg
goes, and scales each leg's speed to take the requested duration. The node
takes a base that drives ahead and turns both ways: `linear_limits`'
max_velocity above 0, and `angular_limits`' min_rate below 0 and max_rate
above 0. A move whose plan takes longer than 60 s, as the fastest move to a
far target does on a slow base, is refused, the refusal giving its time and
saying to split it into moves to nearer targets. Each step steers on the
odometry and the limiter's velocity: a turn as Nav2's Spin turns, a drive as
Nav2's DriveOnHeading drives, ramping from the limiter's velocity, where
DriveOnHeading ramps from its own last command, each braking at the speed from
which the limiter's steps stop the base on the end of its leg, and each at
least its floor: the node's `min_turn_rate_rad_s`, Spin's min_rotational_vel,
for a turn, and `min_forward_speed_m_s` and `min_backward_speed_m_s`,
DriveOnHeading's and BackUp's minimum_speed, for a drive ahead and backward,
each above 0, raised to just above the axis's deadband and held to its limit
that way. The node refuses a way the base moves whose fastest speed lies above
0 and within its axis's deadband, which the limiter executes as 0:
`linear_limits`' max_velocity, and its min_velocity when below 0, and
`angular_limits`' min_rate and max_rate. A leg ends on its measured progress,
as Spin and DriveOnHeading end: a turn once less than 1e-6 rad of it remains
on the odometry, Spin's end, and a drive once the odometry has covered its
distance along the heading. The drive goes the way the
limiter moves the base, and toward the target from rest. At its end a leg
commands 0 on its axis, and the limiter brings the base to rest at the
deceleration. A leg on its stopping speed stops on its end, and a leg at its
floor passes its end by at most one step at the floor and the limiter's stop
from the floor, the overshoot bound of its axis. The drive starts when its
target lies ahead, and the base turns toward the target otherwise. The drive
turns toward the target again once the target's bearing leaves its aim: the
orientation tolerance, at least twice the finest orientation tolerance and
at most the node's `rotate_to_heading_min_angle_rad`, as Nav2's regulated
pure pursuit's rotate_to_heading_min_angle. A turn toward the target passes
its end by at most the finest orientation tolerance, so an aim of twice that
leaves the drive a bearing it holds. A leg that ends with the base outside
the tolerances starts again from where the base stands. The finest tolerances
the node takes are the overshoot bounds at the floors and the limiter: a
position tolerance of at least the drive's, and an orientation tolerance of
at least the turn's and at least 1e-6 rad, Spin's end. A finer one, below the
finest by more than 1e-9 of it, is refused with `rejected`, the message
naming the finest to 9 significant digits, and so is an orientation
tolerance below 1e-6 rad by any amount. A base at rest outside its
tolerances so has a leg that runs and moves the base, and each leg that ends
comes to rest within its tolerance of its end. A drive comes to rest within
its overshoot bound past its end, so a base that drives backward backs up
only to a target that lies behind it past that bound, as after a move that
starts while the base still rolls, and turns toward a target it passed
abeam. The node refuses a turn whose overshoot bound lies past 0.25 rad,
Nav2's default goal yaw tolerance (nav2_controller's SimpleGoalChecker), the
refusal naming what shortens it. Measured on sweeps over targets and limits,
a turn toward the target and the drive then close to about the finest
position tolerance over the cosine of the finest orientation tolerance, at
most 1.032 times the finest position tolerance within 0.25 rad, and the
moves settle. These bounds hold on odometry that gives the pose of the
current step. On odometry that lags by one step, a leg at its floor comes
one step at the floor farther past its end, `min_turn_rate_rad_s` times the
limiter's step for a turn, and the base may need a coarser tolerance to
settle.
The move completes once, at or after its planned end, the base rests within
both tolerances, and fails with `timeout` at the settle timeout after the
planned end. The message gives how far the base stands from the target, each
tolerance it stands past, and what to do by how the base stands: a longer
`settle_timeout_s`, or looser tolerances, for a base that has not come to
rest; a clear way for one that rests while move_base has driven it through
base_state's 0.2 s of rest, as an obstacle holds it; a longer
`settle_timeout_s` for one at the start or the end of a leg; and looser
tolerances for one at rest.

Each result gives `final_pose`, the robot frame's pose in odom at the time of
the newest wheel measurement the clock has reached when the goal ends.
A goal that a robot stop, the fleet hold or its caller's cancel ends comes
to rest and ends cancelled with its result, the reason the robot stop's,
the hold's or the cancel's.
When the base has not come to rest by the goal's settle timeout after the
first step that found the robot stop, the hold or the cancel, as on a slope
or with a measurement noisier than the rest velocity, the goal ends cancelled
then, where the base stands. A robot stop, the fleet hold and a cancel each
turn a goal that runs, or a drive that completed and still comes to rest,
into a cancelled one, and leave a goal already cancelled as it was. The goal's move slot is freed before the outcome goes out, so a client
that sends its next goal on the result is admitted.

`describe_base` answers the base's name, `base`, the name of the link to its
wheels, its odometry source, `measured`, its linear_limits along x and
y, y 0 to 0, and its angular_limits, each with its rest bound, the turn's
derived from `linear_limits.rest_velocity` as above, and the four corners of
its footprint, counterclockwise, in base_footprint at every time. Each
`drive_states` gives the writer the same `linear_limits` and
`angular_limits`: `describe_base` and `drive_states` take them from
`BaseConfig::motion_limits` (`config.rs`).

## Module map

| Module | Owns |
|---|---|
| `main.rs` | tracing, then the node runtime running `setup` |
| `node.rs` | bringup: the parameters, the robot's tree, the follow of the fleet, the channels once the model is named, the fleet listed and the robot ready, task supervision; the first task to exit takes the node down |
| `identity.rs` | the robot's model and the digest of its description, asked of the robot's initializer |
| `startup.rs` | the wait for the robot's initializer to report the robot ready |
| `fleet.rs` | the follow of the fleet into the halt gate |
| `follow.rs` | the other publishers of the robot's tree, taken into it |
| `config.rs` | every parameter parsed once, refused by name, and with the model's base, what the node runs on |
| `model.rs` | the base a model's URDF gives: its wheels and its outline |
| `control.rs` | the control loop: events, steps, the odometry epochs, the goal in flight, the wheel setpoints, the reports and the transforms |
| `transforms.rs` | the messages of transforms: odom to base_footprint, and the wheel joints at their angles |
| `follower.rs` | whether the base follows its writer of drive_link, by the writer's turn and the holds that keep the base from it |
| `reports.rs` | wheel measurements waiting for the clock and the state the base reports |
| `rest.rs` | base_state's rest over the last 0.2 s of base_states |
| `move_control.rs` | move_base's plan and its steering, pure |
| `goal.rs` | the base_motion goals parsed off the wire, and their placed values held to the floor plane and the base's limits |
| `status.rs` | what a goal is admitted on, the halt gate among it |
| `actions.rs` | the drive_base and move_base handlers |
| `streams.rs` | the wheel and setpoint subscriptions |
| `services.rs` | describe_base and the robot stop |
| `failure.rs` | the failure kinds of the goals, given to each generated member with those of a placement |
| `clock.rs` | the node's clock, wall or simulated, in integer nanoseconds, and the wire times |

## Parameters and links

See `peppy.json5` for the commented list and each range the node enforces.
Every parameter but `cache_window_s` is a required launcher argument: the
limits along x, with its rest bound (`linear_limits`), and of the turn
(`angular_limits`), the limiter's rate, the odometry window, the
rotate-to-heading angle of move_base's drive, at least twice the finest
orientation tolerance, the floors of move_base's turn and drive
(`min_turn_rate_rad_s`, `min_forward_speed_m_s` and `min_backward_speed_m_s`,
each above 0, the turn's overshoot bound at most 0.25 rad, Nav2's default
goal yaw tolerance), how long a robot stop waits for the control loop, and
how long a placement waits for the robot's tree.
`cache_window_s` keeps tf2's 10 s by default. The `base` slot is required and
names the node of the wheels, which takes setpoints from this node alone for as
long as the two are linked. A controller of the base links its own `base` slot
to this node's drive_link; a launcher names nothing here for it.
`robot_init`, `robot_identity` and `other_transforms` bind to the robot's
initializer. `fleet` is the daemon's robot_leases target, whose `changes` and
`check_move` the node reads.

## Build, run, test

```sh
# Build into the node stack:
peppy node add /path/to/nodes-hub/botshare/backbone -sb

# A base over MCP in a simulation:
peppy stack launch botshare_simulation --with robot_control

# Unit and harness tests; the harness tests run the node on a simulated clock
# the test ticks:
cargo test
```
