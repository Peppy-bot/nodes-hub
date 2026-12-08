# botshare_openarm_backbone

The robot's backbone of botshare.ai's OpenArm-ready platform: a differential
mobile base on two driven wheels, a lift on the base, and two OpenArm arms,
each with its gripper, on the lift's carriage. One node sits between whatever
drives the robot (the leaders of its pairings, and the clients of its motion
contracts) and the robot's followers. The node opens no device: each of its
leader links pairs with whatever follows joint_link or gripper_link for that
part, Waldo's slots in simulation, and the launcher decides what pairs there.

The base's control is base_control_core's and runs as it runs in
botshare_backbone: the step, the follower of drive_link, the robot stop of the
base, the odometry and the reports, and the base_motion goals are described in
[botshare_backbone's README](../backbone/README.md), and hold here word for
word for the `base` link and the `leader_base` link.

The arms' control is arm_control_core's and runs as it runs in
openarm_backbone: the tick, the governed pipeline, the arms' and grippers'
goals, their leaders, limb_states and the plan check are described in
[openarm_backbone's README](../../openarm/backbone/README.md), and hold here
for the four limb links and the six leader links, with the lift below. The
node has no workspace service.

## The robot it drives

The node asks the robot's initializer for the robot's model on
robot_identity's `get_identity`, and for the digest of the description it
serves on `get_description` (`identity.rs`). It drives the bundled model the
initializer names when, in this order:

1. the model's arms are arm_control_core's two arms of seven joints, `left_arm`
   and `right_arm`, each with its gripper, `left_gripper` and `right_gripper`,
   and the model stands them on a lift on a differential base
   (robot_description's `Body::LiftOnDifferentialBase`): a model of other arms,
   such as `botshare_base`, which has none, and a model of these arms on
   another body, such as `openarm_v1` and `openarm_v2` on their table, end the
   node naming the models it runs, `"botshare_openarm_v2"` today;
2. the model's URDF gives the differential base base_control_core drives, as
   botshare_backbone's README states;
3. the model's lift is the group named `lift` of its SRDF, the link id of the
   lift's pairing slot, and names two states or more: the least spacing between
   adjacent states is the lift's step, and this backbone takes no step of its
   own;
4. the description the initializer serves is the bundled one this node was
   built with.

Each refusal ends the node with a fault that names what failed and what to do.
The node answers `describe_base` from then, and runs its goals, its streams and
the robot stop once the initializer reports the robot ready on robot_ready's
`is_ready` (`startup.rs`).

## The robot's tree

The node holds the robot's tree (control_core's `RobotTree`, `cache_window_s`
long): the messages of the publishers bound to its `other_transforms` link,
the robot's initializer with the model's fixed joints, and the transforms it
publishes itself, odom to base_footprint and the wheel joints, each taken into
the tree as it publishes them. Each goal and each setpoint is placed by the
tree, waiting up to `lookup_timeout_s` on the node's clock for it. The
node declares one publisher of transforms, which both loops publish through.

## The lift

The lift's follower reports the lift's position and velocity on the `lift`
pair's joint_states (`lift/streams.rs`); a measurement of a value that is not
finite is dropped. The coordination loop waits for the lift's first
measurement as it waits for each limb's, and from then reads the lift once a
tick: every arm stands on the frame of that position, and every governor
query of the tick takes it as the position of the arms' mount. The loop
commands the lift once a tick while it reports, where the run of its goals
wants it (arm_control_core's `lift::run`), each command judged by the
governor with the arms where the tick governed them, and stamped on the
runtime clock; with no goal the command holds where a completed goal left it,
its target, or where another goal's end left it. Each limb_states carries the lift's
newest measurement at or before its time, its grasp points and its
transforms stand on that position, the transforms carry `lift_joint`, and a
lift_states of that measurement goes out at the same timestamp. While the
lift's sensing is silent, no limb_states and no lift_states go out, and an
arm whose lift's last measurement lies the governor's stop distance or
farther from the lift's command is held where it stands, its moves failing
with `attempt_failed`.

### describe_lift

`describe_lift` answers from the robot's model for the life of the node, ahead
of the readiness gate: the lift's name, `lift`, its joint, its limits of
position, velocity and effort, its named states by position from lowest to
highest, and its step, the least spacing between adjacent named states, 0.175
m on the platform.

### move_lift

The handler admits one goal at a time, in lift_motion's order
(arm_control_core's `actions::lift`):

1. `rejected`: a duration_s or a settle_timeout_s outside 0 to 60 s, a
   settle_tolerance_m that is not positive, a joint_position that is not
   finite;
2. a joint_position up to 0.001 m outside the limits runs at the nearer limit;
   farther out, `rejected`, naming the target and both limits;
3. a move from the lift's newest measurement that its max_velocity cannot run
   within 60 s: `rejected`, giving its time;
4. `resource_unavailable`: the runtime clock gives no time, the lift's sensing
   is silent as the coordination loop judged it on its last tick, and so before
   its first, the base's sensing is silent;
5. `precondition_failed`: another move_lift runs; a goal of limb_motion or
   postures holds an arm, then a gripper, naming the limb; the goal holds each
   limb's slot from then, and a goal of a limb is refused "a goal of
   lift_motion runs on the lift: wait for it to end, then retry", while the
   leaders' streams of the limbs run on;
6. the hold of the base (base_control_core's `BaseStatus::hold`):
   `leader_streaming` while the leader of drive_link streams, and
   `precondition_failed` while the newest base_states does not report the base
   standing and while a goal of base_motion runs; the hold keeps the base from
   its leader and from base_motion until the goal ends;
7. the claim of the lift's slot, last, so a stop marks only a goal admitted
   whole.

The coordination loop takes the goal and checks the move first: over the span
that holds the lift's measured position, its command and the target, at most
0.005 of the lift's range apart, every limb where it measures. A move the
guard would hold short fails `unreachable`. Once the check passes, the plan
runs on the runtime clock from the command sent last to the target, in the
longer of duration_s and the time max_velocity takes, at constant velocity;
each tick the command chases the plan's position at that time by at most
max_velocity over the loop's period, and the guard judges it as it judges an
arm's step. Each tick the first end that holds ends the goal: a cancel or
robot_stop's stop; the lift's or the base's silence, or the runtime clock
going back (`resource_unavailable`); the base moving (`attempt_failed`); at
or after the planned end, the lift within settle_tolerance_m of the target
(completed); past the planned end and settle_timeout_s (`timeout`, saying how
far the lift stands). A goal that completes leaves the lift commanded to its
target. A goal cancelled, stopped or failed once the lift moved holds: the
command chases the position the lift measured at the end, each step a hold
step whose velocity is that of no step, and the goal replies once the command
stands there or the guard holds it short, holding the base until then. A goal
that ends before the lift moved, or on the lift's silence, replies on its
tick and leaves the command where it was. Each end frees every slot the goal
held before its reply goes out, so a goal sent on the reply is admitted. The
result gives the lift's newest measured position and the wall time since the
loop took the goal.

## The robot stop

robot_stop's `stop` asks the base's control loop and the arms' coordination
loop together, each within `stop_answer_timeout_s` (`services.rs`). The answer
names every part either loop stopped, sorted, each once: the base, each arm
and gripper, and the lift. A move_lift that runs ends cancelled for the stop,
the reason of a cancel its caller sent first kept, and the stop names the
lift; a move_lift in its hold keeps its end. A loop that does not take and
answer the stop in time gives an error reply with `attempt_failed` naming
that loop, and the other loop's stop still runs.

## A clock that steps back

A runtime clock that reads earlier than at the last tick, as a restarted
simulation's clock does, ends each loop's goals by its own rule, whether the
arms' coordination loop runs on the host's time (`setup`, or `setup_with` and
`ArmsTime::Host`) or on the node's clock (`setup_with` and
`ArmsTime::NodeClock`): the arms' and grippers' moves admitted before it fail
with `resource_unavailable` and `the arms' clock went back`, as
openarm_backbone's README tells, a move_lift with `resource_unavailable` and
`the clock went back: retry once it runs on`, and the base's goal with
`resource_unavailable` and `the base's clock went back`.

## parts_within_footprint

Each base_states, and each drive_states, carries whether the robot's parts
stand within the base's footprint at its timestamp. The coordination loop
judges it on each tick whose arms and grippers all report fresh: each limb's
bodies at their measured joints and openings, on the lift's newest
measurement, projected on the floor with their rounding, lie within the
outline describe_base answers (arm_control_core's parts readout), and it
records the flag at the newest of the arms' measurement times. The base's
loop reads the newest flag at or before each base_states' timestamp, from the
flags of the arms' stale limit before it (four periods of
`follower_state_rate_hz`); with none, as before the first and once the limbs
stay stale past that limit, the flag reads false. At Home with the grippers
closed the arms stand within the footprint; an arm raised out to its side
does not.

## Module map

| Module | Owns |
|---|---|
| `main.rs` | tracing, then the node runtime running `setup` |
| `node.rs` | bringup: the parameters, the robot's tree, the spawn of get_limb_names, the arms' bringup and the lift once the model is named, both loops once the robot is ready, task supervision; the first task to exit takes the node down; `setup` runs the arms' coordination loop on the host's time and `setup_with` on the time it is given (`ArmsTime`) |
| `identity.rs` | the robot's model and the digest of its description, asked of the robot's initializer, held to the arms, the body, the base and the lift this node drives |
| `lift/mod.rs` | the lift's name, the link id of its pairing slot, which arm_control_core's `LiftModel` holds the model's lift to |
| `lift/action.rs` | the move_lift handler and its generated context |
| `lift/base.rs` | the base the lift stands on, as a goal of the lift reads it and holds it: the base's status and its slot |
| `lift/port.rs` | the lift's port: the generated publishers of its joint_setpoints and lift_states |
| `lift/streams.rs` | the lift's joint_states subscription |
| `arms/port.rs` | the coordination loop's port: the generated publishers it publishes through |
| `arms/actions/` | the limb_motion and postures handlers and the plan check |
| `arms/streams.rs` | the subscriptions of the arms' and grippers' leaders and followers and of the governor controls |
| `port.rs` | the one send of the node's ports |
| `startup.rs` | the wait for the robot's initializer to report the robot ready |
| `follow.rs` | the other publishers of the robot's tree, taken into it |
| `config.rs` | the generated parameters as base_control_core and arm_control_core take them |
| `base/port.rs` | the base's loop's port: the generated publishers it publishes through, and the generated goal contexts it ends and gives feedback through |
| `base/actions.rs` | the drive_base and move_base handlers |
| `base/streams.rs` | the wheel and drive_link setpoint subscriptions |
| `generated.rs` | the wrapper of a generated goal context behind the libraries' context traits |
| `transforms.rs` | the messages of transforms as the generated topic carries them |
| `services.rs` | get_limb_names, by arm_control_core's handler (`limb_names_handler!`), describe_base, by base_control_core's handler, describe_lift and the robot stop over both loops |
| `failure.rs` | the tests that hold each generated member to the failure kinds of its goals and those of a placement |
| `clock.rs` | the node's clock, wall or simulated, in integer nanoseconds |

## Parameters and links

See `peppy.json5` for the commented list and each range the node enforces: the
base's set of botshare_backbone, the arms' set of openarm_backbone, and
`stop_answer_timeout_s`, `cache_window_s` and `lookup_timeout_s` once, which
both halves read. The `base` and `lift` slots are required and name the
wheels' and the lift's followers; every other pairing slot holds one peer or
none. `robot_init`, `robot_identity` and `other_transforms` bind to the
robot's initializer.

## Build, run, test

```sh
# Build into the node stack:
peppy node add /path/to/nodes-hub/botshare/openarm_backbone -sb

# Unit and harness tests; the harness tests run the node on a clock the test
# steps, the arms' coordination loop on that clock too, each follower played
# by a mock that reports once a step. A test waits in counted steps for what
# the node does on that clock, and steps at most one step a step of real
# time for what the host times; node_test_support's ANSWER_BUDGET of real time
# bounds each wait:
cargo test
```
