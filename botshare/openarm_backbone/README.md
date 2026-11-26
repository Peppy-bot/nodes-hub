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
tree, waiting up to `lookup_timeout_s` on the node's clock for it.

## parts_within_footprint

Each base_states carries whether the robot's parts stand within the base's
footprint at its timestamp, from the flags a readout of the arms records,
kept over the arms' stale limit (four periods of `follower_state_rate_hz`).
No readout records one, so the flag reads false.

## Module map

| Module | Owns |
|---|---|
| `main.rs` | tracing, then the node runtime running `setup` |
| `node.rs` | bringup: the parameters, the robot's tree, the base's loop once the model is named and the robot ready, task supervision; the first task to exit takes the node down |
| `identity.rs` | the robot's model and the digest of its description, asked of the robot's initializer, held to the arms, the body, the base and the lift this node drives |
| `lift/mod.rs` | the lift this node runs: its name, its step |
| `startup.rs` | the wait for the robot's initializer to report the robot ready |
| `follow.rs` | the other publishers of the robot's tree, taken into it |
| `config.rs` | the generated parameters as base_control_core and arm_control_core take them |
| `base/port.rs` | the base's loop's port: the generated publishers it publishes through, and the generated goal contexts it ends and gives feedback through |
| `base/actions.rs` | the drive_base and move_base handlers |
| `base/streams.rs` | the wheel and drive_link setpoint subscriptions |
| `generated.rs` | the wrapper of a generated goal context behind the libraries' context traits |
| `transforms.rs` | the messages of transforms as the generated topic carries them |
| `services.rs` | describe_base and the robot stop |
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

# Unit and harness tests; the harness tests run the node on the wall clock,
# each follower played by a mock that reports every 10 ms:
cargo test
```
