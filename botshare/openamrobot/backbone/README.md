# openamrobot_backbone

One instance controls the wheels, lift, arms and grippers of
OpenAMRobot 2.0 (`openamrobot_v2`). It checks the model name and description digest
from the robot initializer and waits for readiness and the fleet listing.
The robot reports state without a controller.

Each drive, arm and gripper endpoint accepts one writer at a time.
Set `upstream_mode` to `joints` for `leader_left_arm` and
`leader_right_arm`, or `pose` for `leader_left_arm_pose` and
`leader_right_arm_pose`. Both modes accept the gripper endpoints.
A writer can link after startup. Its turn ends when it releases the
endpoint, stops or loses write access.

## Choosing a move

| Group | Conditions |
| --- | --- |
| Base | Wait for the lift and arms to settle. During travel, the lift must stay within 1 mm of its hold and both arms and grippers must stay inside the footprint from `describe_base`. |
| Lift | Stop driving, wait for the wheels to rest and settle both arms at Peppy home. Keep the grippers inside the footprint. They keep their grip. |
| Arms and grippers | Wait for the wheels and lift to rest. Both sides can work together. |

The same checks apply to planned moves and manual control. The backbone
rechecks each moving group's conditions while it runs. If the wheels or
lift start moving during an arm move, it ends with `attempt_failed`. A
missing measurement ends the move with `resource_unavailable`. A drive
writer streams for 0.5 s after its last valid command and a limb writer
for 0.25 s, up to the end of its turn. Stop the conflicting stream and
wait for its window to pass before retrying a refused goal. A dropped
setpoint never runs when a hold clears. During lift travel the base
reports `follower_goal` on `drive_states`.

Use `describe_lift` to read the joint name, limits, named states and
smallest step. Send `move_lift` a position in meters, travel time in
seconds, a positive settling tolerance in meters and a settling timeout
in seconds. A travel time of zero requests the fastest permitted move.
Read `lift_states` and the carriage transform at the measurement time.
The action returns the measured position and elapsed wall time.

One `robot_stop.stop` ends planned moves, holds the lift and brings the
base to rest. A clock reset clears prior commands and measurements.
Wait for fresh reports from each part before retrying.

## Control and sensing

`motion.rs` coordinates the groups. The shared base controller handles
drive goals, writer turns, wheel odometry and braking. The lift controller
checks measurement order and freshness, limits travel and settles each
goal. The shared arm controller places both planners and the collision
governor at the measured carriage height. The node publishes odometry,
joint transforms and the state of each part on the simulation clock.
The initializer supplies the fixed transforms.
