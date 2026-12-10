# waldo_commander

The teleoperation leader of an operator's tracked hands and stick, one per
stack, for any robot. It opens no device and serves no page: the surface that
tracks the hands, such as Waldo's hand panel, publishes each driving hand's
target on `hand_targets`, the surface that holds the stick, such as Waldo's
drive panel, publishes each base's deflection on `drive_targets`, and
waldo_commander leads the robot that target names.

- **Targets in.** Each target names the robot, the hand (`left` or `right`),
  the pose of the arm's grasp point in the robot frame as it stands, and the
  gripper's opening (0 closed, 1 open). A target with a hand other than `left`
  or `right`, a pose that is no pose by pose_link's conventions, or an opening
  outside 0 to 1 counts as no target, and the node logs the first of each run.
- **Setpoints out.** At 100 Hz, while a hand's targets arrive more often than
  every 0.1 s, the node streams the newest one to the robot it names: the
  pose on the hand's `pose_link` pair (`left_arm` or `right_arm`) with no
  frame and no timestamp, and the opening on its `gripper_link` pair
  (`left_gripper` or `right_gripper`) at the time of the node's clock, with
  no effort of its own. Before the first time of a simulated clock, the
  opening waits and the pose goes alone.
- **Release.** Once more than 0.1 s pass with no target of a hand, the node
  streams the arm's newest measured pose, as the arm's `pose_states` gave it,
  for a quarter second and at least three times (control_core's
  `release_burst`, as xr_commander's release burst), then nothing. The arm's
  backbone holds the arm where the hand left it. A hand whose arm has no
  measured pose yet falls silent with no burst.
- **Robot leases.** The hands hold the robot lease of each robot they drive,
  as the stack's headset does. A hand's first target toward a robot whose
  lease the hands do not hold takes the lease under the name `driven by an
  operator` (under the lease another client opened for a take-over, it asks
  `check_move` whether the hands may move the robot), then stops the planned
  moves in flight on every backbone of the robot at once through
  `robot_stop`, and only then streams. A hand that comes to drive a robot the
  hands hold joins at once under their own lease, or beside the other hand
  while it drives the robot; under another client's open lease with no hand
  driving the robot, it asks `check_move` and stops the robot first, as the
  headset's grips join (and a hand whose targets come back during its
  release burst drives again only where a hand joins at once). The lease
  goes back once the release burst of every hand on that robot ended. A lease
  end heard while a take runs, before its stop answers (a stack reset during
  the take's stop), drives nothing at that answer. After a take of the lease,
  `check_move` confirms the lease with the daemon: a refusal lets go of the
  robot, and a yes keeps the hold. Under another client's open lease, what
  waits joins through `check_move` and a stop, as a hand joins there. A take
  or a join that is refused, gets no answer within 2 s, or whose stop fails
  sends nothing to that robot, and the hand's targets toward it count for
  nothing until they pause for 0.1 s; the next target takes again.
- **Robot choice.** Each hand claims the robot its targets name, so a hand
  whose target names another robot starts its claim on that robot at its
  first target, while its claim on the robot it left ends with its release
  burst. Waldo's hand panel starts each hand from the ready place of the new
  robot's block at a change of robot (Waldo's hand_teleop README).
- **Let go.** The hands let go of a robot at once, as at a pause, at a halt,
  when the robot leaves the fleet listing or its arm leaves the slots, when
  the open lease they drive under closes, when a goal of the fleet ends
  (before the node cancels the goals), and when their lease ends and the
  daemon does not confirm that they still hold it. A lease that the fleet
  listing shows the hands holding on a robot they do not drive goes back.
  They drive only the robots of the fleet listing.
- **The stick.** The node leads each base paired into its `base` slot over
  `drive_link`, from the robot's newest `drive_targets` target, on the node's
  clock (the simulation clock in a simulation), as Waldo's drive panel counts
  it. A target drives the base while it is at most 0.25 s old and carries the
  base's count. Its deflection, each axis in [-1, 1], scales to the velocity
  range of that axis in its direction from the base's newest readable
  `drive_states`; a `drive_states` whose `follow_state` is none of
  `drive_link`'s, or whose range is not finite or does not hold 0, is dropped.
  While the base follows (its newest readable `drive_states` says `following`
  and arrived within 0.5 s) and the setpoint is not zero, the node streams it
  every 0.05 s in the robot frame at the latest time, with no frame and no
  timestamp; sideways on a base that drives no sideways is zero. A base that
  got the stream gets control_core's release burst once its target rests,
  grows older than 0.25 s or carries another count, or the base stops
  following, then nothing; the burst runs through a hold, and a deflection
  still held drives again once the base follows again.
- **The stick's lease.** The first target of a base the node does not drive
  yet that asks a twist other than zero on the base's count takes the
  robot's lease as a hand's first target does, and stops the robot through
  `robot_stop`, before the first setpoint; a stick that comes to a robot a
  hand drives now joins at once, as a second hand does, and a hand that comes
  to a robot the stick streams to now joins at once too (the stick's release
  burst drives nothing). The lease goes back once
  neither the hands nor the stick drive the robot and every release burst on
  it ended. The count of a base changes each time its pair changes, at each
  let-go of its robot (a halt and a lost lease among them), and at a take
  that is refused while the stick waits on the robot, so a control held
  through it drives again only from a new press. The node keeps each count
  by the robot's name for its life, so a base that pairs again carries a new
  count. A restarted node starts its counts from a new random 64-bit seed, so
  a target sent before the restart matches a base's count only by a
  1-in-2^64 chance.
- **Robots offered.** The node publishes the robots paired into its arm
  slots, then those paired into its base slot alone, on `drivable_robots`,
  each by the copy its backbone runs in (or the backbone's instance id
  outside any copy, as xr_commander names robots) with
  the hands whose arm slot it holds a pair in (none for a robot with no arm
  paired), its `base` while the base slot holds one (the axes it drives, its
  mode, its count, and its state: `unreadable` with the reason,
  `not_reporting`, or the newest `follow_state`), and its `reason`: why it
  cannot be driven now, in the words of the headset's page where it has them,
  with what the operator does about it. That is the fleet goals' status, a
  halt (`until peppy fleet clear-halt`), not in the fleet listing (with the
  `peppy stack join` that adds a copy), or another client's lease (until
  that client releases it or opens it for a take-over); else, while a hand's
  targets count for nothing, `take the left hand out of view, then bring it
  back` (or the right), after the cause that stopped the hand while it still
  holds; else, after the stick's take was refused or its lease ended for
  another cause (a stop that failed, a daemon that did not answer), that
  cause and `press a control again to drive the base`, until a press on the
  new count. It is absent while they can. The topic retains the newest list, so
  the surface offers these robots alone.

## Launching it

The `stack_commander` axis of openarm_simulation, so101_simulation,
botshare_simulation and simulation_mcp offers it with Waldo, as the one
teleoperation leader of the stack:

```sh
peppy stack launch openarm_simulation --with waldo_commander,alpha.robot_commander=none
peppy stack launch so101_simulation --with waldo_commander
peppy stack launch botshare_simulation --with robot_control,waldo_commander
peppy stack launch simulation_mcp --with waldo_commander --join openarm_sim:alpha,so101_sim:charlie
```

Each deploys `waldo_commander_inst`, links Waldo's hand panel and drive panel
to it, pairs the pose and gripper leader slots of each robot's backbone and
the `leader_base` slot of each base that runs no navigator into it, binds
each robot's `robot_stop` to it, and scopes its fleet target to `changes` and
`lease`. An OpenArm's own commander gives way to it with
`alpha.robot_commander=none`; the SO-101 copies of so101_simulation and the
copies of simulation_mcp run with none.

## Development

```sh
peppy node sync -r .
cargo test --locked
```

The harness tests boot the node with a mock surface, a scripted fleet and
one robot (`tests/common`). `tests/hands_lead_the_robot.rs` checks the robots
it offers with their reasons, the take and the stop before the first
setpoint, the release burst and the release of the lease, a failed stop that
sends nothing until the hand pauses, and the let-go of a halt, of the close
of an open lease and of a lease end the daemon does not confirm.
`tests/the_opening_waits_for_the_clock.rs` boots it on a simulated clock, and
so does `tests/the_stick_drives_the_base.rs`, which checks the bases offered
with their states, the take and the stop before the stream of the limit, the
burst at rest and the release of the lease, and the count's change at a
refused take and at a halt. The unit tests of `src/leases.rs` step the lease
flow over event sequences, a property test among them, those of
`src/claims.rs` each hand's claim, and those of `src/stick.rs` the stick's
stream, burst, counts and claim, with a property test that holds drawn
traces on drive_link's follower model to the leader rule.
