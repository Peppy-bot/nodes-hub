# waldo_commander

The teleoperation leader of an operator's tracked hands, one per stack, for any
robot. It opens no device and serves no page: the surface that tracks the
hands, such as Waldo's hand panel, publishes each driving hand's target on
`hand_targets`, and waldo_commander leads the robot that target names.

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
  lease the hands do not hold takes the lease under the name `driven from the
  hands` (under the lease another client opened for a take-over, it asks
  `check_move` whether the hands may move the robot), then stops the planned
  moves in flight on every backbone of the robot at once through
  `robot_stop`, and only then streams. A hand that comes to drive a robot the
  hands hold joins at once under their own lease, or beside the other hand
  while it drives the robot; under another client's open lease with no hand
  driving the robot, it asks `check_move` and stops the robot first, as the
  headset's grips join (and a hand whose targets come back during its
  release burst drives again only where a hand joins at once). The lease
  goes back once the release burst of every hand on that robot ended. A take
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
- **Robots offered.** The node publishes the robots paired into its arm slots
  on `drivable_robots`, each by the copy its backbone runs in (or the
  backbone's instance id outside any copy, as xr_commander names robots) with
  the hands whose arm slot it holds a pair in and its `reason`: why the hands
  cannot drive it now, in the words of the headset's page where it has them,
  with what the operator does about it. That is the fleet goals' status, a
  halt (`until peppy fleet clear-halt`), not in the fleet listing (with the
  `peppy stack join` that adds a copy), or another client's lease (until
  that client releases it or opens it for a take-over); else, while a hand's
  targets count for nothing, `take the left hand out of view, then bring it
  back` (or the right), after the cause that stopped the hand while it still
  holds. It is absent while they can. The topic retains the newest list, so
  the surface offers these robots alone.

## Launching it

The `stack_commander` axis of openarm_simulation, so101_simulation and
simulation_mcp offers it with Waldo, as the one teleoperation leader of the
stack:

```sh
peppy stack launch openarm_simulation --with waldo_commander,alpha.robot_commander=none
peppy stack launch so101_simulation --with waldo_commander
peppy stack launch simulation_mcp --with waldo_commander --join openarm_sim:alpha,so101_sim:charlie
```

Each deploys `waldo_commander_inst`, links Waldo's hand panel to it, pairs
the pose and gripper leader slots of each robot's backbone into it, binds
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
`tests/the_opening_waits_for_the_clock.rs` boots it on a simulated clock. The
unit tests of `src/leases.rs` step the lease flow over event sequences, a
property test among them, and those of `src/claims.rs` each hand's claim.
