# task_director

The task director runs a task given in words, such as "Put the red apple on
the plate.", on its robot, in a closed loop. It observes the surroundings of
the robot through the robot's own sensors, has a model write Python code as
policy, runs that code in a confined worker process that reaches the robot
only through the director, checks the result from fresh observations, and
reports a verified outcome.

The node implements the contract `task_director:v1` (contracts-hub,
`robot/task_director.json5`). It is a per-robot node, as `vlm_router_brain`
is: one copy runs beside the robot's other nodes, and the launcher binds its
slots to the robot's own instances. It takes no lease: `run` has the mark
`moves_robot`, so its caller (workflow_director, an MCP server of
`robot_control:v1`, `peppy node call`) checks the move under its own lease,
and a halt or an abort reaches the node as a cancel of its goal.

## The contract

- Action `run`: the goal gives the task in words (at most 2000 characters),
  the earlier turns of the conversation (`context`), the task options as
  JSON text (`options`) and who asks (`started_by`). An invalid goal is
  refused `rejected`. One task at a time: a goal that arrives while a task
  runs fails `task_refused`, and the running task goes on.
- Its feedback: `task` (the id of the task), `event` (`task_starts`,
  `cell_starts` and `cell_ends` around each cell, `report` for each
  `progress(...)` of a cell, `stopping`, `task_ends`, and `progress` when
  5 s pass with no other feedback), `activity` (one sentence for the person
  who looks at the robot: "The robot looks at the table." at the start, then
  the last sentence the task reported, then the reason of the stop, the same
  in each message until it changes; it has the mark `activity`, so
  workflow_director streams it as step reports), and `details` (JSON: the
  settings of the task, the cell, the session, or the record of the result
  at `task_ends`, which every goal ends with).
- How a goal ends: it completes for the verdict `success`; it fails with
  the kind of any other verdict, `task_partial`, `task_failed`,
  `task_infeasible` or `task_uncertain`, the message giving the summary and
  the reason; it ends cancelled when its caller cancelled it or its sender
  went away; and it fails `task_refused` (the task did not start: a task
  runs already, the node shuts down, no model provider, no Landlock),
  `task_stopped` (an abort, a robot stop that the task did not send and
  that cancelled one of its moves, a task still running a minute past its
  `max_wall_s`, the shutdown of the node) or `task_error` (an internal
  error). A task that spends a budget, `max_wall_s` among them (checked
  between rounds), ends with a verdict whose reason names the budget.
- Action `abort`: stops the running task, whoever started it, as a cancel
  does (its run fails `task_stopped`), and completes once the task has
  ended, naming the task. It answers success false, naming what failed
  (`robot.stop` not answered, the arms not seen still), when the stop did
  not bring the robot to rest. A task already ending with its own verdict
  keeps it, and the abort names no task; with no task running it succeeds
  and names none.
- Service `get_state`: the running task's id, its words and how long it has
  run, and the model provider (`anthropic`, `openai_compatible`, or empty).

A stop (a cancel, an abort, the shutdown) sends no new call to the robot,
cancels each call in flight, sends `robot_stop`, ends the worker and waits
until the arms hold still. A robot stop of another client, or of a headset
or the Waldo commander taking the robot over, ends the task the same way
when it cancels a move of the task; one that comes while the task sends no
move does not reach it, so `abort` is the way to end a task.

## How a launcher runs it

Slots (link ids are fixed; a camera is named by the instance id it runs
under in the robot's copy, `chest`, `wrist_left`, ..., as sensor_mounts names
it):

| Slot | Contract | Cardinality | Members the node calls |
|---|---|---|---|
| `limb_motion` | limb_motion | one | move_arm, move_arm_joints, move_gripper, execute_joint_path, check_arm_move |
| `limb_state` | limb_state | one | get_limb_names, limb_states |
| `postures` | postures | one | move_to_ready, move_to_home |
| `robot_stop` | robot_stop | one | stop |
| `sensor_mounts` | sensor_mounts | one | describe_sensors |
| `transform_lookup` | transform_lookup | one | lookup_transform |
| `robot_guide` | robot_guide | one | get_guide |
| `workspace` | workspace | one | describe_workspace, check_positions |
| `robot_identity` | robot_identity | zero_or_one | get_identity |
| `collision_status` | collision_status | zero_or_one | collision_status |
| `motion_planning` | motion_planning | zero_or_one | plan_joint_path, plan_cartesian_path, check_joint_path, describe_arms, get_planning_scene, apply_collision_objects, apply_attached_collision_object, set_allowed_collision, clear_occupancy_map |
| `color_cameras` | rgb_camera | zero_or_more | video_stream |
| `rgbd_cameras` | rgbd_camera | zero_or_more | video_stream, depth_stream, depth_stream_info |
| `camera_geometry` | camera_geometry | zero_or_more | get_color_intrinsics, get_depth_intrinsics |
| `item_perception` | item_perception | zero_or_one | scan_items, identify_item |
| `item_manipulation` | item_manipulation | zero_or_one | grab_item, place_item, drop_item, abort, get_state |
| `brain_model` | brain_model | zero_or_one | forget |

An operation that needs an unbound slot fails `unavailable` `not_offered`,
naming the contract and the slot. `robot.info` reads the arms from
motion_planning, so without that slot each task fails at its start. The
node's robot is the copy it runs in.

Parameters:

| Parameter | Default | Meaning |
|---|---|---|
| `runs_root` | | Absolute directory of the host for the records of the tasks, one directory per task named by its id. Peppy binds it into the container at the same path. |
| `model` | `claude-opus-5-5` | The model that writes the cells of a task. A task's options can name another. |
| `vlm_model` | `claude-sonnet-5-5` | The model that answers the questions of a cell about camera pictures (`vlm.ask`). |
| `require_landlock` | `true` | True refuses each task `task_refused` before any motion, naming Landlock and this parameter, when the kernel has no Landlock; no worker starts then. False runs the worker with seccomp and the rlimits alone there. Keep it true wherever the node's environment holds keys that the code of a task must not read, as in a cluster session pod. |

The model credentials come from the node's environment, never from a
parameter. The node logs none of them and gives none to its worker:

1. `ANTHROPIC_API_KEY`: every model runs at Anthropic.
2. Else `OPENAI_COMPATIBLE_API_BASE` and `OPENAI_COMPATIBLE_API_KEY`
   together: every model runs through that OpenAI-compatible API under its
   own name. One of the two alone stops the node at its start, with an error
   that names both.
3. Else no provider: the node runs and refuses each task with
   `task_refused`. It never reads `GEMINI_API_KEY`.

At its start the node makes itself non-dumpable (`prctl(PR_SET_DUMPABLE,
0)`), so that a process of the same user, the worker included, cannot read
its environment or its memory. At its shutdown the node refuses each new
task (`task_refused`), stops the running task (`task_stopped`) and waits
for it up to the shutdown grace of the node: the daemon's
`lifecycle.shutdown_grace_secs` in its `peppy_config.json5`, the same for
every node (peppy's default is 5 s). A whole stop can take longer (a
cancelled goal gets 15 s to end), so each stop sends `robot.stop`
before it waits on the worker or the arms.

## A task

1. The director checks that it can run the task (a provider, Landlock unless
   `require_landlock` is false) and reads the robot's description
   (`robot.info`): its arms, cameras, frames and park pose.
2. It starts the worker and runs a first observation cell: the planner's
   scene cleared, the arms out of the view, the chest RGB-D picture, the
   table-top scene. The arms stay still, and the Director is told to check
   the hands, when a hand may hold an object: after a task that was stopped,
   for the first task since the node started, and when the planner's scene
   has an object of a pick or the item the robot's brain holds at a hand.
3. The Director's loop: the model answers with one tool call at a time,
   `python(code)` to run a cell, or `finish(outcome, summary, evidence)`.
   A `success` must name evidence observed after the last motion.
4. A last chest capture is kept in the record as evidence (not a
   judgement).

Each robot operation of a cell travels over the worker's pipe to the
gateway of the task (`gateway.py`), which checks its arguments, applies the
budgets and the motion lock, records it and calls the robot through the
port (`robot.py`), with the modules peppygen generates for the slots:

- a service with the deadline of its member;
- an action followed to its end. A stop or the deadline sends the goal its
  cancel and waits up to 15 s more for its end; a goal whose end is unknown
  locks motion until the arms hold still;
- a topic (the limb state, the collision status, the camera streams)
  through a cache of its latest messages per instance: a read gives the
  first message that arrives after it, within 2 s. A capture pairs the
  colour and the depth picture of one capture index and decodes the raw
  frames (rgb8, bgr8, jpeg, mjpeg; z16, 16UC1, mono16).

The gateway speaks the canonical values of peppy (a time as RFC 3339 UTC
text); the port converts them to and from the generated messages.

## Gateway operations

The worker may name only these operations. The gateway fixes the robot: no
operation takes a robot name. Positions are meters and orientations unit
quaternions `[x, y, z, w]` in the robot frame unless a frame is named.

| Operation | Contract member | Returns |
|---|---|---|
| `robot.info` | robot_identity, limb_state, sensor_mounts, motion_planning `describe_arms`, robot_guide, camera_geometry, rgbd_camera `depth_stream_info` | robot, model, robot_frame, arms, cameras, park pose |
| `robot.state` | the limb_state and collision_status topics | timestamp, per arm joints and grasp-point pose, per gripper opening, collision readout |
| `robot.capture` | the rgb_camera or rgbd_camera streams, transform_lookup | Frame: rgb, depth (meters, NaN where invalid), intrinsics, `T_base_camera` at the capture time, timestamp, capture_index |
| `robot.lookup_transform` | transform_lookup | 4x4 |
| `robot.describe_workspace`, `robot.check_positions` | workspace | the robot's answer |
| `robot.check_arm_move` | limb_motion | reachable, reason, duration_s |
| `robot.plan_arm_move`, `robot.check_line`, `robot.check_joint_path` | motion_planning | dry runs: they plan and never move |
| `robot.move_arm`, `robot.move_arm_joints`, `robot.move_gripper` | limb_motion | final pose, joints or opening |
| `robot.move_arm_planned`, `robot.move_arm_planned_joints` | motion_planning `plan_joint_path`, then limb_motion `execute_joint_path` | final joints and pose |
| `robot.move_to_ready`, `robot.move_to_home` | postures | |
| `robot.stop` | robot_stop | stopped parts |
| `planner.*` | motion_planning | the robot's answer |
| `brain.*` | item_perception, item_manipulation, brain_model | the answer of the robot's existing Peppy brain backend (`success: false` is a failure) |
| `vlm.ask` | | text from the node's VLM, counted in the model budget |
| `session.show`, `session.progress` | | an image for the Director's next view; a sentence for the user |

The arguments of `planner.*` and `brain.*` are checked against the message
format of the member, as the generated module gives it. Every operation returns
its value or fails with `outcome` `refused` (the robot or the stack would
not start it), `failed` (it started and did not succeed), `cancelled`,
`unavailable` (nothing answered) or `blocked` (budget spent, task stopping,
motion locked).

## The robot's existing brain backend

The `brain.*` operations and the `peppy_brain.pick_place` policy use the
robot's existing Peppy brain backend (`vlm_router_brain`). It is withheld
when the task's options say `brain_backend: "off"` (with
`brain_backend_reason`), or when neither the `item_perception` nor the
`item_manipulation` slot is bound. Then the gateway refuses every
`brain.*` operation before it sends anything, the policy raises the same
refusal, and the Director's manual says in one line that the backend is
unavailable and why. `result.json` records it under `brain_backend`.

## Task options

`options` of a goal is a JSON object of: `mode` (`cap`, the default, or
`direct_tools`, the ablation with a fixed tool per skill), `model`,
`effort`, `vlm_model`, `vlm_effort`, the budgets `max_wall_s`,
`max_robot_actions`, `max_model_calls`, `max_rounds`, `cell_timeout_s` and
`memory_limit_mb` (a whole number for a count; the ranges: `max_wall_s`
above 0 and at most 3600, `max_robot_actions` 1 to 1000, `max_model_calls`
1 to 500, `max_rounds` 1 to 300, `cell_timeout_s` above 0 and at most 900,
`memory_limit_mb` 1024 to 16384),
`final_capture` (a boolean), `brain_backend` and `brain_backend_reason`. An
unknown option, a value of the wrong kind or one out of its range refuses
the goal `rejected`.

## Records

Each task writes `<runs_root>/<task_id>/`: `events.jsonl` (append-only:
each operation with its arguments, outcome and duration, each cell's code
and result, the model's usage and the stop), the images that the
cells showed, `session.json` (what the task last observed, what the grippers
hold, its last cell, its budgets) and `result.json` (the outcome, the
evidence, the times, the model provider and use, the gateway's metrics, the
worker's sandbox layers). The cells of a successful task are kept
as `candidate_policy.py`, unvalidated, and listed in
`<runs_root>/candidates/index.jsonl`.

## Development

```
peppy node sync          # generates .peppy/libs (peppygen, peppylib)
uv sync
uv run pytest
```

The tests run offline: fakes of the generated modules and of the robot, real
workers on this machine, and the port against the mocks of the generated
harness (`peppygen.fixtures.harness`). A simulated robot needs a running
launch.

## The worker sandbox

The code worker runs the Python cells that the Director's model writes. It is
a plain child process of the node, started from the node's own interpreter
(`python -I -B -u <task_director/sandbox/worker.py> '<layers>'`, see
`src/task_director/sandbox/host.py`). It has pipes on its stdin, stdout and
stderr and no other file descriptor, an environment of four variables
(`LANG` and the thread counts of the numerical libraries; no variable of the
node reaches it), and an empty private directory as its working directory.
`-I` keeps the `PYTHON*` variables and the user's site directory out of it.
Each request of a cell (a robot call, a VLM question, `show`, `progress`)
travels over the pipe to the node's gateway, which applies its budgets and
safety rules.

Before it reads its first cell, the worker entry
(`src/task_director/sandbox/worker.py`, with the mechanisms in
`src/task_director/sandbox/confine.py`) confines its own process with these
layers. Each is unprivileged, holds for every thread it starts later and
cannot be lifted from inside:

1. Hard resource limits. `RLIMIT_AS` (the task option `memory_limit_mb`)
   makes an allocation past the limit fail with `MemoryError`;
   `RLIMIT_FSIZE` 0 stops every write into a regular file; `RLIMIT_CORE` 0
   stops core dumps of the worker's memory.
2. `no_new_privs`: no program can gain privileges through a setuid bit or a
   file capability. The kernel requires it before the next two layers.
3. A seccomp filter (libseccomp through ctypes). The calls below fail with
   `EPERM`:
   - `socket` and `socketpair` of any family: no TCP, UDP, UNIX socket (the
     peppy daemon's, a database's, an agent's), netlink or raw socket;
   - `execve`, `execveat`, `fork`, `vfork`, and `clone` without
     `CLONE_THREAD` (threads stay allowed; `clone3` fails with `ENOSYS` so
     the C library falls back to `clone`): no other program and no other
     process;
   - `open` and `openat` with any of `O_WRONLY`, `O_RDWR`, `O_CREAT`,
     `O_TRUNC`, `O_APPEND` (`openat2` fails with `ENOSYS`), `creat`, and the
     calls that change files: unlink, rename, mkdir, rmdir, link, symlink,
     chmod, chown, truncate, utime, mknod and the xattr calls: no file is
     written, created, renamed or deleted, the repositories included;
   - `ptrace`, `process_vm_readv`, `process_vm_writev`, `pidfd_open`,
     `pidfd_getfd`, `kcmp`, and System V and POSIX IPC: no access to the
     memory, the file descriptors or the shared memory of another process;
   - `kill`, `tgkill`, `rt_sigqueueinfo` and `rt_tgsigqueueinfo` aimed at
     another process than the worker, `tkill` and `pidfd_send_signal`: no
     signal to the node or to any other process of the user;
   - `prlimit64`, `sched_setaffinity`, `sched_setscheduler`,
     `sched_setparam`, `sched_setattr`, `setpriority` and `ioprio_set` aimed
     at another process, group or user: no limit (a CPU limit kills a
     process as a signal does), priority, affinity or policy of the node or
     of any other process of the user;
   - `fcntl` with `F_SETOWN`, `F_SETOWN_EX` or `F_SETSIG` in the lower 32
     bits of its command, which are all the kernel reads: no file sends its
     signals (SIGIO, or the one `F_SETSIG` names) to the node or to any other
     process;
   - `io_uring_*` (it runs operations outside the filter), mount and
     namespace calls (`mount`, `umount2`, `pivot_root`, `chroot`, `unshare`,
     `setns`, the new mount API), `bpf`, `perf_event_open`, `userfaultfd`,
     and the keyring calls (`keyctl`, `add_key`, `request_key`).

   A system call of another architecture (a 32-bit call on x86_64) gets
   libseccomp's default action for a foreign architecture, which kills the
   worker (not covered by the tests). The worker runs no cell without this
   filter: when libseccomp is
   missing or the filter does not load, the worker exits before it is ready
   and the cell fails with `WorkerStartFailed`.
4. Landlock (ABI 1 or later). Without it no worker starts while
   `require_landlock` is true; with it false, the worker runs with the three
   layers above alone. The worker can only
   read files and list directories below the interpreter's prefix (its
   standard library), the venv's site-packages, the directories of
   `task_director` and `brainlib`, the directory of the C library (the
   shared libraries that numpy, SciPy and OpenCV load) with the loader's
   cache, `/dev/null` and `/dev/urandom`. Every other path, the user's home,
   `/etc`, `/proc` (other processes' environment included) and `/tmp`
   included, cannot be opened. No path can be written, created, removed or
   executed. With ABI 4 or later, no TCP socket can bind or connect either.

The worker answers `ready` only once every layer the node asked for holds.
The node records them in the run's `session.json` and `result.json` under
`sandbox`, for example
`{"process": "child", "seccomp": true, "landlock_abi": 4, "rlimits": {...}}`;
`landlock_abi` is `null` when the kernel has no Landlock. At its start the
node makes itself non-dumpable, so the worker cannot read the node's
`/proc/<pid>/environ` (the model credentials) or its memory, with or without
Landlock.

### What the sandbox does not isolate

- The worker runs under the node's uid. Without Landlock it can read every
  file that the node's user can read, and the `/proc/<pid>/environ` of every
  dumpable process of that user (the node itself is not dumpable), and a
  device that user can read (a terminal of the user, for example).
  What it reads leaves the worker only over the designed channels below.
- CPU and wall time: a cell is bounded only by the node's deadlines (the
  cell deadline kills the worker, the task's wall-time budget ends the
  task). Memory is bounded only by `RLIMIT_AS`; the worker's threads share
  it. There is no cgroup of its own.
- The kernel beyond the filter: the system calls the filter allows (memory
  management, futexes, reads, `stat` of paths, ...) are the kernel attack
  surface the worker keeps, and a kernel exploit through them is not
  contained.
- `stat`, `access` and `readlink` are not filtered: without Landlock the
  worker can learn which paths exist; with Landlock, too, it can learn the
  existence and the metadata of a path whose directory it cannot list.
- The designed channels: the pipe to the governed gateway (each robot,
  VLM and session call that a cell makes, under the gateway's budgets and
  safety rules), and the cell's output (stdout, stderr, its value, the
  images it shows), which reaches the model and the run's records.

### Where it is verified

- `tests/test_sandbox.py` runs real workers on the development machine
  (Linux 6.8, x86_64, Landlock ABI 4, libseccomp 2.5.5). Each isolation test
  runs in a worker with Landlock and in one with seccomp and the rlimits
  alone, and asserts what the cell observed: no socket of any family, no
  file written, created, renamed or deleted, no fork, exec or spawn, no read
  outside the allowlist (with Landlock), no environ of a non-dumpable
  process, no signal to another process, sent or through a file's owner,
  and no change to its limits or scheduling, no host environment variable. It
  also checks that numpy, SciPy, OpenCV, Pillow and `brainlib.perception`
  on a recorded scene work as on the node, and the memory limit, the cell
  deadline, interrupts, restarts after an exit or a crash, and a worker that
  cannot confine itself.
- Inside an Apptainer container built like the node's image
  (`peppybot/python-uv-base`, Ubuntu 24.04, uv's Python 3.12 under
  `/opt/uv-python`, the packages installed into the venv, numpy 2.2.6,
  SciPy 1.15.3, OpenCV 4.11.0.86, Pillow 11.2.1) and run as peppy runs a
  node (`apptainer run --cleanenv`, home and `/tmp` bound), every layer
  holds, Landlock ABI 4 included.
- Not verified: Kubernetes session pods (non-root, all capabilities
  dropped, no privilege escalation, the RuntimeDefault seccomp profile). The
  layers need no privilege, but the runtime's profile must allow `seccomp`
  and `prctl`; when it refuses the Landlock calls, the node refuses each task
  (`require_landlock` true, the default), and when it refuses `seccomp`, the
  worker does not start.
