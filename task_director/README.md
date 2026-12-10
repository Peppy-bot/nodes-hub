# task_director

The task director runs a task given in words, such as "Put the red apple on
the plate.", on one robot of a Peppy stack, in a closed loop. It observes the
surroundings of the robot through the robot's own sensors, has a model write
Python code as policy, runs that code in a confined worker process that
reaches the robot only through the director, checks the result from fresh
observations, and reports a verified outcome.

The node implements the contract `task_director:v1` (contracts-hub,
`workflow/task_director.json5`). It finds the robots and the pinned
contracts of their instances in the fleet listing of the daemon
(`robot_leases:v1`) and calls the members of those contracts natively,
through the codec API of peppy. It needs no launcher link to a robot, so it
works for any robot of the fleet that implements the contracts below.

## The contract

- Action `run`: the goal names the task in words (at most 2000 characters),
  the robot by its name in the fleet listing, the earlier turns of the
  conversation (`context`), the task options as JSON text (`options`) and
  who asks (`started_by`). An invalid goal is refused `rejected`. The
  feedback gives the events of the task: `task_starts`, `cell_starts` and
  `cell_ends` around each cell, `report` for each `progress(...)` of a cell,
  `stopping`, `task_ends` with the record of the result as JSON, and a
  `progress` with the task's session whenever 5 s pass with no other
  feedback. The goal completes with a verdict (`success`, `partial`,
  `failed`, `infeasible`, `uncertain`), ends cancelled when its caller
  stopped it (a cancel, the loss of the sender, or `stop`), and fails
  `task_refused` (the task did not start: no model provider, an unknown
  robot, a lease of another client, a halted stack, a task of the director
  on the robot), `task_stopped` (a halt, the end of the lease, a task still
  running a minute past its `max_wall_s`, the shutdown of the node) or
  `task_error` (an internal error). A task that spends a budget, `max_wall_s`
  among them (checked between rounds), ends with a verdict whose reason names
  the budget.
- Service `tasks`: the running tasks and the last 50 ended ones of this
  process, newest first.
- Service `status`: the state of one task, with its session while it runs
  and the record of its result once it ended.
- Service `stop`: stops a task as a cancel of its run does, and answers once
  the task ended.

The MCP exposure `task_controls:v1` of mcp-hub gives these members as the
tools `task.run`, `task.tasks`, `task.status` and `task.stop`.

## How a launcher runs it

The launchers-hub fragment `mcp/fragments/task_control.json5` deploys the
node as `task_director_inst`, and `simulation_mcp` composes it in every
launch. The node declares no core node: an instance that serves a daemon
target runs on the coordinator. Its daemon scope is
`fleet: { members: ["list", "contract", "changes", "lease", "check_move"] }`
(`lease` brings `take` and `release`).

Parameters:

| Parameter | Default | Meaning |
|---|---|---|
| `runs_root` | | Absolute directory of the coordinator's disk for the records of the tasks, one directory per task named by its id. Peppy binds it into the container at the same path. The fragment sets `/var/tmp/peppy_task_director`. |
| `model` | `claude-opus-5-5` | The model that writes the cells of a task. A task's options can name another. |
| `vlm_model` | `claude-sonnet-5-5` | The model that answers the questions of a cell about camera pictures (`vlm.ask`). |

The model credentials come from the node's environment, never from a
parameter. The node logs none of them and gives none to its worker:

1. `ANTHROPIC_API_KEY`: every model runs at Anthropic.
2. Else `OPENAI_COMPATIBLE_API_BASE` and `OPENAI_COMPATIBLE_API_KEY`
   together: every model runs through that OpenAI-compatible API under its
   own name. One of the two alone stops the node at its start, with an error
   that names both.
3. Else no provider: the node runs and refuses each task with
   `task_refused`.

The launcher gives the node the first complete set of `ANTHROPIC_API_KEY`,
the OpenAI-compatible pair, or `GEMINI_API_KEY`. The node never reads
`GEMINI_API_KEY`: with that key alone it runs and refuses each task.

At its start the node makes itself non-dumpable (`prctl(PR_SET_DUMPABLE,
0)`), so that a process of the same user, the worker included, cannot read
its environment or its memory. When its `lease` goal ends, the node exits
with an error and peppy starts it again (`restart: on_failure`), so that the
new process holds leases under a new goal. At its shutdown the node stops
each running task (`task_stopped`) and waits for it up to the shutdown grace
of the node: the daemon's `lifecycle.shutdown_grace_secs` in its
`peppy_config.json5`, the same for every node (peppy's default is 5 s). A
whole stop can take longer (a cancelled goal gets 15 s to end), so each stop
sends `robot.stop` before it waits on the worker or the arms; a machine that
runs the director can set the grace to about 30 s.

## A task

1. The director opens the robot in a fresh fleet listing and reads its
   description (`robot.info`): its arms, cameras, frames and park pose.
2. It takes the closed, exclusive lease of the robot under the name
   `task <id>` (`take`). A refusal ends the task refused before any motion.
   So does a take that the daemon does not answer, and the director then
   releases the lease in case the daemon recorded the take. The end of the
   lease under the task, or a halt of the stack, stops the task.
3. It starts the worker and runs a first observation cell: the planner's
   scene cleared, the arms out of the view, the chest RGB-D picture, the
   table-top scene.
4. The Director's loop: the model answers with one tool call at a time,
   `python(code)` to run a cell, or `finish(outcome, summary, evidence)`.
   A `success` must name evidence observed after the last motion.
5. A last chest capture is kept in the record as evidence (not a
   judgement).
6. The lease is released on every end, after the robot stopped. A release
   that the daemon does not answer is sent once more.

Each robot operation of a cell travels over the worker's pipe to the
gateway of the task (`gateway.py`), which checks its arguments, applies the
budgets and the motion lock, records it and calls the robot through the
native port (`robot.py`):

- a service with the deadline of its member;
- an action with `send_goal`, followed to its end. A stop or the deadline
  sends the goal its cancel and waits up to 15 s more for its end; a goal
  whose end is unknown locks motion until the arms hold still;
- before each member with the mark `moves_robot`, the daemon's
  `check_move`: a refusal (`halted`, `leased`, `not_leased`) fails the
  operation `refused` and sends nothing;
- a topic (the limb state, the collision status, the camera streams)
  through a cache of its latest messages: a read gives the first message
  that arrives after it, within 2 s. A capture pairs the colour and the
  depth picture of one capture index and decodes the raw frames (rgb8, bgr8,
  jpeg, mjpeg; z16, 16UC1, mono16).

A camera is the robot's instance of that name in its copy (`chest`,
`wrist_left`, ...): `rgbd_camera` gives the colour and depth streams of a
depth camera, `rgb_camera` the colour stream of any other.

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
| `robot.stop` | robot_stop, on each instance that implements it (each one, even when another fails) | stopped parts |
| `planner.*` | motion_planning | the robot's answer |
| `brain.*` | item_perception, item_manipulation, brain_model | the answer of the robot's existing Peppy brain backend (`success: false` is a failure) |
| `vlm.ask` | | text from the node's VLM, counted in the model budget |
| `session.show`, `session.progress` | | an image for the Director's next view; a sentence for the user |

The arguments of `planner.*` and `brain.*` are checked against the message
format of the member in the robot's pinned contract. Every operation returns
its value or fails with `outcome` `refused` (the robot or the stack would
not start it), `failed` (it started and did not succeed), `cancelled`,
`unavailable` (nothing answered) or `blocked` (budget spent, task stopping,
motion locked).

## The robot's existing brain backend

The `brain.*` operations and the `peppy_brain.pick_place` policy use the
robot's existing Peppy brain backend (`vlm_router_brain`). It is withheld
when the task's options say `brain_backend: "off"` (with
`brain_backend_reason`), or when the robot implements neither
item_perception nor item_manipulation. Then the gateway refuses every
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
and result, the model's usage, the lease and the stop), the images that the
cells showed, `session.json` (what the task last observed, what the grippers
hold, its last cell, its budgets) and `result.json` (the outcome, the
evidence, the times, the model provider and use, the gateway's metrics, the
lease, the worker's sandbox layers). The cells of a successful task are kept
as `candidate_policy.py`, unvalidated, and listed in
`<runs_root>/candidates/index.jsonl`.

## Development

```
peppy node sync          # generates .peppy/libs (peppygen, peppylib)
uv sync
uv run pytest
```

The tests run offline: fakes of the generated fleet clients, of the codec
clients and of the robot, and real workers on this machine. The calls
through a live stack (the codec calls, `check_move`, the leases, the camera
streams of a simulated robot) need a running launch.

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
4. Landlock, when the kernel offers it (ABI 1 or later). The worker can only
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
  process, no signal to another process, no host environment variable. It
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
  and `prctl`; when it refuses the Landlock calls, the worker runs with
  seccomp and the rlimits alone and records `"landlock_abi": null`, and when
  it refuses `seccomp`, the worker does not start.
