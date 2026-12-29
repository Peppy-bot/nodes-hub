# workflow_director

The node that checks workflows and runs them on the robots of the stack. It
implements `workflow_director:v1`. A workflow (`workflow/v1`) names roles, the
contracts of their skills and its stages; a run binds each role to a robot of
the fleet listing. A bundle (`workflow_bundle/v1`) is a workflow with its lock,
its validation and its assets, in one `.workflow` archive. The documents and
their language are in the crate `workflow_documents` of public-peppy-libs.

## Configuration

| Parameter | Meaning |
|---|---|
| `allowed_contracts` | The contracts that runs may command and observe, `name:tag` items separated by commas, such as `"postures:v1, limb_motion:v1"`. With none, no run starts. A run also calls `locations:v1` and the calls of the reset of the robots before a start stage or a jump, whatever this list holds. |
| `poll_s` | The poll interval of each step without a `poll_s` of its own. |
| `cancel_timeout_s` | How long, on the run clock (the simulation clock when the launcher binds the node to it), a cancelled goal has to end before its robot counts as in an unknown state. A simulation clock that stands still for 10 s of wall time ends the wait too. |
| `journal_root` | The absolute host directory of the journals, bound into the container at the same path. |
| `journal_max_runs`, `journal_max_mib` | The journals of ended runs kept; the oldest go first past either bound. |

The launcher gives the node a daemon target `fleet` with the members `list`,
`contract`, `changes` and `lease`, and binds it to the simulation clock when
its robots read that clock.

## The fleet

The node follows the fleet with one `fleet.changes` goal and holds its leases
with one `fleet.lease` goal for its whole life. The end of that goal, whose
leases end with it, ends the node with an error, and its restart policy
`on_failure` starts it again with a new lease goal. Each change of the listing
reads the document of each new contract pin. The director reads the model
and the links of a running robot from its `robot_identity:v1`. It keeps those
answers while the robot's entry stays the same. If the fleet stream ends,
the director keeps the last listing, leases and contracts and reads the
model and links again on reconnect. If the initializer is still starting,
the director asks again after one second. A run asks for any
missing answers when it reads the fleet. `robots` gives that snapshot, with
the contracts of each robot filtered to the allowed ones and the director's
`allowed_contracts` list even when zero robots are running.

The listing names the slot at which each instance serves a contract, and the
director calls the contract there. It refuses an instance that serves one
contract at several slots, since a run names the instance and not the slot.

## Checking

`check` checks a workflow against the contracts of the listing: without roles,
each alias against every pin of its contract; with roles, each role against
the pins of its robot. It names each error at its field or at
`<role>.<step id>`.

A point, a pose or a twist of a request is a record that names its frame
(`frame`) and its time (`timestamp`), as the geometry types of contracts-hub
define them; a record whose values hold at every time, as a plan result,
holds no `timestamp`. Such a record that a workflow gives as a literal names
the robot frame of the robot of its role, the root link of its URDF, or a
frame that the robot's tree holds above its robot frame (odom, map, or world
where a node publishes it), or leaves its frame out: it then goes with none,
which the skill reads as its robot frame, or as world in a simulation, as the
zero target of a grab by an item id does. No node publishes a frame above the
robot frame into a robot's tree, so a workflow passes a point, a pose or a
twist in another link from a report of a skill of the robot by `$ref`. A
literal in an empty frame, one in a link of the robot other than its robot
frame, and one that names a frame for a robot whose links the director does
not know refuse the workflow, the last since the director then cannot tell
that robot's robot frame from its other links; without roles, the frame is
no link other than the robot frame of any robot that implements the contract
of the call. The check takes a literal
in any other frame, and the skill refuses one that its tree does not hold
with `unknown_frame`. A
record given field by field takes its frame, its timestamp and its values in
that frame as literals; a command leaves its timestamp out for the latest
time. A request that names its frame at its own level, as check_positions
does, takes its values by `$ref` to one record that gives one frame, or to
one point, pose or twist that names its own, and takes that frame and the
timestamp of that record with them; a frame or a timestamp given beside them
that is not the `$ref` of theirs, values of two records, a literal value
beside them and a list whose values each name a frame of their own refuse the
workflow. A `$ref` gives a record that names its frame as it is, and a point,
a pose or a twist that names none with the frame and the timestamp of the
record that holds it (the `child_frame` of that record for a twist beside
one), with the fields that the target takes. A record that leaves its
timestamp out, as a report does for values that hold at every time, or holds
none, gives the request no timestamp, which names the latest time. A point
goes to a target that takes a pose whose orientation may be left out, with no
orientation, and a target whose orientation the member needs refuses it. A
`$ref` to such a value in a record that holds a position or an orientation of
its own, which poses the value relative to it, as a shape of a collision
object is posed relative to its object, refuses the workflow, and so does one
in a record that gives no frame, and one to a loop element of the list of an
observation, whose message a call does not read again. A call reads each
observation that its arguments name once, when it sends its request. A value
of another role goes to a call only in `world`, a frame the trees of both
robots hold above their robot frames where a node publishes it: the run fails
the call with `rejected` when it names another frame.

## A run

A `run` goal gives its workflow as JSON5 text (`workflow`) or in the bytes
of a `.workflow` archive (`bundle`), and its settings as arguments, each
optional: `roles`, `attendance`, `versions`, `confirmed`, `incidents`,
`work_cell`, `watch` and `start_stage`. A request with neither or both of
`workflow` and `bundle`, whose `workflow`, `roles`, `work_cell`, `watch`
or `caller_data` is no JSON5 text, or whose `start_stage` is empty, a
placeholder, is refused with `rejected`. Each other request is accepted and
gets the id `r<N>`. A setting that does not read as its type or does not fit
the workflow or the bundle, and bytes that are no archive, refuse the run
(`run_refused`), naming the argument. The event `run_starts`, the journal and
the run result give the settings as one record, with each setting that the
request left out at its default.

The run
reads a fresh fleet listing, refuses a halted stack, binds its roles (the
named roles, then each `"auto"` role to the first fitting robot in name
order, among the robots the caller offered to the director when it offered
any, and simulated in an unattended run; see the sign-off records for the
physical robots of an unattended run), and checks the workflow with those
robots. For a bundle it compares the stack with the lock of the bundle:
the peppy version, the pin of each contract that both name, the tag, the
manifest and the commit of each node the run uses, and each node that a
call step calls and the lock does not name. An unknown peppy version
(`unknown`, which a build that is not a release gives) and a node with no
commit match nothing, themselves included. With
`versions: "refuse"`, the default, a difference refuses the run, and the
refusal counts the differences and names each, with its value in the lock
and on the stack; with `versions: "warn"`, the run goes on, and the event
`differences` and the run result name each. Then it takes the lease of
each robot under the name `run r<N>`, lists the locations of each skill
instance the workflow gives a location to (`locations:v1`, whatever the
allowed contracts) and refuses a run that names one the skill does not know. Then it
checks the assumptions, refuses an unattended run that does not confirm each
assumption without a check (naming the first one: no person confirms it),
waits for the confirmations of an attended run, runs
the initialization and the stages, and at its end releases each lease before
the event `run_ends`. The lock of the run names each contract it reads: those
of its calls, observations and monitor, `locations:v1` of each skill it gives
a location, `alert:v1` of each physical robot and `robot_identity:v1` of each
robot whose role names a model or gives a literal record that names its
frame.

The stages of the workflow run in their order, each once the lanes of the
stage before it completed. Each stage runs one lane for each of its roles.
A lane of a stage starts with no named result and no signal of another
stage. The run evaluates `success` and `minimum` after the last stage. A lane
that fails runs the `safe_state` that the workflow gives its role, and no
later stage starts. Each stage gives `stage_starts` when its lanes start and
`stage_ends` when they end, with the stage id in `step`, no role, the label
as the message and `{ id, label }` as the details. The `stage_ends` of a
stage that did not complete names the failure kind of its first lane that
did not complete, else the kind of the end of the run.

A run with a `start_stage` starts at that stage. After the assumptions and
the confirmations, and before the initialization, the director resets each
bound robot through the contracts of the robot, which need not be allowed
contracts, as each call of a run: get_state of each instance of
`item_manipulation:v1`; when a gripper holds an item, the reset stops there,
and the refusal names the robot and each such gripper. Then `move_to_ready`
of each instance of `postures:v1` with `duration_s` 0, after
`fleet.check_move`, and `forget` of each instance of `brain_model:v1`. A
robot without one of these contracts skips that call. An alert of severity 2
or 3 that stands on a bound robot refuses each `move_to_ready` and each
`forget`, and a fault that comes during the reset (such an alert, or a stop
of the simulation clock) cancels the call that runs and refuses the reset,
as it fails a step of a lane. The run is `running` during the reset, so the
watch of the clock reports its stops, and a suspend lets the reset go on and
suspends the run at its first wait or call. A held item, an alert, a fault,
a call that fails or does not answer within its bound (10 s for a service,
125 s for `move_to_ready`), and a contract of the reset whose document did
not read refuse the run (`run_refused`, cause `reset`); a halt ends it
`halted` and an abort `aborted`. The run then runs the initialization of
each role, also of a role with no lane from `start_stage` on, so that a jump
back finds each role initialized, gives `stage_skipped` for each stage
before `start_stage`, and runs the stages from `start_stage`. An unattended
run on a physical robot with a `start_stage` is refused, as is each run of a
trial with one: no person watches the reset. A run with no `start_stage`
resets no robot.

`jump_to_stage` takes a suspended run to a stage: an earlier stage, its
stage or a later stage. It closes the open lease of each robot of the
suspended lanes, refuses while an alert of severity 2 or 3 stands on a bound
robot, and resets the bound robots as above. Then the suspended lanes leave
their stage with no second `safe_state`, and the roles that wait for a later
stage run none: the stage gives `stage_ends` with `run_suspended`, each
stage that a jump forward passes gives `stage_skipped`, and the stages run
from the target stage. A refused jump opens the leases again, gives
`run_suspends` with the refusal, and fails `run_suspended`: the run stays
suspended. The director refuses with `rejected` a jump of a run or to a
stage that it does not know, and with `precondition_failed` a jump of a run
that is not suspended, that is unattended, that is a run of a trial, or that
is suspended in its initialization. A resume while a jump runs, and a second
jump, are refused. A suspend while a jump runs lets it go on: the lanes of
the target stage run their `safe_state` and suspend at their first wait or
call.

A run that fails or is aborted before its last stage starts leaves roles that
wait for a later stage. Once the lanes of the stage have ended, the director
runs the `safe_state` of each role that has a lane in a later stage, all at
once. It runs none for a role whose lane of the stage did not complete: that
lane ran the `safe_state` when it failed, suspended or was aborted. The rule
is the same for a run that ends at its initialization, for each role that has
a lane in a stage. A halt, the end of a lease and the loss of the caller of
the run cancel these calls and send no more of them, as for the `safe_state`
of a lane. The run is `running` while these calls run, also after an abort of
a suspended run. A call of these that fails is an incident of its role at
that call, with the end of each call of that `safe_state`: the `incident`
event and the run result give it. A call that completes, and a call that a
stop of the run cancels, is no incident. The journal of the run holds each of
these calls.

A call whose failure has the kind `attempt_failed`, `timeout`, `unverified`,
`provider_failed` or `not_found` goes again while the `retry` of its step
lasts, inside the `timeout_s` of the step. Such a failure also runs again a
step around the call that has a `retry`, from its start, and each `as` of
that step takes the result of the new attempt. So a `sequence` with `retry`
of a look and a grab looks again after a grab that failed, and the grab goes
to the place that the new look gives. When the retries of a step are used
up, the incident is at that step, and the resume of an attended run runs the
whole step again. A step whose `timeout_s` passed fails with `timeout` and no
`retry` runs it again, neither its own nor that of a step around it. A
failure of each other kind runs no step again: outside a loop, it is an
incident at the step that failed.

The calls go through the codec API of peppy, so a workflow can name contracts
this node was not built with. Before each call of a member with the mark
`moves_robot`, the node asks `fleet.check_move`. A halt or the end of one of
its leases stops a run at once: every goal is cancelled and nothing more is
sent. A call that its robot refuses with `halted`, as a backbone does while
the stack is halted, ends the run `halted` the same way, in a step, in a
`safe_state` and in the reset. So does a goal that another client cancelled
while `fleet.check_move` answers that the stack is halted: the fleet hold of
a backbone cancels each goal in flight when the stack halts. The journal
keeps each such answer, so a replay decides as the run did, and a replay of
a journal that holds no record of such a check differs at that check.

An incident of an attended run suspends its lane: the lane runs its safe
state, the lease of its robot opens for a take-over, and `resume` closes it,
checks the lane and runs the failed step again. An incident of an unattended
run fails its lane. An alert of severity 2 or 3 of a bound physical robot
refuses the run when it stands at the start, is an incident of the robot's
lane during the run, and refuses a resume of that lane while it stands. An
alert that comes while the role of the robot has no lane in the stage that
runs waits for the lane of the role in a later stage, which meets it at its
first step. A stop of the simulation clock is an incident of each lane that
runs. For a role whose lane ended, whose initialization completed while that
of another role runs, or that has no lane in the stage that runs, the stop
is an incident with no effect on a later lane of the role. A stop that still
stands once the run suspended and runs again, at a resume or a jump, is an
incident of each lane that runs again, and refuses the reset of the jump.
The stop that refuses a jump is an incident of the run, and the parked lanes
do not meet it later.

`suspend` suspends each lane that runs at its next wait or call, or at once
in one. When each lane of the stage ends before a wait or a call, the lanes
of the next stage suspend at their first one.

The incident of a step whose `done_when` is false holds the result of its
call, of its last attempt for a step with `retry`, so that a reader knows the
cause of the failure: the result when its JSON text is 8 KiB or less, else
the size of that text. The `call` line of the step in the journal holds each
result. The journal, the run result and the suspension give the incident.

`run`, `resume`, `jump_to_stage` and `abort` give each event of the run as
feedback, and the status of the run every 5 s; `run_events` gives every event
of every run. The message of `to_confirm` gives, for each assumption that
waits, the command that confirms it, and the message of `run_suspends` gives
the cause of a refused resume or jump, then the commands that resume and
abort the run:

```text
peppy node call <instance> confirm --set run=<run> --set assumption=<name>
peppy node call <instance> resume --set run=<run>
peppy node call <instance> abort --set run=<run>
```

Each command names the instance of the director and the run. The
`run_suspended` failure of a goal gives the resume and abort commands too.

The call of a step whose action has a string field with the mark `activity` at
the top of its feedback message, such as `grab_item` of `item_manipulation:v1`,
gives the event `step_reports` between the `step_starts` and the `step_ends`
of its step, each time the sentence of that field changes: the sentence is
its message, and the feedback message its details. A feedback message with
the same sentence as the one before, or with no sentence, gives no event, so
a skill that publishes at a high rate gives one event for each new sentence.
A feedback message that does not convert gives no event, and the log says
so; the reports go on with the next message.
The director reads the feedback of the goal in a task of its own, as it comes
and up to the end of its stream: a sentence that a skill publishes just
before its goal ends gives its event before the `step_ends`. A goal that the
director cancels gives no event after the cancel.
The director finds the field through the mark alone, and reads the feedback
of no other call: a service, an action with no such field, a call of the
safe state, an observation and the monitor give no report. Each report goes
into the journal with its time, as each event does; it changes no decision
of the run, and `replay` does not compare it, as it does not compare the
status of the run.

`locations` teaches each locations:v1 instance of a robot the locations
given, or lists what each knows; a teach is refused on a robot with a lease,
naming its holder. A location holds at every time and gives no timestamp, and
a location taught with no frame goes to each skill with none, which the skill
reads as its robot frame. A teach holds the robot while it runs: it takes the lease
of the robot under the name `locations`, and no run of the director binds
the robot until the teach ends.

## The work cell

A run takes its work cell block as `work_cell` and its watch parameters as
`watch`, each JSON5 text. A run
of a bundle whose work cell block gives a value of another shape than its
parameter in the bundle, or a value of a watch parameter, or whose own watch
parameter has the name of a parameter of the bundle, is refused. After the
locations, the run reads each watch parameter of the run and of its bundle
through the robots, as it reads the check of an assumption, and a value
that does not read refuses the run. The event `uncovered` and the run
result name each value of the work cell block and each watch value that no
test covered: missing, outside the envelope of the bundle, or with no
envelope. The run result gives the work cell block and each watch value.

## Unattended runs on physical robots

An attended run may bind physical robots, and goes on with values that no
test covered. An unattended run that binds a physical robot needs, before
its initialization: `versions: "refuse"` (a run with
`versions: "warn"` is refused) and no `start_stage`, checked before the lock;
then a bundle
whose validation gives an envelope, with each value of its work cell block
inside it, and a sign-off record that matches the run; then, after the
locations, each watch value inside the envelope. Each refusal names its
cause. A run whose caller confirms assumptions binds no physical robot.

## Sign-off records

A sign-off record names what a trial of a bundle tested: the bundle digest,
the core node of the stack, the binding with the name, the model and the
core node of each bound robot, the versions of the director, of the nodes of
the bound robots and of the node of the anomaly monitor, the incidents
policy and the peppy version. Each is a file,
`<journal_root>/workflow_director/sign_offs/<trial>.json`, which the director
reads at its start; a record that does not read stops the start, naming its
file. A run matches a record when each of these is the same, or when only
its incidents policy differs and is stricter: the same monitor, and each
severity of its `continue_on_severity` also in that of the record. A node
with no commit matches no record. The refusal of an unattended run that no
record matches names how each record of its bundle differs.

In an unattended run, `"auto"` binds physical robots only as one whole
record of the bundle binds them: the first record, in the order of the robot
names of its roles in role name order, whose binding agrees with the named
roles and whose robots are all present and free by the rule of `"auto"`.
With no such record, `"auto"` binds only simulated robots. `forget_robot`
removes each record that binds a robot, after a change of its body, and
gives how many it removed.

## Trials

`trial` runs a trial of a bundle on the physical robots of the stack. Its
arguments are its settings (`name`, `revision`, `roles`, `runs`, and the
optional `work_cell` and `incidents`) and the bytes of the `.workflow`
archive of the bundle (`bundle`). A request with a setting that does not
parse is refused with `rejected`; each other trial gets the id `t<N>`. The
director refuses it (`trial_refused`)
before its first run, naming each cause, unless the stack is not halted, the
bundle opens with its digests and has an envelope, each value of its work
cell is inside the envelope, each assumption of the workflow has a check,
each bound robot is physical and held by no run, teach or other trial of
the director, the workflow holds for the robots, and the stack matches the
lock of the bundle with no version policy. A trial holds its robots from the
check of their holders to its end, so a trial in its other checks refuses
neither another trial nor a run. The trial then takes the lease
of each robot under the name `trial t<N>` (a refused take refuses it, naming
the robot and the cause), holds them to its end, and removes each sign-off
record of its bundle and binding.

Each run has four steps. While the operator prepares the work cell, the
leases stand open for a take-over, and `prepares` gives the number of the
run and the measures so far. `next_run` closes the leases and starts the
run, whose `started_by` is the trial: the run uses the leases of the trial,
takes and releases none, and has the checks of an unattended run on physical
robots but the sign-off record. It evaluates every check, a false one
included, gives `checks_to_judge`, and waits for `judge_checks`: `starts`,
`not_ready` (the run does not count) or `false_check` (the run counts as not
completed, and each wrong check as a false check). The run then runs
unattended, and `suspend` refuses it, naming the trial. Once it ends,
`judge_ending` counts it: completed when it completed, a false success when
it completed and its task is not done, and each emergency stop and other
unsafe event as an unsafe event. A run that the director refuses on a watch
value outside the envelope does not count (its refusal names that cause,
`watch_outside_the_envelope`): the work cell is not ready. Any
other run that ends before it starts counts as not completed. A run that
does not start opens the leases again, and `next_run` fails with
`attempt_failed`. A cancel of `next_run`, or the loss of its sender, aborts
its run. Once the trial ends, `judge_ending` takes no judgement.

The trial ends after its last run that counts, or once the runs left cannot
meet the thresholds of the bundle (plain rates and counts). It then releases
its leases, keeps a sign-off record when its runs meet the thresholds, and
gives `trial_ends` with its report: the settings of the trial, each run with its
ending, its journal and the judgements of the operator, the four measures,
the core node, whether it signs off, and its sign-off record. Its goal
completes only for a sign-off; it ends cancelled when its caller cancels it
or is gone, and fails with `trial_not_signed_off`, `trial_halted` (a halt)
or `trial_interrupted` (a lease that ended with no halt). A halt refuses
every new trial, and a trial that ends early signs off nothing.

Each trial has its record, `<journal_root>/workflow_director/trials/t<N>.json`,
and a trial that the director did not end when it stopped ends interrupted
when it starts again. Two trials that start together get ids of their own.
`runs` lists the trials, and `status` gives the report of a trial `t<N>`:
while the trial runs, each of its runs without its journal, which `journal`
gives; once the trial ended, with the journal of each run.

## Journals

Each run has a journal, `<journal_root>/workflow_director/journals/r<N>.jsonl`: the request with its settings (of a bundle, the bundle document and the workflow alone: the bundle document names each other file by its digest), the inputs of its plan, the locations each skill knows, each call with how it ended, each topic read with how old its message was, each wake of a wait, each answer of the daemon to an open or a close of a lease, each halt check with its answer, each command (a jump with its stage), each event, and its end. A run that the node did not end when it stopped ends `interrupted` when it starts again. `journal` gives the journal of a run. The journal of a run of a trial stays with the report of its trial: the bounds of the journals neither count nor remove it.

The engine of a run takes its inputs one at a time: the end of a call, the wake of a wait, an answer of the daemon about a lease, the answer of a halt check, or a command. It does all that follows from an input before it takes the next, so what a run does follows from the order of its inputs alone. Its run clock is the run time of the last input it took: lanes that read one observation after one input share its read, and a lane that wakes late for a read reads at the run time of its wake. The journal holds a record of each input in the order the engine took them, with that run time:

| Record | Body | What the engine took |
| --- | --- | --- |
| `call` | `{ index, role, contract, member, instance, request, end }` | The end of the call `index` of `role`. A call with no `end` is one that the engine dropped, at the run time of its record. |
| `wake` | `{ role, wait, until }` or `{ role, wait, message }` | The wake of the wait `wait` of `role`: for the run time `until`, as the next read of a `wait_until` or the time bound of a step, or for the first message of the topic `message`. The waits of the run that belong to no lane count under the empty role. |
| `lease` | `{ robot, ask, open, refusal }` | The answer of the daemon to the ask `ask` for an open or a close of the lease of `robot`. |
| `halt_check` | `{ role, ask, halted }` | The answer of the halt check `ask` of `role`. A check with no answer is one that the engine dropped. |
| `command` | `{ queued, command }`, with the fields of the command | A command. One that came before the engine started is `queued`. |

`index`, `wait` and `ask` count from 0 for their role or their robot. A wait that the engine dropped before its wake and an ask for a lease that it dropped before its answer have no record, and keep their place in the count. A `read` record, `{ instance, contract, member, latest, read_ns }`, is a topic read, which the engine makes with no wait. Each event has the run clock at which the engine gave it: the events before the engine starts (`run_starts`, `differences` and `uncovered`) have 0.

`replay` drives the engine again from a journal and compares its decisions with those of the run. It gives the engine each input of the journal in the order of the journal, on a clock that moves to the run time of each record, so the replay decides as the run did however late a lane of the run woke and whichever inputs came at one run time. A replay always ends: when its engine waits for an input that the journal does not hold, the replay left the path of its run, and it ends there with a difference. It gives a decision that differs before a decision that the journal or the replay lacks. It does not compare the events of the stages, which follow from the lane ends, the start stage and the jumps: a journal with no such event replays the same.

The plan record of a journal says `in_order` when the journal keeps the order of its inputs. A journal that does not say so holds no wake: its replay gives each input at the run time of its record and each wait at the time it waited for, a command after the inputs of its run time, and each read that joined another reader's read as the `shared` records of the journal say. Its `lease` records name no ask, so an ask for a lease that finds no record is answered as done. Such a replay can differ from its run where a lane woke late around a command.

## Tests

```bash
cargo test
```

The engine tests run whole runs against a scripted host on a paused clock.
The tests of `tests/` run the director over the wire, against a scripted
fleet and a scripted arm: `serve.rs` its runs, and `validation.rs` the work
cell, the gates of an unattended run on a physical robot and the trials.
They need `PEPPY_HONEZD_PATH` to name a `honezd` binary.
