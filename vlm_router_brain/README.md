# vlm_router_brain

A brain whose models are hosted vision-language models, reached over the
network through [any-llm](https://github.com/mozilla-ai/any-llm), at their
providers or through one OpenAI-compatible API. It serves
`item_perception:v1` and `item_manipulation:v1` as every brain does, and
`brain_model:v1`, which names the model of each role, switches one while
the brain runs, and makes the brain forget the world it knew. The contract rules, the robot, the camera geometry and the
goal loops are [brain_core](https://github.com/Peppy-bot/public-peppy-libs/tree/main/brain_core)'s;
this node brings the catalog of models, the detector that asks them, and
the keys.

It needs no GPU. It needs the key of a model provider, or the address and
the key of an OpenAI-compatible API, a local model server among them.

## The catalog

`src/vlm_router_brain/catalog.json` lists the models the brain can run.
Each has a name of the node's own, the one `get_model`, `list_models` and
`switch_model` use, and one or more routes: a provider and that provider's
model id, with the settings the model was tested with.

| Model | Roles | Route |
|---|---|---|
| `gemini-robotics-er-2-preview` | perception | `gemini:gemini-robotics-er-2-preview` |
| `gemini-4-argon` | perception | `openrouter:google/gemini-4-argon` |
| `claude-opus-5.5` | perception | `openrouter:anthropic/claude-opus-5.5` |
| `gpt-6-astra` | perception | `openrouter:openai/gpt-6-astra` |

Every route asks for `reasoning_effort: "medium"`, and a call never gets
less than 10 s. A model is in the catalog once it returned correct boxes for
a Waldo chest frame through the node's prompt and schema: one question, "Find
the mustard bottle", one box at an IoU of 0.94 or more with the frame's
ground truth, in 3.3 to 4.9 s. Adding a model is an entry in this file: a
name, `"roles": ["perception"]`, `"coordinates": "yx_0_1000"` and its routes.
A catalog the node cannot read stops it at its start, naming the entry and
the field.

Through an OpenAI-compatible API (see [Keys and the OpenAI-compatible
API](#keys-and-the-openai-compatible-api)) the API is asked for each model
by its catalog name, `gemini-4-argon` and never `google/gemini-4-argon`,
with the settings of the model's first route.

Both roles also accept `none`, the role's missing model: its goals are
refused naming it, a search with `precondition_failed`. Manipulation runs
a model built into the node, `scripted`, its default, `graspgenx`, or `none`,
which refuses `grab_item`, `drop_item` and `place_item` in their result with
`no manipulation model: manipulation_model is 'none'`, or a catalog model
that serves manipulation, which runs the scripted grab with an alignment
step the model answers (below). Every shipped model serves both roles:
each passed the real-call check of the alignment on 2026-10-24 (a cube 45
degrees off the jaws, one `move` with `roll_deg` 45 or 37). A catalog
model is never named `none`, `scripted` or `graspgenx`.

## The scripted manipulator

`scripted` is brain_core's `ScriptedManipulator` on its `CentreProposer`, and
makes no model call. A `grab_item` takes the item's seen point lowered 2.5 cm
(a grab by pose takes the pose itself), opens the jaws as wide as the item and
1.5 cm on each side (fully for an item of no known width), then checks with
the backbone's `check_arm_move` that the pre-grasp point 7.5 cm above, the
grasp point and the lifted point 7.5 cm above all plan, trying the gripper
pointing down at 8 rolls (a grab by pose with an orientation tries that one
alone), then reaches, descends on a line down that stops on contact, closes
with the goal's `max_effort` where the line down ended and lifts. A grab that
no roll reaches ends with the jaws open.
It judges the hold
twice: from the close's `final_opening`, below 0.05 of which the grab fails
with `closed on nothing`, then from the first `limb_states` snapshot captured
after the lift, which it waits up to 1 s for; below 0.05, or more than 0.05
below the close's opening (jaws that lose the item close further), the grab
fails with `slipped while lifting`. A grab
that fails once the descent was sent first opens the gripper and moves the
arm straight back up to the pre-grasp point, unless a stop ended the step.
`drop_item` opens the gripper where it is; `place_item` carries the item to
15 cm above the pose (7.5 cm where the backbone has no plan that high), lowers
it to the pose on a line down that stops on contact, so the arm does not press
the item on what it is set on, opens where the line down ended, at the pose or
where the item came to rest on something on the way, and climbs back. A line
down that fails or that a stop ended fails the place, and the gripper still
holds the item. A `place_item` or a `drop_item` with `target_item_id` names
the item to put the held item in or on, such as a bowl, from what the brain
knows of it: an unknown id, the held item itself and an item the other
gripper holds are refused before any move. A place into a target carries the
held item to 12.5 cm above the target's top (7.5 cm where the backbone has no
plan that high), lowers it until it rests on the target's floor or on what
the target holds, opens there and climbs back; the goal's `target` is not
read. A drop above a target carries the same way and opens at that
height with no descent. Every move goes through the
backbone that the `limb_motion` slot binds, and the `limb_state` slot gives
the measured openings and grasp points, so the launcher binds both to the
robot's backbone. Each arm move completes once the backbone has measured the
grasp point within 2 cm and 0.15 rad of its goal, and fails with `timeout`
when it is still outside them 2 s after the planned end of the motion: the
brain waits for no arrival of its own. A line down, the descent of a grab and
of a place, names a contact gap of 2 cm and runs at 5 cm/s: when the fingers
or the held item meet something on the way down, the backbone ends the move on
contact and the arm holds where it stands. Every other move names no contact
check and runs as fast as the joint limits allow.

A `grab_item` that names no item and a `place_item` that names no target item
take the goal's `target`, which names its frame, or none for the robot frame,
and its timestamp: the brain places it in the robot frame by the robot's tree
through `transform_lookup` when it accepts the goal, and refuses the goal with
the lookup's failure kind (`unknown_frame`, `no_chain`, `extrapolation`,
`broken_tree`) for a target the tree cannot place, and with `rejected` for one
no contract takes. A goal that comes before the robot names its robot frame,
or whose lookup gets no answer, is accepted with its target unplaced, and its
result fails naming why, such as "the robot's sensors have not been described
yet". Each move it sends leaves its frame out, for the robot frame, and its
timestamp, for the latest time, and a `place_item` reports where the jaws
opened in the robot frame at the time the backbone measured it.

Known limitation: an abort while the arm climbs back after a `place_item`
released the item leaves the held flag set, though the jaws are open and the
item is down; `get_state`'s gripper opening shows the open jaws.

## The GraspGenX manipulator

`graspgenx` is brain_core's `GraspGenXManipulator` and makes no model call of
the node's own: a `grab_item` sends the item's depth points to the GraspGenX
grasp service (`grasp_service/` of Peppy-bot/GraspGenX) over HTTP and moves
the arm straight to one of its grasps, with no roll search, no alignment
step and no line down. The service runs outside the node, with the gripper
`openarm_v2`. Two variables of the node's environment name it:

- `GRASP_SERVICE_API_BASE`: its base address, `http://` or `https://` with
  a host (`http://localhost:8600` when unset);
- `GRASP_SERVICE_API_KEY`: its token, the `GRASP_SERVICE_API_TOKEN` that
  the service is started with (no `Authorization` header when unset).

Neither value is in a message or a log line. brain_core's README ("A
GraspGenX grab") gives the steps. A grab with no grasp, such as when the
service does not answer or refuses the key, fails, and its message gives the
cause. A key with no base, or a base that is not such an address or that
holds a user or a password, stops the node when `graspgenx` is its starting
model, and refuses a `switch_model` to it as `resource_unavailable`. At the
start the node does not wait for the service: the manipulator asks its
`GET /health` in the background and logs the answer. A `switch_model` to
`graspgenx` asks `GET /health` and is refused as `resource_unavailable`
when the service does not answer or does not serve `openarm_v2`; the role
keeps its model. `drop_item` and `place_item` are the scripted ones with no
alignment step: they go from above, so an item that the hand took from the
side turns with the hand.

## The motion planner

The `motion_planning` slot is optional. When the launcher binds it to the
robot's motion planner (`motion_planner` of nodes-hub), the scripted grab and
place, with or without the alignment step, take the arm to the point above the
item, and above the spot of a place, by a planned path in place of the
backbone's line: for each roll, the planner plans a path of the grasp link to
that point around what the chest camera sees and what its planning scene
holds, within 1 mm and 0.01 rad in 0.5 s, and tests from the end of the plan
that the lines that follow reach; the first roll that passes runs its plan
through the backbone's `execute_joint_path`. A grab or a place that no roll
plans fails before the arm moves, with the planner's failure kind and words,
such as `start_in_collision` and the link that stands too near; no line takes
the place of a plan. The descent, the lift, the retreat and the climb stay the
backbone's lines.

The brain keeps the planner's scene equal to what it holds. Before a grab
plans, it adds the item's object, `brain/<item_id>`, at the item's place (an
upright box around the item's depth points, or a 5 cm sphere for an item no
look measured) and lets the gripper's links touch it; a grab that fails or
stops removes it; a grab that holds moves it with the hand and attaches it to
the arm, so a place plans with the item riding; a place or a drop that lets go
detaches and removes it. Each grab and each place first makes the scene equal
to what the brain holds, which repairs a brain or a planner that restarted.
Just before the descent, a grab logs what a collision-checked descent from
where the arm stands would answer (`checked descent of item ...`); it descends
by lines whatever the answer. Without the slot the brain moves by the
backbone's lines alone.

## The alignment step

With a catalog model as `manipulation_model`, the grab is the scripted one
with one more step between the move to the pre-grasp point and the descent:
the model looks and corrects (this node's `ModelAligner` over its
`RouterStepModel`, both in `manipulators/vlm`). Each step, at most 5, the
model gets the picture of the wrist camera of the gripper's arm, captured
after the arm settled, the chest picture, and the state as text (where the
grasp point stands against the item's seen centre, how high above the close,
the line the jaws close along, the jaws' opening, and where the robot's +x and
+y point in each picture, as clock hours), and answers one JSON object: `move`
(dx, dy in centimetres and roll_deg about the vertical, counter-clockwise seen
from above, at the same height), `ready` (go down, close with the goal's
`max_effort`, lift) or `give_up`. The code holds the limits: a step moves at
most 3 cm and turns at most 90 degrees, the gripper stays within 10 cm of the
item's seen centre, the height never changes, and the backbone must have a
plan for the new pre-grasp, grasp and lifted points before the move is sent. A
step over a limit, or one with no plan, or an answer the loop cannot read,
moves nothing, counts, and the model reads why in its next step. The schema of
the answer is one flat JSON object with `"strict": false`, the shape every
route accepts. The clock hours come from where the robot's tree places the
frame each picture names when the picture was taken. A model that gives up, runs out of steps or has a move stopped
ends the grab before the descent, so nothing retreats. Each step leaves two
log lines: the call's route, tokens and latency, and the answer with what came
of it. The wrist cameras come through the `wrist_cameras` slot, and the
`wrist_cameras` parameter names each arm's camera; an arm without one cannot
be aligned, and such a grab fails before it moves, naming the arm.

A `place_item` whose jaws stand closed on air (the item slipped since the
grab) is refused before any move, naming it; a `drop_item` then lets the brain
forget the item. A `place_item` with the same model gets the same step above
the spot the held item goes to: the model centres the held item over the
container or the free patch the target point is in, within 10 cm of that point
(a container that already holds items is still the spot: the item may rest on
them), and `ready` lowers the item on the line down to the target, which
stops on contact: the place opens where the item comes to rest (a tall fruit
on a bowl's floor well above the target, a fruit on another one already in
the container), or at the target, and climbs back. A place has 2 answers,
not 5: its goal text asks for the whole move in the first, one move may go
anywhere inside the limit, and a place whose last answer was a move that
completed goes on from there with no `ready`.

Above a target item (a place or a drop with `target_item_id`) the goal text
names the target and its width ("a free spot of the wooden bowl, about 19 cm
wide"), the state measures the grasp point from the centre of the target and
gives the height above its bottom, and `ready` says what follows: the line
down until the item rests, or, for a drop, the jaws opening at this height.
The limit is the smaller of 10 cm and half the target's width less 2 cm
(`target_margin_m`), from the centre of the target, so the held item stays
clear of the rim. A drop checks the plan of the pre-place point alone, since
no descent follows.

## The feedback of a goal

Each goal of `grab_item`, `drop_item`, `place_item`, `scan_items` and
`identify_item` publishes one feedback message at the start of each of its
stages, with one sentence for the person who looks at the robot; brain_core
writes the stages and every sentence (its README, "The feedback of a goal").
A grab reports `plan`, `move_above` and `grasp`; a place `plan`,
`move_above` and `set_down`; a drop above a target item `plan`,
`move_above` and `release`, and any other drop `release` alone; a search
`look`.

With a catalog model as `manipulation_model`, the alignment step publishes
its stages between `move_above` and the next stage: `align_look` at the
start of each step, before the step waits for the wrist frame and asks the
model, and `align_move` before each move of a correction that passed the
limits and the backbone's plan checks. Each gives the number of the step
and the steps of the alignment, 5 for a grab and 2 for a place or a drop,
in its `number` and `maximum` and at the end of its sentence:

| Stage | Sentence |
|---|---|
| `align_look`, a grab | The robot looks at the apple and decides how to correct its hand (2 of 5) |
| `align_move`, a grab | The robot corrects the position of its hand above the apple (2 of 5) |
| `align_look`, a place or a drop into the bowl | The robot looks at the bowl and decides where to put the apple (1 of 2) |
| `align_move`, a place or a drop into the bowl | The robot corrects the position of the apple above the bowl (1 of 2) |
| `align_look`, a place at a pose | The robot looks down and decides where to put the apple (1 of 2) |
| `align_move`, a place at a pose | The robot corrects the position of the apple above the spot where it puts it down (1 of 2) |

A step that moves nothing (an answer over a limit, a point with no plan, an
answer the loop cannot read, `ready`, `give_up`) publishes no `align_move`.
The `ToolLoop` gives the aligner the number of each step through its
`observe`, and knows nothing of the feedback.

## Keys and the OpenAI-compatible API

The node reads its keys from its own environment and from nowhere else. No
key is a parameter, and none is logged.

Without an OpenAI-compatible API, the node calls each model at its provider,
with the key of a route: `GEMINI_API_KEY` for `gemini`, `OPENROUTER_API_KEY`
for `openrouter`. A model runs on the first of its routes whose key is set. A
starting model with no keyed route stops the node, and a switch to one fails
with `resource_unavailable`, both naming the variables. A provider message
that holds the route's key shows `***` in its place.

With an OpenAI-compatible API, every model call goes to it, and the node
reads no provider key, even one that is set. Two variables name it:
`OPENAI_COMPATIBLE_API_BASE`, the base address of an API in the chat
completions form of OpenAI's, such as `http://localhost:11434/v1`, and
`OPENAI_COMPATIBLE_API_KEY`, the key the node sends it; a server that needs
no key takes any value. The API is asked for each model by its catalog name,
so a local model server must serve its model under a catalog name: a model
outside the catalog is not reached. A switch to a model the API does not
serve fails with `attempt_failed` and the API's message, and the role keeps
its model. One of the two variables alone, or a base that is not an
`http://` or `https://` address with a host, stops the node at its start,
naming the variables; a value of spaces counts as not set. Neither value is
logged, and an API message that holds the key shows `***` in its place.

Every call carries the route's `reasoning_effort` and a `json_schema`
`response_format`. An API that refuses one fails the call with its message;
an API that ignores the schema can answer in free text, which fails the
search with `the model's answer could not be read`.

The OpenAI SDK under any-llm also reads `OPENAI_ORG_ID`,
`OPENAI_PROJECT_ID`, `OPENAI_CUSTOM_HEADERS`, `OPENAI_ADMIN_KEY` and
`OPENAI_WEBHOOK_SECRET` from the node's environment, and sends the first
three to the API as headers when they are set.

`peppy stack launch` passes the launching shell's environment to the nodes it
starts on that machine, so a local launch reads what the shell exports. A
launcher that names a variable as a launch variable (`env_from_launch`)
passes it to the brain alone, and refuses a launch that does not hold what
it names. `simulation_mcp` names an `any_of` of two sets,
`OPENAI_COMPATIBLE_API_BASE` and `OPENAI_COMPATIBLE_API_KEY`, or
`GEMINI_API_KEY`: the brain takes the first set that the shell holds
complete, and a shell that holds one of the API's two variables without the
other is refused. `openarm_simulation` names no launch variable, so its
brain reads the shell's environment:

```sh
export GEMINI_API_KEY=...
peppy stack launch simulation_mcp --join openarm_sim:alpha --with alpha.vlm_router_brain
```

```sh
export OPENAI_COMPATIBLE_API_BASE=http://localhost:11434/v1 OPENAI_COMPATIBLE_API_KEY=...
peppy stack launch openarm_simulation --with alpha.vlm_router_brain
```

## What a search asks

A search asks one question with one picture: the colour frame at its full
resolution as a JPEG at quality 95. The question depends on the search: an
`identify_item` names one item ("Find the mustard bottle"), and `scan_items`,
or an `identify_item` with an empty description, asks for every object on
the table in the model's own words. Each answer is asked for, and read
against, one schema:

```json
{"boxes": [{"label": "the mustard bottle", "box_2d": [462, 312, 630, 382]}]}
```

`box_2d` is `[y_min, x_min, y_max, x_max]` normalised to 0-1000, and
`{"boxes": []}` means nothing asked for is visible, and an `identify_item`
then fails with `not_found`. An answer of another shape fails the search with
`attempt_failed`, `the model's answer could not be read`, and its text goes
to the log. A hosted model gives no confidence, so every item reports 0.

## Every search keeps a deadline

`timeout_s` is the search's budget, 30 s when zero. A call gets the budget
left, never under the route's `min_call_timeout_s` (10 s for every route), and
the model's provider ends a call with a gateway timeout when the model has
not answered within that. A call that comes back with a 429, a gateway timeout
or a 5xx is asked again once, after 1 s, when the budget has room for the
wait. Any other failure, a lost connection among them, fails the search with
`attempt_failed`, `<model> failed: <class>: <message>`, and the log keeps one
line with no traceback. A search whose budget is gone before a call fails
with `timeout`, `the search did not finish within <budget> s`. Each call logs
its route, its tokens and its latency.

## Switching a model

`switch_model {role: "perception", model: "claude-opus-5.5"}` makes that
model the perception model. The node asks the model once, a small grey
picture and a question whose answer is `{"boxes": []}`, and the switch fails
with `attempt_failed` and the message of the provider or of the API when the
model cannot be reached or its answer does not read; the role then keeps its
model. A switch
is refused with `rejected` for a role or a model the brain does not have, and
with `precondition_failed` while a goal of its role runs, naming it, and
while another switch of its role runs. A goal never sees its model change.
At the node's start the starting model makes no call: the first search is
its first call.

## How it works

brain_core's README draws the parts every brain shares, a goal from its
arrival to its end, and cancel, abort and shutdown. This node brings
`RouterModels`, its `ModelSource`, and `VlmDetector`, the perception model
of a catalog entry.

### switch_model

```mermaid
sequenceDiagram
    autonumber
    participant C as caller
    participant H as switch_model handler
    participant B as Brain.run_guarded
    participant Q as Sequencer
    participant M as Models
    participant RM as RouterModels
    participant P as Provider
    participant S as grasp service
    C->>H: goal with role and model
    H->>H: decide: the checks made before the goal is accepted
    alt the node is shutting down
        H-->>C: refused, precondition_failed
    else not a role of this brain
        H-->>C: refused, rejected: this brain runs no model for the role
    else the role does not take the model (RouterModels.offered)
        H-->>C: refused, rejected: the model is not a model of the role here, see list_models
    else another switch of the role runs, or the role's lane runs a goal
        H-->>C: refused, precondition_failed: switch_model is running for the role, or scan_items is running
    else accepted
        H->>B: run_guarded(ctx, no lane, "switch_model", body, ZERO, STATUS_ENDS)
        B->>Q: start(no lane, "switch_model")
        Q-->>B: Job
        B->>H: body(job)
        H->>M: switch(role, model, job): the checks of the decision again
        M->>M: mark the role as switching
        M->>RM: await prepare(entry), cut short by the job's cancel
        alt a model built into the node: none, or scripted for manipulation
            RM-->>M: its backend, no call made
            M->>M: the job's cancel is checked, then the lane, with no await before the set
            M->>M: the role's model is the new backend
            M-->>H: the model's name
            H-->>B: role and model
        else graspgenx, for manipulation
            alt GRASP_SERVICE_API_BASE or GRASP_SERVICE_API_KEY it cannot take
                RM-->>B: Refusal, resource_unavailable, no call made
            else
                RM->>S: GET /health, in a thread of its own, at most 5 s
                alt no answer, an error, or no openarm_v2 among the grippers
                    S-->>B: Refusal, resource_unavailable, the role keeps its model
                else the service serves openarm_v2
                    RM-->>M: the GraspGenXManipulator
                    M->>M: the job's cancel is checked, then the lane, with no await before the set
                    M->>M: the role's model is the new backend
                    M-->>H: the model's name
                    H-->>B: role and model
                end
            end
        else no OpenAI-compatible API, and no route of the model has a key
            RM-->>B: Refusal, resource_unavailable, naming every key variable, no call made
        else the route through the API, or else the first route with a key
            RM->>P: await ask(route, a small grey picture, the probe question, at least 30 s)
            alt the provider or the API fails, or the answer does not read
                P-->>B: ProviderFailure or UnreadableAnswer, attempt_failed, the role keeps its model
            else the model answers
                RM-->>M: a VlmDetector on that route
                M->>M: the job's cancel is checked, then the lane, with no await before the set
                M->>M: the role's model is the new VlmDetector
                M-->>H: the model's name
                H-->>B: role and model
            end
        end
        M->>M: release the switching mark
        B-->>C: completed with role and model, failed with the kind, or cancelled; action_time the elapsed time
        B->>Q: finish(job)
    end
```

### scan_items, from the detector to the provider

```mermaid
sequenceDiagram
    autonumber
    participant P as Perceiver
    participant D as VlmDetector
    participant V as Provider
    P->>D: await detect(image, [], deadline)
    D->>D: the scan prompt, and the frame as a JPEG at quality 95
    loop at most 2 calls
        D->>D: deadline.check()
        D->>V: await ask(route, jpeg, prompt, the budget left, never under the route's floor)
        V-->>D: Reply, or ProviderFailure
        Note over D,V: one more call, after 1 s, only for a 429, a gateway timeout or a 5xx, with budget left
    end
    alt the deadline passed before a call
        D-->>P: SearchTimeout
    else the provider failed
        D-->>P: ProviderFailure, one log line with no traceback
    else the answer does not read against the schema
        D-->>P: UnreadableAnswer, its text in the log
    else boxes, or none
        D->>D: box_2d from yx_0_1000 to pixels, each box at confidence 0
        D-->>P: boxes
    end
```

## Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `limbs` | required | Each arm with its gripper, `"left_arm:left_gripper,right_arm:right_gripper"` |
| `perception_model` | `gemini-robotics-er-2-preview` | A catalog model that serves perception, or `none` |
| `manipulation_model` | `scripted` | `scripted`, `graspgenx`, `none`, or a catalog model that serves manipulation, which aligns the scripted grab |
| `camera_name` | required | The name the camera the brain looks through runs under, which each search's result names |
| `lookup_timeout_s` | required | How long a lookup in the robot's tree waits for the robot's transforms of its time (s), from 0 to 1, the longest wait `transform_lookup` takes |
| `wrist_cameras` | `left_arm:wrist_left,right_arm:wrist_right` | Each arm with the instance id of the wrist camera it carries; an arm not named has no wrist camera |

## Tests

`uv run --locked --with pytest pytest` runs the suite with no network beyond
127.0.0.1 and no real key: the catalog, the keys, the OpenAI-compatible API
(both variables or neither, and each model under its catalog name), the
any-llm adapter against any-llm's own exception classes, the parser, the
detector, the alignment (its loop, the aligner's guards, ends and reports,
the picture directions, the step model and its probe), the switch against a
scripted provider, and the whole node over the wire under the generated
harness, its camera and backbone mocked: a search, a switch (a manipulation
switch to a catalog model probes with the alignment's question), and the
scripted grab from the identified item to the held flag. `tests/fake_api.py`
is an OpenAI-compatible API in the test process, on 127.0.0.1; against it
the whole node runs with its real any-llm client, and a test with a recorder
in place of `os.environ` proves that no provider key is read. No test of the
API waits on the clock: the fake API answers at once, and the poll interval
of its thread only bounds its stop.
