# lerobot_recorder

Records a robot's pairing traffic plus any bound cameras into a
[LeRobot v3](https://github.com/huggingface/lerobot) dataset. The node is a
read-only observer: it attaches to each pairing's measured back-channel
(`observation.state`, plus velocities/efforts where sensed) and to the same
pairing's leader setpoint stream (LeRobot's `action` feature: commanded
positions and gripper openings) without claiming either endpoint, samples
every source onto a fixed fps grid, and writes episodes driven by the
`record_episode` peppy action of the `episode_recording:v1` contract the node
implements, beside its `finish_session` and `resume_session` services. The
two "action"s are unrelated: LeRobot's is
a per-frame dataset feature, peppy's is a goal/feedback/result RPC. A
setpoint is a latest-wins command, so the action feature holds the last
commanded value between messages rather than aging out the way state
staleness does.

### What gets recorded

Nothing here names a robot. The observer slots are `zero_or_more`, so a
launcher binds as many `joint_link` and `gripper_link` pairings as its robot
has and the node records exactly those: one arm or two, grippers or none.

A limb is one measured source paired with the commanded source bound at the
same position in the matching slot, so the launcher's binding order is what
says which leader drives which follower. Bind a slot's measured and commanded
sides in the same order; a count that does not line up is refused at startup,
because nothing here can guess which leader a follower was missing. Pairing
the two sides by position (rather than by instance) is what lets one leader
instance drive every limb, which is the shape the openarm backbone has.

A limb is named after the link of the pairing its command travels on, the
backbone's end, and dimension names are that name plus a joint index
(`left_arm_j0`); a gripper's single dimension names the quantity its feature
carries (`left_gripper_opening` in state, `left_gripper_effort` in efforts).
What answers for a limb plays no part in its name: a physical OpenArm answers
from a driver per limb and a simulated one from one simulation for all four,
and both record the same columns. A source is identified by the pair it is
observed on, the end it publishes from plus the far end when the launcher
named the pair by it (`simulation_inst/arms->backbone_inst/left_arm`): one
simulation answers for every arm it stands on its one `arms` slot, and the
far end is what keeps its limbs in separate cache slots. Two limbs commanded
on one link, or one source bound to two limbs, are refused at startup. Joint
counts and which optional vectors (velocities, efforts) a source delivers are
discovered from its first message.
See `peppy.json5` for the parameter reference.

Requires peppy v0.23.0 or newer: the observed membership is read from the
boot config the daemon stamps at spawn, and an older daemon does not stamp
it (startup refuses with an error naming the skew).

### Sessions

A session is one LeRobot dataset holding every episode recorded since the
session opened, exactly the unit lerobot's own recording flow produces: its
`lerobot-record` script records episodes into a single dataset and calls
`finalize()` once at the end of the run. The `finish_session` service is
that end-of-run step without a restart: it finalizes the current dataset
(parquet footers), completes the mirror, and opens a fresh session in
place. A finished session directory is immediately loadable and replayable;
the live session is not (its open files lack footers until finalize, a
lerobot format property). Recording continues into the new session.
Training across several session datasets is standard lerobot practice
(`MultiLeRobotDataset`, or merge them with
`lerobot-edit-dataset --operation.type merge`). `finish_session` gives an
error reply with `precondition_failed` while an episode is recording and
when the session has no episodes, and with `attempt_failed` when the finish
fails; stopping the node finishes the current session the same way.

### Resuming a session

`resume_session` swaps the recorder onto a past session by its directory
name (the one `finish_session` returned), so new episodes append to that
dataset: lerobot's own record, finalize, resume lifecycle. Finished and
unfinished sessions alike are resumable as long as they hold at least one
saved episode; the library appends in fresh chunk files, so finished files
are never rewritten and the session can be finished again afterwards. The
current session must be empty; it is abandoned in place, never deleted.
Resume gets an error reply with `precondition_failed` until every live
source is fresh, because the session's recorded features are checked
against the live sources before anything is constructed; a session recorded
with different cameras, rates, or joints gets the same error reply, with
the difference named. Each session also records which source fed which
dimension (`session.json`), and a launch that binds the same sources to
different limbs gets that error reply too: features alone cannot catch that
swap, since limbs keep the names of their command links either way. A name that
names no session of this node, or a session with no saved episode, gets an
error reply with `rejected`. After an error reply the open session stays as
it was. After
an unclean stop a session
remains resumable, but episodes since its last chunk rotation may be
unreadable (their parquet footer was never written).

### The action feature

The dataset's `action` feature holds the leader's commanded positions. A
commanded link that has not produced yet falls back to the state link
observing the same limb: before the first command, the recorded action is
hold-in-place (the measured pose), so recording works from a cold start in
Actions mode or with only one side driven. The moment a real setpoint
arrives, the action follows it.

## Storage

`storage_root` is an absolute host directory, bind-mounted same-path into
the container by the manifest's `mount_paths`, so sessions persist on the
host by contract rather than by any default runtime bind. Each run creates
`<storage_root>/<utc_ts>/`; a node restart with the same root finds the
previous runs' sessions, which is what makes them resumable by name. The
node refuses to start when the root does not exist, because a missing root
means the mount is not in effect and datasets would die with the container.

With `s3_uri` set (`s3://bucket[/prefix]`), the same root doubles as the
staging area: the dataset mirrors to the bucket after every saved episode
plus once at shutdown, and the root keeps the local copy. Still-growing
files (the open parquet, the current video chunk) are unreadable in the
mirror until the dataset is finalized and mirrored, which `finish_session`
does on demand and shutdown does once more for the session left open.

The shutdown finalize-and-mirror runs inside the daemon's cooperative
shutdown window (`shutdown_grace_secs`, 5 s by default), so a large
unmirrored backlog can be cut off mid-pass; the node logs
`final mirror pass starting` and a `mirror complete` line, and a missing
completion line means the remote copy is behind the local one. Prefer
`finish_session` before stopping the node (it runs the same finalize and
mirror with no time bound), raise `shutdown_grace_secs` for stacks that
stop mid-session, and recover an interrupted pass by re-syncing the kept
local copy: `aws s3 sync <session dir> s3://bucket/prefix/<session>`.

### S3 / R2 credentials

Credentials come from the standard AWS variables of the node's environment,
never from launch parameters.

| Variable | Required | Notes |
|---|---|---|
| `AWS_ACCESS_KEY_ID` | yes | |
| `AWS_SECRET_ACCESS_KEY` | yes | |
| `AWS_ENDPOINT_URL` | non-AWS stores | bare host, no bucket or path: `https://<account_id>.r2.cloudflarestorage.com` |
| `AWS_ENDPOINT_URL_S3` | no | S3-scoped variant; wins over `AWS_ENDPOINT_URL` when both are set |
| `AWS_DEFAULT_REGION` | recommended | R2 uses `auto` |
| `AWS_SESSION_TOKEN` | no | only for temporary STS credentials |

A launcher gives the recorder these variables as launch variables: it names
them in the `env_from_launch` of the recorder's instance, each as optional.
The daemon reads their values once, from the shell of `peppy stack launch`,
and gives the recorder of the launch and of each later join the ones that
shell held: a `peppy stack join` starts a recorder with the same values,
whatever its own shell holds. No other variable of that shell reaches the
node, and of the daemon's environment it gets the proxy variables alone. A
launch variable stays on the machine that launches the stack: a recorder
that runs on another machine gets none of them, and takes its credentials
from the `env_vars` of its instance. `peppy node run`, which starts the node
alone, gives it the environment of the shell that runs it.

Example R2 environment, in the shell that launches the stack:

```sh
export AWS_ACCESS_KEY_ID=<r2-access-key-id>
export AWS_SECRET_ACCESS_KEY=<r2-secret>
export AWS_ENDPOINT_URL=https://<account_id>.r2.cloudflarestorage.com
export AWS_DEFAULT_REGION=auto
```

Any S3-compatible store works the same way through `AWS_ENDPOINT_URL`
(`boto3 >= 1.34` reads it natively).

The launch is refused for none of these variables: the node decides what
it does with the ones it gets.

| `s3_uri` | The node's environment holds | The node |
|---|---|---|
| empty | anything | Records with no mirror, and reads no credential. |
| set | `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` | Mirrors to AWS. |
| set | both keys and `AWS_ENDPOINT_URL` | Mirrors to the store at that endpoint. |
| set | one of the two keys alone | Stops at its start: `s3_uri is set, and AWS_ACCESS_KEY_ID is set and AWS_SECRET_ACCESS_KEY is not: set both in the node's environment, or neither`, or the same with the two names exchanged. |
| set | no credentials | Stops at its start: `s3_uri is set and the node has no credentials: set AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY in the node's environment, or leave s3_uri empty to record with no mirror`. |

At startup a mirroring target logs the fully resolved destination
(endpoint, bucket, prefix), so a wrong or missing endpoint is visible at
launch instead of at the first upload. The `s3_uri` netloc is the bucket,
never a host: the URI names a location inside whatever store the
environment points the client at, which is the standard `s3://`
convention (aws-cli, spark, smart_open).

## Episodes

One `record_episode` goal is one episode, and the goal never completes. A
goal is refused with `precondition_failed` until every observed source and
camera has produced a fresh sample (within `max_staleness_s`, and since a
simulation's clock last stepped back), the disk floor holds
(`min_remaining_disk_bytes`), and the dataset schema still matches the live
sources, and while another episode records. The caller's cancel ends the
episode with a save. So does the recorder itself when a source goes stale or
silent mid-episode, when the disk floor trips, when it cannot keep its frame
rate, when it shuts down, and at the length where LeRobot's float32
timestamps would stop loading. A saved episode ends its goal cancelled with
its result, for a reason that names the cause. The result gives the index of
the saved episode, its frame count and `video_frames_missing`: the frames
that the shortest camera video of the episode misses against its state rows.
The streaming encoder drops video frames on a host that cannot encode at the
capture rate (`streaming_encoding`). An episode with missing frames should
not be trained on; the log names each camera whose video came up short.
Feedback carries one message per recorded frame with `disk_free_bytes`
riding along about once per second. The frame grid runs on the instance's
clock: the first frame is taken as the episode starts, then one per `1/fps`,
of simulated time in a simulation, and none while the simulation stands. A
recorder behind its grid takes the frames it owes back to back until it is on
the grid again.

An episode that cannot be written or saved fails its goal with
`attempt_failed`, and its frames are dropped. So does an episode of fewer
than four frames. LeRobot
computes episode stats differently below two samples and the two branches
disagree on dtype for the integer columns, so a one-frame episode writes a
dataset schema every later episode is rejected against, which wedges the
session past rescue by `finish_session`. LeRobot's depth encoder gives a video
of one or two frames random decode times, which can make its own save or every
later save into the same video file fail. After an episode of three frames, the
first depth frame of the next episode can be impossible to load.
