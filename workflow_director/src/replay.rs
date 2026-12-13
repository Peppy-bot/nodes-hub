//! The record of a run's inputs and its replay. While a run goes, the
//! [`Recorded`] host writes each call with how it ended, each topic read,
//! each answer to an open or a close of a lease, each answer of the halt
//! check after a goal that another client cancelled and the plan's inputs to
//! the journal, and each command with the reads of the observations that
//! the run has started. A
//! replay rebuilds the plan from the journal and drives the engine again on
//! a clock of its own, with each call answered as the journal says, and with
//! its commands and its reads of the observations that services give in the
//! order of the run, and compares the decisions of each lane: the calls it
//! sends, the halt checks it asks and the events it gives.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{Value as Json, json};
use tokio::sync::{mpsc, oneshot, watch};
use tokio_util::sync::CancellationToken;
use workflow_documents::result::{Ending, RunResult};
use workflow_documents::{
    EventKind, Name, RobotName, RunConfig, Validation, Workflow, uncovered_work_cell,
};

use crate::checker::{self, RunChoices};
use crate::config::AllowedContracts;
use crate::contract::ContractShape;
use crate::engine::failure::Failure;
use crate::engine::host::{CallEnd, Event, Feedback, Host, Join, Joining};
use crate::engine::plan::{ObservationRead, Target, TopicKey, Watch};
use crate::engine::{self, ChecksJudged, Phase, ResultBase, RunCommand};
use crate::fleet::{Fleet, RobotLinks, Snapshot};
use crate::journal::{self, Journals, Record};

/// The inputs of the plan of a run, as its journal keeps them.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Planned {
    pub fleet: Fleet,
    /// The pinned documents of the contracts of the fleet, by sha256.
    pub documents: BTreeMap<String, String>,
    pub models: BTreeMap<String, String>,
    /// The links of each robot, as its URDF names them.
    pub links: BTreeMap<String, RobotLinks>,
    pub allowed: String,
    pub binding: BTreeMap<Name, RobotName>,
    /// The settings of the run.
    pub settings: RunConfig,
    pub poll_s: f64,
    pub cancel_timeout_ns: u64,
    /// The run clock and wall time when the engine started.
    pub run_ns: u64,
    pub wall_ns: u64,
}

/// A call of a run with how it ended, and its place among the calls of its
/// role in the order they were sent. A call with no end is one that the
/// engine dropped at the run time of its record, as a read past its bound.
#[derive(Clone, Serialize, Deserialize)]
struct CallRecord {
    index: u64,
    role: String,
    contract: String,
    member: String,
    instance: String,
    request: Json,
    end: Option<CallEnd>,
}

/// The record of a call that runs, which the journal gets when the engine
/// drops the call before it ends.
struct Unanswered<'a, 'h, H: Host> {
    recorder: &'a Recorded<'h, H>,
    record: Option<CallRecord>,
}

impl<H: Host> Drop for Unanswered<'_, '_, H> {
    fn drop(&mut self) {
        if let Some(record) = self.record.take() {
            self.recorder.write(journal::CALL, json!(record));
        }
    }
}

/// A topic read of a run: its latest message with the run time it arrived,
/// and the run time of the read.
#[derive(Clone, Serialize, Deserialize)]
struct ReadRecord {
    instance: String,
    contract: String,
    member: String,
    latest: Option<(Json, u64)>,
    read_ns: u64,
}

/// What the daemon answered to an open or a close of a lease of a run; the
/// run time of its record is when the answer came.
#[derive(Serialize, Deserialize)]
struct LeaseRecord {
    robot: String,
    open: bool,
    refusal: Option<String>,
}

/// What `fleet.check_move` answered for the producer of a goal of `role`
/// that another client cancelled: whether the stack is halted. The run time
/// of its record is when the answer came.
#[derive(Serialize, Deserialize)]
struct HaltCheckRecord {
    role: String,
    halted: bool,
}

/// A step of the read `nth` of `name` in the run, which joined another
/// reader's read in flight; the run time of its record is when it came. A
/// later record of one read replaces an earlier one.
#[derive(Serialize, Deserialize)]
struct SharedRecord {
    name: Name,
    nth: u64,
    join: Join,
}

/// How many reads of each observation a run started.
type Observed = BTreeMap<Name, u64>;

/// A command to a run as its journal keeps it: `queued` when it came before
/// the engine started, which takes it before its first step, and `observed`,
/// the reads that the run had started when it came. A lane wakes for a read
/// after the time the read was due, so a command with a run time past that
/// time can come before the read: a replay starts each later read of an
/// observation that a service gives once it gave the command to its engine,
/// and gives the command once it started each earlier one. A command with
/// no `observed` holds no read of its replay back and waits for none.
#[derive(Clone, Serialize, Deserialize)]
struct CommandEntry {
    queued: bool,
    observed: Option<Observed>,
    #[serde(flatten)]
    command: CommandRecord,
}

/// A command to a run, as its journal keeps it.
#[derive(Clone, Serialize, Deserialize)]
#[serde(tag = "command", rename_all = "snake_case")]
enum CommandRecord {
    Confirm {
        assumption: Name,
    },
    Suspend,
    Resume,
    JumpToStage {
        stage: Name,
    },
    Abort,
    Stop {
        halted: bool,
        reason: String,
    },
    Fault {
        role: Name,
        failure: Failure,
    },
    Alerts {
        role: Name,
        source: String,
        standing: Vec<String>,
    },
    JudgeChecks {
        judged: ChecksJudged,
    },
}

impl CommandRecord {
    fn of(command: &RunCommand) -> CommandRecord {
        match command {
            RunCommand::Confirm { assumption, .. } => CommandRecord::Confirm {
                assumption: assumption.clone(),
            },
            RunCommand::Suspend => CommandRecord::Suspend,
            RunCommand::Resume { .. } => CommandRecord::Resume,
            RunCommand::JumpToStage { stage, .. } => CommandRecord::JumpToStage {
                stage: stage.clone(),
            },
            RunCommand::Abort => CommandRecord::Abort,
            RunCommand::Stop { halted, reason } => CommandRecord::Stop {
                halted: *halted,
                reason: reason.clone(),
            },
            RunCommand::Alerts {
                role,
                source,
                standing,
            } => CommandRecord::Alerts {
                role: role.clone(),
                source: source.clone(),
                standing: standing.clone(),
            },
            RunCommand::Fault { role, failure } => CommandRecord::Fault {
                role: role.clone(),
                failure: failure.clone(),
            },
            RunCommand::JudgeChecks { judged } => CommandRecord::JudgeChecks {
                judged: judged.clone(),
            },
        }
    }

    fn command(self) -> RunCommand {
        match self {
            CommandRecord::Confirm { assumption } => RunCommand::Confirm { assumption },
            CommandRecord::Suspend => RunCommand::Suspend,
            CommandRecord::Resume => RunCommand::Resume {
                reply: oneshot::channel().0,
            },
            CommandRecord::JumpToStage { stage } => RunCommand::JumpToStage {
                stage,
                reply: oneshot::channel().0,
            },
            CommandRecord::Abort => RunCommand::Abort,
            CommandRecord::Stop { halted, reason } => RunCommand::Stop { halted, reason },
            CommandRecord::Fault { role, failure } => RunCommand::Fault { role, failure },
            CommandRecord::Alerts {
                role,
                source,
                standing,
            } => RunCommand::Alerts {
                role,
                source,
                standing,
            },
            CommandRecord::JudgeChecks { judged } => RunCommand::JudgeChecks { judged },
        }
    }
}

/// A host that writes each call and each topic read of `inner` to the
/// journal of `run`.
pub struct Recorded<'a, H: Host> {
    pub inner: H,
    journals: &'a Journals,
    run: String,
    /// The calls each role has sent.
    sent: Mutex<BTreeMap<String, u64>>,
    /// The reads of each observation that the run has started.
    observed: Mutex<Observed>,
}

impl<'a, H: Host> Recorded<'a, H> {
    pub fn new(inner: H, journals: &'a Journals, run: &str) -> Recorded<'a, H> {
        Recorded {
            inner,
            journals,
            run: run.to_owned(),
            sent: Mutex::new(BTreeMap::new()),
            observed: Mutex::new(BTreeMap::new()),
        }
    }

    /// Writes `command`, which came to the run at `run_ns`, to the journal,
    /// with the reads that the run has started; `queued` when it came before
    /// the engine started.
    pub fn command(&self, run_ns: u64, queued: bool, command: &RunCommand) {
        let observed = self.observed.lock().expect("no recorder panics").clone();
        let entry = CommandEntry {
            queued,
            observed: Some(observed),
            command: CommandRecord::of(command),
        };
        self.write_at(run_ns, journal::COMMAND, json!(entry));
    }

    fn write(&self, kind: &str, body: Json) {
        self.write_at(self.inner.now(), kind, body);
    }

    fn write_at(&self, run_ns: u64, kind: &str, body: Json) {
        if let Err(error) = self.journals.append(&self.run, run_ns, kind, body) {
            tracing::error!("the journal of {} lost a record: {error}", self.run);
        }
    }
}

impl<H: Host> Host for Recorded<'_, H> {
    fn now(&self) -> u64 {
        self.inner.now()
    }

    fn wall_now(&self) -> u64 {
        self.inner.wall_now()
    }

    async fn until(&self, at: u64) {
        self.inner.until(at).await
    }

    async fn call(
        &self,
        target: &Target,
        request: Json,
        cancel: CancellationToken,
        feedback: Option<Feedback<'_>>,
    ) -> CallEnd {
        let index = {
            let mut sent = self.sent.lock().expect("no recorder panics");
            let count = sent.entry(target.role.to_string()).or_insert(0);
            *count += 1;
            *count - 1
        };
        let mut unanswered = Unanswered {
            recorder: self,
            record: Some(CallRecord {
                index,
                role: target.role.to_string(),
                contract: target.contract.clone(),
                member: target.member.to_string(),
                instance: target.producer.instance.clone(),
                request: request.clone(),
                end: None,
            }),
        };
        let end = self.inner.call(target, request, cancel, feedback).await;
        if let Some(record) = unanswered.record.take() {
            let answered = CallRecord {
                end: Some(end.clone()),
                ..record
            };
            self.write(journal::CALL, json!(answered));
        }
        end
    }

    fn latest(&self, target: &Target) -> Option<(Json, u64)> {
        let latest = self.inner.latest(target);
        let record = ReadRecord {
            instance: target.producer.instance.clone(),
            contract: target.contract.clone(),
            member: target.member.to_string(),
            latest: latest.clone(),
            read_ns: self.inner.now(),
        };
        self.write(journal::READ, json!(record));
        latest
    }

    async fn message_arrives(&self, target: &Target) {
        self.inner.message_arrives(target).await
    }

    async fn joining(&self, name: &Name, nth: u64) -> Joining {
        self.observed
            .lock()
            .expect("no recorder panics")
            .insert(name.clone(), nth + 1);
        self.inner.joining(name, nth).await
    }

    fn joined(&self, name: &Name, nth: u64, join: &Join) {
        let record = SharedRecord {
            name: name.clone(),
            nth,
            join: join.clone(),
        };
        self.write(journal::SHARED, json!(record));
        self.inner.joined(name, nth, join);
    }

    async fn stack_halted(&self, target: &Target) -> bool {
        let halted = self.inner.stack_halted(target).await;
        let record = HaltCheckRecord {
            role: target.role.to_string(),
            halted,
        };
        self.write(journal::HALT_CHECK, json!(record));
        halted
    }

    async fn set_lease_open(&self, robot: &RobotName, open: bool) -> Result<(), String> {
        let answer = self.inner.set_lease_open(robot, open).await;
        let record = LeaseRecord {
            robot: robot.to_string(),
            open,
            refusal: answer.clone().err(),
        };
        self.write(journal::LEASE, json!(record));
        answer
    }

    fn event(&self, event: Event) {
        self.inner.event(event)
    }
}

/// What a replay found.
#[derive(Clone, Debug, PartialEq)]
pub struct Outcome {
    /// Whether every decision of the replay is the decision of the run.
    pub same: bool,
    /// The decisions compared.
    pub decisions: u32,
    /// The first decision that differs, empty when none does.
    pub difference: String,
}

/// The decisions of a run, in order: the calls and the halt checks of each
/// role, and the events of each role and of the run (the empty role).
type Decisions = BTreeMap<(String, Stream), Vec<Decision>>;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Stream {
    Calls,
    HaltChecks,
    Events,
}

/// A decision of a lane: a call it sent, a halt check it asked after a goal
/// that another client cancelled, or an event it gave.
#[derive(Clone, Debug, PartialEq)]
enum Decision {
    Call {
        contract: String,
        member: String,
        instance: String,
        request: Json,
    },
    HaltCheck,
    Event {
        kind: String,
        step: String,
        failure_kind: String,
    },
}

impl Decision {
    fn of_call(record: &CallRecord) -> Decision {
        Decision::Call {
            contract: record.contract.clone(),
            member: record.member.clone(),
            instance: record.instance.clone(),
            request: record.request.clone(),
        }
    }
}

impl std::fmt::Display for Decision {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Decision::Call {
                contract,
                member,
                instance,
                request,
            } => write!(f, "call {contract}.{member} on {instance} with {request}"),
            Decision::HaltCheck => write!(f, "halt check"),
            Decision::Event {
                kind,
                step,
                failure_kind,
            } => write!(f, "event {kind} {step} {failure_kind}"),
        }
    }
}

/// Whether the replay compares the events of `kind`: the events of the
/// engine, which its decisions give. The director gives the run's own events
/// (its start, its differences, its end and its heartbeat), and a step gives
/// its reports from the feedback of its goal, which decides nothing. The
/// events of the stages follow from the lane ends, the start stage of the
/// run and its jumps, which the replay compares or takes from the journal,
/// so a journal with no event of a stage replays the same.
fn compared(kind: EventKind) -> bool {
    !matches!(
        kind,
        EventKind::RunStarts
            | EventKind::Differences
            | EventKind::RunEnds
            | EventKind::Progress
            | EventKind::StepReports
            | EventKind::StageStarts
            | EventKind::StageEnds
            | EventKind::StageSkipped
    )
}

/// The recorded calls of each role, with the run time each ended.
type Calls = BTreeMap<String, VecDeque<(u64, CallRecord)>>;

/// The recorded reads of each topic.
type Reads = BTreeMap<TopicKey, VecDeque<ReadRecord>>;

/// The recorded answers to the opens and closes of the lease of each robot,
/// with the run time each came.
type Leases = BTreeMap<String, VecDeque<(u64, Result<(), String>)>>;

/// The recorded answers of the halt check after a goal of each role that
/// another client cancelled, with the run time each came.
type HaltChecks = BTreeMap<String, VecDeque<(u64, bool)>>;

/// The recorded reads that joined another reader's read, by the observation
/// and the place of the read among its reads: how each went on last, and
/// when.
type Shares = BTreeMap<(Name, u64), (u64, Join)>;

/// The journal of a run, read for its replay.
struct Recording {
    workflow: Workflow,
    /// Whether the run is a run of a trial.
    of_a_trial: bool,
    /// The validation of the bundle of the run, when it has one.
    validation: Option<Validation>,
    planned: Planned,
    calls: Calls,
    reads: Reads,
    leases: Leases,
    halt_checks: HaltChecks,
    shares: Shares,
    commands: Vec<(u64, CommandEntry)>,
    decisions: Decisions,
    ending: Option<Ending>,
}

fn body<T: for<'de> Deserialize<'de>>(record: &Record) -> Result<T, String> {
    serde_json::from_value(record.body.clone())
        .map_err(|e| format!("record {} ({}): {e}", record.seq, record.kind))
}

impl Recording {
    fn read(text: &str) -> Result<Recording, String> {
        let records: Vec<Record> = text
            .lines()
            .filter(|line| !line.trim().is_empty())
            .map(|line| {
                serde_json::from_str(line).map_err(|e| format!("a line of the journal: {e}"))
            })
            .collect::<Result<_, _>>()?;
        let opened = records
            .iter()
            .find(|r| r.kind == journal::OPENED)
            .ok_or("the journal has no opened record")?;
        let workflow = crate::director::workflow_of(&opened.body)?;
        let validation = crate::director::bundle_document_of(&opened.body)?
            .and_then(|document| document.validation);
        let planned = records
            .iter()
            .find(|r| r.kind == journal::PLANNED)
            .ok_or("the run ended before its plan: there is nothing to replay")?;
        let planned: Planned = body(planned)?;
        let mut recording = Recording {
            workflow,
            of_a_trial: opened.body["trial"].is_string(),
            validation,
            planned,
            calls: BTreeMap::new(),
            reads: BTreeMap::new(),
            leases: BTreeMap::new(),
            halt_checks: BTreeMap::new(),
            shares: BTreeMap::new(),
            commands: Vec::new(),
            decisions: BTreeMap::new(),
            ending: None,
        };
        for record in &records {
            match record.kind.as_str() {
                journal::CALL => {
                    let call: CallRecord = body(record)?;
                    recording
                        .calls
                        .entry(call.role.clone())
                        .or_default()
                        .push_back((record.run_ns, call));
                }
                journal::READ => {
                    let read: ReadRecord = body(record)?;
                    recording
                        .reads
                        .entry((
                            read.instance.clone(),
                            read.contract.clone(),
                            read.member.clone(),
                        ))
                        .or_default()
                        .push_back(read);
                }
                journal::LEASE => {
                    let lease: LeaseRecord = body(record)?;
                    let answer = lease.refusal.map_or(Ok(()), Err);
                    recording
                        .leases
                        .entry(lease.robot)
                        .or_default()
                        .push_back((record.run_ns, answer));
                }
                journal::HALT_CHECK => {
                    let check: HaltCheckRecord = body(record)?;
                    recording
                        .decisions
                        .entry((check.role.clone(), Stream::HaltChecks))
                        .or_default()
                        .push(Decision::HaltCheck);
                    recording
                        .halt_checks
                        .entry(check.role)
                        .or_default()
                        .push_back((record.run_ns, check.halted));
                }
                journal::SHARED => {
                    let shared: SharedRecord = body(record)?;
                    recording
                        .shares
                        .insert((shared.name, shared.nth), (record.run_ns, shared.join));
                }
                journal::COMMAND => recording.commands.push((record.run_ns, body(record)?)),
                journal::EVENT => {
                    let name = record.body["event"].as_str().unwrap_or_default();
                    let kind = EventKind::parse(name).ok_or_else(|| {
                        format!(
                            "record {}: the event `{name}` is no event of a run",
                            record.seq
                        )
                    })?;
                    if compared(kind) {
                        let role = record.body["role"].as_str().unwrap_or_default().to_owned();
                        recording
                            .decisions
                            .entry((role, Stream::Events))
                            .or_default()
                            .push(Decision::Event {
                                kind: kind.name().to_owned(),
                                step: record.body["step"].as_str().unwrap_or_default().to_owned(),
                                failure_kind: record.body["failure_kind"]
                                    .as_str()
                                    .unwrap_or_default()
                                    .to_owned(),
                            });
                    }
                }
                journal::END => {
                    recording.ending = serde_json::from_value(record.body["ending"].clone()).ok()
                }
                _ => {}
            }
        }
        for (role, calls) in recording.calls.iter_mut() {
            calls.make_contiguous().sort_by_key(|(_, call)| call.index);
            let decisions = calls
                .iter()
                .map(|(_, call)| Decision::of_call(call))
                .collect();
            recording
                .decisions
                .insert((role.clone(), Stream::Calls), decisions);
        }
        Ok(recording)
    }
}

/// The host of a replay: a clock that starts where the run's started and
/// moves only while every task waits, each call answered as the journal
/// says, at the run time it ended, and the commands and the reads of the
/// observations that services give in the order of the run.
struct ReplayHost {
    base_ns: u64,
    wall_base_ns: u64,
    start: tokio::time::Instant,
    calls: Mutex<Calls>,
    reads: Mutex<Reads>,
    leases: Mutex<Leases>,
    halt_checks: Mutex<HaltChecks>,
    shares: Mutex<Shares>,
    /// The observations that a service gives. A read of one is a call, which
    /// the replay compares, so a replay on the path of its journal starts as
    /// many of them as its run did, and the replay holds one back by its
    /// place among them. A read of a topic is no decision: a replay reads a
    /// topic once more than its run did when its lane takes the tick of an
    /// invariant that the lane of the run took after the end of its step, so
    /// the reads of a topic have no sure place and the replay holds none
    /// back.
    services: BTreeSet<Name>,
    /// The reads that the run had started at each command that the replay
    /// gives at its run time, in the order of the commands.
    commands: Vec<Option<Observed>>,
    /// How many of those commands the replay gave to its engine.
    given: watch::Sender<usize>,
    /// The reads of each observation of `services` that the replay started.
    observed: watch::Sender<Observed>,
    decisions: Mutex<Decisions>,
}

impl ReplayHost {
    fn elapsed(&self) -> u64 {
        self.start.elapsed().as_nanos() as u64
    }

    fn instant_of(&self, at: u64) -> tokio::time::Instant {
        self.start + Duration::from_nanos(at.saturating_sub(self.base_ns))
    }

    fn decide(&self, role: &str, stream: Stream, decision: Decision) {
        self.decisions
            .lock()
            .expect("no replay panics")
            .entry((role.to_owned(), stream))
            .or_default()
            .push(decision);
    }

    /// How many of the commands that the replay gives at their run time
    /// came, in the run, before the read `place` of `name`.
    fn commands_before(&self, name: &Name, place: u64) -> usize {
        self.commands
            .iter()
            .rposition(|observed| {
                observed
                    .as_ref()
                    .is_some_and(|observed| reads_of(observed, name) <= place)
            })
            .map_or(0, |last| last + 1)
    }

    /// Starts a read of `name`, the read `nth` of it that the engine asks,
    /// and gives its place among the reads of `name`. A read of a service
    /// starts once the replay gave its engine each command that came before
    /// that read in the run, at its place among the reads of `name` that the
    /// replay started: a read that the engine drops while it waits here
    /// takes no place, as the run started no such read. A read of a topic
    /// starts at once, at the place that the engine gives it.
    async fn start_read(&self, name: &Name, nth: u64) -> u64 {
        if !self.services.contains(name) {
            return nth;
        }
        let mut given = self.given.subscribe();
        loop {
            let given_so_far = *given.borrow_and_update();
            let mut place = None;
            self.observed.send_if_modified(|observed| {
                let next = observed.entry(name.clone()).or_default();
                if given_so_far < self.commands_before(name, *next) {
                    return false;
                }
                place = Some(*next);
                *next += 1;
                true
            });
            if let Some(place) = place {
                return place;
            }
            if given.changed().await.is_err() {
                return std::future::pending().await;
            }
        }
    }

    /// Waits until the replay started each read of a service that its run
    /// had started when a command with `observed` came, so the command comes
    /// after them, as it did in the run. The clock of a replay moves only
    /// while every task waits, so it passes [`READS_START_WITHIN`] only when
    /// the replay starts no such read: it left the path of its journal, and
    /// the command comes.
    async fn reads_before_a_command(&self, observed: Option<&Observed>) {
        let Some(observed) = observed else {
            return;
        };
        let mut started = self.observed.subscribe();
        let all_started = started.wait_for(|started| {
            self.services
                .iter()
                .all(|name| reads_of(started, name) >= reads_of(observed, name))
        });
        tokio::select! {
            biased;
            _ = all_started => {}
            () = tokio::time::sleep(READS_START_WITHIN) => {}
        }
    }
}

/// How many reads of `name` `observed` holds.
fn reads_of(observed: &Observed, name: &Name) -> u64 {
    observed.get(name).copied().unwrap_or(0)
}

impl Host for ReplayHost {
    fn now(&self) -> u64 {
        self.base_ns + self.elapsed()
    }

    fn wall_now(&self) -> u64 {
        self.wall_base_ns + self.elapsed()
    }

    async fn until(&self, at: u64) {
        tokio::time::sleep_until(self.instant_of(at)).await
    }

    /// A replayed goal gives no feedback: its reports are not compared.
    async fn call(
        &self,
        target: &Target,
        request: Json,
        _cancel: CancellationToken,
        _feedback: Option<Feedback<'_>>,
    ) -> CallEnd {
        let role = target.role.to_string();
        self.decide(
            &role,
            Stream::Calls,
            Decision::Call {
                contract: target.contract.clone(),
                member: target.member.to_string(),
                instance: target.producer.instance.clone(),
                request,
            },
        );
        let next = self
            .calls
            .lock()
            .expect("no replay panics")
            .get_mut(&role)
            .and_then(VecDeque::pop_front);
        let Some((ended_at, record)) = next else {
            return CallEnd::Unknown;
        };
        // The engine dropped this call when it ran, and drops it again at the
        // same run time.
        let Some(end) = record.end else {
            return std::future::pending().await;
        };
        tokio::time::sleep_until(self.instant_of(ended_at)).await;
        end
    }

    /// The message of the next recorded read, as old at the replay's own
    /// run time as it was at the run time of the read.
    fn latest(&self, target: &Target) -> Option<(Json, u64)> {
        let mut reads = self.reads.lock().expect("no replay panics");
        let queue = reads.get_mut(&target.topic_key())?;
        let read = match queue.len() {
            0 => None,
            1 => queue.front().cloned(),
            _ => queue.pop_front(),
        }?;
        let (message, at) = read.latest?;
        let age = read.read_ns.saturating_sub(at);
        Some((message, self.now().saturating_sub(age)))
    }

    /// Resolves at the run time the first message of the topic came: that
    /// of the first recorded read of it still to come that holds a message.
    async fn message_arrives(&self, target: &Target) {
        let arrived = self
            .reads
            .lock()
            .expect("no replay panics")
            .get(&target.topic_key())
            .and_then(|reads| reads.iter().find_map(|read| read.latest.as_ref()))
            .map(|(_, at)| *at);
        match arrived {
            Some(at) => tokio::time::sleep_until(self.instant_of(at)).await,
            None => std::future::pending().await,
        }
    }

    /// A read of a service starts after the commands that came before it in
    /// the run, at its place among the reads that the replay started
    /// ([`ReplayHost::start_read`]): the engine also counts a read that it
    /// dropped before its start. A read that joined another reader's read in
    /// the run then goes on as it did: it takes the answer it took, at the
    /// run time it took it; it reads itself from the run time the read it
    /// joined was dropped; and it waits with no end when the run dropped it
    /// before an answer. Every other read goes on its own.
    async fn joining(&self, name: &Name, nth: u64) -> Joining {
        let nth = self.start_read(name, nth).await;
        let shared = self
            .shares
            .lock()
            .expect("no replay panics")
            .remove(&(name.clone(), nth));
        let Some((at, join)) = shared else {
            return Joining::Own;
        };
        match join {
            Join::Waits => std::future::pending().await,
            Join::Took(answer) => {
                tokio::time::sleep_until(self.instant_of(at)).await;
                Joining::Took(answer)
            }
            Join::ReadsItself => {
                tokio::time::sleep_until(self.instant_of(at)).await;
                Joining::Own
            }
        }
    }

    fn joined(&self, _name: &Name, _nth: u64, _join: &Join) {}

    /// The next recorded answer of the halt check of the role of `target`,
    /// at the run time it came. Each check is a decision of its lane, so a
    /// check that the journal holds no record of makes the replay differ
    /// from the run; that check gets no answer, which reads as not halted,
    /// as the host's checks read.
    async fn stack_halted(&self, target: &Target) -> bool {
        let role = target.role.to_string();
        self.decide(&role, Stream::HaltChecks, Decision::HaltCheck);
        let answer = self
            .halt_checks
            .lock()
            .expect("no replay panics")
            .get_mut(&role)
            .and_then(VecDeque::pop_front);
        let Some((at, halted)) = answer else {
            return false;
        };
        tokio::time::sleep_until(self.instant_of(at)).await;
        halted
    }

    /// The next recorded answer to an open or a close of the lease of
    /// `robot`, at the run time it came.
    async fn set_lease_open(&self, robot: &RobotName, _open: bool) -> Result<(), String> {
        let answer = self
            .leases
            .lock()
            .expect("no replay panics")
            .get_mut(robot.as_str())
            .and_then(VecDeque::pop_front);
        let Some((at, answer)) = answer else {
            return Ok(());
        };
        tokio::time::sleep_until(self.instant_of(at)).await;
        answer
    }

    fn event(&self, event: Event) {
        if compared(event.kind) {
            self.decide(
                &event.role,
                Stream::Events,
                Decision::Event {
                    kind: event.kind.name().to_owned(),
                    step: event.step,
                    failure_kind: event.failure_kind,
                },
            );
        }
    }
}

/// Replays the journal `text`.
pub fn replay(text: &str) -> Result<Outcome, String> {
    let recording = Recording::read(text)?;
    let planned = &recording.planned;
    let allowed = AllowedContracts::parse(&planned.allowed)?;
    let contracts = planned
        .documents
        .iter()
        .map(|(sha256, document)| {
            ContractShape::parse(document, sha256).map(|shape| (sha256.clone(), Arc::new(shape)))
        })
        .collect::<Result<BTreeMap<_, _>, _>>()?;
    let snapshot = Snapshot {
        fleet: planned.fleet.clone(),
        contracts,
        unreadable: BTreeMap::new(),
        models: planned.models.clone(),
        links: planned.links.clone(),
        unread_links: BTreeSet::new(),
        ready: true,
    };
    let settings = &planned.settings;
    let choices = RunChoices {
        attendance: settings.attendance,
        confirmed: settings.confirmed.clone(),
        incidents: &settings.incidents,
        poll: workflow_documents::Bound::from_seconds(planned.poll_s)
            .map_err(|e| format!("poll: {e}"))?,
        cancel_timeout: Duration::from_nanos(planned.cancel_timeout_ns),
        watch: Watch::of(settings, recording.validation.as_ref()),
        of_a_trial: recording.of_a_trial,
        start_stage: settings.start_stage.clone(),
    };
    let plan = checker::plan(
        Arc::new(recording.workflow.clone()),
        &snapshot,
        &allowed,
        &planned.binding,
        choices,
    )
    .map_err(|errors| {
        format!(
            "the plan of the journal does not hold: {}",
            errors
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join("; ")
        )
    })?;
    // The commands that came before the engine started wait for it in its
    // channel, as they did in the run; the others come at their run time.
    let (queued, later): (Vec<_>, Vec<_>) = recording
        .commands
        .iter()
        .cloned()
        .partition(|(_, entry)| entry.queued);
    let host = ReplayHost {
        base_ns: planned.run_ns,
        wall_base_ns: planned.wall_ns,
        start: tokio::time::Instant::now(),
        calls: Mutex::new(recording.calls.clone()),
        reads: Mutex::new(recording.reads.clone()),
        leases: Mutex::new(recording.leases.clone()),
        halt_checks: Mutex::new(recording.halt_checks.clone()),
        shares: Mutex::new(recording.shares.clone()),
        services: plan
            .observations
            .iter()
            .filter(|(_, observation)| matches!(observation.read, ObservationRead::Service { .. }))
            .map(|(name, _)| name.clone())
            .collect(),
        commands: later
            .iter()
            .map(|(_, entry)| entry.observed.clone())
            .collect(),
        given: watch::Sender::new(0),
        observed: watch::Sender::new(BTreeMap::new()),
        decisions: Mutex::new(BTreeMap::new()),
    };
    // The replay runs on a runtime of its own whose clock moves only while
    // every task waits, on a thread of its own, since the service that asks
    // for it answers on a thread of the node's runtime.
    let replayed = std::thread::scope(|scope| {
        scope
            .spawn(|| {
                let runtime = tokio::runtime::Builder::new_current_thread()
                    .enable_time()
                    .start_paused(true)
                    .build()
                    .map_err(|e| format!("the replay did not start: {e}"))?;
                runtime.block_on(async {
                    let host = ReplayHost {
                        start: tokio::time::Instant::now(),
                        ..host
                    };
                    let (commands_tx, commands_rx) = mpsc::unbounded_channel();
                    for (_, entry) in queued {
                        let _ = commands_tx.send(entry.command.command());
                    }
                    // Each later command comes at its run time, after the
                    // reads that the run had started before it, and the
                    // reads that waited for it start: the commands and the
                    // reads of services of one instant come in the order of
                    // the run.
                    let commands = async {
                        for (at, entry) in later {
                            tokio::time::sleep_until(host.instant_of(at)).await;
                            host.reads_before_a_command(entry.observed.as_ref()).await;
                            let _ = commands_tx.send(entry.command.command());
                            host.given.send_modify(|given| *given += 1);
                        }
                        // The paused clock reaches the horizon once only a
                        // command can move the run; the commands then close,
                        // which ends the run interrupted, as its director
                        // ended it.
                        tokio::time::sleep(REPLAY_HORIZON).await;
                        drop(commands_tx);
                        std::future::pending::<std::convert::Infallible>().await
                    };
                    let (phase, _) = watch::channel(Phase::Preparing);
                    // The base of the result gives the engine the values of
                    // the work cell that no test covered, as the director
                    // gave them to the run.
                    let base = ResultBase {
                        result: RunResult {
                            uncovered: uncovered_work_cell(
                                recording.validation.as_ref(),
                                &settings.work_cell,
                            ),
                            ..crate::director::empty_result()
                        },
                    };
                    // At one instant, the lanes go before the command.
                    let result = tokio::select! {
                        biased;
                        result = engine::drive(&plan, &host, base, commands_rx, phase, planned.run_ns) => result,
                        never = commands => match never {},
                    };
                    let decisions = host.decisions.into_inner().expect("no replay panics");
                    Ok::<_, String>((decisions, result.ending))
                })
            })
            .join()
            .map_err(|_| "the replay panicked".to_owned())?
    })?;
    Ok(compare(
        &recording.decisions,
        &replayed.0,
        recording.ending,
        replayed.1,
    ))
}

/// How long a command of a replay waits, past its run time, for the reads
/// that its run had started before it: one step of the timers of the replay.
const READS_START_WITHIN: Duration = Duration::from_millis(1);

/// How long a replay waits after the last command of its journal, on its
/// paused clock: a year of run time, longer than a run of the director
/// lasts, so a replay that still waits then waits for a command that its
/// journal does not hold.
const REPLAY_HORIZON: Duration = Duration::from_secs(366 * 24 * 3600);

/// Compares the decisions of each lane of a run and of its replay. The
/// journal of an interrupted run ends where its director stopped, so its
/// replay is compared up to there.
fn compare(
    recorded: &Decisions,
    replayed: &Decisions,
    recorded_ending: Option<Ending>,
    replayed_ending: Ending,
) -> Outcome {
    let interrupted = recorded_ending == Some(Ending::Interrupted);
    let mut decisions = 0u32;
    let streams: std::collections::BTreeSet<&(String, Stream)> =
        recorded.keys().chain(replayed.keys()).collect();
    for key in streams {
        let empty = Vec::new();
        let run = recorded.get(key).unwrap_or(&empty);
        let again = replayed.get(key).unwrap_or(&empty);
        let (role, stream) = key;
        let lane = match (role.is_empty(), stream) {
            (true, _) => "the run".to_owned(),
            (false, Stream::Calls) => format!("the calls of {role}"),
            (false, Stream::HaltChecks) => format!("the halt checks of {role}"),
            (false, Stream::Events) => format!("the events of {role}"),
        };
        let compared = match interrupted {
            true => run.len(),
            false => run.len().max(again.len()),
        };
        for index in 0..compared {
            decisions += 1;
            match (run.get(index), again.get(index)) {
                (Some(a), Some(b)) if a == b => {}
                (a, b) => {
                    let said =
                        |d: Option<&Decision>| d.map_or("nothing".to_owned(), Decision::to_string);
                    return Outcome {
                        same: false,
                        decisions,
                        difference: json!({
                            "at": lane,
                            "decision": index + 1,
                            "journal": said(a),
                            "replay": said(b),
                        })
                        .to_string(),
                    };
                }
            }
        }
    }
    if let Some(ending) = recorded_ending
        && ending != replayed_ending
    {
        return Outcome {
            same: false,
            decisions,
            difference: json!({ "at": "the ending", "journal": ending, "replay": replayed_ending })
                .to_string(),
        };
    }
    Outcome {
        same: true,
        decisions,
        difference: String::new(),
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use tokio::sync::{mpsc, watch};
    use workflow_documents::run::{Attendance, RoleBinding};

    use super::*;
    use crate::engine::{Phase, ResultBase, RunCommand, drive};
    use crate::testing::{
        Answer, ScriptedHost, found, home, name, one_arm, plan_starting_at, rest, robot_name,
        robot_with_a_reset, snapshot, with_beta,
    };

    /// The journal of one run of a workflow that looks and grabs, its grab
    /// missed once and taken again.
    async fn journal_of_a_run() -> String {
        let grabs = vec![
            Answer::after(1, json!({ "success": false, "item_id": "b1" })),
            Answer::after(2, json!({ "success": true, "item_id": "b1" })),
        ];
        journal_of_a_run_with(grabs, Attendance::Attended).await
    }

    /// The longest time that a grab of `journal_of_a_run_with` takes, so two
    /// of them end within the 30 s bound of their step.
    const GRAB_ANSWERS_WITHIN_S: u64 = 14;

    /// The journal of one run of the workflow of `journal_of_a_run`, whose
    /// grabs answer `grabs` in order, with `attendance`.
    async fn journal_of_a_run_with(grabs: Vec<Answer>, attendance: Attendance) -> String {
        journal_of_a_run_until(Answer::now(found()), grabs, attendance, |_| false).await
    }

    /// The journal of the run of `journal_of_a_run_with`, whose `look`
    /// answers `look`, and whose director stops once the run reaches a phase
    /// that `stops` holds; the next director ends its journal interrupted.
    async fn journal_of_a_run_until(
        look: Answer,
        grabs: Vec<Answer>,
        attendance: Attendance,
        stops: impl Fn(&Phase) -> bool,
    ) -> String {
        let scripted = ScriptedHost::new()
            .answer("find", vec![Answer::now(found()), look])
            .answer("grab", grabs)
            .answer("home", vec![Answer::now(json!({ "at_home": true }))]);
        journal_of(scripted, attendance, Commands::default(), stops).await
    }

    /// The commands of a run of a test: those that wait before the engine
    /// starts, and those that come at their second of the run; and the
    /// trial of a run of a trial, whose operator gives the judgement of its
    /// checks as a command.
    #[derive(Default)]
    struct Commands {
        queued: Vec<RunCommand>,
        later: Vec<(u64, RunCommand)>,
        trial: Option<&'static str>,
    }

    /// The journal of the run of `journal_of_a_run_until` on `scripted`, with
    /// `commands`, each journaled as the director journals it.
    async fn journal_of(
        scripted: ScriptedHost,
        attendance: Attendance,
        commands: Commands,
        stops: impl Fn(&Phase) -> bool,
    ) -> String {
        journal_of_a_run_of(&picking(), scripted, attendance, commands, stops).await
    }

    /// The workflow of `journal_of_a_run`: a look, then a grab with one retry.
    fn picking() -> Json {
        one_arm(
            "alpha",
            json!({ "id": "pick", "sequence": [
            { "id": "look", "timeout_s": 5, "call": { "member": "arm.find", "args": { "description": "block" }, "as": "seen" } },
            { "id": "grab", "timeout_s": 30, "retry": 1, "call": {
                "member": "arm.grab",
                "args": { "item_id": { "$ref": "seen.item_id" }, "target": { "$ref": "seen.item_point" }, "speed": 1 },
                "as": "grabbed", "done_when": "grabbed.success",
            } },
        ] }),
            home(),
        )
    }

    /// The journal of a run of `value`, each role on the robot of its name,
    /// on `scripted`, with `commands`, each journaled as the director
    /// journals it, up to its end or a phase that `stops` holds.
    async fn journal_of_a_run_of(
        value: &Json,
        scripted: ScriptedHost,
        attendance: Attendance,
        commands: Commands,
        stops: impl Fn(&Phase) -> bool,
    ) -> String {
        let workflow = Workflow::parse(&value.to_string()).unwrap();
        let settings = RunConfig {
            attendance,
            ..settings_of(&workflow)
        };
        journal_of_a_run_by(value, scripted, settings, commands, stops).await
    }

    /// The settings of an attended run of `workflow`, each role on the
    /// robot of its name.
    fn settings_of(workflow: &Workflow) -> RunConfig {
        let roles = binding_of(workflow)
            .into_iter()
            .map(|(role, robot)| (role, RoleBinding::Robot(robot)))
            .collect();
        RunConfig::of_roles(workflow, roles).unwrap()
    }

    /// Each role of `workflow` bound to the robot of its name.
    fn binding_of(workflow: &Workflow) -> BTreeMap<Name, RobotName> {
        workflow
            .roles
            .keys()
            .map(|role| (role.clone(), robot_name(role.as_str())))
            .collect()
    }

    /// The journal of a run of `value` with `settings`, as
    /// `journal_of_a_run_of` gives it.
    async fn journal_of_a_run_by(
        value: &Json,
        scripted: ScriptedHost,
        settings: RunConfig,
        commands: Commands,
        stops: impl Fn(&Phase) -> bool,
    ) -> String {
        let text = value.to_string();
        let workflow = Workflow::parse(&text).unwrap();
        let binding = binding_of(&workflow);
        let fleet = snapshot(
            binding
                .values()
                .map(|robot| robot_with_a_reset(robot.as_str()))
                .collect(),
        );
        let dir = tempfile::tempdir().unwrap();
        let journals = Journals::open(dir.path(), 10, u64::MAX).unwrap();
        let run = journals.next_run().unwrap();
        journals
            .append(
                &run,
                0,
                journal::OPENED,
                json!({ "workflow": text, "trial": commands.trial }),
            )
            .unwrap();
        let mut planned = Planned {
            fleet: fleet.fleet.clone(),
            documents: fleet
                .contracts
                .iter()
                .map(|(pin, shape)| (pin.clone(), shape.document.clone()))
                .collect(),
            models: BTreeMap::new(),
            links: fleet.links.clone(),
            allowed: crate::testing::allowed().to_string(),
            binding,
            settings,
            poll_s: 0.5,
            cancel_timeout_ns: 10_000_000_000,
            run_ns: 0,
            wall_ns: 0,
        };
        let mut plan = plan_starting_at(
            value,
            planned.settings.attendance,
            &fleet,
            planned.settings.start_stage.clone(),
        );
        plan.watch = Watch::of(&planned.settings, None);
        plan.of_a_trial = commands.trial.is_some();
        let host = Recorded::new(scripted, &journals, &run);
        planned.run_ns = host.now();
        planned.wall_ns = host.wall_now();
        journals
            .append(&run, planned.run_ns, journal::PLANNED, json!(planned))
            .unwrap();
        let (commands_tx, commands_rx) = mpsc::unbounded_channel();
        for command in commands.queued {
            host.command(planned.run_ns, true, &command);
            commands_tx.send(command).unwrap();
        }
        let sender = async {
            let start = tokio::time::Instant::now();
            for (at, command) in commands.later {
                tokio::time::sleep_until(start + Duration::from_secs(at)).await;
                host.command(host.now(), false, &command);
                let _ = commands_tx.send(command);
            }
            std::future::pending::<()>().await
        };
        let (phase, mut phases) = watch::channel(Phase::Preparing);
        // As the director gives it, the base names each value of the work
        // cell that no test covered: with no bundle, every one.
        let uncovered = uncovered_work_cell(None, &planned.settings.work_cell);
        let driven = drive(
            &plan,
            &host,
            ResultBase {
                result: RunResult {
                    uncovered,
                    ..crate::director::empty_result()
                },
            },
            commands_rx,
            phase,
            planned.run_ns,
        );
        let ending = tokio::select! {
            result = driven => result.ending,
            _ = phases.wait_for(|phase| stops(phase)) => Ending::Interrupted,
            () = sender => unreachable!("the commands of a test never end"),
        };
        for event in host.inner.events.lock().unwrap().iter() {
            journals
                .append(&run, 0, journal::EVENT, json!(event))
                .unwrap();
        }
        journals
            .append(&run, 0, journal::END, json!({ "ending": ending }))
            .unwrap();
        journals.text(&run).unwrap()
    }

    /// An anomaly of a severity that an unattended run lets pass leaves no
    /// incident, and the journal keeps the monitor's answer, anomaly and all.
    #[tokio::test(start_paused = true)]
    async fn the_journal_keeps_the_anomaly_that_an_unattended_run_lets_pass() {
        let tree = json!({ "id": "pick", "sequence": [
            { "id": "look", "timeout_s": 5, "call": { "member": "arm.find", "args": { "description": "block" }, "as": "seen" } },
            { "id": "grab", "timeout_s": 30, "call": {
                "member": "arm.grab",
                "args": { "item_id": { "$ref": "seen.item_id" }, "target": { "$ref": "seen.item_point" }, "speed": 1 },
                "as": "grabbed",
                "done_when": "grabbed.success",
            } },
        ] });
        let mut plan =
            crate::testing::plan(&one_arm("alpha", tree, json!([])), Attendance::Unattended);
        let arm = plan.calls.values().next().unwrap().target.clone();
        plan.monitor = Some(crate::engine::plan::MonitorPlan {
            target: Target {
                member: name("check"),
                ..arm
            },
            continue_on_severity: [workflow_documents::run::Severity::Low]
                .into_iter()
                .collect(),
        });
        let scripted = ScriptedHost::new()
            .answer("find", vec![Answer::now(found())])
            .answer("grab", vec![Answer::now(json!({ "success": true, "item_id": "b1" }))])
            .answer(
                "check",
                vec![Answer::now(json!({ "anomaly": true, "kind": "slip", "severity": "low", "description": "the block slipped" }))],
            );
        let dir = tempfile::tempdir().unwrap();
        let journals = Journals::open(dir.path(), 10, u64::MAX).unwrap();
        let run = journals.next_run().unwrap();
        let host = Recorded::new(scripted, &journals, &run);
        let (_commands, commands_rx) = mpsc::unbounded_channel();
        let (phase, _phases) = watch::channel(Phase::Preparing);
        let result = drive(
            &plan,
            &host,
            ResultBase {
                result: crate::director::empty_result(),
            },
            commands_rx,
            phase,
            host.now(),
        )
        .await;
        assert_eq!(result.ending, Ending::Completed, "{result:#?}");
        assert!(result.incidents.is_empty(), "{:?}", result.incidents);
        let journal = journals.text(&run).unwrap();
        let check = journal
            .lines()
            .find(|line| line.contains(r#""member":"check""#))
            .expect("the monitor's call is in the journal");
        assert!(
            check.contains("the block slipped") && check.contains(r#""severity":"low""#),
            "{check}"
        );
    }

    /// A run whose work cell no test covered gives the event `uncovered`,
    /// and its replay gives it too: the replay reads the work cell of the
    /// settings of the run, as the director does.
    #[tokio::test(start_paused = true)]
    async fn the_replay_of_a_run_with_a_work_cell_no_test_covered_gives_its_uncovered_event() {
        use workflow_documents::work_cell::RoleValues;
        let value = picking();
        let workflow = Workflow::parse(&value.to_string()).unwrap();
        let settings = RunConfig {
            work_cell: [(name("belt_speed_mps"), RoleValues::Single(0.3))].into(),
            ..settings_of(&workflow)
        };
        let scripted = ScriptedHost::new()
            .answer("find", vec![Answer::now(found()), Answer::now(found())])
            .answer(
                "grab",
                vec![Answer::now(json!({ "success": true, "item_id": "b1" }))],
            )
            .answer("home", vec![Answer::now(json!({ "at_home": true }))]);
        let journal =
            journal_of_a_run_by(&value, scripted, settings, Commands::default(), |_| false).await;
        assert!(journal.contains(r#""event":"uncovered""#), "{journal}");
        let outcome = replay(&journal).unwrap();
        assert!(outcome.same, "{outcome:#?}");
    }

    /// A result too large for its incident: the incident gives its size,
    /// and the `call` line of each attempt of the step holds it whole.
    #[tokio::test(start_paused = true)]
    async fn a_result_too_large_for_its_incident_stays_whole_in_the_journal() {
        use workflow_documents::result::{INCIDENT_RESULT_LIMIT_BYTES, IncidentResult};
        let plan = crate::testing::plan(&picking(), Attendance::Unattended);
        let words = "w".repeat(INCIDENT_RESULT_LIMIT_BYTES);
        let missed = json!({ "success": false, "item_id": "b1", "message": words });
        let scripted = ScriptedHost::new()
            .answer("find", vec![Answer::now(found()), Answer::now(found())])
            .answer(
                "grab",
                vec![Answer::now(missed.clone()), Answer::now(missed.clone())],
            )
            .answer("home", vec![Answer::now(json!({ "at_home": true }))]);
        let dir = tempfile::tempdir().unwrap();
        let journals = Journals::open(dir.path(), 10, u64::MAX).unwrap();
        let run = journals.next_run().unwrap();
        let host = Recorded::new(scripted, &journals, &run);
        let (_commands, commands_rx) = mpsc::unbounded_channel();
        let (phase, _phases) = watch::channel(Phase::Preparing);
        let result = drive(
            &plan,
            &host,
            ResultBase {
                result: crate::director::empty_result(),
            },
            commands_rx,
            phase,
            host.now(),
        )
        .await;
        assert_eq!(result.ending, Ending::Failed, "{result:#?}");
        let [incident] = &result.incidents[..] else {
            panic!("one incident: {:#?}", result.incidents);
        };
        assert_eq!(
            incident.result,
            Some(IncidentResult::TooLarge {
                bytes: missed.to_string().len()
            })
        );
        let journal = journals.text(&run).unwrap();
        let calls = journal
            .lines()
            .filter(|line| line.contains(r#""member":"grab""#) && line.contains(&words))
            .count();
        assert_eq!(calls, 2, "each attempt of the grab is in the journal whole");
    }

    /// The journal keeps the answer of the halt check after a goal that
    /// another client cancelled, so a run that such a cancel ended halted
    /// replays to its decisions.
    #[tokio::test(start_paused = true)]
    async fn the_journal_of_a_run_a_cancel_in_a_halt_ended_replays_to_its_decisions() {
        let scripted = ScriptedHost::new()
            .answer("find", vec![Answer::now(found())])
            .answer(
                "grab",
                vec![Answer::cancelled_by_another_client("the stack is halted")],
            )
            .answer("home", vec![Answer::now(json!({ "at_home": true }))])
            .with_the_stack_halted();
        let journal = journal_of(
            scripted,
            Attendance::Unattended,
            Commands::default(),
            |_| false,
        )
        .await;
        assert!(journal.contains(r#""type":"halt_check""#), "{journal}");
        let outcome = replay(&journal).unwrap();
        assert!(outcome.same, "{outcome:#?}");
    }

    /// A journal that holds no record of a halt check that its run asked
    /// after a goal that another client cancelled replays to a difference at
    /// that check.
    #[tokio::test(start_paused = true)]
    async fn a_journal_missing_its_halt_check_differs_at_the_check() {
        let scripted = ScriptedHost::new()
            .answer("find", vec![Answer::now(found())])
            .answer(
                "grab",
                vec![Answer::cancelled_by_another_client("a robot stop")],
            )
            .answer("home", vec![Answer::now(json!({ "at_home": true }))]);
        let journal = journal_of(
            scripted,
            Attendance::Unattended,
            Commands::default(),
            |_| false,
        )
        .await;
        let checks = r#""type":"halt_check""#;
        assert!(journal.contains(checks), "{journal}");
        assert!(
            replay(&journal).unwrap().same,
            "the whole journal replays the same"
        );
        let outcome = replay(&without_lines(&journal, |line| line.contains(checks))).unwrap();
        assert!(!outcome.same, "{outcome:#?}");
        let difference: Json = serde_json::from_str(&outcome.difference).unwrap();
        assert_eq!(difference["journal"], "nothing", "{outcome:#?}");
        assert_eq!(difference["replay"], "halt check", "{outcome:#?}");
        assert!(
            difference["at"]
                .as_str()
                .is_some_and(|at| at.starts_with("the halt checks of ")),
            "{outcome:#?}"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn the_replay_of_a_journal_makes_the_decisions_of_its_run() {
        let journal = journal_of_a_run().await;
        let outcome = replay(&journal).unwrap();
        assert!(outcome.same, "{outcome:#?}");
        assert!(outcome.decisions > 10, "{outcome:#?}");
    }

    /// A runtime whose clock moves only while every task waits, for a test
    /// that draws its run.
    fn paused_runtime() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .start_paused(true)
            .build()
            .unwrap()
    }

    /// Whatever the grabs answer, and whenever within the bound of their
    /// step they answer, the journal of the run replays to the decisions of
    /// the run. The run is unattended, so a step that fails ends it, where an
    /// attended run would wait for a person.
    #[hegel::test]
    fn the_journal_of_any_run_replays_to_its_decisions(tc: hegel::TestCase) {
        use hegel::generators as gs;
        let grabs: Vec<Answer> = (0..2)
            .map(|_| {
                let success = tc.draw(gs::booleans());
                let after = tc.draw(gs::integers::<u64>().max_value(GRAB_ANSWERS_WITHIN_S));
                Answer::after(after, json!({ "success": success, "item_id": "b1" }))
            })
            .collect();
        let runtime = paused_runtime();
        let journal = runtime.block_on(journal_of_a_run_with(grabs, Attendance::Unattended));
        let outcome = replay(&journal).unwrap();
        assert!(outcome.same, "{outcome:#?}");
    }

    /// The first message of a topic comes within this many seconds of the
    /// run: past the 20 s bound of the wait that reads it, the wait ends first.
    const FIRST_STATE_WITHIN_S: u64 = 25;

    #[hegel::test]
    fn the_journal_of_two_lanes_that_wait_for_a_topic_replays_to_its_decisions(
        tc: hegel::TestCase,
    ) {
        use hegel::generators as gs;
        let at = tc.draw(gs::integers::<u64>().max_value(FIRST_STATE_WITHIN_S));
        let busy = tc.draw(gs::booleans());
        let scripted = ScriptedHost::new()
            .answer("find", vec![Answer::now(found())])
            .publishes_at(at, "state", json!({ "busy": busy, "holding": false }))
            .moving_at_each_reading();
        let runtime = paused_runtime();
        let journal = runtime.block_on(journal_unattended(
            &waiting_for_the_state(true),
            scripted,
            Commands::default(),
        ));
        let reads = journal
            .lines()
            .filter(|line| line.contains(r#""type":"read""#))
            .count();
        assert!(
            reads >= 2,
            "each lane reads the topic on its own: {journal}"
        );
        let outcome = replay(&journal).unwrap();
        assert!(outcome.same, "{outcome:#?}");
    }

    #[test]
    fn the_replay_of_an_interrupted_run_ends_where_its_journal_ends() {
        let runtime = paused_runtime();
        // The director stops while the lane waits, suspended, for a person.
        let journal = runtime.block_on(journal_of_a_run_until(
            Answer::now(found()),
            vec![Answer::failing("unreachable")],
            Attendance::Attended,
            |phase| matches!(phase, Phase::Suspended(_)),
        ));
        let outcome = replay(&journal).unwrap();
        assert!(outcome.same, "{outcome:#?}");
    }

    /// A journal with no event of a stage, as a director that gave none
    /// wrote it, replays to the decisions of its run.
    #[tokio::test(start_paused = true)]
    async fn a_journal_with_no_event_of_a_stage_replays_to_its_decisions() {
        let journal = journal_of_a_run().await;
        let of_a_stage = |line: &str| {
            ["stage_starts", "stage_ends", "stage_skipped"]
                .iter()
                .any(|kind| line.contains(&format!(r#""event":"{kind}""#)))
        };
        assert!(journal.lines().any(of_a_stage), "{journal}");
        let outcome = replay(&without_lines(&journal, of_a_stage)).unwrap();
        assert!(outcome.same, "{outcome:#?}");
    }

    /// `journal` without each of its lines that `dropped` holds.
    fn without_lines(journal: &str, dropped: impl Fn(&str) -> bool) -> String {
        journal
            .lines()
            .filter(|line| !dropped(line))
            .map(|line| format!("{line}\n"))
            .collect()
    }

    #[tokio::test(start_paused = true)]
    async fn a_journal_whose_answer_changed_replays_to_other_decisions() {
        let journal = journal_of_a_run().await;
        let changed = journal.replacen(r#""success":false"#, r#""success":true"#, 1);
        assert_ne!(changed, journal);
        let outcome = replay(&changed).unwrap();
        assert!(!outcome.same, "{outcome:#?}");
        assert!(outcome.difference.contains("alpha"), "{outcome:#?}");
    }

    /// A call that the engine dropped, here a `look` that answers past the
    /// 5 s bound of its step, is in the journal, and the replay drops it at
    /// the same run time: the safe state after it replays as it ran.
    #[tokio::test(start_paused = true)]
    async fn a_call_dropped_past_its_bound_replays_as_it_ran() {
        let journal = journal_of_a_run_until(
            Answer::after(6, found()),
            Vec::new(),
            Attendance::Unattended,
            |_| false,
        )
        .await;
        let dropped = journal
            .lines()
            .filter(|line| line.contains(r#""type":"call""#) && line.contains(r#""end":null"#))
            .count();
        assert_eq!(dropped, 1, "{journal}");
        let outcome = replay(&journal).unwrap();
        assert!(outcome.same, "{outcome:#?}");
    }

    /// An abort that came before the engine started ends the run before its
    /// first check, in the run and in its replay.
    #[tokio::test(start_paused = true)]
    async fn a_command_that_waited_for_the_engine_replays_before_its_first_step() {
        let scripted = ScriptedHost::new()
            .answer("find", vec![Answer::now(found())])
            .answer("home", vec![Answer::now(json!({ "at_home": true }))]);
        let commands = Commands {
            queued: vec![RunCommand::Abort],
            later: Vec::new(),
            trial: None,
        };
        let journal = journal_of(scripted, Attendance::Attended, commands, |_| false).await;
        assert!(!journal.contains(r#""type":"call""#), "{journal}");
        let outcome = replay(&journal).unwrap();
        assert!(outcome.same, "{outcome:#?}");
    }

    /// A resume that the daemon refuses as the lease does not close replays
    /// refused: the journal keeps each answer of the daemon to an open and a
    /// close.
    #[tokio::test(start_paused = true)]
    async fn a_resume_refused_by_a_lease_that_did_not_close_replays_refused() {
        let scripted = ScriptedHost::new()
            .answer("find", vec![Answer::now(found())])
            .answer("grab", vec![Answer::failing("unreachable")])
            .answer("home", vec![Answer::now(json!({ "at_home": true }))]);
        *scripted.close_refusal.lock().unwrap() = Some("the daemon is gone".to_owned());
        let (reply, _resumed) = oneshot::channel();
        let commands = Commands {
            queued: Vec::new(),
            later: vec![(60, RunCommand::Resume { reply }), (70, RunCommand::Abort)],
            trial: None,
        };
        let journal = journal_of(scripted, Attendance::Attended, commands, |_| false).await;
        assert!(journal.contains(r#""type":"lease""#), "{journal}");
        let outcome = replay(&journal).unwrap();
        assert!(outcome.same, "{outcome:#?}");
    }

    /// A run that starts at a stage, then jumps back to it from its
    /// suspension, replays to its decisions: the journal keeps the calls of
    /// both resets and the jump.
    #[tokio::test(start_paused = true)]
    async fn the_journal_of_a_start_stage_and_a_jump_replays_to_its_decisions() {
        let grabs = vec![
            Answer::failing("unreachable"),
            Answer::now(json!({ "success": true, "item_id": "b1" })),
        ];
        let scripted = ScriptedHost::new()
            .answer("find", vec![Answer::now(found())])
            .answer("grab", grabs)
            .answer("home", vec![Answer::now(json!({ "at_home": true }))])
            .answer(
                "get_state",
                vec![Answer::now(
                    json!({ "gripper_names": ["left"], "holding": [false] }),
                )],
            )
            .answer("move_to_ready", vec![Answer::after(2, json!({}))])
            .answer("forget", vec![Answer::now(json!({ "item_ids": [] }))]);
        let (reply, _jumped) = oneshot::channel();
        let jump = RunCommand::JumpToStage {
            stage: name("work"),
            reply,
        };
        let commands = Commands {
            queued: Vec::new(),
            later: vec![(60, jump)],
            trial: None,
        };
        let value = picking();
        let workflow = Workflow::parse(&value.to_string()).unwrap();
        let settings = RunConfig {
            start_stage: Some(name("work")),
            ..settings_of(&workflow)
        };
        let journal = journal_of_a_run_by(&value, scripted, settings, commands, |_| false).await;
        for member in ["get_state", "move_to_ready", "forget"] {
            let calls = journal
                .lines()
                .filter(|line| {
                    line.contains(r#""type":"call""#)
                        && line.contains(&format!(r#""member":"{member}""#))
                })
                .count();
            assert_eq!(calls, 2, "{member}: {journal}");
        }
        assert!(
            journal.contains(r#""command":"jump_to_stage","stage":"work""#),
            "{journal}"
        );
        let outcome = replay(&journal).unwrap();
        assert!(outcome.same, "{outcome:#?}");
        assert!(journal.contains(r#""ending":"completed""#), "{journal}");
    }

    /// A topic read replays as old as it was when the run read it, whatever
    /// the run time of the replay at that read.
    #[tokio::test(start_paused = true)]
    async fn a_topic_read_replays_as_old_as_it_was_when_read() {
        let mut value = one_arm(
            "alpha",
            json!({ "id": "idle", "wait_until": "!state.busy", "timeout_s": 5 }),
            json!([]),
        );
        value["observations"]["state"] =
            json!({ "topic": "arm.state", "role": "alpha", "max_age_s": 1 });
        let plan = crate::testing::plan(&value, Attendance::Unattended);
        let target = plan.observations[&name("state")].target.clone();
        let message = json!({ "busy": false, "holding": false });
        let read = ReadRecord {
            instance: target.producer.instance.clone(),
            contract: target.contract.clone(),
            member: target.member.to_string(),
            latest: Some((message.clone(), 9_500_000_000)),
            read_ns: 10_000_000_000,
        };
        let host = ReplayHost {
            base_ns: 9_900_000_000,
            wall_base_ns: 0,
            start: tokio::time::Instant::now(),
            calls: Mutex::new(BTreeMap::new()),
            reads: Mutex::new(BTreeMap::from([(
                target.topic_key(),
                VecDeque::from([read]),
            )])),
            leases: Mutex::new(BTreeMap::new()),
            halt_checks: Mutex::new(BTreeMap::new()),
            shares: Mutex::new(BTreeMap::new()),
            services: BTreeSet::new(),
            commands: Vec::new(),
            given: watch::Sender::new(0),
            observed: watch::Sender::new(BTreeMap::new()),
            decisions: Mutex::new(BTreeMap::new()),
        };
        assert_eq!(host.latest(&target), Some((message, 9_400_000_000)));
    }

    /// Two lanes, `alpha` and `beta`, that each wait until `until`, with the
    /// observation `again` of `find` beside the observations of `one_arm`.
    fn two_lanes_waiting_until(until: &str) -> Json {
        let wait = json!({ "id": "idle", "wait_until": until, "poll_s": 0.5, "timeout_s": 20 });
        with_again(with_beta(one_arm("alpha", wait.clone(), json!([])), wait))
    }

    /// `value` with the observation `again` of `find` beside its own.
    fn with_again(mut value: Json) -> Json {
        value["observations"]["again"] =
            json!({ "member": "arm.find", "role": "alpha", "args": { "description": "block" } });
        value
    }

    /// A scripted arm whose `find` answers the check of the assumption at
    /// once, and each later read after 1 s.
    fn finding_after_a_second() -> ScriptedHost {
        ScriptedHost::new().answer(
            "find",
            vec![Answer::now(found()), Answer::after(1, found())],
        )
    }

    /// The journal of an unattended run of `value` on `scripted`, with
    /// `commands`.
    async fn journal_unattended(
        value: &Json,
        scripted: ScriptedHost,
        commands: Commands,
    ) -> String {
        journal_of_a_run_of(value, scripted, Attendance::Unattended, commands, |_| false).await
    }

    /// Two lanes that wait on one service observation read it at their own
    /// instants on a clock that moves at each reading, as wall time does: the
    /// run and its replay read it on their own, as the journal says, though
    /// the replay reads both at one instant.
    #[tokio::test(start_paused = true)]
    async fn reads_that_the_run_made_on_their_own_replay_on_their_own() {
        let value = two_lanes_waiting_until("again.found");
        let scripted = finding_after_a_second().moving_at_each_reading();
        let journal = journal_unattended(&value, scripted, Commands::default()).await;
        let calls = journal
            .lines()
            .filter(|line| line.contains(r#""type":"call""#))
            .count();
        assert_eq!(calls, 3, "the check, then one read per lane: {journal}");
        let outcome = replay(&journal).unwrap();
        assert!(outcome.same, "{outcome:#?}");
    }

    /// Two lanes that read one service observation at one instant share its
    /// read: the journal keeps the read that took the other's answer, and the
    /// replay takes it again.
    #[tokio::test(start_paused = true)]
    async fn a_read_that_took_another_readers_answer_replays_taking_it() {
        let value = two_lanes_waiting_until("again.found");
        let journal =
            journal_unattended(&value, finding_after_a_second(), Commands::default()).await;
        assert!(journal.contains(r#""type":"shared""#), "{journal}");
        let outcome = replay(&journal).unwrap();
        assert!(outcome.same, "{outcome:#?}");
    }

    /// A read that joined another reader's read and that the run dropped
    /// before the answer, here at a suspension, replays dropped: it sends no
    /// call of its own.
    #[tokio::test(start_paused = true)]
    async fn a_joined_read_that_the_run_dropped_replays_dropped() {
        let value = two_lanes_waiting_until("again.found");
        let scripted = ScriptedHost::new().answer(
            "find",
            vec![Answer::now(found()), Answer::after(2, found())],
        );
        let commands = Commands {
            queued: Vec::new(),
            later: vec![(1, RunCommand::Suspend), (30, RunCommand::Abort)],
            trial: None,
        };
        let journal =
            journal_of_a_run_of(&value, scripted, Attendance::Attended, commands, |_| false).await;
        assert!(journal.contains(r#""join":"waits""#), "{journal}");
        let outcome = replay(&journal).unwrap();
        assert!(outcome.same, "{outcome:#?}");
    }

    /// The poll of the wait of `polling`, in seconds: the wait reads at the
    /// start of its step, at 0 s, and its next read is due at this time.
    const POLL_S: u64 = 2;

    /// How late the arm of the tests of one suspend wakes a lane, in seconds:
    /// the lane of `polling` wakes for its second read at 4 s.
    const WAKES_LATE_S: u64 = 2;

    /// `alpha` waiting until `until`, which it reads every [`POLL_S`], with
    /// `home` as its safe state.
    fn polling(until: &str) -> Json {
        let wait = json!({ "id": "idle", "wait_until": until, "poll_s": POLL_S, "timeout_s": 60 });
        one_arm("alpha", wait, home())
    }

    /// A scripted arm that wakes each lane `late_s` after its time, as a
    /// loaded runtime does, and whose `find` answers `finds`.
    fn arm_waking_late_by(late_s: u64, finds: Vec<Answer>) -> ScriptedHost {
        ScriptedHost::new()
            .answer("find", finds)
            .answer("home", vec![Answer::now(json!({ "at_home": true }))])
            .waking_late_by(Duration::from_secs(late_s))
    }

    /// The journal of an attended run of `value` on `scripted` that a
    /// suspend at `suspend_s` suspends, and that the commands of `then` go on
    /// with, each at its second.
    async fn journal_of_a_run_suspended_at(
        value: &Json,
        scripted: ScriptedHost,
        suspend_s: u64,
        then: Vec<(u64, RunCommand)>,
    ) -> String {
        let mut later = vec![(suspend_s, RunCommand::Suspend)];
        later.extend(then);
        let commands = Commands {
            later,
            ..Commands::default()
        };
        journal_of_a_run_of(value, scripted, Attendance::Attended, commands, |_| false).await
    }

    /// The lines of the calls of `member` in `journal`.
    fn calls_of<'j>(journal: &'j str, member: &str) -> Vec<&'j str> {
        let of_member = format!(r#""member":"{member}""#);
        journal
            .lines()
            .filter(|line| line.contains(r#""type":"call""#) && line.contains(&of_member))
            .collect()
    }

    /// The journal of a run of `polling` on `again`, a service, that a
    /// suspend 1 s after the second read of the wait was due suspends, before
    /// its lane woke for that read: the run sends no second read.
    async fn journal_of_a_suspend_before_a_due_read() -> String {
        let journal = journal_of_a_run_suspended_at(
            &with_again(polling("!again.found")),
            arm_waking_late_by(WAKES_LATE_S, vec![Answer::now(found())]),
            POLL_S + 1,
            vec![(10, RunCommand::Abort)],
        )
        .await;
        assert_eq!(
            calls_of(&journal, "find").len(),
            2,
            "the check of the assumption and the first read: {journal}"
        );
        assert_eq!(calls_of(&journal, "home").len(), 1, "{journal}");
        journal
    }

    /// The journal of a run of `polling` on `again`, a service, that a
    /// suspend 1 s after its lane woke for the second read of the wait
    /// suspends: the run drops that read in flight.
    async fn journal_of_a_suspend_after_a_due_read() -> String {
        let finds = vec![
            Answer::now(found()),
            Answer::now(found()),
            Answer::after(2, found()),
        ];
        let journal = journal_of_a_run_suspended_at(
            &with_again(polling("!again.found")),
            arm_waking_late_by(WAKES_LATE_S, finds),
            POLL_S + WAKES_LATE_S + 1,
            vec![(10, RunCommand::Abort)],
        )
        .await;
        let finds = calls_of(&journal, "find");
        assert_eq!(finds.len(), 3, "{journal}");
        assert!(finds[2].contains(r#""end":null"#), "{journal}");
        assert_eq!(calls_of(&journal, "home").len(), 1, "{journal}");
        journal
    }

    /// A suspend that comes once the next read of a wait is due, before its
    /// lane wakes for it, suspends the lane with no second read. The lane of
    /// the replay wakes at the time of the read: the replay holds the read
    /// back until the suspend, so it sends none either.
    #[tokio::test(start_paused = true)]
    async fn a_suspend_before_a_due_read_replays_before_that_read() {
        let journal = journal_of_a_suspend_before_a_due_read().await;
        let outcome = replay(&journal).unwrap();
        assert!(outcome.same, "{outcome:#?}");
    }

    /// A suspend that comes once the lane sent the next read of its wait
    /// drops that read in flight, and the replay sends it and drops it too.
    #[tokio::test(start_paused = true)]
    async fn a_suspend_after_a_due_read_replays_after_that_read() {
        let journal = journal_of_a_suspend_after_a_due_read().await;
        let outcome = replay(&journal).unwrap();
        assert!(outcome.same, "{outcome:#?}");
    }

    /// The place and the two sides of the difference that `outcome` found.
    fn difference_of(outcome: &Outcome) -> (String, String, String) {
        assert!(!outcome.same, "{outcome:#?}");
        let difference: Json = serde_json::from_str(&outcome.difference).unwrap();
        let text = |side: &str| difference[side].as_str().unwrap_or_default().to_owned();
        (text("at"), text("journal"), text("replay"))
    }

    /// A journal that holds no record of the read that its run sent before
    /// its suspension replays to a difference at that read, and a journal
    /// whose safe state call holds another argument replays to a difference
    /// at that call: a replay holds no call back that its run sent.
    #[tokio::test(start_paused = true)]
    async fn a_call_that_differs_around_a_suspended_wait_replays_to_a_difference() {
        let journal = journal_of_a_suspend_after_a_due_read().await;
        let dropped = |line: &str| line.contains(r#""end":null"#);
        let (at, run, again) = difference_of(&replay(&without_lines(&journal, dropped)).unwrap());
        assert_eq!(at, "the calls of alpha");
        assert!(
            run.contains(".home ") && again.contains(".find "),
            "{run}: {again}"
        );

        let journal = journal_of_a_suspend_before_a_due_read().await;
        let slower: String = journal
            .lines()
            .map(|line| match calls_of(line, "home").is_empty() {
                true => format!("{line}\n"),
                false => format!(
                    "{}\n",
                    line.replace(r#""duration_s":2"#, r#""duration_s":3"#)
                ),
            })
            .collect();
        assert_ne!(slower, journal);
        let (at, run, again) = difference_of(&replay(&slower).unwrap());
        assert_eq!(at, "the calls of alpha");
        assert!(
            run.contains(r#""duration_s":3"#) && again.contains(r#""duration_s":2"#),
            "{run}: {again}"
        );
    }

    /// A read that the replay held back until a suspend, and that the
    /// suspend ended, takes no place among the reads of its observation: the
    /// run resumes, reads twice and suspends again before its next read was
    /// due, and the replay holds back that read alone.
    #[tokio::test(start_paused = true)]
    async fn a_read_that_a_suspend_ended_before_its_start_takes_no_place_among_the_reads() {
        let (reply, _resumed) = oneshot::channel();
        // The lane reads at the resume, at 11 s, wakes at 15 s for the read
        // due at 13 s, and would wake at 17 s for the read due at 15 s.
        let then = vec![
            (11, RunCommand::Resume { reply }),
            (16, RunCommand::Suspend),
            (21, RunCommand::Abort),
        ];
        let journal = journal_of_a_run_suspended_at(
            &with_again(polling("!again.found")),
            arm_waking_late_by(WAKES_LATE_S, vec![Answer::now(found())]),
            POLL_S + 1,
            then,
        )
        .await;
        assert_eq!(
            calls_of(&journal, "find").len(),
            5,
            "the check of the assumption at the start and at the resume, a read before the \
             first suspend and two after the resume: {journal}"
        );
        assert_eq!(calls_of(&journal, "home").len(), 2, "{journal}");
        let outcome = replay(&journal).unwrap();
        assert!(outcome.same, "{outcome:#?}");
    }

    /// `journal` with `change` made to the record of each of its commands.
    fn with_its_commands_changed(journal: &str, change: impl Fn(&mut Record)) -> String {
        journal
            .lines()
            .map(|line| {
                let mut record: Record = serde_json::from_str(line).unwrap();
                if record.kind == journal::COMMAND {
                    change(&mut record);
                }
                format!("{}\n", serde_json::to_string(&record).unwrap())
            })
            .collect()
    }

    /// `journal` whose commands hold no reads of the run.
    fn without_the_reads_of_its_commands(journal: &str) -> String {
        with_its_commands_changed(journal, |record| {
            record.body.as_object_mut().unwrap().remove("observed");
        })
    }

    /// `journal` with the run time of its last suspend `seconds` earlier, as
    /// a clock that ticks gives one run time to what came within one tick.
    fn with_its_last_suspend_earlier_by(journal: &str, seconds: u64) -> String {
        let is_a_suspend = |record: &Record| {
            record.kind == journal::COMMAND && record.body["command"] == "suspend"
        };
        let last = journal
            .lines()
            .rev()
            .map(|line| serde_json::from_str::<Record>(line).unwrap())
            .find(is_a_suspend)
            .unwrap()
            .seq;
        with_its_commands_changed(journal, |record| {
            if record.seq == last {
                record.run_ns -= Duration::from_secs(seconds).as_nanos() as u64;
            }
        })
    }

    /// A suspend with the run time at which a read was due replays on the
    /// side of the read that it took in the run: before a read that the run
    /// did not start, and after a read that it started.
    #[tokio::test(start_paused = true)]
    async fn a_suspend_at_the_run_time_of_a_due_read_replays_on_its_side_of_that_read() {
        let before = journal_of_a_suspend_before_a_due_read().await;
        let outcome = replay(&with_its_last_suspend_earlier_by(&before, 1)).unwrap();
        assert!(outcome.same, "{outcome:#?}");

        let after = journal_of_a_suspend_after_a_due_read().await;
        let at_the_due_time = with_its_last_suspend_earlier_by(&after, WAKES_LATE_S + 1);
        let outcome = replay(&at_the_due_time).unwrap();
        assert!(outcome.same, "{outcome:#?}");
    }

    /// Two commands with one run time and a read that the run started between
    /// them: alerts came once the read was due, the lane then sent the read,
    /// and a suspend dropped it in flight. The replay holds the read back
    /// until the alerts, and the suspend until the read, so it sends the read
    /// and drops it too.
    #[tokio::test(start_paused = true)]
    async fn a_read_between_two_commands_of_one_run_time_replays_between_them() {
        let finds = vec![
            Answer::now(found()),
            Answer::now(found()),
            Answer::after(2, found()),
        ];
        let alerts = RunCommand::Alerts {
            role: name("alpha"),
            source: "test".to_owned(),
            standing: Vec::new(),
        };
        let commands = Commands {
            later: vec![
                (POLL_S + 1, alerts),
                (POLL_S + WAKES_LATE_S + 1, RunCommand::Suspend),
                (10, RunCommand::Abort),
            ],
            ..Commands::default()
        };
        let journal = journal_of_a_run_of(
            &with_again(polling("!again.found")),
            arm_waking_late_by(WAKES_LATE_S, finds),
            Attendance::Attended,
            commands,
            |_| false,
        )
        .await;
        let finds = calls_of(&journal, "find");
        assert_eq!(finds.len(), 3, "{journal}");
        assert!(finds[2].contains(r#""end":null"#), "{journal}");
        let at_the_alerts = with_its_last_suspend_earlier_by(&journal, WAKES_LATE_S);
        let outcome = replay(&at_the_alerts).unwrap();
        assert!(outcome.same, "{outcome:#?}");
    }

    /// A resume and a suspend with one run time, and the reads that the run
    /// started between them: the check of the assumption and the first read
    /// of the wait. The replay gives the suspend once it started those
    /// reads, so its run suspends again where the run did.
    #[tokio::test(start_paused = true)]
    async fn the_reads_after_a_resume_replay_before_a_suspend_of_its_run_time() {
        let (reply, _resumed) = oneshot::channel();
        // The lane reads at the resume, at 11 s, and would wake at 15 s for
        // the read due at 13 s.
        let then = vec![
            (11, RunCommand::Resume { reply }),
            (14, RunCommand::Suspend),
            (21, RunCommand::Abort),
        ];
        let journal = journal_of_a_run_suspended_at(
            &with_again(polling("!again.found")),
            arm_waking_late_by(WAKES_LATE_S, vec![Answer::now(found())]),
            POLL_S + 1,
            then,
        )
        .await;
        assert_eq!(
            calls_of(&journal, "find").len(),
            4,
            "the check of the assumption and a read of the wait, at the start and at the \
             resume: {journal}"
        );
        assert_eq!(calls_of(&journal, "home").len(), 2, "{journal}");
        let at_the_resume = with_its_last_suspend_earlier_by(&journal, 3);
        let outcome = replay(&at_the_resume).unwrap();
        assert!(outcome.same, "{outcome:#?}");
    }

    /// The lane of a run that wakes late takes the end of its step before
    /// the tick of the invariant of the step, which was due before that end.
    /// The lane of the replay wakes on time and reads the topic of the
    /// invariant at that tick, a read that the run did not make. The replay
    /// holds no read of a topic back, so its lane goes on to the next step
    /// before the suspend, as the lane of the run did.
    #[tokio::test(start_paused = true)]
    async fn a_read_of_a_topic_that_its_run_did_not_make_holds_no_replay_back() {
        let mut resting = rest("rest");
        resting["invariant"] = json!("!state.busy");
        let wait = json!({ "id": "idle", "wait_until": "!again.found", "poll_s": POLL_S, "timeout_s": 60 });
        let tree = json!({ "id": "both", "sequence": [resting, wait] });
        // The tick of the invariant is due once the poll of the plan passed,
        // before the end of the rest at 2 s, and the lane wakes for it after.
        let at_home = || json!({ "at_home": true });
        let scripted = ScriptedHost::new()
            .answer("find", vec![Answer::now(found())])
            .answer(
                "home",
                vec![Answer::after(2, at_home()), Answer::now(at_home())],
            )
            .publishes_at(0, "state", json!({ "busy": false, "holding": false }))
            .waking_late_by(Duration::from_secs(WAKES_LATE_S));
        let journal = journal_of_a_run_suspended_at(
            &with_the_state(with_again(one_arm("alpha", tree, home()))),
            scripted,
            3,
            vec![(10, RunCommand::Abort)],
        )
        .await;
        let reads = journal
            .lines()
            .filter(|line| line.contains(r#""type":"read""#))
            .count();
        assert_eq!(reads, 1, "at the start of the rest alone: {journal}");
        assert_eq!(
            calls_of(&journal, "find").len(),
            2,
            "the check of the assumption and the first read of the wait: {journal}"
        );
        let outcome = replay(&journal).unwrap();
        assert!(outcome.same, "{outcome:#?}");
    }

    /// A journal whose commands hold no reads of the run replays each command
    /// at its run time and holds no read back: the read that its run sent
    /// before the suspend replays the same, and the read that the suspend
    /// came before replays at the time it was due.
    #[tokio::test(start_paused = true)]
    async fn a_journal_whose_commands_hold_no_reads_replays_each_at_its_run_time() {
        let journal = journal_of_a_suspend_after_a_due_read().await;
        let bare = without_the_reads_of_its_commands(&journal);
        assert_ne!(bare, journal);
        let outcome = replay(&bare).unwrap();
        assert!(outcome.same, "{outcome:#?}");

        let journal = journal_of_a_suspend_before_a_due_read().await;
        let outcome = replay(&without_the_reads_of_its_commands(&journal)).unwrap();
        let (at, run, again) = difference_of(&outcome);
        assert_eq!(at, "the calls of alpha");
        assert!(
            run.contains(".home ") && again.contains(".find "),
            "{run}: {again}"
        );
    }

    /// Whenever two suspends come around the reads of a wait, however late
    /// its lane wakes for a read and however long a read takes, the journal
    /// of the run replays to its decisions. The lane acts at even seconds of
    /// the run up to its resume, which comes at an odd one, and at odd
    /// seconds from there; the first suspend comes at an odd second, and the
    /// second suspend and the abort at even ones, so each command comes at
    /// an instant at which the lane does nothing, and the run takes one order.
    #[hegel::test]
    fn the_journal_of_suspends_around_the_reads_of_a_wait_replays_to_its_decisions(
        tc: hegel::TestCase,
    ) {
        use hegel::generators as gs;
        let up_to = |max: u64| tc.draw(gs::integers::<u64>().max_value(max));
        let late_s = 2 * up_to(2);
        let read_takes_s = 2 * up_to(2);
        let first_suspend_s = 2 * up_to(4) + 1;
        let resume_s = first_suspend_s + 2 * up_to(2) + 2;
        let second_suspend_s = resume_s + 2 * up_to(5) + 1;
        let (reply, _resumed) = oneshot::channel();
        let then = vec![
            (resume_s, RunCommand::Resume { reply }),
            (second_suspend_s, RunCommand::Suspend),
            (second_suspend_s + 2, RunCommand::Abort),
        ];
        let finds = vec![Answer::now(found()), Answer::after(read_takes_s, found())];
        // The clock of the arm starts with the clock of the runtime, so the
        // times of the run are whole seconds.
        let journal = paused_runtime().block_on(async {
            journal_of_a_run_suspended_at(
                &with_again(polling("!again.found")),
                arm_waking_late_by(late_s, finds),
                first_suspend_s,
                then,
            )
            .await
        });
        let outcome = replay(&journal).unwrap();
        assert!(outcome.same, "{outcome:#?}");
    }

    /// `alpha` waiting until `state` is not busy, with the topic `state` of a
    /// max_age of 600 s, and beside it `beta` when `two` says.
    fn waiting_for_the_state(two: bool) -> Json {
        let wait = json!({ "id": "idle", "wait_until": "!state.busy", "timeout_s": 20 });
        let mut value = one_arm("alpha", wait.clone(), json!([]));
        if two {
            value = with_beta(value, wait);
        }
        with_the_state(value)
    }

    /// `value` with the topic `state` of a max_age of 600 s beside its own
    /// observations.
    fn with_the_state(mut value: Json) -> Json {
        value["observations"]["state"] =
            json!({ "topic": "arm.state", "role": "alpha", "max_age_s": 600 });
        value
    }

    /// A topic that gives its first message 2 s after the run starts: a read
    /// before it waits for it, in the run and in its replay.
    fn first_state_at_two_seconds() -> ScriptedHost {
        ScriptedHost::new()
            .answer("find", vec![Answer::now(found())])
            .publishes_at(2, "state", json!({ "busy": false, "holding": false }))
    }

    /// A read before the first message of a topic replays as it ran: it waits
    /// for that message, which comes at its run time.
    #[tokio::test(start_paused = true)]
    async fn a_read_before_the_first_message_of_a_topic_replays_waiting_for_it() {
        let journal = journal_unattended(
            &waiting_for_the_state(false),
            first_state_at_two_seconds(),
            Commands::default(),
        )
        .await;
        let outcome = replay(&journal).unwrap();
        assert!(outcome.same, "{outcome:#?}");
    }

    /// Two lanes that read a topic before its first message, each at its own
    /// instant on a clock that moves at each reading, both wait for it, in
    /// the run and in its replay, though the read of the other lane comes
    /// first in the journal.
    #[tokio::test(start_paused = true)]
    async fn two_lanes_that_wait_for_the_first_message_of_a_topic_replay_waiting() {
        let journal = journal_unattended(
            &waiting_for_the_state(true),
            first_state_at_two_seconds().moving_at_each_reading(),
            Commands::default(),
        )
        .await;
        let reads = journal
            .lines()
            .filter(|line| line.contains(r#""type":"read""#))
            .count();
        assert_eq!(
            reads, 4,
            "each lane reads on its own, before and at the message: {journal}"
        );
        let outcome = replay(&journal).unwrap();
        assert!(outcome.same, "{outcome:#?}");
    }

    /// An abort that comes while one lease opens and another closes replays as
    /// it ran: the journal keeps the run time of each answer of the daemon.
    #[tokio::test(start_paused = true)]
    async fn the_answers_of_the_daemon_to_leases_replay_at_their_run_time() {
        let value = with_beta(
            one_arm("alpha", rest("rest"), json!([])),
            json!({ "id": "look", "timeout_s": 30, "call": { "member": "arm.find", "args": { "description": "block" } } }),
        );
        let late_failure = Answer {
            after: Duration::from_secs(3),
            ..Answer::failing("unreachable")
        };
        let scripted = ScriptedHost::new()
            .answer("find", vec![Answer::now(found()), late_failure])
            .answer("home", vec![Answer::failing("unreachable")])
            .opens_leases_after(Duration::from_secs(5))
            .closes_leases_after(Duration::from_secs(5));
        let commands = Commands {
            queued: Vec::new(),
            later: vec![(6, RunCommand::Abort)],
            trial: None,
        };
        let journal =
            journal_of_a_run_of(&value, scripted, Attendance::Attended, commands, |_| false).await;
        let outcome = replay(&journal).unwrap();
        assert!(outcome.same, "{outcome:#?}");
    }

    /// The journal of a run that reads a watch parameter before its
    /// assumptions replays to its decisions, the event `uncovered` included.
    #[tokio::test(start_paused = true)]
    async fn the_journal_of_a_run_that_watches_replays_to_its_decisions() {
        let value = picking();
        let workflow = Workflow::parse(&value.to_string()).unwrap();
        let mut settings = settings_of(&workflow);
        settings.watch = serde_json::from_value(
            json!({ "loose": { "unit": "items", "observation": "target.count" } }),
        )
        .unwrap();
        let scripted = ScriptedHost::new()
            .answer("find", vec![Answer::now(found())])
            .answer(
                "grab",
                vec![Answer::now(json!({ "success": true, "item_id": "b1" }))],
            )
            .answer("home", vec![Answer::now(json!({ "at_home": true }))]);
        let text =
            journal_of_a_run_by(&value, scripted, settings, Commands::default(), |_| false).await;
        assert!(text.contains("\"uncovered\""), "{text}");
        let outcome = replay(&text).unwrap();
        assert!(outcome.same, "{}", outcome.difference);
    }

    /// The journal of a run whose grab reports its stages holds each report
    /// with its sentence and its feedback message, and its replay, whose
    /// goals give no feedback, finds no difference.
    #[tokio::test(start_paused = true)]
    async fn the_journal_keeps_each_report_and_its_replay_is_the_same() {
        let reaching = json!({ "stage": "reach", "activity": "The robot moves its hand above the block", "number": 0, "maximum": 0 });
        let looking = json!({ "stage": "look", "activity": "The robot looks at the block (1 of 5)", "number": 1, "maximum": 5 });
        let scripted = ScriptedHost::new()
            .answer("find", vec![Answer::now(found())])
            .answer(
                "grab",
                vec![
                    Answer::after(4, json!({ "success": true, "item_id": "b1" }))
                        .with_feedback(vec![(1, reaching.clone()), (3, looking.clone())]),
                ],
            )
            .answer("home", vec![Answer::now(json!({ "at_home": true }))]);
        let journal = journal_of_a_run_of(
            &picking(),
            scripted,
            Attendance::Attended,
            Commands::default(),
            |_| false,
        )
        .await;
        let reports: Vec<Record> = journal
            .lines()
            .map(|line| serde_json::from_str::<Record>(line).unwrap())
            .filter(|record| {
                record.kind == journal::EVENT && record.body["event"] == "step_reports"
            })
            .collect();
        let bodies: Vec<(Json, Json, Json)> = reports
            .iter()
            .map(|record| {
                (
                    record.body["step"].clone(),
                    record.body["message"].clone(),
                    record.body["details"].clone(),
                )
            })
            .collect();
        assert_eq!(
            bodies,
            [
                (json!("alpha.grab"), reaching["activity"].clone(), reaching),
                (json!("alpha.grab"), looking["activity"].clone(), looking),
            ]
        );
        let outcome = replay(&journal).unwrap();
        assert!(outcome.same, "{}", outcome.difference);
    }

    /// The journal of a run of a trial, whose checks wait for the judgement
    /// of the operator, replays to its decisions with the judgement at its
    /// run time.
    #[tokio::test(start_paused = true)]
    async fn the_journal_of_a_run_of_a_trial_replays_with_the_judgement_of_its_checks() {
        let scripted = ScriptedHost::new()
            .answer("find", vec![Answer::now(found())])
            .answer(
                "grab",
                vec![Answer::now(json!({ "success": true, "item_id": "b1" }))],
            )
            .answer("home", vec![Answer::now(json!({ "at_home": true }))]);
        let commands = Commands {
            later: vec![(
                4,
                RunCommand::JudgeChecks {
                    judged: ChecksJudged::Starts,
                },
            )],
            trial: Some("t1"),
            ..Commands::default()
        };
        let text = journal_of(scripted, Attendance::Unattended, commands, |_| false).await;
        assert!(text.contains("\"checks_to_judge\""), "{text}");
        assert!(text.contains("\"judge_checks\""), "{text}");
        let outcome = replay(&text).unwrap();
        assert!(outcome.same, "{}", outcome.difference);
        assert!(outcome.decisions > 2, "{}", outcome.decisions);
    }
}
