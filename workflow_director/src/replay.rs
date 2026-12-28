//! The record of a run's inputs and its replay. The engine of a run takes
//! its inputs from the [`Recorded`] host one at a time: the end of a call,
//! the wake of a wait, an answer of the daemon to an open or a close of a
//! lease, the answer of a halt check, a command. The host gives the engine
//! an input once the engine waits, moves the run clock of the engine to the
//! run time of that input and writes it to the journal, so the journal holds
//! the inputs in the order the engine took them, and each time the engine
//! reads is the run time of a record. The journal also holds each topic
//! read and the plan's inputs. A replay rebuilds the plan from the journal
//! and drives the engine again with each input in the order of the journal,
//! on a clock that the records move, and compares the decisions of each
//! lane: the calls it sends, the halt checks it asks and the events it
//! gives.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::future::{Future, poll_fn};
use std::pin::{Pin, pin};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::task::{Context, Poll, Wake, Waker, ready};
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
use crate::engine::host::{CallEnd, Event, Feedback, Host, Joining};
use crate::engine::plan::{Plan, Target, TopicKey, Watch};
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
}

/// The record of the plan of a run: its inputs, the run clock and wall time
/// when its engine started, and whether the journal keeps the order of its
/// inputs: each input that the engine took, the wake of each wait among
/// them, in the order the engine took them. A journal that keeps no order
/// holds no wake, and its replay gives each input at its run time.
#[derive(Serialize, Deserialize)]
struct PlannedRecord {
    #[serde(flatten)]
    plan: Planned,
    run_ns: u64,
    wall_ns: u64,
    #[serde(default)]
    in_order: bool,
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

/// The record of an ask of the engine that waits for its answer. The
/// journal gets it when the ask ends: with its answer, or with none when the
/// engine drops the ask before it takes one.
struct AskRecord<'r, 'a, H: Host, R: Serialize> {
    recorded: &'r Recorded<'a, H>,
    kind: &'static str,
    body: R,
}

impl<H: Host, R: Serialize> Drop for AskRecord<'_, '_, H, R> {
    fn drop(&mut self) {
        self.recorded.write(self.kind, json!(self.body));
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

/// A wait of a run that woke: the wait `wait` among the waits that `role`
/// started, from 0, and what it waited for. The waits of the run, with no
/// lane of their own, count under the empty role. The run time of its record
/// is when the engine took the wake.
#[derive(Serialize, Deserialize)]
struct WakeRecord {
    role: String,
    wait: u64,
    #[serde(flatten)]
    waited_for: WaitedFor,
}

/// What a wait of a run waited for.
#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum WaitedFor {
    /// A run time.
    Until(u64),
    /// The first message of a topic.
    Message {
        instance: String,
        contract: String,
        member: String,
    },
}

/// What the daemon answered to an open or a close of the lease of `robot`:
/// the ask `ask` among the asks of the run for that lease, from 0. The run
/// time of its record is when the engine took the answer. An ask that the
/// engine dropped before its answer has no record. A record with no `ask`,
/// in a journal that keeps no order of its inputs, is the next of its robot.
#[derive(Serialize, Deserialize)]
struct LeaseRecord {
    robot: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    ask: Option<u64>,
    open: bool,
    refusal: Option<String>,
}

/// What `fleet.check_move` answered for the producer of a goal of `role`
/// that another client cancelled, whether the stack is halted: the check
/// `ask` among the halt checks of the role, from 0. The run time of its
/// record is when the engine took the answer. A check with no answer is one
/// that the engine dropped at the run time of its record. A record with no
/// `ask`, in a journal that keeps no order of its inputs, is the next of its
/// role.
#[derive(Serialize, Deserialize)]
struct HaltCheckRecord {
    role: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    ask: Option<u64>,
    halted: Option<bool>,
}

/// A step of the read `nth` of `name` in the run, which joined another
/// reader's read in flight, in a journal that keeps no order of its inputs;
/// the run time of its record is when it came. A later record of one read
/// replaces an earlier one.
#[derive(Deserialize)]
struct SharedRecord {
    name: Name,
    nth: u64,
    join: Join,
}

/// How a read that joined another reader's read in flight went on.
#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Join {
    /// It waited for the answer of that read.
    Waits,
    /// It took the answer.
    Took(Result<Json, Failure>),
    /// The read it joined was dropped, and it read itself.
    ReadsItself,
}

/// A command to a run as its journal keeps it: `queued` when it came before
/// the engine started, which takes it before its first step.
#[derive(Serialize, Deserialize)]
struct CommandEntry {
    queued: bool,
    #[serde(flatten)]
    command: CommandRecord,
}

/// A command to a run, as its journal keeps it.
#[derive(Serialize, Deserialize)]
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

/// How many asks of one kind each of their owners made.
#[derive(Default)]
struct Counts(BTreeMap<String, u64>);

/// Why a lock of a recorder is never poisoned.
const NO_PANIC: &str = "no recorder panics";

impl Counts {
    /// The place of the next ask of `owner` among its asks, from 0.
    fn next(&mut self, owner: &str) -> u64 {
        let count = self.0.entry(owner.to_owned()).or_insert(0);
        *count += 1;
        *count - 1
    }
}

/// The turn of the engine of a run to take an input. An input takes the
/// turn, and the turn is free again once the engine waits: the engine then
/// did all that follows from that input. So the engine takes its inputs one
/// at a time, and what it does follows from their order alone.
struct Turns(Mutex<Turn>);

struct Turn {
    /// Whether the start of the engine or an input holds the turn.
    taken: bool,
    /// What waits for the turn.
    waiting: Vec<Waker>,
}

impl Turns {
    /// The turn that the start of the engine holds.
    fn new() -> Turns {
        Turns(Mutex::new(Turn {
            taken: true,
            waiting: Vec::new(),
        }))
    }

    /// Takes the turn when it is free; else the task of `cx` wakes once it
    /// is.
    fn take(&self, cx: &Context<'_>) -> bool {
        let mut turn = self.0.lock().expect("no taker of the turn panics");
        if !turn.taken {
            turn.taken = true;
            return true;
        }
        if !turn.waiting.iter().any(|waker| waker.will_wake(cx.waker())) {
            turn.waiting.push(cx.waker().clone());
        }
        false
    }

    /// Frees the turn, and wakes what waits for it.
    fn free(&self) {
        let waiting = {
            let mut turn = self.0.lock().expect("no taker of the turn panics");
            turn.taken = false;
            std::mem::take(&mut turn.waiting)
        };
        waiting.into_iter().for_each(Waker::wake);
    }
}

/// The waker of an engine that a driver polls: it keeps whether the engine
/// was woken, and wakes the task of the driver when the driver has one.
#[derive(Default)]
struct Woken {
    woke: AtomicBool,
    task: Mutex<Option<Waker>>,
}

/// How a poll of an engine ended.
enum Polled<T> {
    /// The engine ended.
    Ended(T),
    /// The engine was woken while it was polled: it has more to do.
    Goes,
    /// The engine waits for an input.
    Waits,
}

impl Woken {
    /// Polls `engine` once.
    fn poll<F: Future>(self: &Arc<Self>, engine: Pin<&mut F>) -> Polled<F::Output> {
        self.woke.store(false, Ordering::SeqCst);
        let waker = Waker::from(Arc::clone(self));
        match engine.poll(&mut Context::from_waker(&waker)) {
            Poll::Ready(output) => Polled::Ended(output),
            Poll::Pending if self.woke.load(Ordering::SeqCst) => Polled::Goes,
            Poll::Pending => Polled::Waits,
        }
    }
}

impl Wake for Woken {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.woke.store(true, Ordering::SeqCst);
        let task = self.task.lock().expect("no waker panics").clone();
        if let Some(task) = task {
            task.wake();
        }
    }
}

/// The recorder of the run `run`: it drives the engine of the run on
/// `inner`, gives the engine its inputs one at a time ([`Turns`]) and writes
/// each to the journal of the run.
pub struct Recorded<'a, H: Host> {
    pub inner: H,
    journals: &'a Journals,
    run: String,
    /// The calls each role has sent.
    sent: Mutex<Counts>,
    /// The waits each role has started.
    waits: Mutex<Counts>,
    /// The asks made for the lease of each robot.
    leases: Mutex<Counts>,
    /// The halt checks of each role.
    halt_checks: Mutex<Counts>,
    /// The run clock of the engine: the run time of the last input it took,
    /// and of the start of the recorder before the first.
    now: AtomicU64,
    turns: Turns,
    /// The waker of the engine while it is driven.
    engine: Arc<Woken>,
}

impl<'a, H: Host> Recorded<'a, H> {
    pub fn new(inner: H, journals: &'a Journals, run: &str) -> Recorded<'a, H> {
        let now = AtomicU64::new(inner.now());
        Recorded {
            inner,
            journals,
            run: run.to_owned(),
            sent: Mutex::default(),
            waits: Mutex::default(),
            leases: Mutex::default(),
            halt_checks: Mutex::default(),
            now,
            turns: Turns::new(),
            engine: Arc::default(),
        }
    }

    /// The run clock of the engine of the run.
    pub fn now(&self) -> u64 {
        self.now.load(Ordering::SeqCst)
    }

    /// Writes `plan`, the inputs of the plan of the run, to the journal,
    /// with the run clock and wall time at which the engine starts.
    pub fn planned(&self, plan: Planned) {
        let record = PlannedRecord {
            plan,
            run_ns: self.now(),
            wall_ns: self.inner.wall_now(),
            in_order: true,
        };
        self.write(journal::PLANNED, json!(record));
    }

    /// Writes `command`, which came before the engine started and waits for
    /// it, to the journal; its caller then passes it to the engine.
    pub fn queued(&self, command: &RunCommand) {
        self.write_command(true, command);
    }

    /// Gives `command` the turn of the engine once the engine waits, and
    /// writes it to the journal at the run time of now; its caller then
    /// passes it to the engine.
    pub async fn command(&self, command: &RunCommand) {
        self.taken(std::future::ready(())).await;
        self.write_command(false, command);
        // The engine frees the turn at its next poll, whether or not it
        // reads its commands now.
        self.engine.wake_by_ref();
    }

    fn write_command(&self, queued: bool, command: &RunCommand) {
        let entry = CommandEntry {
            queued,
            command: CommandRecord::of(command),
        };
        self.write(journal::COMMAND, json!(entry));
    }

    /// Drives the engine of the run on this host to the end of the run
    /// ([`engine::drive`]), from the run time of its plan record. The turn
    /// is free at each poll in which the engine did not wake itself.
    pub async fn drive(
        &self,
        plan: &Plan,
        base: ResultBase,
        commands: mpsc::UnboundedReceiver<RunCommand>,
        phase: watch::Sender<Phase>,
    ) -> RunResult {
        let host = InTurns(self);
        let mut engine = pin!(engine::drive(
            plan,
            &host,
            base,
            commands,
            phase,
            self.now()
        ));
        poll_fn(|cx| {
            *self.engine.task.lock().expect("no waker panics") = Some(cx.waker().clone());
            match self.engine.poll(engine.as_mut()) {
                Polled::Ended(result) => Poll::Ready(result),
                Polled::Goes => Poll::Pending,
                Polled::Waits => {
                    self.turns.free();
                    Poll::Pending
                }
            }
        })
        .await
    }

    /// The output of `input` as the next input of the engine: `input` goes
    /// on at each poll, its output waits for the turn, and the run clock of
    /// the engine then moves to the run time of now. `input` lives on the
    /// heap, so an ask of the engine is a small future whatever the size of
    /// the future of its host.
    fn taken<'r, T: Send + 'r>(
        &'r self,
        input: impl Future<Output = T> + Send + 'r,
    ) -> impl Future<Output = T> + Send + 'r {
        let mut input = Box::pin(input);
        let mut came = None;
        poll_fn(move |cx| {
            let output = match came.take() {
                Some(output) => output,
                None => ready!(input.as_mut().poll(cx)),
            };
            if !self.turns.take(cx) {
                came = Some(output);
                return Poll::Pending;
            }
            self.now.fetch_max(self.inner.now(), Ordering::SeqCst);
            Poll::Ready(output)
        })
    }

    /// Writes a record at the run clock of the engine.
    fn write(&self, kind: &str, body: Json) {
        if let Err(error) = self.journals.append(&self.run, self.now(), kind, body) {
            tracing::error!("the journal of {} lost a record: {error}", self.run);
        }
    }
}

/// The host of the engine of a recorded run: the host of its recorder, with
/// each input in its turn and the run clock of the recorder.
struct InTurns<'r, 'a, H: Host>(&'r Recorded<'a, H>);

impl<H: Host> Host for InTurns<'_, '_, H> {
    fn now(&self) -> u64 {
        self.0.now()
    }

    fn wall_now(&self) -> u64 {
        self.0.inner.wall_now()
    }

    async fn until(&self, role: &str, at: u64) {
        let recorded = self.0;
        let wait = recorded.waits.lock().expect(NO_PANIC).next(role);
        recorded.taken(recorded.inner.until(role, at)).await;
        let record = WakeRecord {
            role: role.to_owned(),
            wait,
            waited_for: WaitedFor::Until(at),
        };
        recorded.write(journal::WAKE, json!(record));
    }

    async fn call(
        &self,
        target: &Target,
        request: Json,
        cancel: CancellationToken,
        feedback: Option<Feedback<'_>>,
    ) -> CallEnd {
        let recorded = self.0;
        let role = target.role.to_string();
        let index = recorded.sent.lock().expect(NO_PANIC).next(&role);
        let mut record = AskRecord {
            recorded,
            kind: journal::CALL,
            body: CallRecord {
                index,
                role,
                contract: target.contract.clone(),
                member: target.member.to_string(),
                instance: target.producer.instance_id.clone(),
                request: request.clone(),
                end: None,
            },
        };
        let end = recorded
            .taken(recorded.inner.call(target, request, cancel, feedback))
            .await;
        record.body.end = Some(end.clone());
        end
    }

    fn latest(&self, target: &Target) -> Option<(Json, u64)> {
        let latest = self.0.inner.latest(target);
        let record = ReadRecord {
            instance: target.producer.instance_id.clone(),
            contract: target.contract.clone(),
            member: target.member.to_string(),
            latest: latest.clone(),
            read_ns: self.0.now(),
        };
        self.0.write(journal::READ, json!(record));
        latest
    }

    async fn message_arrives(&self, target: &Target) {
        let recorded = self.0;
        let wait = recorded.waits.lock().expect(NO_PANIC).next("");
        recorded.taken(recorded.inner.message_arrives(target)).await;
        let record = WakeRecord {
            role: String::new(),
            wait,
            waited_for: WaitedFor::Message {
                instance: target.producer.instance_id.clone(),
                contract: target.contract.clone(),
                member: target.member.to_string(),
            },
        };
        recorded.write(journal::WAKE, json!(record));
    }

    async fn joining(&self, name: &Name, nth: u64) -> Joining {
        self.0.inner.joining(name, nth).await
    }

    async fn stack_halted(&self, target: &Target) -> bool {
        let recorded = self.0;
        let role = target.role.to_string();
        let ask = recorded.halt_checks.lock().expect(NO_PANIC).next(&role);
        let mut record = AskRecord {
            recorded,
            kind: journal::HALT_CHECK,
            body: HaltCheckRecord {
                role,
                ask: Some(ask),
                halted: None,
            },
        };
        let halted = recorded.taken(recorded.inner.stack_halted(target)).await;
        record.body.halted = Some(halted);
        halted
    }

    async fn set_lease_open(&self, robot: &RobotName, open: bool) -> Result<(), String> {
        let recorded = self.0;
        let ask = recorded.leases.lock().expect(NO_PANIC).next(robot.as_str());
        let answer = recorded
            .taken(recorded.inner.set_lease_open(robot, open))
            .await;
        let record = LeaseRecord {
            robot: robot.to_string(),
            ask: Some(ask),
            open,
            refusal: answer.clone().err(),
        };
        recorded.write(journal::LEASE, json!(record));
        answer
    }

    fn event(&self, event: Event) {
        self.0.inner.event(event)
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

/// An input that the engine of a run waits for: the end of the call `index`
/// of a role, the wake of the wait `wait` of a role, the answer to the ask
/// `nth` for the lease of a robot or of the halt check of a role, or the
/// step of the read `nth` of an observation that joined another reader's
/// read. Each counts from 0 among its kind for its owner.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Input {
    CallEnd { role: String, index: u64 },
    Wake { role: String, wait: u64 },
    Lease { robot: String, nth: u64 },
    HaltCheck { role: String, nth: u64 },
    Join { name: Name, nth: u64 },
}

/// What the engine of a run took once it had started.
enum Taken {
    Input(Input),
    Command(CommandRecord),
}

/// The order in which a replay gives the engine the inputs of its journal.
enum Schedule {
    /// Each input that the engine of the run took, in the order of the
    /// journal, with the run time of its record.
    InOrder(VecDeque<(u64, Taken)>),
    /// The schedule of a journal that keeps no order of its inputs: each
    /// input that the engine waits for at its run time and each wait at the
    /// time it waits for, while the journal lasts, up to `last_ns`, and each
    /// command of `commands` at its run time, after the inputs of that time.
    ByTime {
        commands: VecDeque<(u64, CommandRecord)>,
        last_ns: u64,
    },
}

impl Schedule {
    /// Gives the engine, which waits, its next input; `false` when the
    /// journal holds no input that the engine can take. An input of a
    /// journal in order that the engine does not wait for is passed over:
    /// the replay left the path of its run.
    fn give_next(&mut self, host: &ReplayHost, engine: &mpsc::UnboundedSender<RunCommand>) -> bool {
        let command = match self {
            Schedule::InOrder(taken) => loop {
                match taken.pop_front() {
                    None => return false,
                    Some((run_ns, Taken::Input(input))) if host.give(&input, run_ns) => {
                        return true;
                    }
                    Some((_, Taken::Input(_))) => {}
                    Some((run_ns, Taken::Command(command))) => break (run_ns, command),
                }
            },
            Schedule::ByTime { commands, last_ns } => {
                let command_at = commands.front().map(|(run_ns, _)| *run_ns);
                if let Some((due, input)) = host.first_due(*last_ns)
                    && command_at.is_none_or(|run_ns| due <= run_ns)
                {
                    return host.give(&input, due);
                }
                match commands.pop_front() {
                    Some(command) => command,
                    None => return false,
                }
            }
        };
        let (run_ns, command) = command;
        host.state().move_to(run_ns);
        // An engine that ended its reading of commands takes no more.
        let _ = engine.send(command.command());
        true
    }
}

/// The answers of one kind that a journal holds, each by its owner and its
/// place among the asks of that owner, with the run time it came.
type Answered<T> = BTreeMap<(String, u64), (u64, T)>;

/// The recorded reads of each topic.
type Reads = BTreeMap<TopicKey, VecDeque<ReadRecord>>;

/// What a journal holds of the answers that its run got: the calls of each
/// role, the reads of each topic, the answers to the opens and closes of the
/// lease of each robot, the answers of the halt checks of each role, and,
/// in a journal that keeps no order of its inputs, how each read that joined
/// another reader's read went on last, by its observation and its place
/// among the reads of it.
#[derive(Default)]
struct Answers {
    calls: Answered<CallRecord>,
    reads: Reads,
    leases: Answered<Result<(), String>>,
    halt_checks: Answered<Option<bool>>,
    joins: BTreeMap<(Name, u64), (u64, Join)>,
}

/// The journal of a run, read for its replay.
struct Recording {
    workflow: Workflow,
    /// Whether the run is a run of a trial.
    of_a_trial: bool,
    /// The validation of the bundle of the run, when it has one.
    validation: Option<Validation>,
    planned: PlannedRecord,
    answers: Answers,
    /// The commands that came before the engine started.
    queued: Vec<CommandRecord>,
    schedule: Schedule,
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
        let planned: PlannedRecord = body(planned)?;
        let mut answers = Answers::default();
        let mut queued = Vec::new();
        let mut taken = VecDeque::new();
        let mut decisions: Decisions = BTreeMap::new();
        let mut ending = None;
        let (mut leases, mut halt_checks) = (Counts::default(), Counts::default());
        for record in &records {
            let input = match record.kind.as_str() {
                journal::CALL => {
                    let call: CallRecord = body(record)?;
                    let (role, index) = (call.role.clone(), call.index);
                    let ended = call.end.is_some();
                    answers
                        .calls
                        .insert((role.clone(), index), (record.run_ns, call));
                    ended.then_some(Input::CallEnd { role, index })
                }
                journal::WAKE => {
                    let WakeRecord { role, wait, .. } = body(record)?;
                    Some(Input::Wake { role, wait })
                }
                journal::READ => {
                    let read: ReadRecord = body(record)?;
                    answers
                        .reads
                        .entry((
                            read.instance.clone(),
                            read.contract.clone(),
                            read.member.clone(),
                        ))
                        .or_default()
                        .push_back(read);
                    None
                }
                journal::LEASE => {
                    let lease: LeaseRecord = body(record)?;
                    let next = leases.next(&lease.robot);
                    let nth = lease.ask.unwrap_or(next);
                    let answer = lease.refusal.map_or(Ok(()), Err);
                    answers
                        .leases
                        .insert((lease.robot.clone(), nth), (record.run_ns, answer));
                    Some(Input::Lease {
                        robot: lease.robot,
                        nth,
                    })
                }
                journal::HALT_CHECK => {
                    let check: HaltCheckRecord = body(record)?;
                    let next = halt_checks.next(&check.role);
                    let nth = check.ask.unwrap_or(next);
                    let role = check.role;
                    decisions
                        .entry((role.clone(), Stream::HaltChecks))
                        .or_default()
                        .push(Decision::HaltCheck);
                    answers
                        .halt_checks
                        .insert((role.clone(), nth), (record.run_ns, check.halted));
                    check
                        .halted
                        .is_some()
                        .then_some(Input::HaltCheck { role, nth })
                }
                journal::SHARED => {
                    let shared: SharedRecord = body(record)?;
                    answers
                        .joins
                        .insert((shared.name, shared.nth), (record.run_ns, shared.join));
                    None
                }
                journal::COMMAND => {
                    let entry: CommandEntry = body(record)?;
                    match entry.queued {
                        true => queued.push(entry.command),
                        false => taken.push_back((record.run_ns, Taken::Command(entry.command))),
                    }
                    None
                }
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
                        decisions.entry((role, Stream::Events)).or_default().push(
                            Decision::Event {
                                kind: kind.name().to_owned(),
                                step: record.body["step"].as_str().unwrap_or_default().to_owned(),
                                failure_kind: record.body["failure_kind"]
                                    .as_str()
                                    .unwrap_or_default()
                                    .to_owned(),
                            },
                        );
                    }
                    None
                }
                journal::END => {
                    ending = serde_json::from_value(record.body["ending"].clone()).ok();
                    None
                }
                _ => None,
            };
            if let Some(input) = input {
                taken.push_back((record.run_ns, Taken::Input(input)));
            }
        }
        for ((role, _), (_, call)) in &answers.calls {
            decisions
                .entry((role.clone(), Stream::Calls))
                .or_default()
                .push(Decision::of_call(call));
        }
        let schedule = match planned.in_order {
            true => Schedule::InOrder(taken),
            false => Schedule::ByTime {
                commands: taken
                    .into_iter()
                    .filter_map(|(run_ns, taken)| match taken {
                        Taken::Command(command) => Some((run_ns, command)),
                        Taken::Input(_) => None,
                    })
                    .collect(),
                last_ns: records.iter().map(|r| r.run_ns).max().unwrap_or(0),
            },
        };
        Ok(Recording {
            workflow,
            of_a_trial: opened.body["trial"].is_string(),
            validation,
            planned,
            answers,
            queued,
            schedule,
            decisions,
            ending,
        })
    }
}

/// The host of a replay: each call, each wait, each ask for a lease and
/// each halt check of the engine waits until the replay gives it
/// ([`Schedule`]), and is answered as the journal says; a call that the
/// journal holds no answer of gets none. The run clock starts where the
/// run's started and moves to the run time of each input given.
struct ReplayHost {
    base_ns: u64,
    wall_base_ns: u64,
    /// Whether the journal keeps the order of its inputs.
    in_order: bool,
    state: Mutex<Replaying>,
}

/// The state of a replay.
struct Replaying {
    now: u64,
    answers: Answers,
    /// The calls each role has sent, and the waits each has started.
    sent: Counts,
    waits: Counts,
    /// The asks made for the lease of each robot, and the halt checks of
    /// each role.
    leases: Counts,
    halt_checks: Counts,
    /// The inputs the engine waits for.
    asked: BTreeMap<Input, Asked>,
    /// How many inputs the engine has asked for.
    asks: u64,
    /// The input that the replay gives to the engine now.
    given: Option<Input>,
    decisions: Decisions,
}

/// An input the engine waits for: the run time at which a journal that
/// keeps no order of its inputs gives it, its place among the inputs asked
/// for, and what wakes the engine for it.
struct Asked {
    due: u64,
    order: u64,
    waker: Waker,
}

/// The wait of the engine for an input, which ends when the engine drops
/// it.
struct Asking<'h> {
    host: &'h ReplayHost,
    input: Input,
}

impl Drop for Asking<'_> {
    fn drop(&mut self) {
        self.host.state().asked.remove(&self.input);
    }
}

impl Replaying {
    /// Moves the run clock to `run_ns`, when it is not there yet.
    fn move_to(&mut self, run_ns: u64) {
        self.now = self.now.max(run_ns);
    }

    fn decide(&mut self, role: &str, stream: Stream, decision: Decision) {
        self.decisions
            .entry((role.to_owned(), stream))
            .or_default()
            .push(decision);
    }
}

/// The place of the next ask of `owner` among its asks of one kind, and the
/// answer that the journal holds for it, with its run time.
fn next_answer<T>(
    asked: &mut Counts,
    answers: &mut Answered<T>,
    owner: &str,
) -> (u64, Option<(u64, T)>) {
    let nth = asked.next(owner);
    (nth, answers.remove(&(owner.to_owned(), nth)))
}

impl ReplayHost {
    /// The host of the replay of a run that started at `run_ns` and
    /// `wall_ns`, with the `answers` of its journal.
    fn new(run_ns: u64, wall_ns: u64, in_order: bool, answers: Answers) -> ReplayHost {
        ReplayHost {
            base_ns: run_ns,
            wall_base_ns: wall_ns,
            in_order,
            state: Mutex::new(Replaying {
                now: run_ns,
                answers,
                sent: Counts::default(),
                waits: Counts::default(),
                leases: Counts::default(),
                halt_checks: Counts::default(),
                asked: BTreeMap::new(),
                asks: 0,
                given: None,
                decisions: BTreeMap::new(),
            }),
        }
    }

    fn state(&self) -> MutexGuard<'_, Replaying> {
        self.state.lock().expect("no replay panics")
    }

    /// Resolves once the replay gives `input` to the engine; `due` is the
    /// run time at which a journal that keeps no order of its inputs gives
    /// it.
    async fn given(&self, input: Input, due: u64) {
        let asking = Asking { host: self, input };
        poll_fn(|cx| {
            let mut state = self.state();
            if state.given.as_ref() == Some(&asking.input) {
                state.given = None;
                return Poll::Ready(());
            }
            let state = &mut *state;
            match state.asked.get_mut(&asking.input) {
                Some(asked) => asked.waker.clone_from(cx.waker()),
                None => {
                    let asked = Asked {
                        due,
                        order: state.asks,
                        waker: cx.waker().clone(),
                    };
                    state.asked.insert(asking.input.clone(), asked);
                    state.asks += 1;
                }
            }
            Poll::Pending
        })
        .await
    }

    /// Gives `input` to the engine at `run_ns`, when the engine waits for
    /// it.
    fn give(&self, input: &Input, run_ns: u64) -> bool {
        let mut state = self.state();
        let Some(asked) = state.asked.remove(input) else {
            return false;
        };
        state.move_to(run_ns);
        state.given = Some(input.clone());
        asked.waker.wake();
        true
    }

    /// The input that the engine waits for whose run time comes first, no
    /// later than `last_ns`, with that time: the one asked for first among
    /// those of one time.
    fn first_due(&self, last_ns: u64) -> Option<(u64, Input)> {
        self.state()
            .asked
            .iter()
            .filter(|(_, asked)| asked.due <= last_ns)
            .min_by_key(|(_, asked)| (asked.due, asked.order))
            .map(|(input, asked)| (asked.due, input.clone()))
    }
}

impl Host for ReplayHost {
    fn now(&self) -> u64 {
        self.state().now
    }

    fn wall_now(&self) -> u64 {
        self.wall_base_ns + self.now().saturating_sub(self.base_ns)
    }

    async fn until(&self, role: &str, at: u64) {
        let wait = self.state().waits.next(role);
        let role = role.to_owned();
        self.given(Input::Wake { role, wait }, at).await
    }

    /// A replayed goal gives no feedback: its reports are not compared. A
    /// call that the journal holds no end of gets none: the engine dropped
    /// it when it ran, or the journal ends before its end.
    async fn call(
        &self,
        target: &Target,
        request: Json,
        _cancel: CancellationToken,
        _feedback: Option<Feedback<'_>>,
    ) -> CallEnd {
        let role = target.role.to_string();
        let (index, record) = {
            let state = &mut *self.state();
            state.decide(
                &role,
                Stream::Calls,
                Decision::Call {
                    contract: target.contract.clone(),
                    member: target.member.to_string(),
                    instance: target.producer.instance_id.clone(),
                    request,
                },
            );
            next_answer(&mut state.sent, &mut state.answers.calls, &role)
        };
        let Some((ended_at, CallRecord { end: Some(end), .. })) = record else {
            return std::future::pending().await;
        };
        self.given(Input::CallEnd { role, index }, ended_at).await;
        end
    }

    /// The message of the next recorded read, as old at the replay's own
    /// run time as it was at the run time of the read.
    fn latest(&self, target: &Target) -> Option<(Json, u64)> {
        let mut state = self.state();
        let queue = state.answers.reads.get_mut(&target.topic_key())?;
        let read = match queue.len() {
            0 => None,
            1 => queue.front().cloned(),
            _ => queue.pop_front(),
        }?;
        let (message, at) = read.latest?;
        let age = read.read_ns.saturating_sub(at);
        Some((message, state.now.saturating_sub(age)))
    }

    /// A wait of the run (the empty role), which a journal that keeps no
    /// order of its inputs ends at the run time the first message of the
    /// topic came: that of the first recorded read of it still to come that
    /// holds a message.
    async fn message_arrives(&self, target: &Target) {
        let (wait, arrived) = {
            let state = &mut *self.state();
            let arrived = state
                .answers
                .reads
                .get(&target.topic_key())
                .and_then(|reads| reads.iter().find_map(|read| read.latest.as_ref()))
                .map(|(_, at)| *at);
            (state.waits.next(""), arrived)
        };
        let role = String::new();
        self.given(Input::Wake { role, wait }, arrived.unwrap_or(u64::MAX))
            .await
    }

    /// The engine of a journal that keeps the order of its inputs joins its
    /// reads as it finds them, as the engine of its run did. A journal that
    /// keeps no order holds how each read that joined another reader's read
    /// went on: it takes the answer it took, at the run time it took it; it
    /// reads itself from the run time the read it joined was dropped; and it
    /// waits with no end when the run dropped it before an answer. Every
    /// other read of such a journal goes on its own.
    async fn joining(&self, name: &Name, nth: u64) -> Joining {
        if self.in_order {
            return Joining::AsFound;
        }
        let key = (name.clone(), nth);
        let Some((at, join)) = self.state().answers.joins.remove(&key) else {
            return Joining::Own;
        };
        let (name, nth) = key;
        let input = Input::Join { name, nth };
        match join {
            Join::Waits => std::future::pending().await,
            Join::Took(answer) => {
                self.given(input, at).await;
                Joining::Took(answer)
            }
            Join::ReadsItself => {
                self.given(input, at).await;
                Joining::Own
            }
        }
    }

    /// The recorded answer of the next halt check of the role of `target`.
    /// A check that its run dropped before its answer gets none. Each check
    /// is a decision of its lane, so a check that the journal holds no
    /// record of makes the replay differ from the run; that check reads as
    /// not halted, as the host's checks read.
    async fn stack_halted(&self, target: &Target) -> bool {
        let role = target.role.to_string();
        let (nth, answer) = {
            let state = &mut *self.state();
            state.decide(&role, Stream::HaltChecks, Decision::HaltCheck);
            next_answer(
                &mut state.halt_checks,
                &mut state.answers.halt_checks,
                &role,
            )
        };
        match answer {
            None => false,
            Some((_, None)) => std::future::pending().await,
            Some((at, Some(halted))) => {
                self.given(Input::HaltCheck { role, nth }, at).await;
                halted
            }
        }
    }

    /// The recorded answer to the next open or close of the lease of
    /// `robot`. An ask that a journal in order holds no answer of is one
    /// that its run dropped, and gets none. A journal that keeps no order
    /// names no ask, so its answers shift past an ask that its run dropped
    /// and its last ask finds none: that ask is answered as done.
    async fn set_lease_open(&self, robot: &RobotName, _open: bool) -> Result<(), String> {
        let (nth, answer) = {
            let state = &mut *self.state();
            next_answer(&mut state.leases, &mut state.answers.leases, robot.as_str())
        };
        let Some((at, answer)) = answer else {
            return match self.in_order {
                true => std::future::pending().await,
                false => Ok(()),
            };
        };
        let robot = robot.to_string();
        self.given(Input::Lease { robot, nth }, at).await;
        answer
    }

    fn event(&self, event: Event) {
        if compared(event.kind) {
            self.state().decide(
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

/// Replays the journal `text`. The replay ends with the engine, or once the
/// engine waits and the journal holds no input that it can take.
pub fn replay(text: &str) -> Result<Outcome, String> {
    let Recording {
        workflow,
        of_a_trial,
        validation,
        planned,
        answers,
        queued,
        mut schedule,
        decisions,
        ending,
    } = Recording::read(text)?;
    let PlannedRecord {
        plan: planned,
        run_ns,
        wall_ns,
        in_order,
    } = planned;
    let allowed = AllowedContracts::parse(&planned.allowed)?;
    let contracts = planned
        .documents
        .iter()
        .map(|(sha256, document)| {
            ContractShape::parse(document, sha256).map(|shape| (sha256.clone(), Arc::new(shape)))
        })
        .collect::<Result<BTreeMap<_, _>, _>>()?;
    let snapshot = Snapshot {
        fleet: planned.fleet,
        contracts,
        unreadable: BTreeMap::new(),
        models: planned.models,
        links: planned.links,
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
        watch: Watch::of(settings, validation.as_ref()),
        of_a_trial,
        start_stage: settings.start_stage.clone(),
    };
    let plan = checker::plan(
        Arc::new(workflow),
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
    let host = ReplayHost::new(run_ns, wall_ns, in_order, answers);
    // The commands that came before the engine started wait for it in its
    // channel, as they did in the run.
    let (commands_tx, commands_rx) = mpsc::unbounded_channel();
    for command in queued {
        let _ = commands_tx.send(command.command());
    }
    let (phase, _) = watch::channel(Phase::Preparing);
    // The base of the result gives the engine the values of the work cell
    // that no test covered, as the director gave them to the run.
    let base = ResultBase {
        result: RunResult {
            uncovered: uncovered_work_cell(validation.as_ref(), &settings.work_cell),
            ..crate::director::empty_result()
        },
    };
    let replayed_ending = {
        // The replay polls the engine itself, also on a task of a runtime,
        // whose budget an engine that works long would wait for. The engine
        // lives on the heap, off the stack of the caller of the replay.
        let mut engine = Box::pin(tokio::task::unconstrained(engine::drive(
            &plan,
            &host,
            base,
            commands_rx,
            phase,
            run_ns,
        )));
        let woken = Arc::new(Woken::default());
        loop {
            match woken.poll(engine.as_mut()) {
                Polled::Ended(result) => break Some(result.ending),
                Polled::Goes => {}
                Polled::Waits if schedule.give_next(&host, &commands_tx) => {}
                Polled::Waits => break None,
            }
        }
    };
    let replayed = host.state.into_inner().expect("no replay panics").decisions;
    Ok(compare(&decisions, &replayed, ending, replayed_ending))
}

/// Compares the decisions of each lane of a run and of its replay, then
/// their endings. A decision that differs goes before a decision that one
/// side lacks: a replay that left the path of its run waits for an input
/// that the journal does not hold, and lacks each decision after it. A
/// replay with no ending still waited when its journal held no input that it
/// could take. The journal of an interrupted run ends where its director
/// stopped, so its replay is compared up to there, and waits there as the
/// run did.
fn compare(
    recorded: &Decisions,
    replayed: &Decisions,
    recorded_ending: Option<Ending>,
    replayed_ending: Option<Ending>,
) -> Outcome {
    let interrupted = recorded_ending == Some(Ending::Interrupted);
    let mut decisions = 0u32;
    let mut lacking = None;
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
            let (a, b) = (run.get(index), again.get(index));
            if a.is_some() && a == b {
                continue;
            }
            let said = |d: Option<&Decision>| d.map_or("nothing".to_owned(), Decision::to_string);
            let difference = Outcome {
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
            if a.is_some() && b.is_some() {
                return difference;
            }
            lacking.get_or_insert(difference);
            break;
        }
    }
    if let Some(difference) = lacking {
        return difference;
    }
    let waits_where_its_run_stopped = interrupted && replayed_ending.is_none();
    if let Some(ending) = recorded_ending
        && replayed_ending != Some(ending)
        && !waits_where_its_run_stopped
    {
        let replay = replayed_ending.map_or(json!(NO_END), |ending| json!(ending));
        return Outcome {
            same: false,
            decisions,
            difference: json!({ "at": "the ending", "journal": ending, "replay": replay })
                .to_string(),
        };
    }
    Outcome {
        same: true,
        decisions,
        difference: String::new(),
    }
}

/// The ending of a replay whose engine still waited when its journal held no
/// input that it could take, as a difference names it.
const NO_END: &str = "no end";

#[cfg(test)]
mod tests {
    use serde_json::json;
    use tokio::sync::{mpsc, watch};
    use workflow_documents::run::{Attendance, RoleBinding};

    use super::*;
    use crate::engine::{Phase, ResultBase, RunCommand};
    use crate::testing::{
        Answer, START_NS, ScriptedHost, found, home, name, one_arm, plan_starting_at, rest,
        robot_name, robot_with_a_reset, snapshot, with_beta,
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
        let planned = Planned {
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
        };
        let mut plan = plan_starting_at(
            value,
            planned.settings.attendance,
            &fleet,
            planned.settings.start_stage.clone(),
        );
        plan.watch = Watch::of(&planned.settings, None);
        plan.of_a_trial = commands.trial.is_some();
        // As the director gives it, the base names each value of the work
        // cell that no test covered: with no bundle, every one.
        let uncovered = uncovered_work_cell(None, &planned.settings.work_cell);
        let host = Recorded::new(scripted, &journals, &run);
        host.planned(planned);
        let (commands_tx, commands_rx) = mpsc::unbounded_channel();
        for command in commands.queued {
            host.queued(&command);
            commands_tx.send(command).unwrap();
        }
        let sender = async {
            let start = tokio::time::Instant::now();
            for (at, command) in commands.later {
                tokio::time::sleep_until(start + Duration::from_secs(at)).await;
                host.command(&command).await;
                let _ = commands_tx.send(command);
            }
            std::future::pending::<()>().await
        };
        let (phase, mut phases) = watch::channel(Phase::Preparing);
        let driven = host.drive(
            &plan,
            ResultBase {
                result: RunResult {
                    uncovered,
                    ..crate::director::empty_result()
                },
            },
            commands_rx,
            phase,
        );
        // At one instant, the director stops first, then the engine goes on,
        // and a command takes the turn as soon as the engine waits.
        let ending = tokio::select! {
            biased;
            _ = phases.wait_for(|phase| stops(phase)) => Ending::Interrupted,
            result = driven => result.ending,
            () = sender => unreachable!("the commands of a test never end"),
        };
        for event in host.inner.events.lock().unwrap().iter() {
            journals
                .append(&run, 0, journal::EVENT, json!(event))
                .unwrap();
        }
        journals
            .append(&run, host.now(), journal::END, json!({ "ending": ending }))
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
        let result = host
            .drive(
                &plan,
                ResultBase {
                    result: crate::director::empty_result(),
                },
                commands_rx,
                phase,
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
        let result = host
            .drive(
                &plan,
                ResultBase {
                    result: crate::director::empty_result(),
                },
                commands_rx,
                phase,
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

    /// A halt check that its run dropped before its answer gets no answer in
    /// the replay: the lane of the replay waits at the check, where the lane
    /// of this run went on, so the replay lacks what the lane did next.
    #[tokio::test(start_paused = true)]
    async fn a_halt_check_that_its_run_dropped_gets_no_answer_in_its_replay() {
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
        let dropped: String = journal
            .lines()
            .map(|line| match line.contains(r#""type":"halt_check""#) {
                true => line.replace(r#""halted":false"#, r#""halted":null"#),
                false => line.to_owned(),
            })
            .map(|line| format!("{line}\n"))
            .collect();
        assert_ne!(dropped, journal);
        let (at, run, again) = difference_of(&replay(&dropped).unwrap());
        assert_eq!(
            (at.as_str(), again.as_str()),
            ("the calls of alpha", "nothing"),
            "{run}"
        );
        assert!(run.contains(".home "), "{run}");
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
        assert!(reads >= 1, "the lanes read the topic: {journal}");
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
            instance: target.producer.instance_id.clone(),
            contract: target.contract.clone(),
            member: target.member.to_string(),
            latest: Some((message.clone(), 9_500_000_000)),
            read_ns: 10_000_000_000,
        };
        let answers = Answers {
            reads: BTreeMap::from([(target.topic_key(), VecDeque::from([read]))]),
            ..Answers::default()
        };
        let host = ReplayHost::new(9_900_000_000, 0, true, answers);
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

    /// Two lanes that wait on one service observation read it at one instant
    /// of the run clock of their engine, the run time of the input that they
    /// follow, on a clock of the host that moves at each reading too: they
    /// share its read, in the run and in its replay.
    #[tokio::test(start_paused = true)]
    async fn two_lanes_that_read_one_observation_after_one_input_share_its_read() {
        let value = two_lanes_waiting_until("again.found");
        for scripted in [
            finding_after_a_second(),
            finding_after_a_second().moving_at_each_reading(),
        ] {
            let journal = journal_unattended(&value, scripted, Commands::default()).await;
            assert_eq!(
                calls_of(&journal, "find").len(),
                2,
                "the check, then one read for both lanes: {journal}"
            );
            let outcome = replay(&journal).unwrap();
            assert!(outcome.same, "{outcome:#?}");
        }
    }

    /// A read that two lanes share and that the run dropped before the
    /// answer, here at a suspension, replays dropped: neither lane sends a
    /// call of its own.
    #[tokio::test(start_paused = true)]
    async fn a_shared_read_that_the_run_dropped_replays_dropped() {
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
        let finds = calls_of(&journal, "find");
        assert_eq!(finds.len(), 2, "the check, then one read: {journal}");
        assert!(finds[1].contains(r#""end":null"#), "{journal}");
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

    /// The records of the wakes of the waits of `role` in `journal`.
    fn wakes_of(journal: &str, role: &str) -> Vec<Record> {
        journal
            .lines()
            .map(|line| serde_json::from_str::<Record>(line).unwrap())
            .filter(|record| record.kind == journal::WAKE && record.body["role"] == role)
            .collect()
    }

    /// The run time `seconds` into a run of the tests.
    fn run_ns_at(seconds: u64) -> u64 {
        START_NS + Duration::from_secs(seconds).as_nanos() as u64
    }

    /// A suspend that comes once the next read of a wait is due, before its
    /// lane wakes for it, suspends the lane with no second read: the journal
    /// holds no wake of the lane, so the lane of the replay does not wake
    /// for that read either.
    #[tokio::test(start_paused = true)]
    async fn a_suspend_before_a_due_read_replays_before_that_read() {
        let journal = journal_of_a_suspend_before_a_due_read().await;
        assert!(wakes_of(&journal, "alpha").is_empty(), "{journal}");
        let outcome = replay(&journal).unwrap();
        assert!(outcome.same, "{outcome:#?}");
    }

    /// A suspend that comes once the lane sent the next read of its wait
    /// drops that read in flight: the journal holds the wake of the lane at
    /// the run time it came, late, before the suspend, and the replay sends
    /// the read and drops it too.
    #[tokio::test(start_paused = true)]
    async fn a_suspend_after_a_due_read_replays_after_that_read() {
        let journal = journal_of_a_suspend_after_a_due_read().await;
        let [wake] = &wakes_of(&journal, "alpha")[..] else {
            panic!("one wake of the lane: {journal}");
        };
        assert_eq!(wake.body["until"], run_ns_at(POLL_S), "{journal}");
        assert_eq!(wake.run_ns, run_ns_at(POLL_S + WAKES_LATE_S), "{journal}");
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
    /// at that call.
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

    /// A replay that leaves the path of its journal ends, with a difference.
    /// The journal holds no wake of its lane here, so the lane of the replay
    /// sends no second read, and its safe state takes the place of that read
    /// among the calls of the journal: a call that the run dropped, which
    /// gets no end. The replay then waits for an input that the journal does
    /// not hold.
    #[tokio::test(start_paused = true)]
    async fn a_replay_that_leaves_the_path_of_its_journal_ends_with_a_difference() {
        let journal = journal_of_a_suspend_after_a_due_read().await;
        let no_wake = without_lines(&journal, |line| line.contains(r#""type":"wake""#));
        assert_ne!(no_wake, journal);
        let (at, run, again) = difference_of(&replay(&no_wake).unwrap());
        assert_eq!(at, "the calls of alpha");
        assert!(
            run.contains(".find ") && again.contains(".home "),
            "{run}: {again}"
        );
    }

    /// A replay that still waits where its journal says that the run ended
    /// differs at the ending: here the journal of a run that its director
    /// left suspended, with the ending of an aborted run.
    #[test]
    fn a_replay_that_waits_where_its_journal_ends_the_run_differs_at_the_ending() {
        let journal = paused_runtime().block_on(journal_of_a_run_until(
            Answer::now(found()),
            vec![Answer::failing("unreachable")],
            Attendance::Attended,
            |phase| matches!(phase, Phase::Suspended(_)),
        ));
        let aborted = journal.replace(r#""ending":"interrupted""#, r#""ending":"aborted""#);
        assert_ne!(aborted, journal);
        let difference = difference_of(&replay(&aborted).unwrap());
        let (at, run, again) = &difference;
        assert_eq!(
            (at.as_str(), run.as_str(), again.as_str()),
            ("the ending", "aborted", NO_END)
        );
    }

    /// A run that suspends twice around the reads of its wait replays to its
    /// decisions: its lane reads at the resume, at 11 s, wakes at 15 s for
    /// the read due at 13 s, and the second suspend comes at 16 s, before it
    /// wakes for the read due at 15 s.
    #[tokio::test(start_paused = true)]
    async fn a_run_suspended_twice_around_the_reads_of_its_wait_replays_to_its_decisions() {
        let (reply, _resumed) = oneshot::channel();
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

    /// `journal` with its records as `change` leaves them, each numbered by
    /// its place.
    fn with_its_records(journal: &str, change: impl FnOnce(&mut Vec<Record>)) -> String {
        let mut records: Vec<Record> = journal
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        change(&mut records);
        records
            .iter_mut()
            .enumerate()
            .map(|(seq, record)| {
                record.seq = seq as u64;
                format!("{}\n", serde_json::to_string(record).unwrap())
            })
            .collect()
    }

    /// An input that the engine of a replay does not wait for is passed
    /// over, and the replay goes on with the next input of its journal: a
    /// replay compares the decisions of a run, and a wake is none. Here the
    /// journal holds, before the wake of its lane, the wake of a wait that
    /// the lane does not start.
    #[tokio::test(start_paused = true)]
    async fn an_input_that_the_engine_of_a_replay_does_not_wait_for_is_passed_over() {
        let journal = journal_of_a_suspend_after_a_due_read().await;
        let with_a_wake_more = with_its_records(&journal, |records| {
            let place = records
                .iter()
                .position(|record| record.kind == journal::WAKE)
                .expect("the lane of the run woke");
            let mut wake = records[place].clone();
            wake.body["wait"] = json!(99);
            records.insert(place, wake);
        });
        assert_eq!(wakes_of(&with_a_wake_more, "alpha").len(), 2);
        let outcome = replay(&with_a_wake_more).unwrap();
        assert!(outcome.same, "{outcome:#?}");
    }

    /// The inputs of one run time replay in the order of the journal. The
    /// wake of a lane for the second read of its wait and a suspend come at
    /// one run time: the lane wakes and sends its read, and the suspend
    /// drops that read in flight. The same journal with the suspend before
    /// the wake replays to a difference, at a lane that suspends before it
    /// reads.
    #[tokio::test(start_paused = true)]
    async fn the_inputs_of_one_run_time_replay_in_the_order_of_the_journal() {
        let journal = journal_of_a_run_suspended_at(
            &with_again(polling("!again.found")),
            arm_waking_late_by(0, vec![Answer::now(found())]),
            POLL_S,
            vec![(10, RunCommand::Abort)],
        )
        .await;
        let records: Vec<Record> = journal
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        let said = |record: &Record| {
            let body = &record.body;
            match record.kind.as_str() {
                journal::COMMAND => body["command"].as_str().unwrap().to_owned(),
                journal::CALL => body["member"].as_str().unwrap().to_owned(),
                kind => kind.to_owned(),
            }
        };
        let (places, inputs): (Vec<usize>, Vec<String>) = records
            .iter()
            .enumerate()
            .filter(|(_, record)| record.run_ns == run_ns_at(POLL_S))
            .map(|(place, record)| (place, said(record)))
            .unzip();
        assert_eq!(
            inputs,
            ["wake", "suspend", "find", "home", "lease"],
            "{journal}"
        );
        assert!(calls_of(&journal, "find")[2].contains(r#""end":null"#));
        let outcome = replay(&journal).unwrap();
        assert!(outcome.same, "{outcome:#?}");

        let suspend_first = with_its_records(&journal, |records| {
            let suspend = records.remove(places[1]);
            records.insert(places[0], suspend);
        });
        let (at, run, again) = difference_of(&replay(&suspend_first).unwrap());
        assert_eq!(at, "the calls of alpha");
        assert!(
            run.contains(".find ") && again.contains(".home "),
            "{run}: {again}"
        );
    }

    /// The lane of a run that wakes late takes the end of its step before
    /// the tick of the invariant of the step, which was due before that end,
    /// and drops the wait for that tick. The journal holds no wake for the
    /// tick, so the lane of the replay does not read the topic of the
    /// invariant there either, and goes on to the next step as the lane of
    /// the run did.
    #[tokio::test(start_paused = true)]
    async fn a_tick_that_its_lane_did_not_wake_for_is_no_tick_of_its_replay() {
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

    /// The journal of a run of `polling` on `state`, a topic that says busy
    /// until 7 s into the run, which a suspend at `suspend_s` suspends and a
    /// resume at 10 s resumes: its wait then reads that the arm is free, and
    /// the run completes.
    async fn journal_of_a_wait_on_a_topic_suspended_at(suspend_s: u64) -> String {
        let state = |busy: bool| json!({ "busy": busy, "holding": false });
        let scripted = arm_waking_late_by(WAKES_LATE_S, vec![Answer::now(found())])
            .publishes_at(0, "state", state(true))
            .publishes_at(7, "state", state(false));
        let (reply, _resumed) = oneshot::channel();
        let journal = journal_of_a_run_suspended_at(
            &with_the_state(polling("!state.busy")),
            scripted,
            suspend_s,
            vec![(10, RunCommand::Resume { reply })],
        )
        .await;
        assert!(journal.contains(r#""ending":"completed""#), "{journal}");
        journal
    }

    /// The reads of the topic `state` in `journal`.
    fn reads_of_the_state(journal: &str) -> usize {
        journal
            .lines()
            .filter(|line| line.contains(r#""type":"read""#))
            .count()
    }

    /// A suspend around the due read of a wait on a topic replays on its
    /// side of that read: before the late wake of the lane, the run reads
    /// the topic at its start and at its resume, and after that wake, once
    /// more between them. A read of a topic is no decision of its lane, so
    /// the place of the suspend shows in the events alone.
    #[tokio::test(start_paused = true)]
    async fn a_suspend_around_a_due_read_of_a_topic_replays_on_its_side_of_that_read() {
        let before = journal_of_a_wait_on_a_topic_suspended_at(POLL_S + 1).await;
        assert_eq!(reads_of_the_state(&before), 2, "{before}");
        assert!(wakes_of(&before, "alpha").is_empty(), "{before}");
        let outcome = replay(&before).unwrap();
        assert!(outcome.same, "{outcome:#?}");

        let after = journal_of_a_wait_on_a_topic_suspended_at(POLL_S + WAKES_LATE_S + 1).await;
        assert_eq!(reads_of_the_state(&after), 3, "{after}");
        assert_eq!(wakes_of(&after, "alpha").len(), 1, "{after}");
        let outcome = replay(&after).unwrap();
        assert!(outcome.same, "{outcome:#?}");
    }

    /// The bound of the wait of `bounded`, in seconds.
    const BOUND_S: u64 = 4;

    /// `alpha` waiting, [`BOUND_S`] at most, until `again` finds no block,
    /// which it reads once: its poll is longer than its bound.
    fn bounded() -> Json {
        let wait = json!({ "id": "idle", "wait_until": "!again.found", "poll_s": 100, "timeout_s": BOUND_S });
        with_again(one_arm("alpha", wait, home()))
    }

    /// The journal of an attended run of `bounded`, whose lane wakes
    /// [`WAKES_LATE_S`] after the bound of its wait, which a suspend at
    /// `suspend_s` suspends and an abort ends.
    async fn journal_of_a_bounded_wait_suspended_at(suspend_s: u64) -> String {
        journal_of_a_run_suspended_at(
            &bounded(),
            arm_waking_late_by(WAKES_LATE_S, vec![Answer::now(found())]),
            suspend_s,
            vec![(12, RunCommand::Abort)],
        )
        .await
    }

    /// A suspend around the bound of a step replays on its side of that
    /// bound: before the late wake of the lane, the lane suspends at its
    /// wait, and after that wake, the wait ends with a timeout.
    #[tokio::test(start_paused = true)]
    async fn a_suspend_around_a_due_bound_of_a_step_replays_on_its_side_of_that_bound() {
        let timed_out = r#""failure_kind":"timeout""#;
        let before = journal_of_a_bounded_wait_suspended_at(BOUND_S + 1).await;
        assert!(!before.contains(timed_out), "{before}");
        assert!(wakes_of(&before, "alpha").is_empty(), "{before}");
        let outcome = replay(&before).unwrap();
        assert!(outcome.same, "{outcome:#?}");

        let after = journal_of_a_bounded_wait_suspended_at(BOUND_S + WAKES_LATE_S + 1).await;
        assert!(after.contains(timed_out), "{after}");
        let [wake] = &wakes_of(&after, "alpha")[..] else {
            panic!("one wake of the lane: {after}");
        };
        assert_eq!(wake.body["until"], run_ns_at(BOUND_S), "{after}");
        assert_eq!(wake.run_ns, run_ns_at(BOUND_S + WAKES_LATE_S), "{after}");
        let outcome = replay(&after).unwrap();
        assert!(outcome.same, "{outcome:#?}");
    }

    /// A run whose run times are no whole milliseconds replays to its
    /// decisions: on a clock that moves by a nanosecond at each reading, the
    /// `look` answers as the 5 s bound of its step passes, and the engine
    /// takes that answer and no wake for the bound.
    #[tokio::test(start_paused = true)]
    async fn a_run_on_a_clock_of_nanoseconds_replays_to_its_decisions() {
        let scripted = ScriptedHost::new()
            .answer(
                "find",
                vec![Answer::now(found()), Answer::after(5, found())],
            )
            .answer(
                "grab",
                vec![Answer::now(json!({ "success": true, "item_id": "b1" }))],
            )
            .answer("home", vec![Answer::now(json!({ "at_home": true }))])
            .moving_at_each_reading();
        let journal = journal_of(
            scripted,
            Attendance::Unattended,
            Commands::default(),
            |_| false,
        )
        .await;
        let look: Record = serde_json::from_str(calls_of(&journal, "find")[1]).unwrap();
        assert!(
            look.run_ns > run_ns_at(5) && !look.run_ns.is_multiple_of(1_000_000),
            "{journal}"
        );
        assert!(journal.contains(r#""ending":"completed""#), "{journal}");
        let outcome = replay(&journal).unwrap();
        assert!(outcome.same, "{outcome:#?}");
    }

    /// Each time that the engine of a run reads is the run time of the last
    /// input it took: on a clock that moves at each reading, each topic read
    /// of the journal holds the run time of the record before it, the answer
    /// of the check of the assumption, then the wake for the first message.
    #[tokio::test(start_paused = true)]
    async fn the_engine_of_a_run_reads_the_run_time_of_its_last_input() {
        let journal = journal_unattended(
            &waiting_for_the_state(false),
            first_state_at_two_seconds().moving_at_each_reading(),
            Commands::default(),
        )
        .await;
        let records: Vec<Record> = journal
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        let before_each_read: Vec<(&str, bool)> = records
            .windows(2)
            .filter(|pair| pair[1].kind == journal::READ)
            .map(|pair| {
                let same_time =
                    pair[0].run_ns == pair[1].run_ns && pair[1].body["read_ns"] == pair[1].run_ns;
                (pair[0].kind.as_str(), same_time)
            })
            .collect();
        assert_eq!(
            before_each_read,
            [(journal::CALL, true), (journal::WAKE, true)],
            "{journal}"
        );
    }

    /// An input that came waits for the turn of the engine, which the start
    /// of the engine holds first: the first input polled once the turn is
    /// free takes it, and the next waits until the turn is free again.
    #[test]
    fn an_input_waits_for_the_turn_of_the_engine() {
        let dir = tempfile::tempdir().unwrap();
        let journals = Journals::open(dir.path(), 10, u64::MAX).unwrap();
        let recorded = Recorded::new(ScriptedHost::new(), &journals, "r1");
        let mut first = pin!(recorded.taken(std::future::ready(1)));
        let mut second = pin!(recorded.taken(std::future::ready(2)));
        let woken = Arc::new(Woken::default());
        let waker = Waker::from(Arc::clone(&woken));
        let mut cx = Context::from_waker(&waker);
        assert!(first.as_mut().poll(&mut cx).is_pending());
        assert!(second.as_mut().poll(&mut cx).is_pending());
        assert!(!woken.woke.load(Ordering::SeqCst));
        recorded.turns.free();
        assert!(
            woken.woke.load(Ordering::SeqCst),
            "a free turn wakes what waits for it"
        );
        assert_eq!(second.as_mut().poll(&mut cx), Poll::Ready(2));
        assert!(first.as_mut().poll(&mut cx).is_pending());
        recorded.turns.free();
        assert_eq!(first.as_mut().poll(&mut cx), Poll::Ready(1));
    }

    /// The journals of `tests/fixtures/journals`, which keep no order of
    /// their inputs: each holds the records of a run with no wake, and with
    /// the joins of its reads, without the pinned documents of its
    /// contracts, which [`with_its_documents`] gives back.
    const JOURNALS_WITH_NO_ORDER: [(&str, &str); 4] = [
        (
            "two lanes that share a read, which the second takes",
            include_str!("../tests/fixtures/journals/shared_read.jsonl"),
        ),
        (
            "two lanes that share a read, which a suspend drops",
            include_str!("../tests/fixtures/journals/dropped_join.jsonl"),
        ),
        (
            "two lanes that wait for the first message of a topic",
            include_str!("../tests/fixtures/journals/first_message.jsonl"),
        ),
        (
            "a wait that a suspend, a resume and a suspend come around",
            include_str!("../tests/fixtures/journals/resumed.jsonl"),
        ),
    ];

    /// `journal` with the documents of `tests/fixtures/journals` in its plan
    /// record.
    fn with_its_documents(journal: &str) -> String {
        let documents: Json =
            serde_json::from_str(include_str!("../tests/fixtures/journals/documents.json"))
                .unwrap();
        journal
            .lines()
            .map(|line| {
                let mut record: Record = serde_json::from_str(line).unwrap();
                if record.kind == journal::PLANNED {
                    record.body["documents"] = documents.clone();
                }
                format!("{}\n", serde_json::to_string(&record).unwrap())
            })
            .collect()
    }

    /// A journal that keeps no order of its inputs replays to the decisions
    /// of its run: each input at its run time, each wait at the time it
    /// waited for, and each read that joined another as the journal says.
    #[test]
    fn a_journal_that_keeps_no_order_of_its_inputs_replays_to_its_decisions() {
        for ((run, journal), decisions) in JOURNALS_WITH_NO_ORDER.into_iter().zip([10, 11, 9, 19]) {
            let journal = with_its_documents(journal);
            assert!(!journal.contains(r#""in_order""#), "{run}");
            assert!(!journal.contains(r#""type":"wake""#), "{run}");
            let outcome = replay(&journal).unwrap();
            assert!(outcome.same, "{run}: {outcome:#?}");
            assert_eq!(outcome.decisions, decisions, "{run}");
        }
    }

    /// A journal that keeps no order of its inputs names no ask for a
    /// lease, so it holds no trace of an ask that its run dropped, and its
    /// last ask finds no answer: the replay answers that ask as done. Here
    /// the journal lacks the answer to the close of the lease as its lane
    /// leaves.
    #[test]
    fn an_ask_for_a_lease_with_no_answer_in_a_journal_with_no_order_is_answered_as_done() {
        let (_, journal) = JOURNALS_WITH_NO_ORDER[3];
        let journal = with_its_records(&with_its_documents(journal), |records| {
            let last = records
                .iter()
                .rposition(|record| record.kind == journal::LEASE)
                .expect("the run asked for its lease");
            assert_eq!(records[last].body["open"], false);
            records.remove(last);
        });
        let outcome = replay(&journal).unwrap();
        assert!(outcome.same, "{outcome:#?}");
    }

    /// A journal that keeps no order of its inputs and holds a changed
    /// answer replays to a difference, and its replay ends: each of its
    /// waits wakes while the journal lasts, and no later.
    #[test]
    fn a_journal_that_keeps_no_order_and_holds_a_changed_answer_replays_to_a_difference() {
        for (run, journal) in JOURNALS_WITH_NO_ORDER {
            let journal = with_its_documents(journal);
            let changed = journal.replace(r#""found":true"#, r#""found":false"#);
            assert_ne!(changed, journal, "{run}");
            let outcome = replay(&changed).unwrap();
            assert!(!outcome.same, "{run}: {outcome:#?}");
        }
    }

    /// Whenever two suspends come around the reads of a wait, however late
    /// its lane wakes for a read, however long a read takes, and whichever
    /// of its commands, its wakes and its answers come at one run time, the
    /// journal of the run replays to its decisions.
    #[hegel::test]
    fn the_journal_of_suspends_around_the_reads_of_a_wait_replays_to_its_decisions(
        tc: hegel::TestCase,
    ) {
        use hegel::generators as gs;
        let up_to = |max: u64| tc.draw(gs::integers::<u64>().max_value(max));
        let late_s = up_to(4);
        let read_takes_s = up_to(4);
        let first_suspend_s = up_to(9);
        let resume_s = first_suspend_s + up_to(5);
        let second_suspend_s = resume_s + up_to(10);
        let (reply, _resumed) = oneshot::channel();
        let then = vec![
            (resume_s, RunCommand::Resume { reply }),
            (second_suspend_s, RunCommand::Suspend),
            (second_suspend_s + up_to(3), RunCommand::Abort),
        ];
        let finds = vec![Answer::now(found()), Answer::after(read_takes_s, found())];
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

    /// An ask for a lease that the engine drops before it takes the answer
    /// replays dropped. A resume, a suspend and an abort come at one run
    /// time: the resume asks for the close of the lease, the abort drops
    /// that ask before the engine takes its answer, and the lane asks for
    /// the close again as it leaves. The journal holds no record of the ask
    /// that was dropped, and the record of the next names its place.
    #[tokio::test(start_paused = true)]
    async fn an_ask_for_a_lease_that_an_abort_drops_replays_dropped() {
        let (reply, _resumed) = oneshot::channel();
        let then = vec![
            (2, RunCommand::Resume { reply }),
            (2, RunCommand::Suspend),
            (2, RunCommand::Abort),
        ];
        let journal = journal_of_a_run_suspended_at(
            &with_again(polling("!again.found")),
            arm_waking_late_by(0, vec![Answer::now(found())]),
            1,
            then,
        )
        .await;
        let leases: Vec<Json> = journal
            .lines()
            .map(|line| serde_json::from_str::<Record>(line).unwrap())
            .filter(|record| record.kind == journal::LEASE)
            .map(|record| json!([record.body["ask"], record.body["open"]]))
            .collect();
        assert_eq!(leases, [json!([0, true]), json!([2, false])], "{journal}");
        let outcome = replay(&journal).unwrap();
        assert!(outcome.same, "{outcome:#?}");
    }

    /// A halt check that the engine drops before it takes the answer leaves
    /// a record with no answer, an ask for a lease that it drops leaves no
    /// record, and the record of the next of each names its place among the
    /// asks.
    #[tokio::test(start_paused = true)]
    async fn an_ask_that_the_engine_drops_before_its_answer_keeps_its_place() {
        let dir = tempfile::tempdir().unwrap();
        let journals = Journals::open(dir.path(), 10, u64::MAX).unwrap();
        let run = journals.next_run().unwrap();
        let recorded = Recorded::new(ScriptedHost::new(), &journals, &run);
        let host = InTurns(&recorded);
        let plan = crate::testing::plan(&picking(), Attendance::Unattended);
        let target = plan.calls.values().next().unwrap().target.clone();
        let robot = robot_name("alpha");
        // The start of the engine holds the turn, so each answer waits.
        let asks = async {
            tokio::join!(
                host.stack_halted(&target),
                host.set_lease_open(&robot, true)
            )
        };
        let dropped = tokio::time::timeout(Duration::from_secs(1), asks).await;
        assert!(dropped.is_err());
        recorded.turns.free();
        assert!(!host.stack_halted(&target).await);
        recorded.turns.free();
        assert_eq!(host.set_lease_open(&robot, true).await, Ok(()));
        let records: Vec<(String, Json)> = journals
            .text(&run)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str::<Record>(line).unwrap())
            .map(|record| (record.kind, record.body))
            .collect();
        let expected = [
            (
                journal::HALT_CHECK,
                json!({ "role": "alpha", "ask": 0, "halted": null }),
            ),
            (
                journal::HALT_CHECK,
                json!({ "role": "alpha", "ask": 1, "halted": false }),
            ),
            (
                journal::LEASE,
                json!({ "robot": "alpha", "ask": 1, "open": true, "refusal": null }),
            ),
        ]
        .map(|(kind, body)| (kind.to_owned(), body));
        assert_eq!(records, expected);
    }

    /// Whatever commands come to a run of two lanes, one that waits on a
    /// service and one on a topic, whenever they come, however late the
    /// lanes wake and however long the arm and the daemon take to answer,
    /// the journal of the run replays to its decisions.
    #[hegel::test]
    fn the_journal_of_two_lanes_around_any_commands_replays_to_its_decisions(tc: hegel::TestCase) {
        use hegel::generators as gs;
        let up_to = |max: u64| tc.draw(gs::integers::<u64>().max_value(max));
        let wait = |until: &str| json!({ "id": "idle", "wait_until": until, "poll_s": POLL_S, "timeout_s": 5 + up_to(15) });
        let alpha = one_arm("alpha", wait("!again.found"), home());
        let value = with_the_state(with_again(with_beta(alpha, wait("!state.busy"))));
        let state = |busy: bool| json!({ "busy": busy, "holding": false });
        let finds = vec![Answer::now(found()), Answer::after(up_to(3), found())];
        let scripted = arm_waking_late_by(up_to(3), finds)
            .publishes_at(up_to(4), "state", state(true))
            .publishes_at(5 + up_to(20), "state", state(false))
            .opens_leases_after(Duration::from_secs(up_to(2)))
            .closes_leases_after(Duration::from_secs(up_to(2)));
        let mut resumed = Vec::new();
        let mut at = 0;
        let mut later: Vec<(u64, RunCommand)> = (0..up_to(5))
            .map(|_| {
                at += up_to(6);
                let command = match up_to(2) {
                    0 => RunCommand::Suspend,
                    1 => {
                        let (reply, answer) = oneshot::channel();
                        resumed.push(answer);
                        RunCommand::Resume { reply }
                    }
                    _ => RunCommand::Abort,
                };
                (at, command)
            })
            .collect();
        // A run that waits suspended for a person ends there.
        later.push((60, RunCommand::Abort));
        let attendance = match tc.draw(gs::booleans()) {
            true => Attendance::Attended,
            false => Attendance::Unattended,
        };
        let commands = Commands {
            later,
            ..Commands::default()
        };
        let journal = paused_runtime().block_on(journal_of_a_run_of(
            &value,
            scripted,
            attendance,
            commands,
            |_| false,
        ));
        let outcome = replay(&journal).unwrap();
        assert!(outcome.same, "{outcome:#?}\n{journal}");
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

    /// Two lanes that read a topic before its first message, on a clock of
    /// the host that moves at each reading, share that read and both wait
    /// for the message, in the run and in its replay.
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
            reads, 2,
            "one read for both lanes, before and at the message: {journal}"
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
