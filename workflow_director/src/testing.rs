//! The fixtures of the tests of the director: a fleet of simulated robots
//! that implement synthetic contracts, the plan of a workflow on it, and a
//! host whose calls a test scripts, on a paused clock.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{Value as Json, json};
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;
use workflow_documents::run::{Attendance, Incidents};
use workflow_documents::{EventKind, Name, RobotName, Validation, Workflow};

use crate::checker::{self, RunChoices};
use crate::config::AllowedContracts;
use crate::contract::ContractShape;
use crate::contract::tests::TEST_ARM;
use crate::engine::failure::Failure;
use crate::engine::host::{CallEnd, Event, Feedback, Host, Joining};
use crate::engine::plan::{Plan, Target};
use crate::fleet::{Endpoint, Fleet, Instance, Node, Robot, RobotContract, RobotLinks, Snapshot};

/// A perception contract for the tests: a scan that gives item ids and
/// their points, in one frame at one time, a locate that gives the point of
/// one, a lookup that gives a pose with no timestamp where it holds at every
/// time, as lookup_transform does, an aim at a pose whose orientation it
/// needs, and a follow whose request holds the point of a find in a record.
const TEST_PERCEPTION: &str = r#"
{
  peppy_schema: "contract/v1",
  manifest: { name: "test_perception", tag: "v1", description: ["A perception for the tests of the director."] },
  interfaces: {
    services: [
      {
        name: "scan",
        description: "The ids of the items that a description names.",
        request_message_format: { description: "string" },
        response_message_format: {
          item_ids: { $type: "array", $items: { $type: "string", $marks: ["item_id"] } },
          frame: "string",
          timestamp: "time",
          points: { $type: "array", $items: { $type: "object", position: { $type: "array", $items: "f64", $length: 3 } } },
        },
      },
      {
        name: "locate_all",
        description: "The position of each item that a description names, each with its frame and its time.",
        request_message_format: { description: "string" },
        response_message_format: {
          item_points: { $type: "array", $items: { $type: "object", frame: "string", timestamp: "time", position: { $type: "array", $items: "f64", $length: 3 } } },
        },
      },
      {
        name: "locate",
        description: "The position of one item.",
        request_message_format: { item_id: { $type: "string", $marks: ["item_id"] } },
        response_message_format: {
          found: "bool",
          item_point: { $type: "object", frame: "string", timestamp: "time", position: { $type: "array", $items: "f64", $length: 3 } },
        },
      },
      {
        name: "lookup",
        description: "Where a frame stands, with no timestamp where it holds at every time.",
        request_message_format: { source_frame: "string" },
        response_message_format: {
          frame: "string",
          child_frame: "string",
          timestamp: { $type: "time", $optional: true },
          position: { $type: "array", $items: "f64", $length: 3 },
          orientation: { $type: "array", $items: "f64", $length: 4 },
        },
      },
      {
        name: "aim",
        description: "Look along a pose, whose orientation the aim needs.",
        request_message_format: {
          target: {
            $type: "object",
            frame: { $type: "string", $optional: true },
            timestamp: { $type: "time", $optional: true },
            position: { $type: "array", $items: "f64", $length: 3 },
            orientation: { $type: "array", $items: "f64", $length: 4 },
          },
        },
        response_message_format: { aimed: "bool" },
      },
      {
        name: "follow",
        description: "Follow the item that a find found, at the point it gives.",
        request_message_format: {
          found: {
            $type: "object",
            item_point: { $type: "object", frame: { $type: "string", $optional: true }, timestamp: { $type: "time", $optional: true }, position: { $type: "array", $items: "f64", $length: 3 } },
          },
        },
        response_message_format: { following: "bool" },
      },
    ],
  },
}
"#;

pub const ARM_PIN: &str = "1111111111111111111111111111111111111111111111111111111111111111";
const PERCEPTION_PIN: &str = "2222222222222222222222222222222222222222222222222222222222222222";
/// The contract of the locations a skill knows, as the hub gives it, and its pin.
const TEST_LOCATIONS: &str = include_str!("../tests/fixtures/locations.json5");
pub const LOCATIONS_PIN: &str = "3333333333333333333333333333333333333333333333333333333333333333";
/// The contracts of the reset of the robots, as the hub gives them, and
/// their pins.
const ITEM_MANIPULATION: &str = include_str!("../tests/fixtures/item_manipulation.json5");
const ITEM_MANIPULATION_PIN: &str =
    "6666666666666666666666666666666666666666666666666666666666666666";
const POSTURES: &str = include_str!("../tests/fixtures/postures.json5");
const POSTURES_PIN: &str = "7777777777777777777777777777777777777777777777777777777777777777";
const BRAIN_MODEL: &str = include_str!("../tests/fixtures/brain_model.json5");
const BRAIN_MODEL_PIN: &str = "8888888888888888888888888888888888888888888888888888888888888888";
const CORE: &str = "core";
/// The links of each robot of the tests, as its URDF names them: its robot
/// frame first.
pub const LINKS: [&str; 3] = ["base_link", "arm_link", "grasp_link"];

/// The links of each robot of the tests: [`LINKS`], its root link first.
pub fn robot_links() -> RobotLinks {
    RobotLinks {
        root: LINKS[0].to_owned(),
        others: LINKS[1..].iter().map(|link| (*link).to_owned()).collect(),
    }
}
/// The time at which `find` measured the block, on the clock of transforms.
pub const FOUND_AT: &str = "2026-11-18T12:00:00.250000000Z";

pub fn name(text: &str) -> Name {
    Name::parse(text).unwrap()
}

pub fn robot_name(text: &str) -> RobotName {
    RobotName::parse(text).unwrap()
}

/// The instance of `robot` that serves both test contracts.
fn instance_of(robot: &str) -> String {
    format!("{robot}_brain")
}

/// A simulated, running robot that implements both test contracts on one
/// instance.
pub fn robot(name: &str) -> Robot {
    Robot {
        name: name.to_owned(),
        core_node: CORE.to_owned(),
        kind: "simulated".to_owned(),
        clock: "wall".to_owned(),
        software: "running".to_owned(),
        robot_commander: String::new(),
        instances: vec![Instance {
            name: "brain".to_owned(),
            instance: instance_of(name),
            core_node: CORE.to_owned(),
        }],
        contracts: vec![
            on_the_brain("test_arm", ARM_PIN),
            on_the_brain("test_perception", PERCEPTION_PIN),
            on_the_brain("locations", LOCATIONS_PIN),
        ],
    }
}

/// The entry of `contract:v1` at `sha256`, served by the instance `brain`.
fn on_the_brain(contract: &str, sha256: &str) -> RobotContract {
    RobotContract {
        name: contract.to_owned(),
        tag: "v1".to_owned(),
        sha256: sha256.to_owned(),
        instances: vec!["brain".to_owned()],
    }
}

/// [`robot`] `name`, whose instance `brain` also serves the contracts of
/// the reset: item_manipulation:v1, postures:v1 and brain_model:v1.
pub fn robot_with_a_reset(name: &str) -> Robot {
    let mut robot = robot(name);
    robot.contracts.extend([
        on_the_brain("item_manipulation", ITEM_MANIPULATION_PIN),
        on_the_brain("postures", POSTURES_PIN),
        on_the_brain("brain_model", BRAIN_MODEL_PIN),
    ]);
    robot
}

/// The node of `instance` of `robot`, which serves each contract that the
/// robot lists for it at the slot of the name of the contract.
fn node_of(robot: &Robot, instance: &Instance) -> Node {
    Node {
        name: format!("test_{}", instance.name),
        tag: "v1".to_owned(),
        endpoints: robot
            .contracts
            .iter()
            .filter(|contract| contract.instances.contains(&instance.name))
            .map(|contract| Endpoint {
                slot: contract.name.clone(),
                contract: contract.name.clone(),
                contract_tag: contract.tag.clone(),
            })
            .collect(),
        machines: Vec::new(),
        instances: vec![(
            instance.instance.clone(),
            instance.core_node.clone(),
            robot.name.clone(),
        )],
    }
}

/// A snapshot of a fleet of `robots`, with the node of each instance.
pub fn snapshot(robots: Vec<Robot>) -> Snapshot {
    let contracts = [
        (ARM_PIN, TEST_ARM),
        (PERCEPTION_PIN, TEST_PERCEPTION),
        (LOCATIONS_PIN, TEST_LOCATIONS),
        (ITEM_MANIPULATION_PIN, ITEM_MANIPULATION),
        (POSTURES_PIN, POSTURES),
        (BRAIN_MODEL_PIN, BRAIN_MODEL),
    ]
    .into_iter()
    .map(|(pin, document)| {
        (
            pin.to_owned(),
            Arc::new(ContractShape::parse(document, pin).unwrap()),
        )
    })
    .collect();
    let links = robots
        .iter()
        .map(|robot| (robot.name.clone(), robot_links()))
        .collect();
    let nodes = robots
        .iter()
        .flat_map(|robot| robot.instances.iter().map(|i| node_of(robot, i)))
        .collect();
    let fleet = Fleet {
        version: "0.0.0-test".to_owned(),
        core_node: CORE.to_owned(),
        nodes,
        robots: robots
            .into_iter()
            .map(|robot| (robot.name.clone(), robot))
            .collect(),
        ..Fleet::default()
    };
    Snapshot {
        fleet,
        contracts,
        unreadable: BTreeMap::new(),
        models: BTreeMap::new(),
        links,
        unread_links: BTreeSet::new(),
        ready: true,
    }
}

pub fn allowed() -> AllowedContracts {
    AllowedContracts::parse("test_arm:v1, test_perception:v1").unwrap()
}

/// A workflow from its JSON value.
pub fn workflow(value: &Json) -> Workflow {
    Workflow::parse(&value.to_string())
        .unwrap_or_else(|refusals| panic!("the workflow does not parse: {refusals}"))
}

/// The plan of `workflow` with each role bound to the robot of its name,
/// in a run of `attendance`.
pub fn plan(workflow: &Json, attendance: Attendance) -> Plan {
    let roles: Vec<Robot> = self::workflow(workflow)
        .roles
        .keys()
        .map(|role| robot(role.as_str()))
        .collect();
    plan_on(workflow, attendance, &snapshot(roles))
}

/// The plan of `workflow` on the fleet of `snapshot`, with each role bound
/// to the robot of its name, in a run of `attendance`.
pub fn plan_on(workflow: &Json, attendance: Attendance, snapshot: &Snapshot) -> Plan {
    plan_starting_at(workflow, attendance, snapshot, None)
}

/// The plan of `workflow` on robots with the contracts of the reset
/// ([`robot_with_a_reset`]), each role bound to the robot of its name, in a
/// run of `attendance` that starts at the stage `start_stage`, when given.
pub fn plan_with_a_reset(
    workflow: &Json,
    attendance: Attendance,
    start_stage: Option<&str>,
) -> Plan {
    let roles: Vec<Robot> = self::workflow(workflow)
        .roles
        .keys()
        .map(|role| robot_with_a_reset(role.as_str()))
        .collect();
    plan_starting_at(
        workflow,
        attendance,
        &snapshot(roles),
        start_stage.map(name),
    )
}

/// The plan of `workflow` on the fleet of `snapshot`, with each role bound
/// to the robot of its name, in a run of `attendance` that starts at
/// `start_stage`, when given.
pub fn plan_starting_at(
    workflow: &Json,
    attendance: Attendance,
    snapshot: &Snapshot,
    start_stage: Option<Name>,
) -> Plan {
    let workflow = self::workflow(workflow);
    let binding: BTreeMap<Name, RobotName> = workflow
        .roles
        .keys()
        .map(|role| (role.clone(), robot_name(role.as_str())))
        .collect();
    let choices = RunChoices {
        attendance,
        confirmed: Default::default(),
        incidents: &Incidents::None,
        poll: workflow_documents::Bound::from_seconds(0.5).unwrap(),
        cancel_timeout: Duration::from_secs(10),
        watch: Default::default(),
        of_a_trial: false,
        start_stage,
    };
    checker::plan(Arc::new(workflow), snapshot, &allowed(), &binding, choices)
        .unwrap_or_else(|errors| panic!("the workflow does not hold: {errors:#?}"))
}

/// A workflow of one role named after its robot, with one stage and an
/// assumption on the reach of the block.
pub fn one_arm(role: &str, tree: Json, safe_state: Json) -> Json {
    json!({
        "workflow_schema": "workflow/v1",
        "manifest": { "name": "test", "revision": 1 },
        "task": { "objective": "Move a block" },
        "contracts": { "arm": "test_arm:v1", "eyes": "test_perception:v1" },
        "roles": { role: {} },
        "observations": {
            "target": { "member": "arm.find", "role": role, "args": { "description": "block" } },
        },
        "assumptions": {
            "in_reach": { "kind": "reach", "says": "The block is in reach", "check": "target.found" },
        },
        "success": "true",
        "safe_state": { role: safe_state },
        "stages": [stage(json!({ role: { "tree": tree } }))],
    })
}

/// The stage `work` with the lanes `actions`, the one stage of a workflow
/// of the tests.
pub fn stage(actions: Json) -> Json {
    json!({ "id": "work", "label": "Do the work", "actions": actions })
}

/// The step `id`: a rest of the arm at home for 1 s, within 10 s.
pub fn rest(id: &str) -> Json {
    json!({ "id": id, "timeout_s": 10, "call": { "member": "arm.home", "args": { "duration_s": 1 } } })
}

/// A safe state that sends the arm home, within 10 s.
pub fn home() -> Json {
    json!([{ "id": "home", "timeout_s": 10, "call": { "member": "arm.home", "args": { "duration_s": 2 } } }])
}

/// `value` with a second role `beta` whose lane is `beta_tree`, on the robot
/// `beta`.
pub fn with_beta(mut value: Json, beta_tree: Json) -> Json {
    value["roles"]["beta"] = json!({});
    value["stages"][0]["actions"]["beta"] = json!({ "tree": beta_tree });
    value
}

/// The validation of a signed-off sweep with the work cell parameters and
/// the envelope given as JSON, and thresholds that a run of each that counts
/// meets.
pub fn validation(parameters: Json, envelope: Json) -> Validation {
    let thresholds = json!({
        "completed_at_least": 1.0, "unsafe_events_at_most": 0,
        "false_successes_at_most": 0.0, "false_assumption_checks_at_most": 0,
    });
    Validation::new(
        serde_json::from_value(thresholds).unwrap(),
        serde_json::from_value(parameters).unwrap(),
        serde_json::from_value(envelope).unwrap(),
    )
    .unwrap()
}

/// The answer of a scripted call: after how long, how it ends, how it ends
/// when the director cancels it first (`None`: cancelled), and the feedback
/// messages of a goal, each with how long after the call it comes.
#[derive(Clone, Debug)]
pub struct Answer {
    pub after: Duration,
    pub end: CallEnd,
    pub on_cancel: Option<CallEnd>,
    pub feedback: Vec<(Duration, Json)>,
}

impl Answer {
    pub fn now(result: Json) -> Answer {
        Answer {
            after: Duration::ZERO,
            end: CallEnd::Completed(result),
            on_cancel: None,
            feedback: Vec::new(),
        }
    }

    pub fn after(seconds: u64, result: Json) -> Answer {
        Answer {
            after: Duration::from_secs(seconds),
            end: CallEnd::Completed(result),
            on_cancel: None,
            feedback: Vec::new(),
        }
    }

    pub fn failing(kind: &str) -> Answer {
        let failure = Failure::new(kind, format!("scripted {kind}"));
        Answer {
            after: Duration::ZERO,
            end: CallEnd::Failed(failure),
            on_cancel: None,
            feedback: Vec::new(),
        }
    }

    /// A call that its producer refuses with `kind`.
    pub fn refusing(kind: &str) -> Answer {
        Answer {
            end: CallEnd::Refused(Failure::new(kind, format!("scripted {kind}"))),
            ..Answer::failing(kind)
        }
    }

    /// A goal that a client other than the director cancels, for `reason`.
    pub fn cancelled_by_another_client(reason: &str) -> Answer {
        Answer {
            end: CallEnd::Cancelled {
                asked: false,
                reason: reason.to_owned(),
            },
            ..Answer::now(Json::Null)
        }
    }

    /// This answer, with each message of `feedback` given `seconds` after
    /// the call.
    pub fn with_feedback(self, feedback: Vec<(u64, Json)>) -> Answer {
        Answer {
            feedback: feedback
                .into_iter()
                .map(|(seconds, message)| (Duration::from_secs(seconds), message))
                .collect(),
            ..self
        }
    }

    /// A call that never ends by itself.
    pub fn hangs() -> Answer {
        Answer {
            after: Duration::from_secs(1_000_000),
            end: CallEnd::Completed(Json::Null),
            on_cancel: None,
            feedback: Vec::new(),
        }
    }

    /// A goal that never ends by itself, nor within the cancel timeout
    /// once cancelled.
    pub fn hangs_past_its_cancel() -> Answer {
        Answer {
            on_cancel: Some(CallEnd::Unknown),
            ..Answer::hangs()
        }
    }
}

/// A call the host received.
#[derive(Clone, Debug, PartialEq)]
pub struct Sent {
    pub role: String,
    pub member: String,
    pub request: Json,
    pub at_s: f64,
    pub cancelled: bool,
}

/// A host whose calls answer from a script per member, in order, with the
/// last answer kept for the calls past it. Its clock is tokio's, paused in
/// each test, so a run takes no wall time.
pub struct ScriptedHost {
    start: tokio::time::Instant,
    answers: Mutex<BTreeMap<String, VecDeque<Answer>>>,
    topics: Mutex<BTreeMap<String, (Json, u64)>>,
    /// Counts the messages published, so a read that waits for one wakes.
    published: watch::Sender<u64>,
    /// The messages to publish at their run time: `(at, member, message)`.
    scheduled: Mutex<Vec<(u64, String, Json)>>,
    /// The nanoseconds the clock moved at its readings, when it moves at
    /// each reading as wall time does.
    readings: Option<AtomicU64>,
    pub sent: Mutex<Vec<Sent>>,
    pub events: Mutex<Vec<Event>>,
    pub leases: Mutex<Vec<(String, bool)>>,
    /// How many events the host had given at each lease change.
    pub events_before_lease: Mutex<Vec<usize>>,
    /// Why the daemon refuses each close of a lease, when it does.
    pub close_refusal: Mutex<Option<String>>,
    /// Whether `fleet.check_move` answers that the stack is halted.
    stack_halted: bool,
    /// How long the daemon takes to open a lease.
    opening: Duration,
    /// How long the daemon takes to close a lease.
    closing: Duration,
    /// How long after its time each wait wakes.
    waking_late: Duration,
}

/// The run clock starts at 1 s, so 0 never reads as a time.
pub const START_NS: u64 = 1_000_000_000;

impl ScriptedHost {
    pub fn new() -> ScriptedHost {
        ScriptedHost {
            start: tokio::time::Instant::now(),
            answers: Mutex::new(BTreeMap::new()),
            topics: Mutex::new(BTreeMap::new()),
            published: watch::Sender::new(0),
            scheduled: Mutex::new(Vec::new()),
            readings: None,
            sent: Mutex::new(Vec::new()),
            events: Mutex::new(Vec::new()),
            leases: Mutex::new(Vec::new()),
            events_before_lease: Mutex::new(Vec::new()),
            close_refusal: Mutex::new(None),
            stack_halted: false,
            opening: Duration::ZERO,
            closing: Duration::ZERO,
            waking_late: Duration::ZERO,
        }
    }

    /// A clock that moves by a nanosecond at each reading, as wall time
    /// moves between any two readings.
    pub fn moving_at_each_reading(self) -> ScriptedHost {
        ScriptedHost {
            readings: Some(AtomicU64::new(0)),
            ..self
        }
    }

    /// Wakes each wait `late` after its time, as a loaded runtime polls a
    /// lane after its clock passed the time.
    pub fn waking_late_by(self, late: Duration) -> ScriptedHost {
        ScriptedHost {
            waking_late: late,
            ..self
        }
    }

    /// A host whose `fleet.check_move` answers that the stack is halted.
    pub fn with_the_stack_halted(self) -> ScriptedHost {
        ScriptedHost {
            stack_halted: true,
            ..self
        }
    }

    /// Closes each lease `after` it was asked.
    pub fn closes_leases_after(self, after: Duration) -> ScriptedHost {
        ScriptedHost {
            closing: after,
            ..self
        }
    }

    /// Opens each lease `after` it was asked.
    pub fn opens_leases_after(self, after: Duration) -> ScriptedHost {
        ScriptedHost {
            opening: after,
            ..self
        }
    }

    /// Answers the calls of `member` with `answers`, in order.
    pub fn answer(self, member: &str, answers: Vec<Answer>) -> ScriptedHost {
        self.answers
            .lock()
            .unwrap()
            .insert(member.to_owned(), answers.into());
        self
    }

    /// Publishes `message` on the topic `member` once the run reaches
    /// `seconds`.
    pub fn publishes_at(self, seconds: u64, member: &str, message: Json) -> ScriptedHost {
        let at = START_NS + Duration::from_secs(seconds).as_nanos() as u64;
        self.scheduled
            .lock()
            .unwrap()
            .push((at, member.to_owned(), message));
        self
    }

    /// Delivers each scheduled message whose run time came.
    fn deliver_due(&self) {
        let now = self.now();
        let mut scheduled = self.scheduled.lock().unwrap();
        let (due, later): (Vec<_>, Vec<_>) = std::mem::take(&mut *scheduled)
            .into_iter()
            .partition(|(at, _, _)| *at <= now);
        *scheduled = later;
        let mut topics = self.topics.lock().unwrap();
        for (at, member, message) in due {
            topics.insert(member, (message, at));
        }
    }

    /// Sets the latest message of the topic `member`, arrived now.
    pub fn publish(&self, member: &str, message: Json) {
        let now = self.now();
        self.topics
            .lock()
            .unwrap()
            .insert(member.to_owned(), (message, now));
        self.published.send_modify(|count| *count += 1);
    }

    /// The members called, in order.
    pub fn members(&self) -> Vec<String> {
        self.sent
            .lock()
            .unwrap()
            .iter()
            .map(|sent| sent.member.clone())
            .collect()
    }

    pub fn calls_of(&self, member: &str) -> Vec<Sent> {
        self.sent
            .lock()
            .unwrap()
            .iter()
            .filter(|sent| sent.member == member)
            .cloned()
            .collect()
    }

    /// The kinds of the events given, with their step, in order.
    pub fn event_kinds(&self) -> Vec<(EventKind, String)> {
        self.events
            .lock()
            .unwrap()
            .iter()
            .map(|event| (event.kind, event.step.clone()))
            .collect()
    }

    /// The details of each event of `kind`, in the order of the events.
    pub fn event_details(&self, kind: EventKind) -> Vec<Json> {
        self.events
            .lock()
            .unwrap()
            .iter()
            .filter(|event| event.kind == kind)
            .map(|event| event.details.clone())
            .collect()
    }

    fn next_answer(&self, member: &str) -> Answer {
        let mut answers = self.answers.lock().unwrap();
        let queue = answers
            .get_mut(member)
            .unwrap_or_else(|| panic!("no answer of `{member}` is scripted"));
        match queue.len() {
            0 => panic!("no answer of `{member}` is left"),
            1 => queue.front().cloned().unwrap(),
            _ => queue.pop_front().unwrap(),
        }
    }
}

impl Host for ScriptedHost {
    fn now(&self) -> u64 {
        let moved = self
            .readings
            .as_ref()
            .map_or(0, |readings| readings.fetch_add(1, Ordering::Relaxed));
        START_NS + self.start.elapsed().as_nanos() as u64 + moved
    }

    fn wall_now(&self) -> u64 {
        self.now()
    }

    async fn until(&self, _role: &str, at: u64) {
        let due = self.start + Duration::from_nanos(at.saturating_sub(START_NS));
        tokio::time::sleep_until(due + self.waking_late).await
    }

    async fn call(
        &self,
        target: &Target,
        request: Json,
        cancel: CancellationToken,
        feedback: Option<Feedback<'_>>,
    ) -> CallEnd {
        let called = tokio::time::Instant::now();
        let index = {
            let mut sent = self.sent.lock().unwrap();
            sent.push(Sent {
                role: target.role.to_string(),
                member: target.member.to_string(),
                request,
                at_s: (self.now() - START_NS) as f64 / 1e9,
                cancelled: false,
            });
            sent.len() - 1
        };
        let answer = self.next_answer(target.member.as_str());
        let answered = async {
            for (after, message) in &answer.feedback {
                tokio::time::sleep_until(called + *after).await;
                if let Some(feedback) = feedback {
                    feedback(message.clone());
                }
            }
            tokio::time::sleep_until(called + answer.after).await;
        };
        tokio::select! {
            () = answered => answer.end,
            _ = cancel.cancelled() => {
                self.sent.lock().unwrap()[index].cancelled = true;
                answer.on_cancel.unwrap_or(CallEnd::Cancelled { asked: true, reason: "cancelled".to_owned() })
            }
        }
    }

    fn latest(&self, target: &Target) -> Option<(Json, u64)> {
        self.deliver_due();
        self.topics
            .lock()
            .unwrap()
            .get(target.member.as_str())
            .cloned()
    }

    async fn message_arrives(&self, target: &Target) {
        let due = self
            .scheduled
            .lock()
            .unwrap()
            .iter()
            .find(|(_, member, _)| member == target.member.as_str())
            .map(|(at, _, _)| *at);
        if let Some(at) = due {
            let after = Duration::from_nanos(at.saturating_sub(START_NS));
            tokio::time::sleep_until(self.start + after).await;
            return;
        }
        let mut published = self.published.subscribe();
        let _ = published
            .wait_for(|_| {
                self.topics
                    .lock()
                    .unwrap()
                    .contains_key(target.member.as_str())
            })
            .await;
    }

    async fn joining(&self, _name: &Name, _nth: u64) -> Joining {
        Joining::AsFound
    }

    async fn stack_halted(&self, _target: &Target) -> bool {
        self.stack_halted
    }

    async fn set_lease_open(&self, robot: &RobotName, open: bool) -> Result<(), String> {
        if let Some(refusal) = self.close_refusal.lock().unwrap().clone()
            && !open
        {
            return Err(refusal);
        }
        tokio::time::sleep(match open {
            true => self.opening,
            false => self.closing,
        })
        .await;
        let given = self.events.lock().unwrap().len();
        self.events_before_lease.lock().unwrap().push(given);
        self.leases.lock().unwrap().push((robot.to_string(), open));
        Ok(())
    }

    fn event(&self, event: Event) {
        self.events.lock().unwrap().push(event);
    }
}

/// The answer of `find` for a block in reach, in the robot frame at
/// [`FOUND_AT`].
pub fn found() -> Json {
    json!({
        "found": true,
        "item_id": "b1",
        "item_point": { "frame": LINKS[0], "timestamp": FOUND_AT, "position": [0.3, 0.0, 0.1] },
        "kind": "block",
        "count": "1",
    })
}
