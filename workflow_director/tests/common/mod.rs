//! What the tests of the director run it against: the generated harness, control_core's scripted fleet served on
//! the fleet mock of the harness, the director its client, and one simulated robot `alpha` whose instance
//! `alpha_arm` implements `test_arm:v1` and answers its `home` action. Each test binary compiles its own copy, so
//! a helper that only one of them calls is unused in the others.
#![allow(dead_code)]

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use control_core::test_support::fleet::{
    RobotKind, ScriptedContract, ScriptedDocument, ScriptedEndpoint, ScriptedFleet,
    ScriptedInstance, ScriptedNode, ScriptedRobot, ScriptedStack,
};
use peppy_codec::MessageCodec;
use peppy_codec::contract::{InterfaceKind, MessageSide, PeppyContractParser};
use peppygen::Parameters;
use peppygen::fixtures::exposed_actions::director::run;
use peppygen::fixtures::exposed_services::director::robots;
use peppygen::fixtures::harness::{Config, Harness, Mocks};
use peppygen::mock::deps::fleet;
use peppylib::Payload;
use peppylib::messaging::NonEmptyPayload;
use peppylib::messaging::{EndpointRef, SenderTarget, ServedTarget, TopicMessenger};
use peppylib::messaging::{Failure, FailureKindName};
use peppylib::testing::{MockActionServerCore, MockServiceCore};
use serde_json::{Value, json};
use workflow_director::Fault;
use workflow_documents::lock::UNKNOWN_PEPPY;

/// How long the wire may take for any one exchange.
pub const WIRE: Duration = Duration::from_secs(10);
/// How often a test reads the director again while it waits for the director to see the fleet.
pub const SETTLE: Duration = Duration::from_millis(50);
/// How long a mock waits for the next request of the director.
const IDLE: Duration = Duration::from_secs(3600);
/// The arm of the tests, as the fleet serves it.
pub const TEST_ARM: &str = include_str!("../fixtures/test_arm.json5");
/// The pin of the arm in the listing.
pub const ARM_PIN: &str = "1111111111111111111111111111111111111111111111111111111111111111";
/// The contract of the locations the arm knows, as the hub gives it, and its pin in the listing.
pub const LOCATIONS: &str = include_str!("../fixtures/locations.json5");
pub const LOCATIONS_PIN: &str = "3333333333333333333333333333333333333333333333333333333333333333";
const IDENTITY_PIN: &str = "4444444444444444444444444444444444444444444444444444444444444444";
const IDENTITY: &str = include_str!("../fixtures/robot_identity.json5");
/// The robot of the tests.
pub const ROBOT: &str = "alpha";
/// The robot frame of the arm, in which `find` gives the point of the block.
pub const ROBOT_FRAME: &str = "base_link";
/// The time at which `find` measured the block, on the clock of transforms.
pub const FOUND_AT: &str = "2026-11-18T12:00:00.250000000Z";
/// The instance of the robot that serves the arm.
pub const ARM_INSTANCE: &str = "alpha_arm";
/// The name of that instance in the copy of the robot.
const ARM_NAME: &str = "arm";
/// The node of that instance.
const ARM_NODE: &str = "test_arm_node";

/// How many journals of ended runs a director of the tests keeps, unless a test names its own bound.
const JOURNAL_MAX_RUNS: u32 = 100;

/// How long a cancelled goal has to end, for a director of the tests.
pub const CANCEL_TIMEOUT: Duration = Duration::from_secs(1);

/// The parameters of a director whose journals live in `journal_root`, keeping those of `journal_max_runs` ended
/// runs, which allows the arm of the tests.
pub fn parameters(journal_root: &std::path::Path, journal_max_runs: u32) -> Parameters {
    Parameters {
        allowed_contracts: "test_arm:v1".to_owned(),
        cancel_timeout_s: CANCEL_TIMEOUT.as_secs_f64(),
        journal_max_mib: 64,
        journal_max_runs,
        journal_root: journal_root.display().to_string(),
        poll_s: 0.1,
    }
}

/// The peppy release that the stack of the tests runs, unless a rig names
/// another build.
const RELEASE: &str = "0.36.0";

/// `alpha`, of `kind`, whose instance `alpha_arm` serves the arm of the tests and the locations it knows.
fn alpha(kind: RobotKind) -> ScriptedRobot {
    let contract = |name: &str, sha256: &str| ScriptedContract {
        name: name.to_owned(),
        tag: "v1".to_owned(),
        sha256: sha256.to_owned(),
        instances: vec![ARM_NAME.to_owned()],
    };
    ScriptedRobot {
        kind,
        instances: vec![ScriptedInstance {
            name: ARM_NAME.to_owned(),
            id: ARM_INSTANCE.to_owned(),
            node: ARM_NODE.to_owned(),
            node_tag: "v1".to_owned(),
        }],
        contracts: vec![
            contract("test_arm", ARM_PIN),
            contract("locations", LOCATIONS_PIN),
        ],
        ..ScriptedRobot::named(ROBOT)
    }
}

/// The slot at which the arm serves `contract`: the one of its name.
fn slot_of(contract: &str) -> ScriptedEndpoint {
    ScriptedEndpoint {
        slot: contract.to_owned(),
        contract: contract.to_owned(),
        contract_tag: "v1".to_owned(),
    }
}

fn endpoint_of(contract: &str) -> EndpointRef {
    slot_of(contract)
        .slot
        .parse()
        .expect("a slot is an endpoint")
}

/// What the arm serves the members of `contract` as.
fn served(contract: &str) -> peppygen::Result<ServedTarget> {
    Ok(SenderTarget::contract(contract, "v1")?.at(endpoint_of(contract)))
}

/// The stack of the tests on `core_node`, running the peppy build `version`, whose client is the director
/// `director`: the documents of the arm and of its locations, and the node of `alpha_arm`.
fn the_stack(core_node: String, director: &str, version: &str) -> ScriptedStack {
    let document = |name: &str, sha256: &str, document: &str| ScriptedDocument {
        name: name.to_owned(),
        tag: "v1".to_owned(),
        sha256: sha256.to_owned(),
        document: document.to_owned(),
    };
    ScriptedStack {
        core_node,
        version: version.to_owned(),
        client: Some(director.to_owned()),
        documents: vec![
            document("test_arm", ARM_PIN, TEST_ARM),
            document("locations", LOCATIONS_PIN, LOCATIONS),
        ],
        nodes: vec![ScriptedNode {
            name: ARM_NODE.to_owned(),
            tag: "v1".to_owned(),
            endpoints: vec![slot_of("test_arm"), slot_of("locations")],
            manifest_sha256: "a".repeat(64),
            commit: "0123456".to_owned(),
        }],
    }
}

/// Serves `scripted` on every member of `mock`, the fleet mock of the harness.
fn serve_the_fleet(mock: fleet::Mock, scripted: &ScriptedFleet) {
    let fleet::Mock {
        list,
        take,
        release,
        open,
        close,
        check_move,
        changes,
        lease,
        ..
    } = mock;
    control_core::serve_fleet_list!(list, scripted);
    control_core::serve_fleet_take!(take, scripted);
    control_core::serve_fleet_release!(release, scripted);
    control_core::serve_fleet_open!(open, scripted);
    control_core::serve_fleet_close!(close, scripted);
    control_core::serve_fleet_check_move!(check_move, scripted);
    control_core::serve_fleet_changes!(changes, scripted);
    control_core::serve_fleet_lease!(lease, scripted);
}

/// `alpha` leaves the stack and joins it again as a physical robot, once the director lists it so.
pub async fn alpha_becomes_physical(rig: &Rig) -> peppygen::Result<()> {
    rig.fleet.leave(ROBOT);
    rig.fleet.join(alpha(RobotKind::Physical));
    loop {
        let listed = listed_robots(rig).await?;
        if listed
            .robots
            .iter()
            .any(|robot| robot.name == ROBOT && robot.kind == RobotKind::Physical.as_str())
        {
            return Ok(());
        }
        tokio::time::sleep(SETTLE).await;
    }
}

/// How the `home` goals of the arm end.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Home {
    /// At home at once.
    AtOnce,
    /// Never: the goal stays until the director cancels it.
    Never,
    /// The first goal stays until the director cancels it; every later goal is at home at once.
    NeverFirst,
    /// The first goal ends cancelled by another client, as a stop of the robot ends it; every later goal is at home
    /// at once.
    StoppedFirst,
    /// The first goal stays until the director cancels it, and the producer of the arm then stops, as a process that
    /// dies during the cancel; no goal of `home` reaches it after.
    DiesOnCancel,
}

/// The arm of `alpha` on the session of `harness`: it answers each `home` goal as `home` says, counts the goals, and
/// tells `arrived` of each; it goes to each place a `go_to` goal names, and keeps the names in `visited`; it grabs
/// at each `grab` goal, keeps the goals in `grabbed`, gives a feedback message that does not decode and then those of
/// `GRAB_REPORTS`, and completes once the test gives `grabs` a permit, or, at a cancel, gives `LATE_REPORT`, counts
/// the grab in `grabs_cancelled` and ends cancelled; it serves `locations:v1`, knowing the locations of `known`,
/// which a teach replaces, each one taught with no frame in its robot frame, and keeps the locations of the last teach
/// request as it came in `taught`; and it answers each `find` once the test
/// gives `finds` a permit, with a block found in its robot frame at `FOUND_AT`.
pub struct ScriptedArm {
    pub goals: Arc<Mutex<u32>>,
    pub arrived: Arc<tokio::sync::Notify>,
    pub visited: Arc<Mutex<Vec<String>>>,
    pub grabbed: Arc<Mutex<Vec<Value>>>,
    pub grabs: Arc<tokio::sync::Semaphore>,
    /// How many grabs got a cancel and gave their `LATE_REPORT`.
    pub grabs_cancelled: Arc<Mutex<u32>>,
    /// The locations the arm knows, as `list` gives them.
    pub known: Arc<Mutex<Vec<Value>>>,
    /// The locations of the last teach request, as the director sent them.
    pub taught: Arc<Mutex<Vec<Value>>>,
    pub finds: Arc<tokio::sync::Semaphore>,
    /// The error reply, a failure kind and its message, that each answer of `find` gives while it is set.
    pub find_fails: Arc<Mutex<Option<(String, String)>>>,
    /// Told when a `DiesOnCancel` arm gets the cancel of its goal.
    pub cancelled: Arc<tokio::sync::Notify>,
}

/// The surface `name` in map, as `list` of locations:v1 gives it.
fn surface_in_map(name: &str) -> Value {
    json!({
        "name": name,
        "kind": "surface",
        "frame": "map",
        "position": [0.0, 0.0, 0.0],
        "orientation": [0.0, 0.0, 0.0, 1.0],
        "size": [0.0, 0.0, 0.0],
    })
}

/// A location that teach of locations:v1 takes, as the arm knows it after: in [`ROBOT_FRAME`] when it gives no
/// frame.
fn taught_location(mut location: Value) -> Value {
    if location.get("frame").is_none() {
        location["frame"] = json!(ROBOT_FRAME);
    }
    location
}

impl ScriptedArm {
    /// The name of each location the arm knows, in order.
    pub fn known_names(&self) -> Vec<String> {
        self.known
            .lock()
            .unwrap()
            .iter()
            .map(|location| location["name"].as_str().unwrap_or_default().to_owned())
            .collect()
    }

    pub async fn serve(
        harness: &Harness,
        core_node: &str,
        home: Home,
        known: &[&str],
    ) -> peppygen::Result<ScriptedArm> {
        let known = Arc::new(Mutex::new(
            known
                .iter()
                .map(|place| surface_in_map(place))
                .collect::<Vec<_>>(),
        ));
        let taught = Arc::new(Mutex::new(Vec::new()));
        let visited = Arc::new(Mutex::new(Vec::new()));
        let places =
            PeppyContractParser::from_content(LOCATIONS).expect("the locations contract parses");
        let listing = places
            .message_format(InterfaceKind::Service, "list", MessageSide::Response)
            .expect("list gives a response")
            .clone();
        let teaching = places
            .message_format(InterfaceKind::Service, "teach", MessageSide::Request)
            .expect("teach takes a request")
            .clone();
        let identity = served("locations")?;
        let list = MockServiceCore::listen(
            harness.session(),
            core_node,
            ARM_INSTANCE,
            identity.clone(),
            "list",
        )
        .await?;
        let teach = MockServiceCore::listen(
            harness.session(),
            core_node,
            ARM_INSTANCE,
            identity,
            "teach",
        )
        .await?;
        {
            let (known, listing) = (Arc::clone(&known), listing.clone());
            tokio::spawn(async move {
                let codec = MessageCodec::new("list response", &listing).expect("a codec of list");
                while let Ok((_, responder)) = list.next_request(IDLE).await {
                    let answer = json!({ "locations": *known.lock().unwrap() });
                    let payload = codec.encode(&answer).expect("a list response encodes");
                    let _ = responder.respond(Payload::from(payload)).await;
                }
            });
        }
        {
            let (known, taught) = (Arc::clone(&known), Arc::clone(&taught));
            tokio::spawn(async move {
                let request =
                    MessageCodec::new("teach request", &teaching).expect("a codec of teach");
                let response =
                    MessageCodec::new("teach response", &listing).expect("a codec of teach");
                while let Ok((context, responder)) = teach.next_request(IDLE).await {
                    let decoded = request
                        .decode(context.message().payload_bytes().as_ref())
                        .expect("a teach request decodes");
                    let Value::Array(locations) = decoded["locations"].clone() else {
                        panic!("a teach request gives a list of locations: {decoded}")
                    };
                    taught.lock().unwrap().clone_from(&locations);
                    *known.lock().unwrap() = locations.into_iter().map(taught_location).collect();
                    let answer = json!({ "locations": *known.lock().unwrap() });
                    let payload = response.encode(&answer).expect("a teach response encodes");
                    let _ = responder.respond(Payload::from(payload)).await;
                }
            });
        }
        let target = served("test_arm")?;
        let finds = Arc::new(tokio::sync::Semaphore::new(0));
        let find_fails: Arc<Mutex<Option<(String, String)>>> = Arc::new(Mutex::new(None));
        let finding = MockServiceCore::listen(
            harness.session(),
            core_node,
            ARM_INSTANCE,
            target.clone(),
            "find",
        )
        .await?;
        {
            let finds = Arc::clone(&finds);
            let find_fails = Arc::clone(&find_fails);
            let arm =
                PeppyContractParser::from_content(TEST_ARM).expect("the arm of the tests parses");
            let response = arm
                .message_format(InterfaceKind::Service, "find", MessageSide::Response)
                .expect("find gives a response")
                .clone();
            tokio::spawn(async move {
                let codec = MessageCodec::new("find response", &response).expect("a codec of find");
                while let Ok((_, responder)) = finding.next_request(IDLE).await {
                    let Ok(permit) = finds.acquire().await else {
                        return;
                    };
                    permit.forget();
                    let fails = find_fails.lock().unwrap().clone();
                    if let Some((kind, message)) = fails {
                        let kind =
                            FailureKindName::parse(&kind).expect("a failure kind of the tests");
                        let _ = responder.respond_failure(Failure::new(kind, message)).await;
                        continue;
                    }
                    let found = json!({
                        "found": true,
                        "item_id": "b1",
                        "item_point": { "frame": ROBOT_FRAME, "timestamp": FOUND_AT, "position": [0.3, 0.0, 0.1] },
                        "kind": "block",
                        "count": "1",
                    });
                    let payload = codec.encode(&found).expect("a find response encodes");
                    let _ = responder.respond(Payload::from(payload)).await;
                }
            });
        }
        let mut going = MockActionServerCore::expose(
            harness.session(),
            core_node,
            ARM_INSTANCE,
            target.clone(),
            "go_to",
            false,
        )
        .await?;
        {
            let arm =
                PeppyContractParser::from_content(TEST_ARM).expect("the arm of the tests parses");
            let goal = arm
                .message_format(InterfaceKind::Action, "go_to", MessageSide::Goal)
                .expect("go_to takes a goal")
                .clone();
            let result = arm
                .message_format(InterfaceKind::Action, "go_to", MessageSide::Result)
                .expect("go_to gives a result")
                .clone();
            let visited = Arc::clone(&visited);
            tokio::spawn(async move {
                let goal = MessageCodec::new("go_to goal", &goal).expect("a codec of the goal");
                let result =
                    MessageCodec::new("go_to result", &result).expect("a codec of the result");
                while let Ok(pending) = going.next_goal(IDLE).await {
                    let asked = goal
                        .decode(pending.request_bytes())
                        .expect("a go_to goal decodes");
                    visited
                        .lock()
                        .unwrap()
                        .push(asked["place"].as_str().unwrap_or_default().to_owned());
                    let Ok(goal) = pending.accept(Payload::new()).await else {
                        continue;
                    };
                    let arrived = result
                        .encode(&json!({ "arrived": true }))
                        .expect("a result of go_to");
                    let _ = goal.complete(Payload::from(arrived)).await;
                }
            });
        }
        let grabbed = Arc::new(Mutex::new(Vec::new()));
        let grabs = Arc::new(tokio::sync::Semaphore::new(0));
        let grabs_cancelled = Arc::new(Mutex::new(0));
        let mut grabbing = MockActionServerCore::expose(
            harness.session(),
            core_node,
            ARM_INSTANCE,
            target.clone(),
            "grab",
            true,
        )
        .await?;
        {
            let arm =
                PeppyContractParser::from_content(TEST_ARM).expect("the arm of the tests parses");
            let goal = arm
                .message_format(InterfaceKind::Action, "grab", MessageSide::Goal)
                .expect("grab takes a goal")
                .clone();
            let result = arm
                .message_format(InterfaceKind::Action, "grab", MessageSide::Result)
                .expect("grab gives a result")
                .clone();
            let feedback = arm
                .message_format(InterfaceKind::Action, "grab", MessageSide::Feedback)
                .expect("grab gives a feedback")
                .clone();
            let grabbed = Arc::clone(&grabbed);
            let grabs = Arc::clone(&grabs);
            let grabs_cancelled = Arc::clone(&grabs_cancelled);
            tokio::spawn(async move {
                let goal = MessageCodec::new("grab goal", &goal).expect("a codec of the goal");
                let result =
                    MessageCodec::new("grab result", &result).expect("a codec of the result");
                let feedback =
                    MessageCodec::new("grab feedback", &feedback).expect("a codec of the feedback");
                assert!(
                    feedback.decode(&UNREADABLE_FEEDBACK).is_err(),
                    "the unreadable feedback of the arm does not decode"
                );
                while let Ok(pending) = grabbing.next_goal(IDLE).await {
                    let asked = goal
                        .decode(pending.request_bytes())
                        .expect("a grab goal decodes");
                    let item_id = asked["item_id"].clone();
                    grabbed.lock().unwrap().push(asked);
                    let Ok(goal) = pending.accept(Payload::new()).await else {
                        continue;
                    };
                    let publish = |message: Vec<u8>| {
                        let goal = Arc::clone(&goal);
                        async move {
                            let payload = NonEmptyPayload::try_new(Payload::from(message))
                                .expect("a feedback of grab holds bytes");
                            let _ = goal.publish_feedback(payload).await;
                        }
                    };
                    publish(UNREADABLE_FEEDBACK.to_vec()).await;
                    for report in GRAB_REPORTS {
                        publish(
                            feedback
                                .encode(&grab_report(report))
                                .expect("a feedback of grab"),
                        )
                        .await;
                    }
                    let permit = tokio::select! {
                        permit = grabs.acquire() => permit,
                        () = goal.cancel_signal() => {
                            publish(feedback.encode(&grab_report(LATE_REPORT)).expect("a feedback of grab")).await;
                            let stopped = result
                                .encode(&json!({ "success": false, "item_id": "" }))
                                .expect("a result of grab");
                            // Counted before the end of the goal, so a test that saw the end of the run reads
                            // the count of each grab that the run cancelled.
                            *grabs_cancelled.lock().unwrap() += 1;
                            let _ = goal.complete_cancelled("cancelled", Payload::from(stopped)).await;
                            continue;
                        }
                    };
                    let Ok(permit) = permit else {
                        return;
                    };
                    permit.forget();
                    let done = result
                        .encode(&json!({ "success": true, "item_id": item_id }))
                        .expect("a result of grab");
                    let _ = goal.complete(Payload::from(done)).await;
                }
            });
        }
        let mut action = MockActionServerCore::expose(
            harness.session(),
            core_node,
            ARM_INSTANCE,
            target,
            "home",
            true,
        )
        .await?;
        let contract =
            PeppyContractParser::from_content(TEST_ARM).expect("the arm of the tests parses");
        let format = contract
            .message_format(InterfaceKind::Action, "home", MessageSide::Result)
            .expect("home gives a result")
            .clone();
        let codec =
            MessageCodec::new("home result", &format).expect("a codec of the result of home");
        let goals = Arc::new(Mutex::new(0));
        let arrived = Arc::new(tokio::sync::Notify::new());
        let cancelled = Arc::new(tokio::sync::Notify::new());
        let (counted, told, told_cancel) = (goals.clone(), arrived.clone(), cancelled.clone());
        tokio::spawn(async move {
            while let Ok(pending) = action.next_goal(IDLE).await {
                let number = {
                    let mut counted = counted.lock().unwrap();
                    *counted += 1;
                    *counted
                };
                let Ok(goal) = pending.accept(Payload::new()).await else {
                    continue;
                };
                told.notify_one();
                match (home, number) {
                    (Home::Never, _) | (Home::NeverFirst, 1) => {
                        tokio::spawn(async move {
                            goal.cancel_signal().await;
                            let _ = goal.complete_cancelled("cancelled", Payload::new()).await;
                        });
                    }
                    (Home::StoppedFirst, 1) => {
                        let _ = goal
                            .complete_cancelled("stopped: another client", Payload::new())
                            .await;
                    }
                    (Home::DiesOnCancel, _) => {
                        goal.cancel_signal().await;
                        told_cancel.notify_one();
                        action.stop();
                        drop(goal);
                        return;
                    }
                    (Home::AtOnce | Home::NeverFirst | Home::StoppedFirst, _) => {
                        let result = codec
                            .encode(&json!({ "at_home": true }))
                            .expect("a result of home");
                        let _ = goal.complete(Payload::from(result)).await;
                    }
                }
            }
        });
        Ok(ScriptedArm {
            goals,
            arrived,
            visited,
            grabbed,
            grabs,
            grabs_cancelled,
            known,
            taught,
            finds,
            find_fails,
            cancelled,
        })
    }
}

/// A director over the scripted fleet of `alpha` and its arm, with its journals in a directory of its own.
pub struct Rig {
    pub harness: Harness,
    pub fleet: ScriptedFleet,
    pub arm: ScriptedArm,
    pub journals: tempfile::TempDir,
    pub fault: Fault,
}

async fn serve_late_initializer(
    harness: &Harness,
    core: &str,
    online: &Arc<AtomicBool>,
) -> peppygen::Result<()> {
    let contract =
        PeppyContractParser::from_content(IDENTITY).expect("the identity contract parses");
    let urdf = format!(r#"<robot name="arm"><link name="{ROBOT_FRAME}"/></robot>"#);
    for (member, answer) in [
        (
            "get_identity",
            json!({"robot": ROBOT, "model": "openarm_v2", "core_node": core}),
        ),
        (
            "get_description",
            json!({
                "urdf": urdf,
                "srdf": "<robot name='arm'/>",
                "meshes": [],
                "digest": "0".repeat(64),
            }),
        ),
    ] {
        let service = MockServiceCore::listen(
            harness.session(),
            core,
            ARM_INSTANCE,
            served("robot_identity")?,
            member,
        )
        .await?;
        let format = contract
            .message_format(InterfaceKind::Service, member, MessageSide::Response)
            .unwrap();
        let codec = MessageCodec::new(member, format).unwrap();
        let payload = codec.encode(&answer).unwrap();
        let online = Arc::clone(online);
        tokio::spawn(async move {
            while let Ok((_, responder)) = service.next_request(IDLE).await {
                if online.load(Ordering::SeqCst) {
                    let _ = responder.respond(Payload::from(payload.clone())).await;
                } else {
                    let kind = FailureKindName::parse("resource_unavailable").unwrap();
                    let _ = responder
                        .respond_failure(Failure::new(kind, "initializer starting".to_owned()))
                        .await;
                }
            }
        });
    }
    Ok(())
}

impl Rig {
    pub async fn with_late_initializer() -> peppygen::Result<(Rig, Arc<AtomicBool>)> {
        let journals = tempfile::tempdir().expect("a temporary directory");
        let online = Arc::new(AtomicBool::new(false));
        let rig = Rig::start_on_build(
            Home::AtOnce,
            &[],
            journals,
            JOURNAL_MAX_RUNS,
            RELEASE,
            Some(&online),
        )
        .await?;
        assert_eq!(listed_robots(&rig).await?.robots[0].model, "");
        Ok((rig, online))
    }

    pub async fn start(home: Home) -> peppygen::Result<Rig> {
        Rig::knowing(home, &[]).await
    }

    /// A director over an arm that knows the places `known`.
    pub async fn knowing(home: Home, known: &[&str]) -> peppygen::Result<Rig> {
        Rig::start_on(
            home,
            known,
            tempfile::tempdir().expect("a temporary directory"),
        )
        .await
    }

    /// A director whose journals are in `journals`, as a director that starts again over the journals of its runs.
    pub async fn start_on(
        home: Home,
        known: &[&str],
        journals: tempfile::TempDir,
    ) -> peppygen::Result<Rig> {
        Rig::start_keeping(home, known, journals, JOURNAL_MAX_RUNS).await
    }

    /// A director over the journals in `journals` that keeps those of `journal_max_runs` ended runs.
    pub async fn start_keeping(
        home: Home,
        known: &[&str],
        journals: tempfile::TempDir,
        journal_max_runs: u32,
    ) -> peppygen::Result<Rig> {
        Rig::start_on_build(home, known, journals, journal_max_runs, RELEASE, None).await
    }

    /// A director over a stack that runs a peppy build that is not a release, whose version the listing gives
    /// as `unknown`.
    pub async fn start_on_unreleased_build(home: Home) -> peppygen::Result<Rig> {
        let journals = tempfile::tempdir().expect("a temporary directory");
        Rig::start_on_build(home, &[], journals, JOURNAL_MAX_RUNS, UNKNOWN_PEPPY, None).await
    }

    /// A director over the journals in `journals` that keeps those of `journal_max_runs` ended runs, on a stack
    /// that runs the peppy build `version`.
    async fn start_on_build(
        home: Home,
        known: &[&str],
        journals: tempfile::TempDir,
        journal_max_runs: u32,
        version: &str,
        initializer: Option<&Arc<AtomicBool>>,
    ) -> peppygen::Result<Rig> {
        // The codec writes the Cap'n Proto compiler the process carries into
        // this directory, once per process.
        let compilers = std::env::temp_dir().join("workflow_director_tests");
        std::fs::create_dir_all(&compilers).expect("a directory for the compiler");
        peppy_codec::compiler::extract_into(compilers);
        let config = Config {
            parameters: Some(parameters(journals.path(), journal_max_runs)),
            ..Config::default()
        };
        let fault = Fault::default();
        let raised = fault.clone();
        let (harness, Mocks { deps, .. }) = Harness::start_with(config, move |params, runner| {
            workflow_director::setup(params, runner, raised)
        })
        .await?;
        let core_node = harness
            .node_runner()
            .processor()
            .bound_core_node()
            .to_owned();
        let mut stack = the_stack(core_node.clone(), harness.instance_id(), version);
        let mut robot = alpha(RobotKind::Simulated);
        if let Some(online) = initializer {
            serve_late_initializer(&harness, &core_node, online).await?;
            stack.documents.push(ScriptedDocument {
                name: "robot_identity".to_owned(),
                tag: "v1".to_owned(),
                sha256: IDENTITY_PIN.to_owned(),
                document: IDENTITY.to_owned(),
            });
            robot.contracts.push(ScriptedContract {
                name: "robot_identity".to_owned(),
                tag: "v1".to_owned(),
                sha256: IDENTITY_PIN.to_owned(),
                instances: vec![ARM_NAME.to_owned()],
            });
            stack.nodes[0].endpoints.push(slot_of("robot_identity"));
        }
        let fleet = ScriptedFleet::launch(stack, vec![robot]);
        serve_the_fleet(deps.fleet, &fleet);
        let arm = ScriptedArm::serve(&harness, &core_node, home, known).await?;
        Ok(Rig {
            harness,
            fleet,
            arm,
            journals,
            fault,
        })
    }
}

/// Publishes the `state` of the arm, idle and holding nothing, every `period` from now on, as its instance
/// `alpha_arm` does.
pub async fn publish_state_every(
    harness: &Harness,
    period: Duration,
) -> peppygen::Result<tokio::task::JoinHandle<()>> {
    let core_node = harness
        .node_runner()
        .processor()
        .bound_core_node()
        .to_owned();
    let arm = PeppyContractParser::from_content(TEST_ARM).expect("the arm of the tests parses");
    let topic = arm
        .topic("state")
        .expect("the arm of the tests has the topic state")
        .clone();
    let format = arm
        .message_format(InterfaceKind::Topic, "state", MessageSide::Message)
        .expect("state gives a message")
        .clone();
    let codec = MessageCodec::new("state message", &format).expect("a codec of state");
    let message = codec
        .encode(&json!({ "busy": false, "holding": false }))
        .expect("a state message encodes");
    let publisher = TopicMessenger::declare_publisher(
        harness.session(),
        &core_node,
        ARM_INSTANCE,
        SenderTarget::contract("test_arm", "v1")?,
        Some(&endpoint_of("test_arm").to_wire_segment()),
        "state",
        topic.qos_profile,
        topic.retention,
    )
    .await?;
    Ok(tokio::spawn(async move {
        loop {
            let _ = publisher.publish(Payload::from(message.clone())).await;
            tokio::time::sleep(period).await;
        }
    }))
}

/// A workflow of the arm `arm`: one `home` step, and `home` again as the safe state.
pub fn home_workflow() -> String {
    json!({
        "workflow_schema": "workflow/v1",
        "manifest": { "name": "go_home", "revision": 1 },
        "task": { "objective": "Go home" },
        "contracts": { "arm": "test_arm:v1" },
        "roles": { "arm": {} },
        "success": "true",
        "safe_state": {
            "arm": [{ "id": "safe", "timeout_s": 5, "call": { "member": "arm.home", "args": { "duration_s": 0 } } }],
        },
        "stages": [{
            "id": "home",
            "label": "Move the arm to its home posture",
            "actions": {
                "arm": { "tree": { "id": "home", "timeout_s": 5, "call": { "member": "arm.home", "args": { "duration_s": 0 } } } },
            },
        }],
    })
    .to_string()
}

/// A `run` request of `workflow` with no setting, started by `tests`.
pub fn run_request(workflow: String) -> run::GoalRequestData {
    run::GoalRequestData {
        workflow: Some(workflow),
        bundle: None,
        roles: None,
        attendance: None,
        versions: None,
        confirmed: None,
        incidents: None,
        work_cell: None,
        watch: None,
        start_stage: None,
        started_by: Some("tests".to_owned()),
        caller_data: None,
    }
}

/// The instance of the director of `rig`, as the commands of its events name it.
pub fn director_instance(rig: &Rig) -> &str {
    rig.harness.instance_id()
}

/// The roles of a run of `home_workflow` on `alpha`.
pub fn on_alpha() -> String {
    json!({ "arm": ROBOT }).to_string()
}

/// The robots of the director, once it lists `alpha`: before the first feedback of the fleet, `robots` answers
/// `resource_unavailable`.
pub async fn listed_robots(rig: &Rig) -> peppygen::Result<robots::Response> {
    loop {
        match robots::poll(&rig.harness, WIRE).await {
            Ok(listed) if !listed.robots.is_empty() => return Ok(listed),
            Ok(_) => {}
            Err(error)
                if robots::Failure::of(&error)
                    .is_some_and(|failure| failure.kind.to_string() == "resource_unavailable") => {}
            Err(error) => return Err(error),
        }
        tokio::time::sleep(SETTLE).await;
    }
}

/// The stage and the sentence of each feedback message of each `grab` of the
/// arm, in order: the same sentence twice, then another.
pub const GRAB_REPORTS: [(&str, &str); 3] = [
    ("reach", "The robot moves its hand above the block"),
    ("reach", "The robot moves its hand above the block"),
    ("close", "The robot closes its hand on the block"),
];

/// The bytes of a feedback message of `grab` that does not decode, which the
/// arm gives before its reports.
pub const UNREADABLE_FEEDBACK: [u8; 3] = [0xff, 0xff, 0xff];

/// The report that the arm gives once the director cancelled its grab.
pub const LATE_REPORT: (&str, &str) = ("close", "The robot closes its hand after the cancel");

/// The feedback message of `grab` of the arm for `(stage, sentence)`.
pub fn grab_report((stage, activity): (&str, &str)) -> Value {
    json!({ "stage": stage, "activity": activity, "number": 0, "maximum": 0 })
}

/// The feedback of the run `goal` up to the end of its stream.
pub async fn feedback_messages_of(goal: &mut run::GoalHandle) -> Vec<run::Feedback> {
    let mut messages = Vec::new();
    while let Ok(feedback) = goal.on_next_feedback().await {
        messages.push(feedback);
    }
    messages
}

/// The events of the feedback of the run `goal` up to the end of its stream.
pub async fn feedback_of(goal: &mut run::GoalHandle) -> Vec<String> {
    feedback_messages_of(goal)
        .await
        .into_iter()
        .map(|feedback| feedback.event)
        .collect()
}
