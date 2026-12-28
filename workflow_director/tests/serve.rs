//! The director over the wire, against a scripted fleet and a scripted arm: the robots it lists, and a run of a
//! workflow from its goal to its end, with the calls it makes of the fleet and of the robot in order.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use peppygen::DEFAULT_FEEDBACK_BOUND;
use peppygen::exposed_actions::director::locations::GoalTeachItem;
use peppygen::fixtures::exposed_actions::director::{abort, jump_to_stage, locations, resume, run};
use peppygen::fixtures::exposed_services::director::{
    check, confirm, journal, robots, runs, status, suspend,
};
use serde_json::{Value, json};

mod common;
use common::{
    ARM_INSTANCE, ARM_PIN, FOUND_AT, GRAB_REPORTS, Home, LATE_REPORT, ROBOT, ROBOT_FRAME, Rig,
    SETTLE, WIRE, director_instance, feedback_messages_of, feedback_of, grab_report, home_workflow,
    listed_robots, on_alpha, run_request,
};

/// The goal of a run of `home_workflow` on `alpha`, once the director lists `alpha`.
async fn run_home(rig: &Rig) -> peppygen::Result<run::GoalHandle> {
    run_on_alpha(rig, home_workflow()).await
}

/// `home_workflow` whose lane goes to the location `bin` with `arm.go_to`.
fn go_to_workflow() -> String {
    let mut workflow: Value = serde_json::from_str(&home_workflow()).expect("the workflow is JSON");
    workflow["locations"] = json!(["bin"]);
    workflow["stages"][0]["actions"]["arm"]["tree"] = json!({ "id": "go", "timeout_s": 5, "call": { "member": "arm.go_to", "args": { "place": { "$location": "bin" } } } });
    workflow.to_string()
}

/// The location `place`, a surface in map, as a teach of `locations` takes it.
fn teach_item(place: &str) -> GoalTeachItem {
    GoalTeachItem {
        name: place.to_owned(),
        kind: "surface".to_owned(),
        frame: Some("map".to_owned()),
        position: [0.0; 3],
        orientation: [0.0, 0.0, 0.0, 1.0],
        size: [0.0; 3],
    }
}

/// A `locations` goal of `alpha` that teaches `taught`, or lists with `None`: the places each skill knows after.
async fn locations_of(
    rig: &Rig,
    taught: Option<&[&str]>,
) -> peppygen::Result<locations::GoalHandle> {
    let teach = taught.map(|places| places.iter().map(|place| teach_item(place)).collect());
    locations_teaching(rig, teach).await
}

/// A `locations` goal of `alpha` that teaches the locations `teach`, or lists with `None`.
async fn locations_teaching(
    rig: &Rig,
    teach: Option<Vec<GoalTeachItem>>,
) -> peppygen::Result<locations::GoalHandle> {
    let request = locations::GoalRequestData {
        robot: ROBOT.to_owned(),
        teach,
    };
    locations::send_goal(&rig.harness, &request, DEFAULT_FEEDBACK_BOUND, WIRE).await
}

/// `home_workflow` with the assumption `clear`, which has no check, so that a run of it waits for its confirmation.
fn home_workflow_to_confirm() -> String {
    let mut workflow: Value = serde_json::from_str(&home_workflow()).expect("the workflow is JSON");
    workflow["assumptions"] = json!({ "clear": { "says": "The table is clear" } });
    workflow.to_string()
}

/// The longest bound of a step, in seconds: no step of a test reaches it.
const A_DAY_S: u32 = 86_400;

/// `home_workflow` whose lane looks for the block, which its reach assumption reads too, and then does the steps
/// `after_the_look`, which read what the look found as `seen`. No bound of the look ends it: `find` answers once the
/// test gives it a permit.
fn look_then(after_the_look: &[Value]) -> String {
    let mut workflow: Value = serde_json::from_str(&home_workflow()).expect("the workflow is JSON");
    workflow["observations"] = json!({ "block": { "member": "arm.find", "role": "arm", "args": { "description": "block" } } });
    workflow["assumptions"] = json!({ "in_reach": { "kind": "reach", "says": "The block is in reach", "check": "block.found" } });
    let look = json!({ "id": "look", "timeout_s": A_DAY_S, "call": { "member": "arm.find", "args": { "description": "block" }, "as": "seen" } });
    let sequence: Vec<Value> = std::iter::once(look)
        .chain(after_the_look.iter().cloned())
        .collect();
    workflow["stages"][0]["actions"]["arm"]["tree"] = json!({ "id": "pick", "sequence": sequence });
    workflow.to_string()
}

/// The step `grab` of the block that the look of `look_then` found. No bound of the step ends it: the grab ends
/// once the test gives it a permit, or at a cancel.
fn grab_of_the_seen_block() -> Value {
    json!({ "id": "grab", "timeout_s": A_DAY_S, "call": {
        "member": "arm.grab",
        "args": { "item_id": { "$ref": "seen.item_id" }, "target": { "$ref": "seen.item_point" }, "speed": 1 },
    } })
}

/// The events of `feedback` of the step `arm.grab`, each as its event, its message and its details.
fn events_of_the_grab(feedback: &[run::Feedback]) -> Vec<(String, String, Value)> {
    feedback
        .iter()
        .filter(|event| event.step == "arm.grab" && event.event.starts_with("step_"))
        .map(|event| {
            let details = match event.details.as_str() {
                "" => Value::Null,
                text => serde_json::from_str(text).expect("the details are JSON"),
            };
            (event.event.clone(), event.message.clone(), details)
        })
        .collect()
}

/// The start or the end of a step, as `events_of_the_grab` gives it.
fn edge(event: &str) -> (String, String, Value) {
    (event.to_owned(), String::new(), Value::Null)
}

/// The event `step_reports` of `report`, a stage and its sentence, as `events_of_the_grab` gives it.
fn reported(report: (&str, &str)) -> (String, String, Value) {
    (
        "step_reports".to_owned(),
        report.1.to_owned(),
        grab_report(report),
    )
}

/// The feedback of the run `goal` up to the event `step_reports` of `sentence`.
async fn feedback_until_the_report(
    goal: &mut run::GoalHandle,
    sentence: &str,
) -> peppygen::Result<Vec<run::Feedback>> {
    let mut feedback = Vec::new();
    while !feedback
        .iter()
        .any(|event: &run::Feedback| event.event == "step_reports" && event.message == sentence)
    {
        let next = tokio::time::timeout(WIRE, goal.on_next_feedback())
            .await
            .expect("the run gives the report while its step runs");
        feedback.push(next?);
    }
    Ok(feedback)
}

/// The goal of a run of `workflow` on `alpha`, once the director lists `alpha`.
async fn run_on_alpha(rig: &Rig, workflow: String) -> peppygen::Result<run::GoalHandle> {
    listed_robots(rig).await?;
    let request = run::GoalRequestData {
        roles: Some(on_alpha()),
        ..run_request(workflow)
    };
    let goal = run::send_goal(&rig.harness, &request, DEFAULT_FEEDBACK_BOUND, WIRE).await?;
    assert!(goal.accepted, "{:?}", goal.refusal);
    Ok(goal)
}

/// Reads the feedback of the run `goal` up to its `to_confirm`, which it gives.
async fn until_it_waits_for_its_confirmation(
    goal: &mut run::GoalHandle,
) -> peppygen::Result<run::Feedback> {
    loop {
        let feedback = goal.on_next_feedback().await?;
        if feedback.event == "to_confirm" {
            return Ok(feedback);
        }
    }
}

/// The failure kind that `confirm` gives for `assumption` of `run`, or `None` when the director admits it.
async fn kind_of_confirm(rig: &Rig, run: &str, assumption: &str) -> Option<String> {
    let request = confirm::RequestData {
        run: run.to_owned(),
        assumption: assumption.to_owned(),
    };
    let error = confirm::poll(&rig.harness, &request, WIRE).await.err()?;
    let failure = confirm::Failure::of(&error).unwrap_or_else(|| panic!("{error}"));
    Some(failure.kind.to_string())
}

/// The failure kind that `suspend` gives for `run`, or `None` when the director admits it.
async fn kind_of_suspend(rig: &Rig, run: &str) -> Option<String> {
    let request = suspend::RequestData {
        run: run.to_owned(),
    };
    let error = suspend::poll(&rig.harness, &request, WIRE).await.err()?;
    let failure = suspend::Failure::of(&error).unwrap_or_else(|| panic!("{error}"));
    Some(failure.kind.to_string())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_robots_are_the_robots_of_the_listing_with_the_allowed_contracts_and_their_documents()
-> peppygen::Result<()> {
    let rig = Rig::start(Home::AtOnce).await?;
    let listed = listed_robots(&rig).await?;
    let [alpha] = &listed.robots[..] else {
        panic!("{:?}", listed.robots)
    };
    assert_eq!(
        (
            alpha.name.as_str(),
            alpha.kind.as_str(),
            alpha.lease_holder.as_str()
        ),
        (ROBOT, "simulated", "")
    );
    let contracts: Vec<(&str, &str)> = alpha
        .contracts
        .iter()
        .map(|contract| (contract.name.as_str(), contract.sha256.as_str()))
        .collect();
    assert_eq!(contracts, [("test_arm", ARM_PIN)]);
    assert_eq!(
        listed
            .documents
            .iter()
            .map(|document| document.sha256.as_str())
            .collect::<Vec<_>>(),
        [ARM_PIN]
    );
    assert_eq!(listed.allowed_contracts, ["test_arm:v1"]);
    assert!(!listed.halted);
    rig.harness.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn robots_returns_allowed_contracts_when_fleet_is_empty() -> peppygen::Result<()> {
    let rig = Rig::start(Home::AtOnce).await?;
    let _ = listed_robots(&rig).await?;
    rig.fleet.leave(ROBOT);
    let deadline = tokio::time::Instant::now() + WIRE;
    let listed = loop {
        let answer = robots::poll(&rig.harness, WIRE).await?;
        if answer.robots.is_empty() {
            break answer;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "the director did not observe the empty fleet in time: {:?}",
            answer.robots
        );
        tokio::time::sleep(SETTLE).await;
    };
    assert!(listed.robots.is_empty());
    assert_eq!(listed.allowed_contracts, ["test_arm:v1"]);
    rig.harness.shutdown().await
}

fn grab_in_the_robot_frame() -> String {
    let mut grab = grab_of_the_seen_block();
    grab["call"]["args"]["target"] = json!({"frame": ROBOT_FRAME, "position": [0.3, 0.0, 0.1]});
    let mut workflow: Value = serde_json::from_str(&look_then(&[grab])).unwrap();
    workflow["roles"]["arm"]["model"] = json!("openarm_v2");
    workflow.to_string()
}

async fn missing_model_and_frame(rig: &Rig, request: &check::RequestData) -> peppygen::Result<()> {
    let unavailable = check::poll(&rig.harness, request, WIRE).await?;
    assert!(!unavailable.passed);
    assert!(
        unavailable
            .errors
            .iter()
            .any(|error| error.at == "roles.arm")
    );
    assert!(
        unavailable
            .errors
            .iter()
            .any(|error| error.at == "arm.grab")
    );
    Ok(())
}

async fn until_model_and_frame(
    rig: &Rig,
    request: &check::RequestData,
    lease: &str,
) -> peppygen::Result<()> {
    tokio::time::timeout(WIRE, async {
        loop {
            let listed = listed_robots(rig).await?;
            if listed.robots[0].model == "openarm_v2"
                && listed.robots[0].lease_name == lease
                && check::poll(&rig.harness, request, WIRE).await?.passed
            {
                return Ok::<_, peppygen::Error>(());
            }
            tokio::time::sleep(SETTLE).await;
        }
    })
    .await
    .expect("the model and frame appear on the listed robot")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_late_initializer_reaches_robots_and_check_without_a_fleet_change() -> peppygen::Result<()>
{
    let (rig, online) = Rig::with_late_initializer().await?;
    let revision = rig.fleet.now().revision;
    let request = check::RequestData {
        workflow: grab_in_the_robot_frame(),
        roles: Some(on_alpha()),
    };
    missing_model_and_frame(&rig, &request).await?;
    online.store(true, Ordering::SeqCst);
    until_model_and_frame(&rig, &request, "").await?;
    assert_eq!(rig.fleet.now().revision, revision);
    rig.harness.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_lost_fleet_stream_keeps_the_listing_and_lease_until_the_initializer_answers_again()
-> peppygen::Result<()> {
    let (rig, online) = Rig::with_late_initializer().await?;
    online.store(true, Ordering::SeqCst);
    let mut goal = run_on_alpha(&rig, home_workflow_to_confirm()).await?;
    until_it_waits_for_its_confirmation(&mut goal).await?;
    let request = check::RequestData {
        workflow: grab_in_the_robot_frame(),
        roles: Some(on_alpha()),
    };
    until_model_and_frame(&rig, &request, "run r1").await?;
    rig.fleet.silence();
    rig.fleet.lose_follow();
    tokio::time::timeout(WIRE, async {
        loop {
            let listed = robots::poll(&rig.harness, WIRE).await?;
            let robot = &listed.robots[0];
            assert_eq!(robot.lease_name, "run r1");
            assert_eq!(listed.documents[0].sha256, ARM_PIN);
            if robot.model.is_empty() {
                return Ok::<_, peppygen::Error>(());
            }
            tokio::time::sleep(SETTLE).await;
        }
    })
    .await
    .expect("a lost fleet invalidates the model")?;
    assert!(runs::poll(&rig.harness, WIRE).await?.runs[0].robots[0].leased);
    missing_model_and_frame(&rig, &request).await?;

    rig.fleet.answer_again();
    until_model_and_frame(&rig, &request, "run r1").await?;
    assert_eq!(kind_of_confirm(&rig, "r1", "clear").await, None);
    feedback_of(&mut goal).await;
    let ended = goal.get_result(WIRE).await?;
    assert!(matches!(ended.outcome, run::ResultOutcome::Completed(_)));
    assert_eq!(*rig.arm.goals.lock().unwrap(), 1);
    rig.harness.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_run_reads_the_robot_frame_after_a_late_initializer() -> peppygen::Result<()> {
    let (rig, online) = Rig::with_late_initializer().await?;
    let revision = rig.fleet.now().revision;
    let mut refused = run_on_alpha(&rig, grab_in_the_robot_frame()).await?;
    feedback_of(&mut refused).await;
    let ended = refused.get_result(WIRE).await?;
    let run::ResultOutcome::Failed(failure) = ended.outcome else {
        panic!("{:?}", ended.outcome)
    };
    assert_eq!(failure.kind.to_string(), "run_refused");
    assert!(
        failure.message.contains("reports no model"),
        "{}",
        failure.message
    );
    assert!(
        failure.message.contains("gives no URDF"),
        "{}",
        failure.message
    );
    assert!(rig.arm.grabbed.lock().unwrap().is_empty());
    assert_eq!(rig.fleet.now().revision, revision);

    online.store(true, Ordering::SeqCst);
    rig.arm.finds.add_permits(2);
    rig.arm.grabs.add_permits(1);
    let mut goal = run_on_alpha(&rig, grab_in_the_robot_frame()).await?;
    feedback_of(&mut goal).await;
    let ended = goal.get_result(WIRE).await?;
    assert!(
        matches!(ended.outcome, run::ResultOutcome::Completed(_)),
        "{:?}",
        ended.outcome
    );
    assert_eq!(rig.arm.grabbed.lock().unwrap().len(), 1);
    assert_eq!(rig.fleet.now().revision, revision + 2);
    let calls = rig.fleet.calls();
    let leases: Vec<_> = calls
        .iter()
        .filter(|call| call.starts_with("take ") || call.starts_with("release "))
        .collect();
    assert_eq!(leases, ["take alpha run r2", "release alpha"]);
    rig.harness.shutdown().await
}

/// A run takes the lease of its robot under its name, asks the fleet before the move, moves the robot, gives the
/// lease back, then sends `run_ends`, and only then completes its goal. The details of its `run_starts` are its
/// settings as a plain record: the workflow, the roles with the robots they bind, and the settings that the request
/// left out at their defaults.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_run_takes_its_lease_moves_after_the_move_check_and_gives_the_lease_back_before_it_ends()
-> peppygen::Result<()> {
    let rig = Rig::start(Home::AtOnce).await?;
    let mut goal = run_home(&rig).await?;
    let feedback = feedback_messages_of(&mut goal).await;
    let starts = feedback.first().expect("the run gives its start");
    assert_eq!(starts.event, "run_starts");
    let settings: Value = serde_json::from_str(&starts.details).expect("the settings are JSON");
    assert_eq!(
        settings,
        json!({
            "workflow": { "name": "go_home", "revision": 1 },
            "roles": { "arm": ROBOT },
            "attendance": "attended",
            "versions": "refuse",
        })
    );
    let events: Vec<String> = feedback.into_iter().map(|event| event.event).collect();
    let ended = goal.get_result(WIRE).await?;
    let run::ResultOutcome::Completed(result) = ended.outcome else {
        panic!("{:?}", ended.outcome)
    };
    assert_eq!(result.run, "r1");
    assert!(
        result.result.contains("\"ending\":\"completed\""),
        "{}",
        result.result
    );
    let moving: Vec<&String> = events.iter().filter(|event| *event != "progress").collect();
    assert_eq!(
        moving.first().map(|event| event.as_str()),
        Some("run_starts")
    );
    assert_eq!(
        moving.last().map(|event| event.as_str()),
        Some("run_ends"),
        "{events:?}"
    );
    let calls = rig.fleet.calls();
    let take = format!("take {ROBOT} run r1");
    let order: Vec<&str> = calls
        .iter()
        .map(String::as_str)
        .filter(|call| {
            [
                take.as_str(),
                "check_move alpha_arm/test_arm",
                "release alpha",
            ]
            .contains(call)
        })
        .collect();
    assert_eq!(
        order,
        [
            take.as_str(),
            "check_move alpha_arm/test_arm",
            "release alpha"
        ],
        "{calls:?}"
    );
    assert_eq!(*rig.arm.goals.lock().unwrap(), 1);
    assert!(rig.fleet.now().leases.is_empty());
    rig.harness.shutdown().await
}

/// A halt during a move ends the run halted: the director sends the robot nothing more, and the goal fails with
/// `run_halted`.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_halt_during_a_move_ends_the_run_halted() -> peppygen::Result<()> {
    let rig = Rig::start(Home::Never).await?;
    let mut goal = run_home(&rig).await?;
    rig.arm.arrived.notified().await;
    rig.fleet.halt("tests");
    feedback_of(&mut goal).await;
    let ended = goal.get_result(WIRE).await?;
    let run::ResultOutcome::Failed(failure) = ended.outcome else {
        panic!("{:?}", ended.outcome)
    };
    assert_eq!(failure.kind.to_string(), "run_halted");
    assert_eq!(
        *rig.arm.goals.lock().unwrap(),
        1,
        "no move after the halt, the safe state included"
    );
    rig.harness.shutdown().await
}

/// An abort of a run that moves its robot ends it aborted: the abort answers with the result, and the goal of the
/// run ends cancelled with the same result; the lease goes back.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_abort_ends_a_moving_run_aborted_and_gives_its_lease_back() -> peppygen::Result<()> {
    let rig = Rig::start(Home::Never).await?;
    let goal = run_home(&rig).await?;
    rig.arm.arrived.notified().await;
    let request = abort::GoalRequestData {
        run: "r1".to_owned(),
    };
    let aborting = abort::send_goal(&rig.harness, &request, DEFAULT_FEEDBACK_BOUND, WIRE).await?;
    assert!(aborting.accepted, "{:?}", aborting.refusal);
    let aborted = aborting.get_result(WIRE).await?;
    let abort::ResultOutcome::Completed(result) = aborted.outcome else {
        panic!("{:?}", aborted.outcome)
    };
    assert!(
        result.result.contains("\"ending\":\"aborted\""),
        "{}",
        result.result
    );
    let ended = goal.get_result(WIRE).await?;
    let run::ResultOutcome::Cancelled { reason, .. } = ended.outcome else {
        panic!("{:?}", ended.outcome)
    };
    assert_eq!(reason, "aborted");
    assert!(rig.fleet.calls().contains(&format!("release {ROBOT}")));
    rig.harness.shutdown().await
}

/// A resume of a run that the director does not keep is refused with `rejected`.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_resume_of_an_unknown_run_is_refused() -> peppygen::Result<()> {
    let rig = Rig::start(Home::AtOnce).await?;
    listed_robots(&rig).await?;
    let request = resume::GoalRequestData {
        run: "r9".to_owned(),
    };
    let refused = resume::send_goal(&rig.harness, &request, DEFAULT_FEEDBACK_BOUND, WIRE).await?;
    assert!(!refused.accepted);
    assert_eq!(
        refused
            .refusal
            .map(|failure| failure.kind.to_string())
            .as_deref(),
        Some("rejected")
    );
    rig.harness.shutdown().await
}

/// A stop of the robot during a step suspends the attended run: the lane runs its safe state, the lease opens for a
/// person, and the goal fails with `run_suspended`. A resume closes the lease, runs the step again and completes.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_stopped_step_suspends_the_run_and_a_resume_closes_the_lease_and_runs_it_again()
-> peppygen::Result<()> {
    let rig = Rig::start(Home::StoppedFirst).await?;
    let mut goal = run_home(&rig).await?;
    let events = feedback_of(&mut goal).await;
    let ended = goal.get_result(WIRE).await?;
    let run::ResultOutcome::Failed(failure) = ended.outcome else {
        panic!("{:?}", ended.outcome)
    };
    assert_eq!(failure.kind.to_string(), "run_suspended");
    let director = director_instance(&rig);
    assert_eq!(
        failure.message,
        format!(
            "the run `r1` is suspended; to resume: `peppy node call {director} resume --set run=r1`; to abort: `peppy node call {director} abort --set run=r1`"
        ),
        "the goal names the commands that resume and abort its run"
    );
    for event in ["incident", "lane_suspends", "run_suspends"] {
        assert!(
            events.iter().any(|seen| seen == event),
            "{event}: {events:?}"
        );
    }
    assert_eq!(
        *rig.arm.goals.lock().unwrap(),
        2,
        "the step, then the safe state"
    );
    assert_eq!(
        rig.fleet.now().leases.first().map(|lease| lease.open),
        Some(true)
    );
    let request = resume::GoalRequestData {
        run: "r1".to_owned(),
    };
    let mut resuming =
        resume::send_goal(&rig.harness, &request, DEFAULT_FEEDBACK_BOUND, WIRE).await?;
    assert!(resuming.accepted, "{:?}", resuming.refusal);
    let mut resumed = Vec::new();
    while let Ok(feedback) = resuming.on_next_feedback().await {
        resumed.push(feedback.event);
    }
    let ended = resuming.get_result(WIRE).await?;
    let resume::ResultOutcome::Completed(result) = ended.outcome else {
        panic!("{:?}", ended.outcome)
    };
    assert!(
        result.result.contains("\"ending\":\"completed\""),
        "{}",
        result.result
    );
    assert_eq!(
        resumed.first().map(String::as_str),
        Some("lane_resumes"),
        "{resumed:?}"
    );
    let calls = rig.fleet.calls();
    let lease_calls: Vec<&str> = calls
        .iter()
        .map(String::as_str)
        .filter(|call| call.starts_with("open") || call.starts_with("close"))
        .collect();
    assert_eq!(lease_calls, ["open alpha", "close alpha"]);
    assert_eq!(*rig.arm.goals.lock().unwrap(), 3);
    assert!(rig.fleet.now().leases.is_empty());
    rig.harness.shutdown().await
}

/// The goal of a jump of the run `run` to the stage `stage`.
async fn jump(rig: &Rig, run: &str, stage: &str) -> peppygen::Result<jump_to_stage::GoalHandle> {
    let request = jump_to_stage::GoalRequestData {
        run: run.to_owned(),
        stage: stage.to_owned(),
    };
    jump_to_stage::send_goal(&rig.harness, &request, DEFAULT_FEEDBACK_BOUND, WIRE).await
}

/// The failure kind of a jump that the director refuses before it starts, with its message.
async fn refused_jump(rig: &Rig, run: &str, stage: &str) -> peppygen::Result<(String, String)> {
    let refused = jump(rig, run, stage).await?;
    assert!(!refused.accepted);
    let failure = refused.refusal.expect("a refused goal names its failure");
    Ok((failure.kind.to_string(), failure.message))
}

/// A jump of a run that the director does not keep, or to a stage that its workflow does not have, is rejected; a
/// jump of a run that is not suspended fails its precondition.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_jump_names_a_suspended_run_that_the_director_keeps_and_a_stage_of_its_workflow()
-> peppygen::Result<()> {
    let rig = Rig::start(Home::AtOnce).await?;
    let goal = run_home(&rig).await?;
    goal.get_result(WIRE).await?;
    assert_eq!(
        refused_jump(&rig, "r9", "home").await?,
        ("rejected".to_owned(), "no run `r9`".to_owned())
    );
    let (kind, message) = refused_jump(&rig, "r1", "away").await?;
    assert_eq!(kind, "rejected");
    assert_eq!(
        message,
        "the workflow of the run `r1` has no stage `away`; its stages are `home`"
    );
    let (kind, message) = refused_jump(&rig, "r1", "home").await?;
    assert_eq!(kind, "precondition_failed");
    assert!(
        message.ends_with("only a suspended run jumps to a stage; suspend it first"),
        "{message}"
    );
    rig.harness.shutdown().await
}

/// A jump of a suspended run to its stage closes the lease of the robot, gives the end of the stage that it leaves
/// and the start of the stage that it goes to, and runs the stage again with no second safe state, to the end of
/// the run. The journal keeps the jump, and each event of the engine on the run clock.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_jump_of_a_suspended_run_closes_the_lease_and_runs_its_stage_again()
-> peppygen::Result<()> {
    let rig = Rig::start(Home::StoppedFirst).await?;
    let mut goal = run_home(&rig).await?;
    feedback_of(&mut goal).await;
    goal.get_result(WIRE).await?;
    assert_eq!(
        *rig.arm.goals.lock().unwrap(),
        2,
        "the step, then the safe state"
    );
    let mut jumping = jump(&rig, "r1", "home").await?;
    assert!(jumping.accepted, "{:?}", jumping.refusal);
    let mut feedback = Vec::new();
    while let Ok(progress) = jumping.on_next_feedback().await {
        feedback.push((progress.event, progress.step, progress.failure_kind));
    }
    let ended = jumping.get_result(WIRE).await?;
    let jump_to_stage::ResultOutcome::Completed(result) = ended.outcome else {
        panic!("{:?}", ended.outcome)
    };
    assert!(
        result.result.contains("\"ending\":\"completed\""),
        "{}",
        result.result
    );
    let of_the_stage: Vec<(&str, &str, &str)> = feedback
        .iter()
        .filter(|(event, ..)| event.starts_with("stage_"))
        .map(|(event, step, failure_kind)| (event.as_str(), step.as_str(), failure_kind.as_str()))
        .collect();
    assert_eq!(
        of_the_stage,
        [
            ("stage_ends", "home", "run_suspended"),
            ("stage_starts", "home", ""),
            ("stage_ends", "home", ""),
        ]
    );
    assert_eq!(
        *rig.arm.goals.lock().unwrap(),
        3,
        "the step runs again, and no second safe state runs"
    );
    let calls = rig.fleet.calls();
    let lease_calls: Vec<&str> = calls
        .iter()
        .map(String::as_str)
        .filter(|call| call.starts_with("open") || call.starts_with("close"))
        .collect();
    assert_eq!(lease_calls, ["open alpha", "close alpha"]);

    let kept = journal::poll(
        &rig.harness,
        &journal::RequestData {
            run: "r1".to_owned(),
        },
        WIRE,
    )
    .await?;
    let records: Vec<Value> = kept
        .journal
        .lines()
        .map(|line| serde_json::from_str(line).expect("a record of the journal is JSON"))
        .collect();
    assert!(
        records.iter().any(|record| record["type"] == "command"
            && record["body"]["command"] == "jump_to_stage"
            && record["body"]["stage"] == "home"),
        "{}",
        kept.journal
    );
    let events: Vec<(&str, u64)> = records
        .iter()
        .filter(|record| record["type"] == "event")
        .map(|record| {
            (
                record["body"]["event"].as_str().unwrap_or_default(),
                record["run_ns"]
                    .as_u64()
                    .expect("a record has its run time"),
            )
        })
        .collect();
    let of_the_engine = events
        .iter()
        .skip_while(|(event, _)| *event != "initialization_starts");
    assert!(
        of_the_engine.clone().all(|(_, run_ns)| *run_ns > 0),
        "{events:?}"
    );
    let times: Vec<u64> = of_the_engine.map(|(_, run_ns)| *run_ns).collect();
    assert!(times.is_sorted(), "{events:?}");
    rig.harness.shutdown().await
}

/// A jump that the director refuses, here as the lease of the robot does not close, fails `run_suspended` with a
/// message that names the jump and ends with the commands that resume and abort the run.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_refused_jump_fails_run_suspended_and_the_run_stays_suspended() -> peppygen::Result<()> {
    let rig = Rig::start(Home::StoppedFirst).await?;
    let mut goal = run_home(&rig).await?;
    feedback_of(&mut goal).await;
    goal.get_result(WIRE).await?;
    rig.fleet.refuse_closes();
    let mut jumping = jump(&rig, "r1", "home").await?;
    assert!(jumping.accepted, "{:?}", jumping.refusal);
    while jumping.on_next_feedback().await.is_ok() {}
    let ended = jumping.get_result(WIRE).await?;
    let jump_to_stage::ResultOutcome::Failed(failure) = ended.outcome else {
        panic!("{:?}", ended.outcome)
    };
    assert_eq!(failure.kind.to_string(), "run_suspended");
    let director = director_instance(&rig);
    let commands = format!(
        "; to resume: `peppy node call {director} resume --set run=r1`; to abort: `peppy node call {director} abort --set run=r1`"
    );
    assert!(
        failure
            .message
            .starts_with("the jump of `r1` to `home` was refused at ")
            && failure.message.ends_with(&commands),
        "{}",
        failure.message
    );
    let kept = status::poll(
        &rig.harness,
        &status::RequestData {
            run: "r1".to_owned(),
        },
        WIRE,
    )
    .await?;
    assert_eq!(kept.state, "suspended");
    rig.harness.shutdown().await
}

/// A run that names a robot that another client leases and did not offer is refused before any take, naming the
/// holder.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_run_on_a_robot_that_another_client_leases_is_refused_naming_the_holder()
-> peppygen::Result<()> {
    let rig = Rig::start(Home::AtOnce).await?;
    rig.fleet.start_lease_of(ROBOT, "headset_inst", "teleop");
    let mut goal = run_home(&rig).await?;
    feedback_of(&mut goal).await;
    let ended = goal.get_result(WIRE).await?;
    let run::ResultOutcome::Failed(failure) = ended.outcome else {
        panic!("{:?}", ended.outcome)
    };
    assert_eq!(failure.kind.to_string(), "run_refused");
    assert!(
        failure.message.contains("headset_inst"),
        "{}",
        failure.message
    );
    assert!(
        !rig.fleet
            .calls()
            .iter()
            .any(|call| call.starts_with("take")),
        "{:?}",
        rig.fleet.calls()
    );
    assert_eq!(*rig.arm.goals.lock().unwrap(), 0);
    rig.harness.shutdown().await
}

/// A workflow that reads as JSON5 but breaks its schema starts a run, which its check refuses: the run's first
/// event is run_starts, with no settings, and its end is run_refused, with a run result that names no workflow.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_run_whose_workflow_breaks_its_schema_starts_and_is_refused() -> peppygen::Result<()> {
    let rig = Rig::start(Home::AtOnce).await?;
    listed_robots(&rig).await?;
    let request = run::GoalRequestData {
        roles: Some(on_alpha()),
        ..run_request("{ workflow_schema: \"workflow/v1\" }".to_owned())
    };
    let mut goal = run::send_goal(&rig.harness, &request, DEFAULT_FEEDBACK_BOUND, WIRE).await?;
    assert!(goal.accepted, "{:?}", goal.refusal);
    let first = goal.on_next_feedback().await?;
    assert_eq!(first.event, "run_starts");
    assert!(first.run.starts_with('r'), "{}", first.run);
    assert_eq!(first.details, "null");
    let mut last = first;
    while let Ok(feedback) = goal.on_next_feedback().await {
        last = feedback;
    }
    assert_eq!(last.event, "run_ends");
    let result: Value = serde_json::from_str(&last.details).expect("the run result is JSON");
    assert_eq!(result["ending"], "refused");
    assert!(
        result.get("workflow").is_none(),
        "a workflow that does not read names no workflow: {result}"
    );
    let ended = goal.get_result(WIRE).await?;
    let run::ResultOutcome::Failed(failure) = ended.outcome else {
        panic!("{:?}", ended.outcome)
    };
    assert_eq!(failure.kind.to_string(), "run_refused");
    rig.harness.shutdown().await
}

/// The registry gives a run ended before its goal ends: a run of the same robot right after the end of the first
/// binds it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_run_right_after_the_end_of_another_binds_its_robot() -> peppygen::Result<()> {
    let rig = Rig::start(Home::AtOnce).await?;
    for run in ["r1", "r2"] {
        let mut goal = run_home(&rig).await?;
        feedback_of(&mut goal).await;
        let ended = goal.get_result(WIRE).await?;
        let run::ResultOutcome::Completed(result) = ended.outcome else {
            panic!("{run}: {:?}", ended.outcome)
        };
        assert_eq!(result.run, run);
    }
    rig.harness.shutdown().await
}

/// A director that starts again over the journals of its runs keeps those runs: `runs` and `status` give the run that
/// ended before the restart as it ended, and the next run takes the next id.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_director_that_starts_again_keeps_the_runs_of_its_journals() -> peppygen::Result<()> {
    let rig = Rig::start(Home::AtOnce).await?;
    let mut goal = run_home(&rig).await?;
    feedback_of(&mut goal).await;
    goal.get_result(WIRE).await?;
    let Rig {
        harness, journals, ..
    } = rig;
    harness.shutdown().await?;

    let rig = Rig::start_on(Home::AtOnce, &[], journals).await?;
    let listed = runs::poll(&rig.harness, WIRE).await?;
    let kept: Vec<(&str, &str)> = listed
        .runs
        .iter()
        .map(|run| (run.run.as_str(), run.state.as_str()))
        .collect();
    assert_eq!(kept, [("r1", "completed")]);
    let ended = status::poll(
        &rig.harness,
        &status::RequestData {
            run: "r1".to_owned(),
        },
        WIRE,
    )
    .await?;
    assert_eq!(ended.state, "completed");
    assert!(
        ended.details.contains("\"ending\":\"completed\""),
        "{}",
        ended.details
    );

    let mut goal = run_home(&rig).await?;
    feedback_of(&mut goal).await;
    let next = goal.get_result(WIRE).await?;
    let run::ResultOutcome::Completed(result) = next.outcome else {
        panic!("{:?}", next.outcome)
    };
    assert_eq!(result.run, "r2", "run ids go on across a restart");
    rig.harness.shutdown().await
}

/// A resume that the director refuses, here as the lease of the robot does not close, fails `run_suspended` with a
/// message that ends with the commands that resume and abort the run: its caller reads the suspension that names the
/// refusal as its last progress, and the run stays suspended with it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_refused_resume_gives_its_caller_the_suspension_that_names_the_refusal()
-> peppygen::Result<()> {
    let rig = Rig::start(Home::StoppedFirst).await?;
    let mut goal = run_home(&rig).await?;
    feedback_of(&mut goal).await;
    goal.get_result(WIRE).await?;
    rig.fleet.refuse_closes();

    let request = resume::GoalRequestData {
        run: "r1".to_owned(),
    };
    let mut resuming =
        resume::send_goal(&rig.harness, &request, DEFAULT_FEEDBACK_BOUND, WIRE).await?;
    assert!(resuming.accepted, "{:?}", resuming.refusal);
    let mut feedback = Vec::new();
    while let Ok(progress) = resuming.on_next_feedback().await {
        feedback.push(progress);
    }
    let ended = resuming.get_result(WIRE).await?;
    let resume::ResultOutcome::Failed(failure) = ended.outcome else {
        panic!("{:?}", ended.outcome)
    };
    assert_eq!(failure.kind.to_string(), "run_suspended");
    let director = director_instance(&rig);
    let commands = format!(
        "; to resume: `peppy node call {director} resume --set run=r1`; to abort: `peppy node call {director} abort --set run=r1`"
    );
    assert!(
        failure
            .message
            .starts_with("the resume of `r1` was refused at ")
            && failure.message.ends_with(&commands),
        "{}",
        failure.message
    );
    let last = feedback.last().expect("the caller reads the suspension");
    assert_eq!(last.event, "run_suspends");
    assert!(last.details.contains("did not close"), "{}", last.details);
    let kept = status::poll(
        &rig.harness,
        &status::RequestData {
            run: "r1".to_owned(),
        },
        WIRE,
    )
    .await?;
    assert_eq!(kept.state, "suspended");
    assert!(kept.details.contains("did not close"), "{}", kept.details);
    rig.harness.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_end_of_the_lease_goal_shuts_the_director_down_with_a_fault() -> peppygen::Result<()> {
    let rig = Rig::start(Home::AtOnce).await?;
    listed_robots(&rig).await?;
    assert!(rig.fault.end().is_ok());
    rig.fleet.end_lease_goal();
    rig.harness
        .node_runner()
        .cancellation_token()
        .cancelled()
        .await;
    let fault = rig.fault.end().expect_err("the director ends with a fault");
    assert!(
        fault
            .to_string()
            .contains("the lease goal of the director ended"),
        "{fault}"
    );
    rig.harness.shutdown().await
}

/// `confirm` admits the confirmation of an assumption that the run waits for, after which the run goes on. It refuses
/// an unknown run and an assumption that the workflow does not have with `rejected`, and a confirmation that the run
/// does not wait for with `precondition_failed`. The message of `to_confirm` gives the command that confirms the
/// assumption, with the instance of the director and the run.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_confirm_admits_only_an_assumption_that_the_run_waits_for() -> peppygen::Result<()> {
    let rig = Rig::start(Home::AtOnce).await?;
    let mut goal = run_on_alpha(&rig, home_workflow_to_confirm()).await?;
    let to_confirm = until_it_waits_for_its_confirmation(&mut goal).await?;
    assert_eq!(
        to_confirm.message,
        format!(
            "to confirm `clear`: `peppy node call {} confirm --set run=r1 --set assumption=clear`",
            director_instance(&rig)
        )
    );
    let rejected = Some("rejected".to_owned());
    assert_eq!(kind_of_confirm(&rig, "r9", "clear").await, rejected);
    assert_eq!(kind_of_confirm(&rig, "r1", "dry").await, rejected);
    assert_eq!(kind_of_confirm(&rig, "r1", "clear").await, None);
    let events = feedback_of(&mut goal).await;
    assert!(events.iter().any(|event| event == "run_ends"), "{events:?}");
    let ended = goal.get_result(WIRE).await?;
    assert!(
        matches!(ended.outcome, run::ResultOutcome::Completed(_)),
        "{:?}",
        ended.outcome
    );
    assert_eq!(
        kind_of_confirm(&rig, "r1", "clear").await,
        Some("precondition_failed".to_owned())
    );
    rig.harness.shutdown().await
}

/// `suspend` admits a run whose lanes run, which then suspends. It refuses an unknown run with `rejected` and a run
/// whose lanes do not run with `precondition_failed`.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_suspend_admits_only_a_run_whose_lanes_run() -> peppygen::Result<()> {
    let rig = Rig::start(Home::NeverFirst).await?;
    listed_robots(&rig).await?;
    assert_eq!(
        kind_of_suspend(&rig, "r9").await,
        Some("rejected".to_owned())
    );
    let mut goal = run_on_alpha(&rig, home_workflow_to_confirm()).await?;
    until_it_waits_for_its_confirmation(&mut goal).await?;
    assert_eq!(
        kind_of_suspend(&rig, "r1").await,
        Some("precondition_failed".to_owned())
    );
    assert_eq!(kind_of_confirm(&rig, "r1", "clear").await, None);
    rig.arm.arrived.notified().await;
    assert_eq!(kind_of_suspend(&rig, "r1").await, None);
    let events = feedback_of(&mut goal).await;
    assert!(
        events.iter().any(|event| event == "run_suspends"),
        "{events:?}"
    );
    let ended = goal.get_result(WIRE).await?;
    let run::ResultOutcome::Failed(failure) = ended.outcome else {
        panic!("{:?}", ended.outcome)
    };
    assert_eq!(failure.kind.to_string(), "run_suspended");
    rig.harness.shutdown().await
}

/// A run gives a location to a skill by its name, once the skill knows it: the arm goes to `bin`.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_run_gives_a_location_the_skill_knows_by_its_name() -> peppygen::Result<()> {
    let rig = Rig::knowing(Home::AtOnce, &["bin"]).await?;
    let mut goal = run_on_alpha(&rig, go_to_workflow()).await?;
    feedback_of(&mut goal).await;
    let ended = goal.get_result(WIRE).await?;
    assert!(
        matches!(ended.outcome, run::ResultOutcome::Completed(_)),
        "{:?}",
        ended.outcome
    );
    assert_eq!(*rig.arm.visited.lock().unwrap(), ["bin"]);
    rig.harness.shutdown().await
}

/// A run that gives a skill a location it does not know is refused before the assumptions, naming the skill and
/// the location, and gives back the lease it took. Its assumption reads a topic that never publishes, and a check of
/// it refuses a run naming the assumption: the refusal names the location.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_run_that_names_a_location_the_skill_does_not_know_is_refused_naming_both()
-> peppygen::Result<()> {
    let rig = Rig::knowing(Home::AtOnce, &["shelf"]).await?;
    let mut workflow: Value =
        serde_json::from_str(&go_to_workflow()).expect("the workflow is JSON");
    workflow["observations"] =
        json!({ "state": { "topic": "arm.state", "role": "arm", "max_age_s": 1 } });
    workflow["assumptions"] =
        json!({ "idle": { "says": "The arm is idle", "check": "!state.busy" } });
    let mut goal = run_on_alpha(&rig, workflow.to_string()).await?;
    feedback_of(&mut goal).await;
    let ended = goal.get_result(WIRE).await?;
    let run::ResultOutcome::Failed(failure) = ended.outcome else {
        panic!("{:?}", ended.outcome)
    };
    assert_eq!(failure.kind.to_string(), "run_refused");
    assert!(
        failure.message.contains("knows no location `bin`")
            && failure.message.contains(ARM_INSTANCE)
            && failure.message.contains("locations"),
        "{}",
        failure.message
    );
    assert!(rig.arm.visited.lock().unwrap().is_empty());
    let calls = rig.fleet.calls();
    let take = format!("take {ROBOT} run r1");
    let leases: Vec<&str> = calls
        .iter()
        .map(String::as_str)
        .filter(|call| [take.as_str(), "release alpha"].contains(call))
        .collect();
    assert_eq!(leases, [take.as_str(), "release alpha"], "{calls:?}");
    rig.harness.shutdown().await
}

/// A run whose assumption reads a topic waits for the first message of the topic: the topic publishes every 0.5 s,
/// its first message after the subscription of the director, and the check reads it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_run_waits_for_the_first_message_of_a_topic_it_reads() -> peppygen::Result<()> {
    let rig = Rig::start(Home::AtOnce).await?;
    let publishing = common::publish_state_every(&rig.harness, Duration::from_millis(500)).await?;
    let mut workflow: Value = serde_json::from_str(&home_workflow()).expect("the workflow is JSON");
    workflow["observations"] =
        json!({ "state": { "topic": "arm.state", "role": "arm", "max_age_s": 5 } });
    workflow["assumptions"] =
        json!({ "idle": { "says": "The arm is idle", "check": "!state.busy" } });
    let mut goal = run_on_alpha(&rig, workflow.to_string()).await?;
    feedback_of(&mut goal).await;
    let ended = goal.get_result(WIRE).await?;
    assert!(
        matches!(ended.outcome, run::ResultOutcome::Completed(_)),
        "{:?}",
        ended.outcome
    );
    publishing.abort();
    rig.harness.shutdown().await
}

/// A lease that ends between its take and the start of the run, with no event of it, stops the run before its
/// first step: the run ends interrupted, the arm gets no goal, and the director checks no move with the daemon.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_lease_that_ends_before_the_run_starts_interrupts_it() -> peppygen::Result<()> {
    let rig = Rig::start(Home::AtOnce).await?;
    rig.fleet.end_leases_at_take();
    let mut goal = run_home(&rig).await?;
    feedback_of(&mut goal).await;
    let ended = goal.get_result(WIRE).await?;
    let run::ResultOutcome::Failed(failure) = ended.outcome else {
        panic!("{:?}", ended.outcome)
    };
    assert_eq!(failure.kind.to_string(), "run_interrupted");
    assert_eq!(*rig.arm.goals.lock().unwrap(), 0);
    let calls = rig.fleet.calls();
    assert!(
        !calls.iter().any(|call| call.starts_with("check_move")),
        "{calls:?}"
    );
    rig.harness.shutdown().await
}

/// A director that starts again over the journal of a run that did not end, older than the runs it keeps, ends that
/// run interrupted and prunes its journal with its entry: `runs` gives only the kept runs.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_run_that_a_restart_ends_and_prunes_leaves_no_entry() -> peppygen::Result<()> {
    let rig = Rig::start(Home::AtOnce).await?;
    for _ in 0..3 {
        let mut goal = run_home(&rig).await?;
        feedback_of(&mut goal).await;
        goal.get_result(WIRE).await?;
    }
    let Rig {
        harness, journals, ..
    } = rig;
    harness.shutdown().await?;
    let opened = json!({ "seq": 0, "run_ns": 0, "wall_ns": 0, "type": "opened", "body": { "workflow": home_workflow(), "started_by": "tests" } });
    std::fs::write(
        journals.path().join("workflow_director/journals/r0.jsonl"),
        format!("{opened}\n"),
    )
    .expect("the journal of r0 is written");

    let rig = Rig::start_keeping(Home::AtOnce, &[], journals, 3).await?;
    let listed = runs::poll(&rig.harness, WIRE).await?;
    let kept: Vec<&str> = listed.runs.iter().map(|run| run.run.as_str()).collect();
    assert_eq!(kept, ["r3", "r2", "r1"]);
    rig.harness.shutdown().await
}

/// `locations` teaches each locations:v1 skill of a robot and lists what it knows; a teach on a leased robot is
/// refused, naming the holder.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn locations_teaches_the_skills_of_a_robot_and_lists_what_they_know() -> peppygen::Result<()>
{
    let rig = Rig::knowing(Home::AtOnce, &["bin"]).await?;
    listed_robots(&rig).await?;
    let taught = locations_of(&rig, Some(&["shelf", "crate"])).await?;
    assert!(taught.accepted, "{:?}", taught.refusal);
    let ended = taught.get_result(WIRE).await?;
    let locations::ResultOutcome::Completed(result) = ended.outcome else {
        panic!("{:?}", ended.outcome)
    };
    assert_eq!(result.skills.len(), 1);
    assert_eq!(result.skills[0].instance, ARM_INSTANCE);
    let names: Vec<&str> = result.skills[0]
        .locations
        .iter()
        .map(|location| location.name.as_str())
        .collect();
    assert_eq!(names, ["shelf", "crate"]);
    assert_eq!(rig.arm.known_names(), ["shelf", "crate"]);
    assert_eq!(
        rig.fleet.calls(),
        [
            format!("take {ROBOT} locations"),
            format!("release {ROBOT}")
        ],
        "the teach holds the lease of the robot while it teaches"
    );
    let listed = locations_of(&rig, None).await?;
    let locations::ResultOutcome::Completed(result) = listed.get_result(WIRE).await?.outcome else {
        panic!("the list completes")
    };
    assert_eq!(result.skills[0].locations.len(), 2);

    rig.fleet.start_lease_of(ROBOT, "headset_inst", "teleop");
    loop {
        let listed = robots::poll(&rig.harness, WIRE).await?;
        if listed
            .robots
            .iter()
            .any(|robot| robot.lease_holder == "headset_inst")
        {
            break;
        }
        tokio::time::sleep(SETTLE).await;
    }
    let refused = locations_of(&rig, Some(&["bench"])).await?;
    let refusal = refused
        .refusal
        .expect("a teach on a leased robot is refused");
    assert_eq!(refusal.kind.to_string(), "precondition_failed");
    assert!(
        refusal.message.contains("headset_inst"),
        "{}",
        refusal.message
    );
    assert_eq!(rig.arm.known_names(), ["shelf", "crate"]);
    rig.harness.shutdown().await
}

/// A location that a teach gives with no frame goes to the skill with no frame, which the skill reads as its robot
/// frame; one with a frame goes in that frame.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_location_taught_with_no_frame_lies_in_the_robot_frame() -> peppygen::Result<()> {
    let rig = Rig::knowing(Home::AtOnce, &["bin"]).await?;
    listed_robots(&rig).await?;
    let unframed = GoalTeachItem {
        frame: None,
        ..teach_item("shelf")
    };
    let taught = locations_teaching(&rig, Some(vec![unframed, teach_item("crate")])).await?;
    assert!(taught.accepted, "{:?}", taught.refusal);
    let locations::ResultOutcome::Completed(result) = taught.get_result(WIRE).await?.outcome else {
        panic!("the teach completes")
    };
    let request = rig.arm.taught.lock().unwrap().clone();
    let sent: Vec<(&str, Option<&str>)> = request
        .iter()
        .map(|location| {
            (
                location["name"].as_str().expect("a taught location's name"),
                location
                    .get("frame")
                    .map(|frame| frame.as_str().expect("a frame name")),
            )
        })
        .collect();
    assert_eq!(sent, [("shelf", None), ("crate", Some("map"))]);
    let frames: Vec<(&str, &str)> = result.skills[0]
        .locations
        .iter()
        .map(|location| (location.name.as_str(), location.frame.as_str()))
        .collect();
    assert_eq!(frames, [("shelf", ROBOT_FRAME), ("crate", "map")]);
    rig.harness.shutdown().await
}

/// A service call that the robot answers with an error reply fails its step with the kind and the message of the
/// reply.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_service_call_answered_by_an_error_reply_fails_its_step_with_its_kind()
-> peppygen::Result<()> {
    let rig = Rig::start(Home::AtOnce).await?;
    *rig.arm.find_fails.lock().unwrap() = Some((
        "precondition_failed".to_owned(),
        "the camera is covered".to_owned(),
    ));
    rig.arm.finds.add_permits(1);
    let mut workflow: Value = serde_json::from_str(&home_workflow()).expect("the workflow is JSON");
    workflow["stages"][0]["actions"]["arm"]["tree"] = json!({ "id": "look", "timeout_s": 5, "call": { "member": "arm.find", "args": { "description": "block" } } });
    let mut goal = run_on_alpha(&rig, workflow.to_string()).await?;
    let mut step_kind = None;
    let mut suspension = None;
    while let Ok(feedback) = goal.on_next_feedback().await {
        if feedback.event == "step_ends" && feedback.step == "arm.look" {
            step_kind = Some(feedback.failure_kind);
        }
        if feedback.event == "run_suspends" {
            suspension = Some(feedback.details);
            break;
        }
    }
    assert_eq!(step_kind.as_deref(), Some("precondition_failed"));
    // The attended run suspends on the incident of the step, which keeps the message of the reply.
    let suspension: Value = serde_json::from_str(&suspension.expect("the run suspends"))
        .expect("the suspension is JSON");
    let incident = &suspension["incidents"][0];
    assert_eq!(
        (
            incident["step"].as_str(),
            incident["failure_kind"].as_str(),
            incident["message"].as_str()
        ),
        (
            Some("arm.look"),
            Some("precondition_failed"),
            Some("the camera is covered")
        ),
        "{suspension}"
    );
    rig.harness.shutdown().await
}

/// A suspend of a run whose lanes ended, while it checks its `success`, is refused with `precondition_failed`: the
/// run is ending. Its `success` reads `find`, which the arm answers only once the test lets it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_suspend_of_a_run_whose_lanes_ended_is_refused() -> peppygen::Result<()> {
    let rig = Rig::start(Home::AtOnce).await?;
    let mut workflow: Value = serde_json::from_str(&home_workflow()).expect("the workflow is JSON");
    workflow["observations"] = json!({ "seen": { "member": "arm.find", "role": "arm", "args": { "description": "block" } } });
    workflow["success"] = json!("seen.found");
    let mut goal = run_on_alpha(&rig, workflow.to_string()).await?;
    while goal.on_next_feedback().await?.event != "lane_ends" {}
    assert_eq!(
        kind_of_suspend(&rig, "r1").await.as_deref(),
        Some("precondition_failed")
    );
    rig.arm.finds.add_permits(1);
    feedback_of(&mut goal).await;
    let ended = goal.get_result(WIRE).await?;
    assert!(
        matches!(ended.outcome, run::ResultOutcome::Completed(_)),
        "{:?}",
        ended.outcome
    );
    rig.harness.shutdown().await
}

/// A wait on a topic that gives its first message after the wait started wakes at that message: the topic
/// publishes from the start of the wait, and the wait ends well within its bound of 10 s, where the max_age of the
/// topic is 600 s.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_wait_on_a_topic_wakes_at_its_first_message() -> peppygen::Result<()> {
    let rig = Rig::start(Home::AtOnce).await?;
    let mut workflow: Value = serde_json::from_str(&home_workflow()).expect("the workflow is JSON");
    workflow["observations"] =
        json!({ "state": { "topic": "arm.state", "role": "arm", "max_age_s": 600 } });
    let home = workflow["stages"][0]["actions"]["arm"]["tree"].clone();
    workflow["stages"][0]["actions"]["arm"]["tree"] = json!({ "id": "go", "sequence": [
        { "id": "idle", "timeout_s": 10, "wait_until": "!state.busy" },
        home,
    ] });
    let mut goal = run_on_alpha(&rig, workflow.to_string()).await?;
    loop {
        let feedback = goal.on_next_feedback().await?;
        if feedback.event == "step_starts" && feedback.step == "arm.idle" {
            break;
        }
    }
    let publishing = common::publish_state_every(&rig.harness, Duration::from_millis(500)).await?;
    feedback_of(&mut goal).await;
    let ended = goal.get_result(WIRE).await?;
    assert!(
        matches!(ended.outcome, run::ResultOutcome::Completed(_)),
        "{:?}",
        ended.outcome
    );
    publishing.abort();
    rig.harness.shutdown().await
}

/// The producer of a goal that dies while the director cancels it leaves the robot in an unknown state: once the
/// cancel reached the arm, the step fails with `resource_unavailable`, a failure of the lane, and the attended run
/// suspends on that incident.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_producer_that_dies_during_a_cancel_leaves_its_robot_unknown() -> peppygen::Result<()> {
    let rig = Rig::start(Home::DiesOnCancel).await?;
    let cancel = {
        let cancelled = Arc::clone(&rig.arm.cancelled);
        tokio::spawn(async move { cancelled.notified().await })
    };
    let mut goal = run_home(&rig).await?;
    let mut events = Vec::new();
    while let Ok(feedback) = goal.on_next_feedback().await {
        if feedback.event == "incident" || feedback.event == "step_ends" {
            events.push((feedback.event, feedback.failure_kind));
        }
    }
    cancel.await.expect("the arm got the cancel");
    assert_eq!(
        events,
        [
            ("step_ends".to_owned(), "resource_unavailable".to_owned()),
            ("incident".to_owned(), "resource_unavailable".to_owned()),
        ]
    );
    let ended = goal.get_result(WIRE).await?;
    let run::ResultOutcome::Failed(failure) = ended.outcome else {
        panic!("{:?}", ended.outcome)
    };
    assert_eq!(failure.kind.to_string(), "run_suspended");
    rig.harness.shutdown().await
}

/// A point that the arm gave in its robot frame before a move reaches the grab after the move with the frame and
/// the timestamp of its reading, and with no orientation, as a pose given by a point.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_point_read_before_a_move_reaches_the_grab_after_it_with_its_time() -> peppygen::Result<()>
{
    let rig = Rig::start(Home::AtOnce).await?;
    // The reach assumption reads `find` once, and the lane once.
    rig.arm.finds.add_permits(2);
    rig.arm.grabs.add_permits(1);
    let move_home = json!({ "id": "move", "timeout_s": A_DAY_S, "call": { "member": "arm.home", "args": { "duration_s": 0 } } });
    let mut goal = run_on_alpha(&rig, look_then(&[move_home, grab_of_the_seen_block()])).await?;
    feedback_of(&mut goal).await;
    let ended = goal.get_result(WIRE).await?;
    assert!(
        matches!(ended.outcome, run::ResultOutcome::Completed(_)),
        "{:?}",
        ended.outcome
    );
    assert_eq!(
        *rig.arm.goals.lock().unwrap(),
        1,
        "the arm moved before the grab"
    );
    let grabbed = rig.arm.grabbed.lock().unwrap().clone();
    assert_eq!(
        grabbed
            .iter()
            .map(|goal| goal["target"].clone())
            .collect::<Vec<_>>(),
        [json!({ "frame": ROBOT_FRAME, "timestamp": FOUND_AT, "position": [0.3, 0.0, 0.1] })]
    );
    rig.harness.shutdown().await
}

/// A grab whose goal reports its stages gives, on the feedback of the run,
/// one step_reports for each new sentence, between the start and the end of
/// its step, each with the sentence as its message and the feedback message
/// as its details, while the grab runs: the grab completes only once the
/// test read its reports. A message that does not decode, before the
/// reports, gives none and stops none.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_reports_of_a_grab_reach_the_feedback_of_the_run_while_the_grab_runs()
-> peppygen::Result<()> {
    let rig = Rig::start(Home::AtOnce).await?;
    // The reach assumption reads `find` once, and the lane once.
    rig.arm.finds.add_permits(2);
    let mut goal = run_on_alpha(&rig, look_then(&[grab_of_the_seen_block()])).await?;
    let mut feedback = feedback_until_the_report(&mut goal, GRAB_REPORTS[2].1).await?;
    rig.arm.grabs.add_permits(1);
    feedback.extend(feedback_messages_of(&mut goal).await);
    let ended = goal.get_result(WIRE).await?;
    assert!(
        matches!(ended.outcome, run::ResultOutcome::Completed(_)),
        "{:?}",
        ended.outcome
    );
    assert_eq!(
        events_of_the_grab(&feedback),
        [
            edge("step_starts"),
            reported(GRAB_REPORTS[0]),
            reported(GRAB_REPORTS[2]),
            edge("step_ends"),
        ],
        "the same sentence twice gives one report"
    );
    rig.harness.shutdown().await
}

/// A grab that ends as soon as it gave its reports still gives each of them
/// before the end of its step: the director reads the feedback of the goal
/// to the end of its stream, also when the result of the goal comes first.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_reports_of_a_grab_that_ends_at_once_come_before_the_end_of_its_step()
-> peppygen::Result<()> {
    let rig = Rig::start(Home::AtOnce).await?;
    // The reach assumption reads `find` once, and the lane once.
    rig.arm.finds.add_permits(2);
    rig.arm.grabs.add_permits(1);
    let mut goal = run_on_alpha(&rig, look_then(&[grab_of_the_seen_block()])).await?;
    let feedback = feedback_messages_of(&mut goal).await;
    let ended = goal.get_result(WIRE).await?;
    assert!(
        matches!(ended.outcome, run::ResultOutcome::Completed(_)),
        "{:?}",
        ended.outcome
    );
    assert_eq!(
        events_of_the_grab(&feedback),
        [
            edge("step_starts"),
            reported(GRAB_REPORTS[0]),
            reported(GRAB_REPORTS[2]),
            edge("step_ends"),
        ]
    );
    rig.harness.shutdown().await
}

/// A grab that the director cancels gives no report after the cancel: the
/// test aborts the run once the grab gave its reports, the arm reports once
/// more when the cancel comes, and the director, which sent the cancel, reads
/// no more feedback of the goal.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_cancelled_grab_gives_no_report_after_its_cancel() -> peppygen::Result<()> {
    let rig = Rig::start(Home::AtOnce).await?;
    // The reach assumption reads `find` once, and the lane once.
    rig.arm.finds.add_permits(2);
    // The grab gets no permit: only the cancel ends it.
    let mut goal = run_on_alpha(&rig, look_then(&[grab_of_the_seen_block()])).await?;
    let mut feedback = feedback_until_the_report(&mut goal, GRAB_REPORTS[2].1).await?;
    let request = abort::GoalRequestData {
        run: "r1".to_owned(),
    };
    let aborting = abort::send_goal(&rig.harness, &request, DEFAULT_FEEDBACK_BOUND, WIRE).await?;
    assert!(aborting.accepted, "{:?}", aborting.refusal);
    let aborted = aborting.get_result(WIRE).await?;
    assert!(
        matches!(aborted.outcome, abort::ResultOutcome::Completed(_)),
        "{:?}",
        aborted.outcome
    );
    feedback.extend(feedback_messages_of(&mut goal).await);
    assert_eq!(
        *rig.arm.grabs_cancelled.lock().unwrap(),
        1,
        "the arm gave its late report and ended the grab cancelled"
    );
    assert_eq!(
        events_of_the_grab(&feedback),
        [
            edge("step_starts"),
            reported(GRAB_REPORTS[0]),
            reported(GRAB_REPORTS[2]),
        ],
        "no report of `{}`, and no end of a step that the abort stopped",
        LATE_REPORT.1
    );
    rig.harness.shutdown().await
}
