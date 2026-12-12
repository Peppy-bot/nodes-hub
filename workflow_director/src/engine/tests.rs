//! The engine against a scripted host: each test runs a whole run on a
//! paused clock, and reads the calls it sent, the events it gave and its
//! result.

use std::time::Duration;

use serde_json::{Value as Json, json};
use tokio::sync::{mpsc, oneshot, watch};
use workflow_documents::EventKind;
use workflow_documents::result::{
    AlertCause, Anomaly, Ending, IncidentRecord, IncidentResult, LaneState, RefusalCause,
    RunResult, RunState, SafeStateOutcome, SafeStateResult,
};
use workflow_documents::run::{Attendance, Severity};

use super::failure::{Cause, DirectorKind, Failure};
use super::host::{CallEnd, Host};
use super::plan::{MonitorPlan, Plan, Target, Watch};
use super::{JumpRefusal, Phase, ResultBase, ResumeRefusal, RunCommand, drive};
use crate::testing::{
    Answer, FOUND_AT, LINKS, ScriptedHost, found, home, name, one_arm, plan, plan_with_a_reset,
    rest, stage, validation, with_beta,
};

/// The refusal of a resume that a check of it refused.
fn refused_by_a_check(answer: Result<(), ResumeRefusal>) -> workflow_documents::Located {
    match answer {
        Err(ResumeRefusal::Check(refusal)) => refusal,
        other => panic!("a check refuses the resume: {other:?}"),
    }
}

fn grab(retry: u32, done_when: &str) -> Json {
    json!({ "id": "grab", "timeout_s": 30, "retry": retry, "call": {
        "member": "arm.grab",
        "args": { "item_id": { "$ref": "seen.item_id" }, "target": { "$ref": "seen.item_point" }, "speed": 1 },
        "as": "grabbed", "done_when": done_when,
    } })
}

fn find_then_grab(grab: Json) -> Json {
    json!({ "id": "pick", "sequence": [
        { "id": "look", "timeout_s": 5, "call": { "member": "arm.find", "args": { "description": "block" }, "as": "seen" } },
        grab,
    ] })
}

/// Runs `plan` on `host` to its end, sending each command of `commands` at
/// its time in seconds of the run.
async fn run(
    plan: &Plan,
    host: &ScriptedHost,
    commands: Vec<(u64, RunCommand)>,
) -> (RunResult, Vec<Phase>) {
    let (commands_tx, commands_rx) = mpsc::unbounded_channel();
    let (phase_tx, mut phase_rx) = watch::channel(Phase::Preparing);
    let base = ResultBase {
        result: crate::director::empty_result(),
    };
    let phases = tokio::spawn(async move {
        let mut seen = Vec::new();
        while phase_rx.changed().await.is_ok() {
            seen.push(phase_rx.borrow().clone());
        }
        seen
    });
    let sender = tokio::spawn(async move {
        let start = tokio::time::Instant::now();
        for (at, command) in commands {
            tokio::time::sleep_until(start + Duration::from_secs(at)).await;
            let _ = commands_tx.send(command);
        }
        std::future::pending::<()>().await
    });
    let result = drive(plan, host, base, commands_rx, phase_tx, host.now()).await;
    sender.abort();
    (result, phases.await.unwrap())
}

fn arm() -> ScriptedHost {
    ScriptedHost::new()
        .answer("find", vec![Answer::now(found())])
        .answer("home", vec![Answer::now(json!({ "at_home": true }))])
}

#[tokio::test(start_paused = true)]
async fn a_run_calls_its_steps_in_order_and_completes() {
    let plan = plan(
        &one_arm("alpha", find_then_grab(grab(0, "grabbed.success")), home()),
        Attendance::Attended,
    );
    let host = arm().answer(
        "grab",
        vec![Answer::after(
            2,
            json!({ "success": true, "item_id": "b1" }),
        )],
    );
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    // The reach assumption reads `find` once, then the lane looks and grabs.
    assert_eq!(host.members(), ["find", "find", "grab"]);
    let grab = &host.calls_of("grab")[0];
    assert_eq!(grab.request["item_id"], "b1");
    assert_eq!(
        grab.request["target"],
        json!({ "frame": LINKS[0], "timestamp": FOUND_AT, "position": [0.3, 0.0, 0.1] }),
        "the grab takes the point of the find with its frame and its time"
    );
    let kinds: Vec<EventKind> = host
        .event_kinds()
        .into_iter()
        .map(|(kind, _)| kind)
        .collect();
    let order = [
        EventKind::InitializationStarts,
        EventKind::ActionsStart,
        EventKind::StepStarts,
        EventKind::LaneEnds,
    ];
    let positions: Vec<usize> = order
        .iter()
        .map(|kind| kinds.iter().position(|k| k == kind).unwrap())
        .collect();
    assert!(
        positions.windows(2).all(|pair| pair[0] < pair[1]),
        "{kinds:?}"
    );
}

/// A feedback message of `grab` of the test arm: its stage, its sentence,
/// and the number of a stage that repeats, of 5, or 0 for none.
fn grab_feedback(stage: &str, activity: &str, number: u32) -> Json {
    let maximum = if number == 0 { 0 } else { 5 };
    json!({ "stage": stage, "activity": activity, "number": number, "maximum": maximum })
}

/// The step events of the step `step` (its start, its reports and its end),
/// each with its kind, its role and its message, in order.
fn events_of_step(host: &ScriptedHost, step: &str) -> Vec<(EventKind, String, String)> {
    let of_a_step = [
        EventKind::StepStarts,
        EventKind::StepReports,
        EventKind::StepEnds,
    ];
    host.events
        .lock()
        .unwrap()
        .iter()
        .filter(|event| event.step == step && of_a_step.contains(&event.kind))
        .map(|event| (event.kind, event.role.clone(), event.message.clone()))
        .collect()
}

#[tokio::test(start_paused = true)]
async fn a_call_whose_feedback_gives_a_sentence_reports_each_new_one_between_its_start_and_end() {
    let plan = plan(
        &one_arm("alpha", find_then_grab(grab(0, "grabbed.success")), home()),
        Attendance::Attended,
    );
    let above = grab_feedback("reach", "The robot moves its hand above the block", 0);
    let first = grab_feedback("look", "The robot looks at the block (1 of 5)", 1);
    let unnamed = grab_feedback("look", "", 1);
    let second = grab_feedback("look", "The robot looks at the block (2 of 5)", 2);
    let host = arm().answer(
        "grab",
        vec![
            Answer::after(6, json!({ "success": true, "item_id": "b1" })).with_feedback(vec![
                (1, above.clone()),
                (2, first.clone()),
                (3, first.clone()),
                (4, unnamed),
                (5, second.clone()),
            ]),
        ],
    );
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    let reports = |message: &Json| {
        (
            EventKind::StepReports,
            "alpha".to_owned(),
            message["activity"].as_str().unwrap().to_owned(),
        )
    };
    let edge = |kind| (kind, "alpha".to_owned(), String::new());
    assert_eq!(
        events_of_step(&host, "alpha.grab"),
        [
            edge(EventKind::StepStarts),
            reports(&above),
            reports(&first),
            reports(&second),
            edge(EventKind::StepEnds),
        ],
        "a repeated sentence and an empty one give no event"
    );
    assert_eq!(
        host.event_details(EventKind::StepReports),
        [above, first, second],
        "each report gives the feedback message as its details"
    );
}

#[tokio::test(start_paused = true)]
async fn a_service_call_and_an_action_whose_feedback_has_no_sentence_report_nothing() {
    let tree = json!({ "id": "rest", "sequence": [
        { "id": "look", "timeout_s": 5, "call": { "member": "arm.find", "args": { "description": "block" } } },
        { "id": "go_home", "timeout_s": 5, "call": { "member": "arm.home", "args": { "duration_s": 1 } } },
    ] });
    let plan = plan(&one_arm("alpha", tree, home()), Attendance::Attended);
    let host = ScriptedHost::new()
        .answer(
            "find",
            vec![Answer::now(found()).with_feedback(vec![(0, json!({ "activity": "unread" }))])],
        )
        .answer(
            "home",
            vec![
                Answer::after(2, json!({ "at_home": true }))
                    .with_feedback(vec![(1, json!({ "progress": 0.5, "note": "half way" }))]),
            ],
        );
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    assert_eq!(host.members(), ["find", "find", "home"]);
    assert!(
        host.event_details(EventKind::StepReports).is_empty(),
        "{:?}",
        host.event_kinds()
    );
}

/// A call of the safe state is not a step: its goal gives no report, also
/// when its action has a sentence in its feedback.
#[tokio::test(start_paused = true)]
async fn a_call_of_the_safe_state_reports_nothing() {
    let safe_state = json!([{ "id": "open", "timeout_s": 10, "call": { "member": "arm.release", "args": { "speed": 1 } } }]);
    let plan = plan(
        &one_arm("alpha", rest("rest"), safe_state),
        Attendance::Unattended,
    );
    let host = ScriptedHost::new()
        .answer("find", vec![Answer::now(found())])
        .answer("home", vec![Answer::failing("unreachable")])
        .answer(
            "release",
            vec![
                Answer::after(2, json!({ "released": true }))
                    .with_feedback(vec![(1, json!({ "activity": "The robot opens its hand" }))]),
            ],
        );
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Failed, "{result:#?}");
    assert_eq!(host.members().last().map(String::as_str), Some("release"));
    assert!(
        host.event_details(EventKind::StepReports).is_empty(),
        "{:?}",
        host.event_kinds()
    );
}

#[tokio::test(start_paused = true)]
async fn a_result_that_fails_done_when_takes_the_retries() {
    let plan = plan(
        &one_arm("alpha", find_then_grab(grab(1, "grabbed.success")), home()),
        Attendance::Unattended,
    );
    let missed = Answer::now(json!({ "success": false, "item_id": "b1" }));
    let host = arm().answer(
        "grab",
        vec![
            missed,
            Answer::now(json!({ "success": true, "item_id": "b1" })),
        ],
    );
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    assert_eq!(host.calls_of("grab").len(), 2);
}

/// The answer of a grab that did not grab, with the words of the robot
/// `why`.
fn missed_grab(why: &str) -> Json {
    json!({ "success": false, "item_id": "b1", "message": why })
}

/// The result of the call that the incident `incident` holds.
fn incident_result(incident: &IncidentRecord) -> Option<&IncidentResult> {
    incident.result.as_ref()
}

#[tokio::test(start_paused = true)]
async fn the_incident_of_a_false_done_when_holds_the_result_of_the_call() {
    let plan = plan(
        &one_arm("alpha", find_then_grab(grab(0, "grabbed.success")), home()),
        Attendance::Unattended,
    );
    let missed = missed_grab("start_in_collision: the start is too near the map");
    let host = arm().answer("grab", vec![Answer::now(missed.clone())]);
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Failed, "{result:#?}");
    let [incident] = &result.incidents[..] else {
        panic!("one incident: {:#?}", result.incidents);
    };
    assert_eq!(incident.message, "`done_when` of `grab` is false");
    assert_eq!(
        incident_result(incident),
        Some(&IncidentResult::Value(missed))
    );
}

#[tokio::test(start_paused = true)]
async fn the_incident_of_a_call_that_names_no_result_holds_its_result() {
    let mut unnamed = grab(0, "!seen.found");
    unnamed["call"].as_object_mut().unwrap().remove("as");
    let plan = plan(
        &one_arm("alpha", find_then_grab(unnamed), home()),
        Attendance::Unattended,
    );
    let answer = json!({ "success": true, "item_id": "b1" });
    let host = arm().answer("grab", vec![Answer::now(answer.clone())]);
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Failed, "{result:#?}");
    let [incident] = &result.incidents[..] else {
        panic!("one incident: {:#?}", result.incidents);
    };
    assert_eq!(
        incident_result(incident),
        Some(&IncidentResult::Value(answer))
    );
}

#[tokio::test(start_paused = true)]
async fn the_incident_of_a_step_with_retries_holds_the_result_of_its_last_attempt() {
    let plan = plan(
        &one_arm("alpha", find_then_grab(grab(1, "grabbed.success")), home()),
        Attendance::Unattended,
    );
    let last = missed_grab("the second attempt");
    let host = arm().answer(
        "grab",
        vec![
            Answer::now(missed_grab("the first attempt")),
            Answer::now(last.clone()),
        ],
    );
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(host.calls_of("grab").len(), 2);
    let [incident] = &result.incidents[..] else {
        panic!("one incident: {:#?}", result.incidents);
    };
    assert_eq!(
        incident_result(incident),
        Some(&IncidentResult::Value(last))
    );
}

#[tokio::test(start_paused = true)]
async fn the_suspension_and_the_event_of_an_incident_hold_the_result_of_the_call() {
    let plan = plan(
        &one_arm("alpha", find_then_grab(grab(0, "grabbed.success")), home()),
        Attendance::Attended,
    );
    let missed = missed_grab("the hand is too near the plate");
    let host = arm().answer("grab", vec![Answer::now(missed.clone())]);
    let (result, phases) = run(&plan, &host, vec![(60, RunCommand::Abort)]).await;
    assert_eq!(result.ending, Ending::Aborted, "{result:#?}");
    let held = Some(IncidentResult::Value(missed));
    let suspension = phases
        .iter()
        .find_map(|phase| match phase {
            Phase::Suspended(suspension) => Some(suspension),
            _ => None,
        })
        .expect("the run suspends");
    assert_eq!(suspension.incidents[0].result, held);
    let incident_details = host.event_details(EventKind::Incident);
    let [details] = &incident_details[..] else {
        panic!("one incident event: {incident_details:#?}");
    };
    let recorded: IncidentRecord = serde_json::from_value(details.clone()).unwrap();
    assert_eq!(recorded.result, held);
}

#[tokio::test(start_paused = true)]
async fn the_incident_of_another_failure_holds_no_result() {
    let plan = plan(
        &one_arm("alpha", find_then_grab(grab(0, "grabbed.success")), home()),
        Attendance::Unattended,
    );
    let host = arm().answer("grab", vec![Answer::failing("unreachable")]);
    let (result, _) = run(&plan, &host, Vec::new()).await;
    let [incident] = &result.incidents[..] else {
        panic!("one incident: {:#?}", result.incidents);
    };
    assert_eq!(incident.failure_kind, "unreachable");
    assert_eq!(incident.result, None);
}

#[tokio::test(start_paused = true)]
async fn an_unattended_lane_that_fails_runs_its_safe_state_and_the_run_fails() {
    let plan = plan(
        &one_arm("alpha", find_then_grab(grab(0, "grabbed.success")), home()),
        Attendance::Unattended,
    );
    let host = arm().answer(
        "grab",
        vec![Answer::now(json!({ "success": false, "item_id": "b1" }))],
    );
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Failed, "{result:#?}");
    let failed = result.failed.as_ref().expect("a failed step");
    assert_eq!(failed.failure_kind, "attempt_failed");
    assert_eq!(
        host.members().last().map(String::as_str),
        Some("home"),
        "the safe state runs last"
    );
}

#[tokio::test(start_paused = true)]
async fn a_bound_that_passes_cancels_the_goal_and_fails_with_timeout() {
    let plan = plan(
        &one_arm("alpha", find_then_grab(grab(0, "grabbed.success")), home()),
        Attendance::Unattended,
    );
    let host = arm().answer("grab", vec![Answer::hangs()]);
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Failed, "{result:#?}");
    assert_eq!(result.failed.as_ref().unwrap().failure_kind, "timeout");
    let grab = &host.calls_of("grab")[0];
    assert!(grab.cancelled, "the goal of the passed bound is cancelled");
    let home = &host.calls_of("home")[0];
    assert!(
        (home.at_s - grab.at_s - 30.0).abs() < 1.0,
        "the safe state follows the bound of 30 s: {home:?}"
    );
}

/// A grasp point of the observation of limb_states reaches the grab as a pose with the frame and the timestamp of
/// the message that the call read it from.
#[tokio::test(start_paused = true)]
async fn a_grasp_point_of_an_observation_reaches_the_grab_with_the_frame_and_the_time_of_its_message()
 {
    let tree = json!({ "id": "pick", "sequence": [
        { "id": "look", "timeout_s": 5, "call": { "member": "arm.find", "args": { "description": "block" }, "as": "seen" } },
        { "id": "grab", "timeout_s": 30, "call": {
            "member": "arm.grab",
            "args": { "item_id": { "$ref": "seen.item_id" }, "target": { "$ref": "arms.grasp_points[1]" }, "speed": 1 },
        } },
    ] });
    let mut value = one_arm("alpha", tree, json!([]));
    value["observations"]["arms"] =
        json!({ "topic": "arm.limb_states", "role": "alpha", "max_age_s": 5 });
    let plan = plan(&value, Attendance::Attended);
    let host = arm().answer(
        "grab",
        vec![Answer::now(json!({ "success": true, "item_id": "b1" }))],
    );
    let turned = [
        0.0,
        0.0,
        std::f64::consts::FRAC_1_SQRT_2,
        std::f64::consts::FRAC_1_SQRT_2,
    ];
    host.publish(
        "limb_states",
        json!({
            "frame": LINKS[0],
            "timestamp": FOUND_AT,
            "arm_names": ["left_arm", "right_arm"],
            "grasp_points": [
                { "position": [0.1, 0.2, 0.3], "orientation": [0.0, 0.0, 0.0, 1.0] },
                { "position": [0.4, -0.2, 0.3], "orientation": turned },
            ],
        }),
    );
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    assert_eq!(
        host.calls_of("grab")[0].request["target"],
        json!({ "frame": LINKS[0], "timestamp": FOUND_AT, "position": [0.4, -0.2, 0.3], "orientation": turned })
    );
}

/// The point that the observation of `alpha` reads goes to a call of `beta` only in world: in a link of `alpha`
/// the call fails with rejected, sending nothing.
#[tokio::test(start_paused = true)]
async fn a_point_of_another_role_goes_to_its_call_in_world_alone() {
    let value = with_beta(
        one_arm("alpha", rest("rest"), json!([])),
        json!({ "id": "reach", "timeout_s": 5, "call": {
            "member": "arm.check_reach", "args": { "points": [{ "$ref": "target.item_point" }] },
        } }),
    );
    let plan = plan(&value, Attendance::Unattended);
    let found_in = |frame: &str| {
        let mut answer = found();
        answer["item_point"]["frame"] = json!(frame);
        vec![Answer::now(answer)]
    };
    let in_a_link = arm().answer("find", found_in(LINKS[0]));
    let (result, _) = run(&plan, &in_a_link, Vec::new()).await;
    assert_eq!(result.ending, Ending::Failed, "{result:#?}");
    let failed = result.failed.as_ref().unwrap();
    assert_eq!(
        (failed.step.as_str(), failed.failure_kind.as_str()),
        ("beta.reach", "rejected")
    );
    assert!(
        failed.message.contains(
            "is in `base_link`, a frame of the robot of `alpha`, and goes to the robot of `beta`"
        ),
        "{failed:?}"
    );
    assert!(in_a_link.calls_of("check_reach").is_empty());
    let in_world = arm().answer("find", found_in("world")).answer(
        "check_reach",
        vec![Answer::now(json!({ "reachable": true, "margin": 0.1 }))],
    );
    let (result, _) = run(&plan, &in_world, Vec::new()).await;
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    assert_eq!(
        in_world.calls_of("check_reach")[0].request["points"][0]["frame"],
        "world"
    );
}

/// A request in one frame of `beta` takes the point that the observation of `alpha` reads in world alone: in a link
/// of `alpha` the call fails with rejected, sending nothing, and in world it is sent in world.
#[tokio::test(start_paused = true)]
async fn a_request_in_one_frame_takes_a_point_of_another_role_in_world_alone() {
    let value = with_beta(
        one_arm("alpha", rest("rest"), json!([])),
        json!({ "id": "near", "timeout_s": 5, "call": {
            "member": "arm.check_positions", "args": { "points": [{ "$ref": "target.item_point" }] },
        } }),
    );
    let plan = plan(&value, Attendance::Unattended);
    let found_in = |frame: &str| {
        let mut answer = found();
        answer["item_point"]["frame"] = json!(frame);
        vec![Answer::now(answer)]
    };
    let in_a_link = arm().answer("find", found_in(LINKS[0]));
    let (result, _) = run(&plan, &in_a_link, Vec::new()).await;
    assert_eq!(result.ending, Ending::Failed, "{result:#?}");
    let failed = result.failed.as_ref().unwrap();
    assert_eq!(
        (failed.step.as_str(), failed.failure_kind.as_str()),
        ("beta.near", "rejected")
    );
    assert!(
        failed.message.contains(
            "`target.item_point` is in `base_link`, a frame of the robot of `alpha`, and goes to the robot of `beta`"
        ),
        "{failed:?}"
    );
    assert!(in_a_link.calls_of("check_positions").is_empty());
    let in_world = arm().answer("find", found_in("world")).answer(
        "check_positions",
        vec![Answer::now(json!({ "all_workable": true }))],
    );
    let (result, _) = run(&plan, &in_world, Vec::new()).await;
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    assert_eq!(
        in_world.calls_of("check_positions")[0].request,
        json!({ "frame": "world", "timestamp": FOUND_AT, "points": [{ "position": [0.3, 0.0, 0.1] }] })
    );
}

#[tokio::test(start_paused = true)]
async fn a_bound_that_passes_with_the_bound_inside_it_fails_the_outer_step() {
    // The look answers at once, so both bounds pass at 5 s.
    let tree = json!({ "id": "pick", "timeout_s": 5, "sequence": [
        { "id": "look", "call": { "member": "arm.find", "args": { "description": "block" }, "as": "seen" } },
        { "id": "grab", "timeout_s": 5, "call": {
            "member": "arm.grab",
            "args": { "item_id": { "$ref": "seen.item_id" }, "target": { "$ref": "seen.item_point" }, "speed": 1 },
        } },
    ] });
    let plan = plan(&one_arm("alpha", tree, home()), Attendance::Unattended);
    let host = arm().answer("grab", vec![Answer::hangs()]);
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Failed, "{result:#?}");
    let failed = result.failed.as_ref().unwrap();
    assert_eq!(failed.failure_kind, "timeout");
    assert_eq!(failed.step, "alpha.pick", "{failed:?}");
}

#[tokio::test(start_paused = true)]
async fn a_goal_that_outlives_its_cancel_fails_the_step_with_the_robot_unknown() {
    let plan = plan(
        &one_arm("alpha", find_then_grab(grab(0, "grabbed.success")), home()),
        Attendance::Unattended,
    );
    let host = arm().answer("grab", vec![Answer::hangs_past_its_cancel()]);
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Failed, "{result:#?}");
    assert_eq!(
        result.failed.as_ref().unwrap().failure_kind,
        "resource_unavailable",
        "the robot is in an unknown state, which comes before the passed bound"
    );
    assert!(host.calls_of("grab")[0].cancelled);
}

#[tokio::test(start_paused = true)]
async fn an_attended_lane_suspends_on_an_incident_and_a_resume_runs_the_failed_step_again() {
    let plan = plan(
        &one_arm("alpha", find_then_grab(grab(0, "grabbed.success")), home()),
        Attendance::Attended,
    );
    let host = arm().answer(
        "grab",
        vec![
            Answer::failing("unreachable"),
            Answer::now(json!({ "success": true, "item_id": "b1" })),
        ],
    );
    let (reply, resumed) = oneshot::channel();
    let (result, phases) = run(&plan, &host, vec![(60, RunCommand::Resume { reply })]).await;
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    assert_eq!(resumed.await.unwrap(), Ok(()));
    assert!(
        phases
            .iter()
            .any(|phase| matches!(phase, Phase::Suspended(_))),
        "{phases:?}"
    );
    assert!(
        !phases.iter().any(|phase| matches!(phase, Phase::Ended(_))),
        "the director marks the run ended after its leases and run_ends: {phases:?}"
    );
    assert_eq!(host.calls_of("grab").len(), 2, "the failed step runs again");
    assert_eq!(
        host.calls_of("home").len(),
        1,
        "the suspended lane runs its safe state"
    );
    assert_eq!(
        *host.leases.lock().unwrap(),
        [("alpha".to_owned(), true), ("alpha".to_owned(), false)],
        "the lease opens, then closes"
    );
    assert_eq!(result.incidents.len(), 1);
}

#[tokio::test(start_paused = true)]
async fn an_abort_cancels_the_goal_and_runs_the_safe_state() {
    let plan = plan(
        &one_arm("alpha", find_then_grab(grab(0, "grabbed.success")), home()),
        Attendance::Attended,
    );
    let host = arm().answer("grab", vec![Answer::hangs()]);
    let (result, _) = run(&plan, &host, vec![(3, RunCommand::Abort)]).await;
    assert_eq!(result.ending, Ending::Aborted, "{result:#?}");
    assert!(host.calls_of("grab")[0].cancelled);
    assert_eq!(host.calls_of("home").len(), 1);
}

#[tokio::test(start_paused = true)]
async fn an_abort_of_a_suspended_run_closes_its_leases_and_runs_no_more_safe_state() {
    let plan = plan(
        &one_arm("alpha", find_then_grab(grab(0, "grabbed.success")), home()),
        Attendance::Attended,
    );
    let host = arm()
        .answer("grab", vec![Answer::failing("unreachable")])
        .closes_leases_after(Duration::from_secs(5));
    let (result, _) = run(&plan, &host, vec![(60, RunCommand::Abort)]).await;
    assert_eq!(result.ending, Ending::Aborted, "{result:#?}");
    assert_eq!(
        host.calls_of("home").len(),
        1,
        "the safe state ran at the suspension only"
    );
    assert_eq!(
        *host.leases.lock().unwrap(),
        [("alpha".to_owned(), true), ("alpha".to_owned(), false)]
    );
}

#[tokio::test(start_paused = true)]
async fn a_halt_cancels_the_goal_and_sends_nothing_more() {
    let plan = plan(
        &one_arm("alpha", find_then_grab(grab(0, "grabbed.success")), home()),
        Attendance::Attended,
    );
    let host = arm().answer("grab", vec![Answer::hangs()]);
    let stop = RunCommand::Stop {
        halted: true,
        reason: "the stack is halted".to_owned(),
    };
    let (result, _) = run(&plan, &host, vec![(3, stop)]).await;
    assert_eq!(result.ending, Ending::Halted, "{result:#?}");
    assert!(host.calls_of("grab")[0].cancelled);
    assert!(
        host.calls_of("home").is_empty(),
        "no safe state after a halt"
    );
}

/// A goal that its robot refuses with `halted` ends the run halted, as a
/// halt that the director hears on the fleet does: the lane is interrupted,
/// and nothing more is sent, the goal and the safe state included.
#[tokio::test(start_paused = true)]
async fn a_goal_refused_halted_ends_the_run_halted_and_sends_nothing_more() {
    let plan = plan(
        &one_arm("alpha", find_then_grab(grab(2, "grabbed.success")), home()),
        Attendance::Unattended,
    );
    let host = arm().answer("grab", vec![Answer::refusing("halted")]);
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Halted, "{result:#?}");
    assert_eq!(result.lanes[0].state, LaneState::Interrupted);
    assert_eq!(result.failed, None);
    assert!(result.incidents.is_empty(), "{:?}", result.incidents);
    assert_eq!(host.calls_of("grab").len(), 1);
    assert!(
        host.calls_of("home").is_empty(),
        "no safe state after a halt"
    );
}

/// A goal that another client cancelled ends the run halted while
/// `fleet.check_move` answers that the stack is halted, since the fleet hold
/// of a backbone cancels its goals at a halt, and fails its step `stopped`
/// while the stack is not halted.
#[tokio::test(start_paused = true)]
async fn a_goal_another_client_cancelled_ends_the_run_halted_while_the_stack_is_halted() {
    let plan = plan(
        &one_arm("alpha", find_then_grab(grab(0, "grabbed.success")), home()),
        Attendance::Unattended,
    );
    let cancelled = Answer::cancelled_by_another_client("the stack is halted");
    let host = arm()
        .answer("grab", vec![cancelled.clone()])
        .with_the_stack_halted();
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Halted, "{result:#?}");
    assert_eq!(result.lanes[0].state, LaneState::Interrupted);
    assert!(result.incidents.is_empty(), "{:?}", result.incidents);
    assert!(
        host.calls_of("home").is_empty(),
        "no safe state after a halt"
    );

    let host = arm().answer("grab", vec![cancelled]);
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Failed, "{result:#?}");
    assert_eq!(result.failed.unwrap().failure_kind, "stopped");
    assert_eq!(host.calls_of("home").len(), 1);
}

#[tokio::test(start_paused = true)]
async fn a_leader_streaming_refusal_is_sent_again_each_second_within_the_bound() {
    let tree = rest("rest");
    let plan = plan(&one_arm("alpha", tree, json!([])), Attendance::Attended);
    let refused = Answer::refusing("leader_streaming");
    let host = ScriptedHost::new()
        .answer("find", vec![Answer::now(found())])
        .answer(
            "home",
            vec![
                refused.clone(),
                refused,
                Answer::now(json!({ "at_home": true })),
            ],
        );
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    let times: Vec<f64> = host.calls_of("home").iter().map(|sent| sent.at_s).collect();
    assert_eq!(times.len(), 3);
    assert!(
        times
            .windows(2)
            .all(|pair| (pair[1] - pair[0] - 1.0).abs() < 1e-6),
        "{times:?}"
    );
}

#[tokio::test(start_paused = true)]
async fn a_failed_reach_assumption_refuses_the_run_before_any_command() {
    let plan = plan(
        &one_arm("alpha", find_then_grab(grab(0, "grabbed.success")), home()),
        Attendance::Attended,
    );
    let missing = json!({ "found": false, "item_id": "", "item_point": { "frame": LINKS[0], "timestamp": FOUND_AT, "position": [0.0, 0.0, 0.0] }, "kind": "unknown", "count": "0" });
    let host = ScriptedHost::new().answer("find", vec![Answer::now(missing)]);
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Refused, "{result:#?}");
    let refusal = result.refusal.expect("a refusal");
    assert_eq!(refusal.assumption, Some(name("in_reach")));
    assert_eq!(host.members(), ["find"], "nothing but the check is called");
}

#[tokio::test(start_paused = true)]
async fn a_for_each_runs_its_body_per_item_and_a_parallel_any_cancels_the_rest() {
    let tree = json!({ "id": "all", "sequence": [
        { "id": "scan", "timeout_s": 5, "call": { "member": "eyes.scan", "args": { "description": "blocks" }, "as": "scanned" } },
        { "id": "each", "for_each": { "list": "scanned.item_ids", "as": "item" }, "max_items": 5, "body": {
            "id": "one", "sequence": [
                { "id": "where", "timeout_s": 5, "call": { "member": "eyes.locate", "args": { "item_id": { "$ref": "item" } }, "as": "at" } },
                { "id": "race", "timeout_s": 20, "policy": "any", "parallel": [
                    { "id": "take", "call": { "member": "arm.grab", "args": { "item_id": { "$ref": "item" }, "target": { "$ref": "at.item_point" }, "speed": 2 }, "as": "took", "done_when": "took.success" } },
                    { "id": "rest", "call": { "member": "arm.home", "args": { "duration_s": 9 } } },
                ] },
            ],
        } },
    ] });
    let plan = plan(&one_arm("alpha", tree, json!([])), Attendance::Attended);
    let host = ScriptedHost::new()
        .answer("find", vec![Answer::now(found())])
        .answer(
            "scan",
            vec![Answer::now(scanned_three())],
        )
        .answer(
            "locate",
            vec![Answer::now(
                json!({ "found": true, "item_point": { "frame": LINKS[0], "timestamp": FOUND_AT, "position": [0.2, 0.1, 0.0] } }),
            )],
        )
        .answer(
            "grab",
            vec![Answer::after(1, json!({ "success": true, "item_id": "b" }))],
        )
        .answer("home", vec![Answer::hangs()]);
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    let items: Vec<Json> = host
        .calls_of("grab")
        .iter()
        .map(|sent| sent.request["item_id"].clone())
        .collect();
    assert_eq!(items, [json!("b1"), json!("b2"), json!("b3")]);
    assert!(
        host.calls_of("home").iter().all(|sent| sent.cancelled),
        "the slower child of `any` is cancelled"
    );
}

#[tokio::test(start_paused = true)]
async fn a_repeat_until_that_never_holds_ends_at_its_bound() {
    let mut body = rest("rest");
    body.as_object_mut().unwrap().remove("timeout_s");
    let tree = json!({ "id": "again", "timeout_s": 60, "repeat_until": "false", "max_iterations": 3, "body": body });
    let plan = plan(&one_arm("alpha", tree, json!([])), Attendance::Unattended);
    let host = arm();
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Failed, "{result:#?}");
    assert_eq!(
        result.failed.as_ref().unwrap().failure_kind,
        "bound_reached"
    );
    assert_eq!(host.calls_of("home").len(), 3);
    assert_eq!(result.loops[0].passes, 3);
}

#[tokio::test(start_paused = true)]
async fn a_wait_until_polls_its_topic_until_it_holds() {
    let mut value = one_arm(
        "alpha",
        json!({ "id": "go", "sequence": [
        { "id": "idle", "wait_until": "!state.busy", "poll_s": 0.5, "timeout_s": 20 },
        rest("rest"),
    ] }),
        json!([]),
    );
    value["observations"]["state"] =
        json!({ "topic": "arm.state", "role": "alpha", "max_age_s": 5 });
    let plan = plan(&value, Attendance::Attended);
    let host = arm();
    host.publish("state", json!({ "busy": true, "holding": false }));
    let idle = async {
        tokio::time::sleep(Duration::from_secs(3)).await;
        host.publish("state", json!({ "busy": false, "holding": false }));
    };
    let ((result, _), ()) = tokio::join!(run(&plan, &host, Vec::new()), idle);
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    let rest = &host.calls_of("home")[0];
    assert!(
        (3.0..=3.5).contains(&rest.at_s),
        "the wait ends at the first poll after the topic changed: {rest:?}"
    );
}

#[tokio::test(start_paused = true)]
async fn a_wait_until_on_a_stale_topic_fails_the_lane() {
    let mut value = one_arm(
        "alpha",
        json!({ "id": "idle", "wait_until": "!state.busy", "poll_s": 0.5, "timeout_s": 20 }),
        json!([]),
    );
    value["observations"]["state"] =
        json!({ "topic": "arm.state", "role": "alpha", "max_age_s": 1 });
    let plan = plan(&value, Attendance::Unattended);
    let host = arm();
    host.publish("state", json!({ "busy": true, "holding": false }));
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Failed, "{result:#?}");
    assert_eq!(
        result.failed.as_ref().unwrap().failure_kind,
        "stale_observation"
    );
}

#[tokio::test(start_paused = true)]
async fn a_lane_waits_for_the_signal_of_another() {
    let value = json!({
        "workflow_schema": "workflow/v1",
        "manifest": { "name": "relay", "revision": 1 },
        "task": { "objective": "One arm rests after the other" },
        "contracts": { "arm": "test_arm:v1" },
        "roles": { "alpha": {}, "beta": {} },
        "success": "true",
        "stages": [stage(json!({
            "alpha": { "tree": { "id": "first", "sequence": [rest("rest"), { "id": "tell", "signal": "rested" }] } },
            "beta": { "tree": { "id": "second", "sequence": [{ "id": "hear", "wait_for": ["rested"], "timeout_s": 30 }, rest("rest")] } },
        }))],
    });
    let plan = plan(&value, Attendance::Attended);
    let host =
        ScriptedHost::new().answer("home", vec![Answer::after(2, json!({ "at_home": true }))]);
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    let calls = host.calls_of("home");
    let at = |role: &str| calls.iter().find(|sent| sent.role == role).unwrap().at_s;
    assert_eq!(at("alpha"), 0.0);
    assert!(at("beta") >= 2.0, "beta rests once alpha has: {calls:?}");
}

/// A workflow of the lanes `lanes`, each a role and its tree, on test_arm:v1.
fn lanes(lanes: &[(&str, Json)]) -> Json {
    let roles: serde_json::Map<String, Json> = lanes
        .iter()
        .map(|(role, _)| ((*role).to_owned(), json!({})))
        .collect();
    let actions: serde_json::Map<String, Json> = lanes
        .iter()
        .map(|(role, tree)| ((*role).to_owned(), json!({ "tree": tree })))
        .collect();
    json!({
        "workflow_schema": "workflow/v1",
        "manifest": { "name": "relay", "revision": 1 },
        "task": { "objective": "An arm rests once another tells it to" },
        "contracts": { "arm": "test_arm:v1" },
        "roles": roles,
        "success": "true",
        "stages": [stage(Json::Object(actions))],
    })
}

/// A lane that can emit `ready`, and ends at once without emitting it.
fn never_tells() -> Json {
    json!({ "id": "maybe", "if": "false", "then": { "id": "tell", "signal": "ready" } })
}

/// A lane that rests, then emits `ready`.
fn tells_after_a_rest() -> Json {
    json!({ "id": "first", "sequence": [rest("rest"), { "id": "tell", "signal": "ready" }] })
}

/// A lane that waits for `ready` within `timeout_s`, then rests.
fn hears_within(timeout_s: u64) -> Json {
    json!({ "id": "second", "sequence": [
        { "id": "hear", "wait_for": ["ready"], "timeout_s": timeout_s },
        rest("rest"),
    ] })
}

#[tokio::test(start_paused = true)]
async fn a_wait_for_on_the_signals_of_two_lanes_goes_on_while_one_of_them_runs() {
    // alpha can tell and ends at once without telling; beta tells after its
    // 2 s rest, and gamma hears it then.
    let value = lanes(&[
        ("alpha", never_tells()),
        ("beta", tells_after_a_rest()),
        ("gamma", hears_within(30)),
    ]);
    let plan = plan(&value, Attendance::Unattended);
    let host =
        ScriptedHost::new().answer("home", vec![Answer::after(2, json!({ "at_home": true }))]);
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    let calls = host.calls_of("home");
    let gamma = calls.iter().find(|sent| sent.role == "gamma");
    assert!(
        gamma.is_some_and(|sent| sent.at_s >= 2.0),
        "gamma rests once beta told it: {calls:?}"
    );
}

#[tokio::test(start_paused = true)]
async fn a_wait_for_whose_signal_does_not_come_fails_at_its_bound() {
    // alpha can tell only after its 100 s rest, within 200 s; gamma waits 5 s
    // for it. The abort at 300 s ends a run whose wait never ends.
    let mut slow = rest("rest");
    slow["timeout_s"] = json!(200);
    let alpha = json!({ "id": "first", "sequence": [slow, { "id": "tell", "signal": "ready" }] });
    let value = lanes(&[("alpha", alpha), ("gamma", hears_within(5))]);
    let plan = plan(&value, Attendance::Unattended);
    let host =
        ScriptedHost::new().answer("home", vec![Answer::after(100, json!({ "at_home": true }))]);
    let (result, _) = run(&plan, &host, vec![(300, RunCommand::Abort)]).await;
    assert_eq!(result.ending, Ending::Failed, "{result:#?}");
    let failed = result.failed.as_ref().expect("a failed step");
    assert_eq!(
        (failed.step.as_str(), failed.failure_kind.as_str()),
        ("gamma.hear", "timeout")
    );
}

#[tokio::test(start_paused = true)]
async fn a_wait_for_on_the_signals_of_two_lanes_fails_signal_unreachable_once_both_ended() {
    let value = lanes(&[
        ("alpha", never_tells()),
        ("beta", never_tells()),
        ("gamma", hears_within(30)),
    ]);
    let plan = plan(&value, Attendance::Unattended);
    let host = ScriptedHost::new().answer("home", vec![Answer::now(json!({ "at_home": true }))]);
    let (result, _) = run(&plan, &host, vec![(300, RunCommand::Abort)]).await;
    assert_eq!(result.ending, Ending::Failed, "{result:#?}");
    let failed = result.failed.as_ref().expect("a failed step");
    assert_eq!(
        (failed.step.as_str(), failed.failure_kind.as_str()),
        ("gamma.hear", "signal_unreachable")
    );
    assert!(host.calls_of("home").is_empty(), "gamma never rests");
}

#[tokio::test(start_paused = true)]
async fn a_lane_that_waits_only_on_suspended_lanes_suspends_with_them_and_resumes() {
    // alpha's alert at 1 s suspends it during its 10 s rest; beta, which
    // waits for alpha's signal alone, suspends too and runs its 2 s safe
    // state. The resume at 30 s runs alpha's rest again, 2 s this time, and
    // beta hears it at 32 s.
    let mut value = lanes(&[("alpha", tells_after_a_rest()), ("beta", hears_within(20))]);
    value["safe_state"]["beta"] = home();
    let plan = plan(&value, Attendance::Attended);
    let at_home = json!({ "at_home": true });
    let host = ScriptedHost::new().answer(
        "home",
        vec![
            Answer::after(10, at_home.clone()),
            Answer::after(2, at_home),
        ],
    );
    let (reply, resumed) = oneshot::channel();
    let commands = vec![
        (1, hot_gripper()),
        (30, RunCommand::Resume { reply }),
        (200, RunCommand::Abort),
    ];
    let (result, _) = run(&plan, &host, commands).await;
    assert_eq!(resumed.await.unwrap(), Ok(()));
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    assert_eq!(
        count_of(&host, EventKind::LaneSuspends),
        2,
        "both lanes suspend"
    );
    let calls = host.calls_of("home");
    let beta_safe_state: Vec<f64> = calls
        .iter()
        .filter(|sent| sent.role == "beta" && sent.request["duration_s"] == json!(2))
        .map(|sent| sent.at_s)
        .collect();
    assert_eq!(
        beta_safe_state,
        [1.0],
        "beta suspends with alpha and runs its safe state then: {calls:?}"
    );
    let beta_rests: Vec<f64> = calls
        .iter()
        .filter(|sent| sent.role == "beta" && sent.request["duration_s"] == json!(1))
        .map(|sent| sent.at_s)
        .collect();
    assert!(
        beta_rests.len() == 1 && beta_rests[0] >= 32.0,
        "beta rests once, after alpha told it: {calls:?}"
    );
}

#[tokio::test(start_paused = true)]
async fn a_wait_goes_on_at_the_resume_with_the_time_it_had_left() {
    // The suspension at 5 s finds beta 5 s into its 12 s wait. The resume at
    // 30 s leaves it 7 s, so it fails at 37 s, before alpha, which runs its
    // 10 s rest again from 30 s, tells it at 40 s.
    let mut slow = rest("rest");
    slow["timeout_s"] = json!(200);
    let alpha = json!({ "id": "first", "sequence": [slow, { "id": "tell", "signal": "ready" }] });
    let value = lanes(&[("alpha", alpha), ("beta", hears_within(12))]);
    let plan = plan(&value, Attendance::Attended);
    let host =
        ScriptedHost::new().answer("home", vec![Answer::after(10, json!({ "at_home": true }))]);
    let (reply, resumed) = oneshot::channel();
    let commands = vec![
        (5, RunCommand::Suspend),
        (30, RunCommand::Resume { reply }),
        (200, RunCommand::Abort),
    ];
    let (result, _) = run(&plan, &host, commands).await;
    assert_eq!(resumed.await.unwrap(), Ok(()));
    let incidents: Vec<(&str, &str)> = result
        .incidents
        .iter()
        .map(|incident| (incident.step.as_str(), incident.failure_kind.as_str()))
        .collect();
    assert_eq!(incidents, [("beta.hear", "timeout")], "{result:#?}");
}

#[tokio::test(start_paused = true)]
async fn a_service_call_that_an_error_reply_answers_fails_its_step_with_the_kind_of_the_reply() {
    // The reach check reads `find` first; the look then gets an error reply,
    // which the live host gives as a refusal with the reply's failure.
    let tree = json!({ "id": "look", "timeout_s": 5, "call": { "member": "arm.find", "args": { "description": "block" }, "as": "seen" } });
    let plan = plan(&one_arm("alpha", tree, json!([])), Attendance::Unattended);
    let error_reply = Answer {
        end: CallEnd::Refused(Failure::new("precondition_failed", "the camera is covered")),
        ..Answer::now(found())
    };
    let host = arm().answer("find", vec![Answer::now(found()), error_reply]);
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Failed, "{result:#?}");
    let failed = result.failed.as_ref().expect("a failed step");
    assert_eq!(
        (
            failed.step.as_str(),
            failed.failure_kind.as_str(),
            failed.message.as_str()
        ),
        ("alpha.look", "precondition_failed", "the camera is covered")
    );
}

/// The failure that the clock watch gives a lane of `role` once the
/// simulation clock stopped.
fn clock_stopped(role: &str) -> RunCommand {
    RunCommand::Fault {
        role: name(role),
        failure: Failure::of(
            DirectorKind::ClockStopped,
            "the simulation clock gave no tick for 10 s of wall time",
        ),
    }
}

#[tokio::test(start_paused = true)]
async fn a_stopped_clock_fails_each_running_lane_of_an_unattended_run() {
    let value = with_beta(one_arm("alpha", rest("rest"), json!([])), rest("rest"));
    let plan = plan(&value, Attendance::Unattended);
    let host = arm().answer("home", vec![Answer::after(10, json!({ "at_home": true }))]);
    let commands = vec![(2, clock_stopped("alpha")), (2, clock_stopped("beta"))];
    let (result, _) = run(&plan, &host, commands).await;
    assert_eq!(result.ending, Ending::Failed, "{result:#?}");
    let kinds: Vec<(&str, Option<&str>)> = result
        .lanes
        .iter()
        .map(|lane| (lane.role.as_str(), lane.failure_kind.as_deref()))
        .collect();
    assert_eq!(
        kinds,
        [
            ("alpha", Some("clock_stopped")),
            ("beta", Some("clock_stopped"))
        ]
    );
}

#[tokio::test(start_paused = true)]
async fn a_stopped_clock_suspends_each_running_lane_of_an_attended_run() {
    let value = with_beta(one_arm("alpha", rest("rest"), json!([])), rest("rest"));
    let plan = plan(&value, Attendance::Attended);
    let host = arm().answer("home", vec![Answer::after(10, json!({ "at_home": true }))]);
    let commands = vec![
        (2, clock_stopped("alpha")),
        (2, clock_stopped("beta")),
        (60, RunCommand::Abort),
    ];
    let (result, _) = run(&plan, &host, commands).await;
    assert_eq!(result.ending, Ending::Aborted, "{result:#?}");
    assert_eq!(
        count_of(&host, EventKind::LaneSuspends),
        2,
        "both lanes suspend"
    );
    let kinds: Vec<&str> = result
        .incidents
        .iter()
        .map(|incident| incident.failure_kind.as_str())
        .collect();
    assert_eq!(kinds, ["clock_stopped", "clock_stopped"]);
}

/// A look, then a grab beside a rest of the same arm.
fn grab_beside_a_rest() -> Json {
    json!({ "id": "pick", "sequence": [
        { "id": "look", "timeout_s": 5, "call": { "member": "arm.find", "args": { "description": "block" }, "as": "seen" } },
        { "id": "both", "policy": "all", "parallel": [
            grab(0, "grabbed.success"),
            { "id": "rest", "timeout_s": 30, "call": { "member": "arm.home", "args": { "duration_s": 9 } } },
        ] },
    ] })
}

/// A grab that fails after 1 s, while the rest beside it moves.
fn failing_after_a_second() -> Answer {
    Answer {
        after: Duration::from_secs(1),
        ..Answer::failing("unreachable")
    }
}

fn durations_of_home(host: &ScriptedHost) -> Vec<(Json, bool)> {
    host.calls_of("home")
        .iter()
        .map(|sent| (sent.request["duration_s"].clone(), sent.cancelled))
        .collect()
}

fn count_of(host: &ScriptedHost, kind: EventKind) -> usize {
    host.event_kinds()
        .iter()
        .filter(|(given, _)| *given == kind)
        .count()
}

#[tokio::test(start_paused = true)]
async fn an_incident_in_a_parallel_step_parks_the_whole_lane_once() {
    let plan = plan(
        &one_arm("alpha", grab_beside_a_rest(), home()),
        Attendance::Attended,
    );
    let host = arm()
        .answer(
            "grab",
            vec![
                failing_after_a_second(),
                Answer::now(json!({ "success": true, "item_id": "b1" })),
            ],
        )
        .answer("home", vec![Answer::after(5, json!({ "at_home": true }))]);
    let (reply, resumed) = oneshot::channel();
    let (result, _) = run(&plan, &host, vec![(60, RunCommand::Resume { reply })]).await;
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    assert_eq!(resumed.await.unwrap(), Ok(()));
    // The rest beside the failed grab is cancelled before the safe state,
    // which runs once, and both branches go on at the resume.
    assert_eq!(
        durations_of_home(&host),
        [(json!(9), true), (json!(2), false), (json!(9), false)]
    );
    assert_eq!(host.calls_of("grab").len(), 2);
    assert_eq!(
        *host.leases.lock().unwrap(),
        [("alpha".to_owned(), true), ("alpha".to_owned(), false)],
        "the lease opens once and closes once"
    );
    assert_eq!(count_of(&host, EventKind::LaneSuspends), 1);
    assert_eq!(count_of(&host, EventKind::LaneResumes), 1);
    assert_eq!(result.incidents.len(), 1);
    assert_eq!(result.incidents[0].step, "alpha.grab");
    assert_eq!(result.incidents[0].safe_state.len(), 1);
}

#[tokio::test(start_paused = true)]
async fn an_unattended_incident_in_a_parallel_step_runs_the_safe_state_after_its_siblings() {
    let plan = plan(
        &one_arm("alpha", grab_beside_a_rest(), home()),
        Attendance::Unattended,
    );
    let host = arm()
        .answer("grab", vec![failing_after_a_second()])
        .answer("home", vec![Answer::after(5, json!({ "at_home": true }))]);
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Failed, "{result:#?}");
    assert_eq!(
        durations_of_home(&host),
        [(json!(9), true), (json!(2), false)],
        "the rest is cancelled, then the safe state runs once"
    );
    assert_eq!(result.incidents.len(), 1);
    assert_eq!(result.incidents[0].safe_state.len(), 1);
}

#[tokio::test(start_paused = true)]
async fn a_suspension_asked_between_two_steps_parks_the_lane_at_the_next() {
    // The lane reads `target` for its `if` from 5 s to 10 s, and the run
    // asks it to suspend at 7 s, between two of its calls.
    let tree = json!({ "id": "maybe", "if": "target.found", "then": rest("rest") });
    let plan = plan(&one_arm("alpha", tree, home()), Attendance::Attended);
    let host = ScriptedHost::new()
        .answer("find", vec![Answer::after(5, found())])
        .answer("home", vec![Answer::now(json!({ "at_home": true }))]);
    let (reply, resumed) = oneshot::channel();
    let commands = vec![(7, RunCommand::Suspend), (60, RunCommand::Resume { reply })];
    let (result, phases) = run(&plan, &host, commands).await;
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    assert_eq!(resumed.await.unwrap(), Ok(()));
    assert!(
        phases
            .iter()
            .any(|phase| matches!(phase, Phase::Suspended(_))),
        "{phases:?}"
    );
    let homes = host.calls_of("home");
    assert_eq!(
        durations_of_home(&host),
        [(json!(2), false), (json!(1), false)],
        "the safe state runs before the rest, which waits for the resume"
    );
    assert!(homes[1].at_s >= 60.0, "{homes:?}");
}

#[tokio::test(start_paused = true)]
async fn the_assumptions_that_wait_are_sent_again_after_each_confirmation() {
    let mut value = one_arm("alpha", rest("rest"), home());
    value["assumptions"] = json!({
        "clear": { "says": "The table is clear" },
        "dry": { "says": "The table is dry" },
    });
    let plan = plan(&value, Attendance::Attended);
    let host = arm();
    let confirm = |assumption: &str| RunCommand::Confirm {
        assumption: name(assumption),
    };
    let commands = vec![(1, confirm("dry")), (2, confirm("clear"))];
    let (result, phases) = run(&plan, &host, commands).await;
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    let waiting: Vec<Vec<String>> = phases
        .iter()
        .filter_map(|phase| match phase {
            Phase::Confirming(to_confirm) => Some(
                to_confirm
                    .iter()
                    .map(|item| item.assumption.to_string())
                    .collect(),
            ),
            _ => None,
        })
        .collect();
    assert_eq!(
        waiting,
        [
            vec!["clear".to_owned(), "dry".to_owned()],
            vec!["clear".to_owned()]
        ],
        "the second to_confirm names the assumption still waiting"
    );
    let sent: Vec<Json> = host
        .events
        .lock()
        .unwrap()
        .iter()
        .filter(|event| event.kind == EventKind::ToConfirm)
        .map(|event| event.details.clone())
        .collect();
    assert_eq!(
        sent,
        [
            json!([
                { "assumption": "clear", "says": "The table is clear" },
                { "assumption": "dry", "says": "The table is dry" },
            ]),
            json!([{ "assumption": "clear", "says": "The table is clear" }]),
        ],
        "a to_confirm event goes again after the confirmation, naming what still waits"
    );
}

/// An unattended run has no person to confirm an assumption without a
/// check: it starts only when its `confirmed` names each one, and
/// refuses the first one it does not confirm, naming it, before the
/// initialization.
#[tokio::test(start_paused = true)]
async fn an_unattended_run_refuses_an_assumption_without_a_check_it_does_not_confirm() {
    let mut value = one_arm("alpha", rest("rest"), home());
    value["assumptions"]["clear"] = json!({ "says": "The table is clear" });
    value["assumptions"]["dry"] = json!({ "says": "The table is dry" });
    let mut unconfirmed = plan(&value, Attendance::Unattended);
    unconfirmed.confirmed = [name("dry")].into();
    let host = arm();
    let (result, phases) = run(&unconfirmed, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Refused, "{result:#?}");
    let refusal = result.refusal.as_ref().unwrap();
    assert_eq!(refusal.assumption, Some(name("clear")));
    assert_eq!(
        refusal.message,
        "the assumption `clear` has no check and `confirmed` does not name it, and no person confirms an assumption of an unattended run: The table is clear"
    );
    assert!(
        !phases
            .iter()
            .any(|phase| matches!(phase, Phase::Confirming(_))),
        "{phases:?}"
    );
    assert!(host.calls_of("home").is_empty(), "no lane runs");

    let mut confirmed = plan(&value, Attendance::Unattended);
    confirmed.confirmed = [name("clear"), name("dry")].into();
    let (result, _) = run(&confirmed, &arm(), Vec::new()).await;
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
}

#[tokio::test(start_paused = true)]
async fn a_fault_before_the_lanes_is_met_once_by_the_first_call() {
    let mut value = one_arm("alpha", find_then_grab(grab(0, "grabbed.success")), home());
    value["assumptions"]["clear"] = json!({ "says": "The table is clear" });
    let plan = plan(&value, Attendance::Attended);
    let host = arm().answer(
        "grab",
        vec![Answer::now(json!({ "success": true, "item_id": "b1" }))],
    );
    let (reply, resumed) = oneshot::channel();
    let commands = vec![
        (
            1,
            RunCommand::Fault {
                role: name("alpha"),
                failure: Failure::new("alert", "the left gripper is hot").because(Cause::Alert(
                    AlertCause {
                        source: "gripper_left".to_owned(),
                        kind: "overheat".to_owned(),
                        severity: Some(2),
                        stale: false,
                    },
                )),
            },
        ),
        (
            2,
            RunCommand::Confirm {
                assumption: name("clear"),
            },
        ),
        (60, RunCommand::Resume { reply }),
    ];
    let (result, _) = run(&plan, &host, commands).await;
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    assert_eq!(resumed.await.unwrap(), Ok(()));
    assert_eq!(result.incidents.len(), 1);
    assert_eq!(result.incidents[0].failure_kind, "alert");
    assert_eq!(result.incidents[0].step, "alpha.look");
    assert_eq!(
        result.incidents[0]
            .alert
            .as_ref()
            .map(|alert| (alert.source.as_str(), alert.severity)),
        Some(("gripper_left", Some(2)))
    );
    // The fault arrived while the run waited for its confirmation, and
    // the resumed lane meets it no more.
    assert_eq!(host.calls_of("grab").len(), 1);
}

#[tokio::test(start_paused = true)]
async fn a_suspended_lane_opens_its_lease_before_it_reports_its_suspension() {
    let plan = plan(
        &one_arm("alpha", find_then_grab(grab(0, "grabbed.success")), home()),
        Attendance::Attended,
    );
    let host = arm().answer("grab", vec![Answer::failing("unreachable")]);
    let (result, _) = run(&plan, &host, vec![(60, RunCommand::Abort)]).await;
    assert_eq!(result.ending, Ending::Aborted, "{result:#?}");
    let suspends = host
        .event_kinds()
        .iter()
        .position(|(kind, _)| *kind == EventKind::LaneSuspends)
        .expect("the lane suspends");
    let opened = host.events_before_lease.lock().unwrap()[0];
    assert!(
        opened <= suspends,
        "{opened} events before the lease opened, the suspension is event {suspends}"
    );
}

#[tokio::test(start_paused = true)]
async fn a_resume_whose_lease_does_not_close_is_refused() {
    let plan = plan(
        &one_arm("alpha", find_then_grab(grab(0, "grabbed.success")), home()),
        Attendance::Attended,
    );
    let host = arm().answer("grab", vec![Answer::failing("unreachable")]);
    *host.close_refusal.lock().unwrap() = Some("the daemon is gone".to_owned());
    let (reply, resumed) = oneshot::channel();
    let commands = vec![(60, RunCommand::Resume { reply }), (70, RunCommand::Abort)];
    let (result, _) = run(&plan, &host, commands).await;
    assert_eq!(result.ending, Ending::Aborted, "{result:#?}");
    let refusal = refused_by_a_check(resumed.await.unwrap());
    assert_eq!(refusal.at, "alpha");
    assert!(refusal.message.contains("did not close"), "{refusal:?}");
    assert_eq!(host.calls_of("grab").len(), 1, "the lane does not go on");
}

#[tokio::test(start_paused = true)]
async fn a_halt_of_a_suspended_run_interrupts_its_lanes() {
    let plan = plan(
        &one_arm("alpha", find_then_grab(grab(0, "grabbed.success")), home()),
        Attendance::Attended,
    );
    let host = arm().answer("grab", vec![Answer::failing("unreachable")]);
    let stop = RunCommand::Stop {
        halted: true,
        reason: "the stack is halted".to_owned(),
    };
    let (result, _) = run(&plan, &host, vec![(60, stop)]).await;
    assert_eq!(result.ending, Ending::Halted, "{result:#?}");
    assert_eq!(result.lanes[0].state, LaneState::Interrupted);
    assert_eq!(
        host.calls_of("home").len(),
        1,
        "the safe state ran at the suspension only"
    );
}

/// `one_arm` with a second observation of `arm.find`, `again`, which the
/// tree reads after the assumption check read `target`.
fn reading_again(tree: Json) -> Json {
    let mut value = one_arm("alpha", tree, json!([]));
    value["observations"]["again"] =
        json!({ "member": "arm.find", "role": "alpha", "args": { "description": "block" } });
    value
}

#[tokio::test(start_paused = true)]
async fn a_read_that_gives_no_answer_fails_its_step_at_its_bound() {
    let tree = json!({ "id": "check", "timeout_s": 5, "if": "again.found", "then": rest("rest") });
    let plan = plan(&reading_again(tree), Attendance::Unattended);
    let host = arm().answer("find", vec![Answer::now(found()), Answer::hangs()]);
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Failed, "{result:#?}");
    let failed = result.failed.as_ref().unwrap();
    assert_eq!(
        (failed.step.as_str(), failed.failure_kind.as_str()),
        ("alpha.check", "timeout")
    );
    assert!(
        (result.duration.run_s - 5.0).abs() < 0.5,
        "{:?}",
        result.duration
    );
    assert!(host.calls_of("home").is_empty());
}

/// A sibling that fails ends the parallel step with its failure; the read
/// of the branch it cancels ends cancelled, whatever the order of the
/// branches.
#[tokio::test(start_paused = true)]
async fn a_read_of_a_branch_that_a_sibling_ends_ends_cancelled() {
    let tree = json!({ "id": "both", "timeout_s": 30, "policy": "all", "parallel": [
        { "id": "check", "if": "again.found", "then": rest("after") },
        rest("fail"),
    ] });
    let plan = plan(&reading_again(tree), Attendance::Unattended);
    let host = arm()
        .answer("find", vec![Answer::now(found()), Answer::hangs()])
        .answer("home", vec![failing_after_a_second()]);
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Failed, "{result:#?}");
    let failed = result.failed.as_ref().unwrap();
    assert_eq!(failed.failure_kind, "unreachable", "{failed:?}");
    assert!(
        (result.duration.run_s - 1.0).abs() < 0.5,
        "{:?}",
        result.duration
    );
}

#[tokio::test(start_paused = true)]
async fn an_assumption_check_that_a_leader_stream_refuses_is_asked_again_each_second() {
    let plan = plan(
        &one_arm("alpha", rest("rest"), json!([])),
        Attendance::Unattended,
    );
    let host = arm().answer(
        "find",
        vec![Answer::failing("leader_streaming"), Answer::now(found())],
    );
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    let asked: Vec<f64> = host.calls_of("find").iter().map(|sent| sent.at_s).collect();
    assert_eq!(asked, [0.0, 1.0]);
}

#[tokio::test(start_paused = true)]
async fn a_success_that_gives_no_answer_within_its_bound_ends_the_run_failed() {
    let mut value = reading_again(rest("rest"));
    value["success"] = json!("again.found");
    let plan = plan(&value, Attendance::Unattended);
    let host = arm().answer("find", vec![Answer::now(found()), Answer::hangs()]);
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Failed, "{result:#?}");
    let failed = result
        .failed
        .as_ref()
        .expect("the success check failed the run");
    assert_eq!(
        (failed.step.as_str(), failed.failure_kind.as_str()),
        ("success", "timeout"),
        "{failed:?}"
    );
    assert!(
        (result.duration.run_s - 30.0).abs() < 0.5,
        "{:?}",
        result.duration
    );
}

#[tokio::test(start_paused = true)]
async fn a_reach_check_of_a_resume_that_gives_no_answer_refuses_the_resume_at_its_bound() {
    let plan = plan(
        &one_arm("alpha", find_then_grab(grab(0, "grabbed.success")), home()),
        Attendance::Attended,
    );
    let host = arm()
        .answer(
            "find",
            vec![Answer::now(found()), Answer::now(found()), Answer::hangs()],
        )
        .answer("grab", vec![Answer::failing("unreachable")]);
    let (reply, resumed) = oneshot::channel();
    let commands = vec![(60, RunCommand::Resume { reply }), (120, RunCommand::Abort)];
    let (result, _) = run(&plan, &host, commands).await;
    assert_eq!(result.ending, Ending::Aborted, "{result:#?}");
    let refusal = refused_by_a_check(resumed.await.unwrap());
    assert_eq!(refusal.at, "assumptions.in_reach");
    assert!(
        refusal.message.contains("within its bound of 30 s"),
        "{refusal:?}"
    );
    let asked = host.calls_of("find");
    assert!((asked[2].at_s - 60.0).abs() < 0.5, "{asked:?}");
    assert_eq!(host.calls_of("grab").len(), 1, "the lane does not go on");
}

#[tokio::test(start_paused = true)]
async fn an_abort_during_the_checks_of_a_resume_ends_the_run_at_once() {
    let plan = plan(
        &one_arm("alpha", find_then_grab(grab(0, "grabbed.success")), home()),
        Attendance::Attended,
    );
    let host = arm()
        .answer(
            "find",
            vec![Answer::now(found()), Answer::now(found()), Answer::hangs()],
        )
        .answer("grab", vec![Answer::failing("unreachable")]);
    let (reply, resumed) = oneshot::channel();
    let commands = vec![(60, RunCommand::Resume { reply }), (65, RunCommand::Abort)];
    let (result, _) = run(&plan, &host, commands).await;
    assert_eq!(result.ending, Ending::Aborted, "{result:#?}");
    assert!(
        (result.duration.run_s - 65.0).abs() < 0.5,
        "the abort does not wait for the reach check: {:?}",
        result.duration
    );
    assert!(
        resumed.await.is_err(),
        "the resume has no answer, and its caller follows the run to its end"
    );
}

#[tokio::test(start_paused = true)]
async fn a_resume_during_the_checks_of_another_takes_its_answer() {
    let plan = plan(
        &one_arm("alpha", find_then_grab(grab(0, "grabbed.success")), home()),
        Attendance::Attended,
    );
    let host = arm()
        .answer(
            "find",
            vec![
                Answer::now(found()),
                Answer::now(found()),
                Answer::after(5, found()),
            ],
        )
        .answer(
            "grab",
            vec![
                Answer::failing("unreachable"),
                Answer::now(json!({ "success": true, "item_id": "b1" })),
            ],
        );
    let (first, first_resumed) = oneshot::channel();
    let (second, second_resumed) = oneshot::channel();
    let commands = vec![
        (60, RunCommand::Resume { reply: first }),
        (62, RunCommand::Resume { reply: second }),
    ];
    let (result, _) = run(&plan, &host, commands).await;
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    assert_eq!(first_resumed.await.unwrap(), Ok(()));
    assert_eq!(second_resumed.await.unwrap(), Ok(()));
    assert_eq!(host.calls_of("grab").len(), 2, "the lane goes on once");
}

#[tokio::test(start_paused = true)]
async fn an_abort_during_the_assumption_checks_ends_the_run_at_once() {
    let plan = plan(
        &one_arm("alpha", rest("rest"), json!([])),
        Attendance::Unattended,
    );
    let host = arm().answer("find", vec![Answer::hangs()]);
    let (result, _) = run(&plan, &host, vec![(5, RunCommand::Abort)]).await;
    assert_eq!(result.ending, Ending::Aborted, "{result:#?}");
    assert!(
        (result.duration.run_s - 5.0).abs() < 0.5,
        "{:?}",
        result.duration
    );
    assert_eq!(host.members(), ["find"], "no lane runs");
}

/// A sibling that ends the parallel step before a branch starts leaves the
/// branch cancelled with nothing sent.
#[tokio::test(start_paused = true)]
async fn a_branch_that_a_sibling_ends_before_it_starts_sends_no_goal() {
    let tree = json!({ "id": "either", "timeout_s": 30, "policy": "any", "parallel": [
        { "id": "go", "signal": "go" },
        rest("rest"),
    ] });
    let plan = plan(&one_arm("alpha", tree, json!([])), Attendance::Unattended);
    let host = arm();
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    assert!(host.calls_of("home").is_empty(), "{:?}", host.members());
}

/// `plan` with the anomaly monitor `check` beside the arm, which lets an
/// unattended run go on past an anomaly of each severity of `continues`.
fn monitored(mut plan: Plan, continues: &[Severity]) -> Plan {
    let arm = plan.calls.values().next().unwrap().target.clone();
    plan.monitor = Some(MonitorPlan {
        target: Target {
            member: name("check"),
            ..arm
        },
        continue_on_severity: continues.iter().copied().collect(),
    });
    plan
}

fn anomaly(severity: &str) -> Answer {
    Answer::now(
        json!({ "anomaly": true, "kind": "slip", "severity": severity, "description": "the block slipped" }),
    )
}

#[tokio::test(start_paused = true)]
async fn the_monitor_checks_each_step_whose_done_when_holds_and_its_anomaly_fails_the_step() {
    let plan = monitored(
        plan(
            &one_arm("alpha", find_then_grab(grab(0, "grabbed.success")), home()),
            Attendance::Unattended,
        ),
        &[Severity::Low],
    );
    let host = arm()
        .answer(
            "grab",
            vec![Answer::now(json!({ "success": true, "item_id": "b1" }))],
        )
        .answer("check", vec![anomaly("high")]);
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Failed, "{result:#?}");
    let failed = result.failed.as_ref().unwrap();
    assert_eq!(
        (
            failed.step.as_str(),
            failed.failure_kind.as_str(),
            failed.message.as_str()
        ),
        ("alpha.grab", "anomaly", "high anomaly: the block slipped")
    );
    assert_eq!(
        result.incidents[0].anomaly,
        Some(Anomaly {
            kind: "slip".to_owned(),
            severity: Severity::High,
            description: "the block slipped".to_owned(),
        })
    );
    let checks = host.calls_of("check");
    assert_eq!(
        checks.iter().map(|sent| &sent.request).collect::<Vec<_>>(),
        [&json!({ "robot": "alpha", "step": "alpha.grab" })],
        "the look has no done_when, so only the grab is checked"
    );
}

#[tokio::test(start_paused = true)]
async fn an_unattended_run_goes_on_past_no_anomaly_and_an_anomaly_of_a_severity_it_lets_pass() {
    let plan = monitored(
        plan(
            &one_arm("alpha", find_then_grab(grab(1, "grabbed.success")), home()),
            Attendance::Unattended,
        ),
        &[Severity::Low],
    );
    for check in [anomaly("low"), Answer::now(json!({ "anomaly": false }))] {
        let host = arm()
            .answer(
                "grab",
                vec![Answer::now(json!({ "success": true, "item_id": "b1" }))],
            )
            .answer("check", vec![check]);
        let (result, _) = run(&plan, &host, Vec::new()).await;
        assert_eq!(result.ending, Ending::Completed, "{result:#?}");
        assert_eq!(
            host.calls_of("grab").len(),
            1,
            "a passed check takes no retry"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn an_attended_run_suspends_on_any_anomaly_and_a_monitor_with_no_answer_fails_the_step() {
    let attended = monitored(
        plan(
            &one_arm("alpha", find_then_grab(grab(0, "grabbed.success")), home()),
            Attendance::Attended,
        ),
        &[Severity::Low],
    );
    let host = arm()
        .answer(
            "grab",
            vec![Answer::now(json!({ "success": true, "item_id": "b1" }))],
        )
        .answer("check", vec![anomaly("low")]);
    let (result, phases) = run(&attended, &host, vec![(60, RunCommand::Abort)]).await;
    assert!(
        phases
            .iter()
            .any(|phase| matches!(phase, Phase::Suspended(_))),
        "an attended run lets no severity pass: {phases:?}"
    );
    assert_eq!(result.ending, Ending::Aborted, "{result:#?}");
    assert_eq!(result.incidents[0].step, "alpha.grab");
    assert_eq!(
        result.incidents[0]
            .anomaly
            .as_ref()
            .map(|anomaly| anomaly.severity),
        Some(Severity::Low)
    );

    let unattended = monitored(
        plan(
            &one_arm("alpha", find_then_grab(grab(0, "grabbed.success")), home()),
            Attendance::Unattended,
        ),
        &[],
    );
    let no_answer = Answer {
        end: CallEnd::Unknown,
        ..Answer::now(Json::Null)
    };
    let host = arm()
        .answer(
            "grab",
            vec![Answer::now(json!({ "success": true, "item_id": "b1" }))],
        )
        .answer("check", vec![no_answer]);
    let (result, _) = run(&unattended, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Failed, "{result:#?}");
    let failed = result.failed.as_ref().unwrap();
    assert_eq!(
        (failed.failure_kind.as_str(), failed.message.as_str()),
        ("resource_unavailable", "the anomaly monitor gave no answer")
    );
}

#[tokio::test(start_paused = true)]
async fn an_anomaly_whose_severity_is_none_of_low_medium_and_high_fails_the_step() {
    let plan = monitored(
        plan(
            &one_arm("alpha", find_then_grab(grab(0, "grabbed.success")), home()),
            Attendance::Unattended,
        ),
        &[Severity::Low],
    );
    let host = arm()
        .answer(
            "grab",
            vec![Answer::now(json!({ "success": true, "item_id": "b1" }))],
        )
        .answer("check", vec![anomaly("urgent")]);
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Failed, "{result:#?}");
    let failed = result.failed.as_ref().unwrap();
    assert_eq!(failed.failure_kind, "resource_unavailable");
    assert!(
        failed.message.contains("does not read"),
        "{}",
        failed.message
    );
    assert_eq!(result.incidents[0].anomaly, None);
}

/// A refusal of a leader that streams, `after` it was asked.
fn leader_streams(after: Duration) -> Answer {
    Answer {
        after,
        ..Answer::refusing("leader_streaming")
    }
}

#[tokio::test(start_paused = true)]
async fn a_suspension_during_a_leader_retry_parks_the_lane_with_no_incident() {
    // The refusals come 0.3 s after each try, so the lane waits for its next
    // try from 1.6 s to 2.6 s, and the suspension at 2 s comes in that wait.
    let mut tree = rest("rest");
    tree["timeout_s"] = json!(30);
    let plan = plan(&one_arm("alpha", tree, json!([])), Attendance::Attended);
    let refused = leader_streams(Duration::from_millis(300));
    let host = ScriptedHost::new()
        .answer("find", vec![Answer::now(found())])
        .answer(
            "home",
            vec![
                refused.clone(),
                refused,
                Answer::now(json!({ "at_home": true })),
            ],
        );
    let (reply, resumed) = oneshot::channel();
    let commands = vec![(2, RunCommand::Suspend), (60, RunCommand::Resume { reply })];
    let (result, phases) = run(&plan, &host, commands).await;
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    assert_eq!(resumed.await.unwrap(), Ok(()));
    assert!(
        phases
            .iter()
            .any(|phase| matches!(phase, Phase::Suspended(_))),
        "{phases:?}"
    );
    assert!(
        result.incidents.is_empty(),
        "a suspension is no incident: {:?}",
        result.incidents
    );
    assert_eq!(
        host.calls_of("home").len(),
        3,
        "the step runs again after the resume"
    );
}

#[tokio::test(start_paused = true)]
async fn a_branch_in_a_leader_retry_ends_cancelled_when_its_sibling_wins() {
    let tree = json!({ "id": "either", "policy": "any", "parallel": [
        { "id": "rest", "timeout_s": 30, "call": { "member": "arm.home", "args": { "duration_s": 9 } } },
        { "id": "look", "timeout_s": 30, "call": { "member": "arm.find", "args": { "description": "block" }, "as": "seen" } },
    ] });
    let plan = plan(&one_arm("alpha", tree, json!([])), Attendance::Unattended);
    let refused = leader_streams(Duration::from_millis(300));
    let host = ScriptedHost::new()
        .answer(
            "find",
            vec![
                Answer::now(found()),
                Answer {
                    after: Duration::from_millis(1800),
                    ..Answer::now(found())
                },
            ],
        )
        .answer("home", vec![refused.clone(), refused.clone(), refused]);
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    assert!(result.failed.is_none(), "{:?}", result.failed);
}

#[tokio::test(start_paused = true)]
async fn an_abort_ends_a_read_that_hangs_outside_a_call_step() {
    // The `if` has no bound, and its read of `target`, a second after the
    // read of the assumption check, hangs.
    let tree = json!({ "id": "steps", "sequence": [
        rest("first"),
        { "id": "maybe", "if": "target.found", "then": rest("rest") },
    ] });
    let plan = plan(&one_arm("alpha", tree, home()), Attendance::Attended);
    let at_home = json!({ "at_home": true });
    let host = ScriptedHost::new()
        .answer("find", vec![Answer::now(found()), Answer::hangs()])
        .answer(
            "home",
            vec![Answer::after(1, at_home.clone()), Answer::now(at_home)],
        );
    let started = tokio::time::Instant::now();
    let (result, _) = run(&plan, &host, vec![(5, RunCommand::Abort)]).await;
    assert_eq!(result.ending, Ending::Aborted, "{result:#?}");
    assert!(
        started.elapsed() < Duration::from_secs(10),
        "the abort ends the read at once: {:?}",
        started.elapsed()
    );
}

#[tokio::test(start_paused = true)]
async fn an_abort_while_a_lease_opens_for_a_take_over_closes_it_again() {
    // The grab fails at once, the lane runs its safe state and asks the
    // daemon to open the lease, which takes 5 s; the abort comes at 3 s.
    let plan = plan(
        &one_arm("alpha", find_then_grab(grab(0, "grabbed.success")), home()),
        Attendance::Attended,
    );
    let host = arm()
        .answer("grab", vec![Answer::failing("unreachable")])
        .opens_leases_after(Duration::from_secs(5));
    let (result, _) = run(&plan, &host, vec![(3, RunCommand::Abort)]).await;
    assert_eq!(result.ending, Ending::Aborted, "{result:#?}");
    assert_eq!(
        *host.leases.lock().unwrap(),
        [("alpha".to_owned(), true), ("alpha".to_owned(), false)],
        "the lease that opened closes again"
    );
    assert_eq!(count_of(&host, EventKind::LaneSuspends), 0);
}

#[tokio::test(start_paused = true)]
async fn an_abort_during_the_success_check_ends_the_run_aborted() {
    // Every lane completed at once; the read of `success` hangs, and the
    // abort comes at 5 s, within its 30 s bound.
    let mut value = reading_again(rest("rest"));
    value["success"] = json!("again.found");
    let plan = plan(&value, Attendance::Unattended);
    let host = arm().answer("find", vec![Answer::now(found()), Answer::hangs()]);
    let (result, _) = run(&plan, &host, vec![(5, RunCommand::Abort)]).await;
    assert_eq!(result.ending, Ending::Aborted, "{result:#?}");
    assert!(result.duration.run_s < 10.0, "{:?}", result.duration);
}

/// The answer of `find` for a cup, which no block case of a `match` takes.
fn a_cup() -> Json {
    json!({ "found": true, "item_id": "c1", "item_point": { "frame": LINKS[0], "timestamp": FOUND_AT, "position": [0.3, 0.0, 0.1] }, "kind": "cup", "count": "1" })
}

/// The answer of `find` for no item.
fn nothing() -> Json {
    json!({ "found": false, "item_id": "", "item_point": { "frame": LINKS[0], "timestamp": FOUND_AT, "position": [0.0, 0.0, 0.0] }, "kind": "unknown", "count": "0" })
}

/// The incident alerts that stand on the robot of `alpha`, as the watch of its
/// alerts reports them.
fn standing_on_alpha(alerts: &[&str]) -> RunCommand {
    RunCommand::Alerts {
        role: name("alpha"),
        source: "gripper_inst".to_owned(),
        standing: alerts.iter().map(|alert| (*alert).to_owned()).collect(),
    }
}

#[tokio::test(start_paused = true)]
async fn a_resume_is_refused_while_an_alert_stands_on_the_robot_of_its_lane() {
    // The alert at 1 s suspends the lane during its 10 s rest. The resume at
    // 20 s is refused while the alert stands; the one at 40 s, after it
    // cleared at 30 s, runs the rest again.
    let plan = plan(
        &one_arm("alpha", rest("rest"), json!([])),
        Attendance::Attended,
    );
    let at_home = json!({ "at_home": true });
    let host = arm().answer(
        "home",
        vec![Answer::after(10, at_home.clone()), Answer::now(at_home)],
    );
    let (refused_reply, refused) = oneshot::channel();
    let (reply, resumed) = oneshot::channel();
    let commands = vec![
        (1, hot_gripper()),
        (1, standing_on_alpha(&["gripper_left (overheat)"])),
        (
            20,
            RunCommand::Resume {
                reply: refused_reply,
            },
        ),
        (30, standing_on_alpha(&[])),
        (40, RunCommand::Resume { reply }),
        (200, RunCommand::Abort),
    ];
    let (result, _) = run(&plan, &host, commands).await;
    let Err(ResumeRefusal::Check(refusal)) = refused.await.unwrap() else {
        panic!("the resume at 20 s is refused");
    };
    assert_eq!(refusal.at, "alpha");
    assert!(
        refusal.message.contains("gripper_left (overheat)"),
        "{}",
        refusal.message
    );
    assert_eq!(resumed.await.unwrap(), Ok(()));
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    assert_eq!(
        host.calls_of("home").len(),
        2,
        "the resume runs the rest again"
    );
}

/// The answer of `scan` for three blocks.
fn scanned_three() -> Json {
    json!({
        "item_ids": ["b1", "b2", "b3"],
        "frame": LINKS[0],
        "timestamp": FOUND_AT,
        "points": [{ "position": [0.3, 0.0, 0.1] }, { "position": [0.3, 0.1, 0.1] }, { "position": [0.3, 0.2, 0.1] }],
    })
}

/// A reach check that names its frame at its level takes the points of a scan by `$ref`: it is sent in the frame and
/// at the timestamp of the scan, each point with its position, and the grab of an item of that scan runs after it.
#[tokio::test(start_paused = true)]
async fn a_reach_check_in_one_frame_sends_the_frame_and_the_time_of_the_scan_of_its_points() {
    let tree = json!({ "id": "pick", "sequence": [
        { "id": "scan", "timeout_s": 5, "call": { "member": "eyes.scan", "args": { "description": "blocks" }, "as": "scanned" } },
        { "id": "near", "timeout_s": 5, "call": {
            "member": "arm.check_positions", "args": { "points": { "$ref": "scanned.points" } },
            "as": "near", "done_when": "near.all_workable",
        } },
        { "id": "grab", "timeout_s": 30, "call": {
            "member": "arm.grab",
            "args": { "item_id": { "$ref": "scanned.item_ids[1]" }, "target": { "$ref": "scanned.points[1]" }, "speed": 1 },
        } },
    ] });
    let mut value = one_arm("alpha", tree, json!([]));
    value.as_object_mut().unwrap().remove("assumptions");
    let plan = plan(&value, Attendance::Unattended);
    let host = arm()
        .answer("scan", vec![Answer::now(scanned_three())])
        .answer(
            "check_positions",
            vec![Answer::now(json!({ "all_workable": true }))],
        )
        .answer(
            "grab",
            vec![Answer::now(json!({ "success": true, "item_id": "b2" }))],
        );
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    assert_eq!(
        host.calls_of("check_positions")[0].request,
        json!({
            "frame": LINKS[0],
            "timestamp": FOUND_AT,
            "points": [{ "position": [0.3, 0.0, 0.1] }, { "position": [0.3, 0.1, 0.1] }, { "position": [0.3, 0.2, 0.1] }],
        })
    );
    assert_eq!(
        host.calls_of("grab")[0].request["target"],
        json!({ "frame": LINKS[0], "timestamp": FOUND_AT, "position": [0.3, 0.1, 0.1] })
    );
}

/// A reach check in one frame takes the point that a look found, which names its own frame and time: it is sent in
/// that frame at that timestamp with the point's position, and the grab of the item runs after it.
#[tokio::test(start_paused = true)]
async fn a_reach_check_in_one_frame_sends_the_frame_and_the_time_of_the_point_it_found() {
    let tree = json!({ "id": "pick", "sequence": [
        { "id": "look", "timeout_s": 5, "call": { "member": "arm.find", "args": { "description": "block" }, "as": "seen" } },
        { "id": "near", "timeout_s": 5, "call": {
            "member": "arm.check_positions", "args": { "points": [{ "$ref": "seen.item_point" }] },
            "as": "near", "done_when": "near.all_workable",
        } },
        { "id": "grab", "timeout_s": 30, "call": {
            "member": "arm.grab",
            "args": { "item_id": { "$ref": "seen.item_id" }, "target": { "$ref": "seen.item_point" }, "speed": 1 },
        } },
    ] });
    let mut value = one_arm("alpha", tree, json!([]));
    value.as_object_mut().unwrap().remove("assumptions");
    let plan = plan(&value, Attendance::Unattended);
    let host = arm()
        .answer("find", vec![Answer::now(found())])
        .answer(
            "check_positions",
            vec![Answer::now(json!({ "all_workable": true }))],
        )
        .answer(
            "grab",
            vec![Answer::now(json!({ "success": true, "item_id": "b1" }))],
        );
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    assert_eq!(
        host.calls_of("check_positions")[0].request,
        json!({ "frame": LINKS[0], "timestamp": FOUND_AT, "points": [{ "position": [0.3, 0.0, 0.1] }] })
    );
    assert_eq!(
        host.calls_of("grab")[0].request["target"],
        json!({ "frame": LINKS[0], "timestamp": FOUND_AT, "position": [0.3, 0.0, 0.1] })
    );
}

/// A reach check in one frame takes a pose that holds at every time, which its report gives with no timestamp: it is
/// sent in the frame of the pose with no timestamp, which names the latest time.
#[tokio::test(start_paused = true)]
async fn a_reach_check_in_one_frame_of_a_value_that_holds_at_every_time_sends_no_timestamp() {
    let tree = json!({ "id": "check", "sequence": [
        { "id": "where", "timeout_s": 5, "call": { "member": "eyes.lookup", "args": { "source_frame": "tray" }, "as": "tray" } },
        { "id": "near", "timeout_s": 5, "call": {
            "member": "arm.check_positions", "args": { "points": [{ "$ref": "tray" }] },
            "as": "near", "done_when": "near.all_workable",
        } },
    ] });
    let mut value = one_arm("alpha", tree, json!([]));
    value.as_object_mut().unwrap().remove("assumptions");
    let plan = plan(&value, Attendance::Unattended);
    let tray = json!({ "frame": "map", "child_frame": "tray", "position": [1.0, 0.5, 0.8], "orientation": [0.0, 0.0, 0.0, 1.0] });
    let host = arm().answer("lookup", vec![Answer::now(tray)]).answer(
        "check_positions",
        vec![Answer::now(json!({ "all_workable": true }))],
    );
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    assert_eq!(
        host.calls_of("check_positions")[0].request,
        json!({ "frame": "map", "points": [{ "position": [1.0, 0.5, 0.8] }] })
    );
}

/// A reach check in one frame takes the waypoints of a plan, whose values hold at every time: it is sent in the frame
/// of the plan with no timestamp, which names the latest time.
#[tokio::test(start_paused = true)]
async fn a_reach_check_of_the_waypoints_of_a_plan_sends_the_frame_of_the_plan_and_no_timestamp() {
    let tree = json!({ "id": "check", "sequence": [
        { "id": "plan", "timeout_s": 5, "call": { "member": "arm.plan_path", "args": { "arm_name": "left_arm" }, "as": "plan" } },
        { "id": "near", "timeout_s": 5, "call": {
            "member": "arm.check_positions", "args": { "points": { "$ref": "plan.waypoints" } },
            "as": "near", "done_when": "near.all_workable",
        } },
    ] });
    let mut value = one_arm("alpha", tree, json!([]));
    value.as_object_mut().unwrap().remove("assumptions");
    let plan = plan(&value, Attendance::Unattended);
    let path = json!({
        "frame": LINKS[0],
        "waypoints": [
            { "joint_positions": [0.0, 0.1], "position": [0.3, 0.0, 0.2], "orientation": [0.0, 0.0, 0.0, 1.0] },
            { "joint_positions": [0.0, 0.2], "position": [0.3, 0.1, 0.2], "orientation": [0.0, 0.0, 0.0, 1.0] },
        ],
    });
    let host = arm().answer("plan_path", vec![Answer::now(path)]).answer(
        "check_positions",
        vec![Answer::now(json!({ "all_workable": true }))],
    );
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    assert_eq!(
        host.calls_of("check_positions")[0].request,
        json!({ "frame": LINKS[0], "points": [{ "position": [0.3, 0.0, 0.2] }, { "position": [0.3, 0.1, 0.2] }] })
    );
}

/// A grab by an item id sends its literal zero target as the workflow gives it, with no frame, which the skill reads
/// as its robot frame.
#[tokio::test(start_paused = true)]
async fn a_literal_target_with_no_frame_is_sent_with_no_frame() {
    let tree = json!({ "id": "pick", "sequence": [
        { "id": "look", "timeout_s": 5, "call": { "member": "arm.find", "args": { "description": "block" }, "as": "seen" } },
        { "id": "grab", "timeout_s": 30, "call": {
            "member": "arm.grab",
            "args": { "item_id": { "$ref": "seen.item_id" }, "target": { "position": [0.0, 0.0, 0.0] }, "speed": 1 },
        } },
    ] });
    let plan = plan(&one_arm("alpha", tree, json!([])), Attendance::Attended);
    let host = arm().answer(
        "grab",
        vec![Answer::now(json!({ "success": true, "item_id": "b1" }))],
    );
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    let target = &host.calls_of("grab")[0].request["target"];
    assert_eq!(target.get("frame"), None, "{target}");
    let position: Vec<f64> = target["position"]
        .as_array()
        .unwrap_or_else(|| panic!("{target}"))
        .iter()
        .filter_map(Json::as_f64)
        .collect();
    assert_eq!(position, [0.0; 3]);
}

/// A literal target in the robot frame by its name is sent in that frame, as the workflow gives it.
#[tokio::test(start_paused = true)]
async fn a_literal_target_in_the_robot_frame_by_its_name_is_sent_in_that_frame() {
    let tree = json!({ "id": "pick", "sequence": [
        { "id": "look", "timeout_s": 5, "call": { "member": "arm.find", "args": { "description": "block" }, "as": "seen" } },
        { "id": "grab", "timeout_s": 30, "call": {
            "member": "arm.grab",
            "args": { "item_id": { "$ref": "seen.item_id" }, "target": { "frame": LINKS[0], "position": [0.4, 0.1, 0.2] }, "speed": 1 },
        } },
    ] });
    let plan = plan(&one_arm("alpha", tree, json!([])), Attendance::Attended);
    let host = arm().answer(
        "grab",
        vec![Answer::now(json!({ "success": true, "item_id": "b1" }))],
    );
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    let target = &host.calls_of("grab")[0].request["target"];
    assert_eq!(target["frame"], LINKS[0], "{target}");
}

/// A loop over a scan goes to the location that a table of locations gives the kind of each item it finds.
#[tokio::test(start_paused = true)]
async fn a_loop_goes_to_the_location_a_table_gives_each_kind_it_finds() {
    let tree = json!({ "id": "sort", "sequence": [
        { "id": "scan", "timeout_s": 5, "call": { "member": "eyes.scan", "args": { "description": "blocks" }, "as": "scanned" } },
        { "id": "each", "for_each": { "list": "scanned.item_ids", "as": "item" }, "max_items": 5, "body": { "id": "one", "sequence": [
            { "id": "look", "timeout_s": 5, "call": { "member": "arm.find", "args": { "description": "block" }, "as": "seen" } },
            { "id": "go", "timeout_s": 5, "call": { "member": "arm.go_to", "args": { "place": { "$table": "places", "key": { "$ref": "seen.kind" } } } } },
        ] } },
    ] });
    let mut value = one_arm("alpha", tree, json!([]));
    value.as_object_mut().unwrap().remove("assumptions");
    value["locations"] = json!(["bin", "shelf"]);
    value["tables"] = json!({ "places": {
        "block": { "$location": "bin" }, "cup": { "$location": "shelf" }, "unknown": { "$location": "bin" },
    } });
    let plan = plan(&value, Attendance::Unattended);
    let host = arm()
        .answer("scan", vec![Answer::now(scanned_three())])
        .answer(
            "find",
            vec![
                Answer::now(found()),
                Answer::now(a_cup()),
                Answer::now(nothing()),
            ],
        )
        .answer("go_to", vec![Answer::now(json!({ "arrived": true })); 3]);
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    let places: Vec<Json> = host
        .calls_of("go_to")
        .iter()
        .map(|call| call.request["place"].clone())
        .collect();
    assert_eq!(places, [json!("bin"), json!("shelf"), json!("bin")]);
}

/// An alert of the gripper of `alpha`, as the watch of its alerts gives it.
fn hot_gripper() -> RunCommand {
    hot_gripper_of("alpha")
}

/// The alert of severity 2 of the left gripper of the robot of `role`.
fn hot_gripper_of(role: &str) -> RunCommand {
    RunCommand::Fault {
        role: name(role),
        failure: Failure::new("alert", "the left gripper is hot").because(Cause::Alert(
            AlertCause {
                source: "gripper_left".to_owned(),
                kind: "overheat".to_owned(),
                severity: Some(2),
                stale: false,
            },
        )),
    }
}

#[tokio::test(start_paused = true)]
async fn the_steps_of_a_for_each_item_name_their_item_and_its_loop_counts_its_fallbacks() {
    let tree = json!({ "id": "all", "sequence": [
        { "id": "scan", "timeout_s": 5, "call": { "member": "eyes.scan", "args": { "description": "blocks" }, "as": "scanned" } },
        { "id": "each", "for_each": { "list": "scanned.item_ids", "as": "item" }, "max_items": 5, "body": {
            "id": "one", "sequence": [
                { "id": "look", "timeout_s": 5, "call": { "member": "arm.find", "args": { "description": "block" }, "as": "seen" } },
                { "id": "sort", "match": "seen.kind", "cases": { "block": rest("put") }, "otherwise": rest("drop") },
            ],
        } },
    ] });
    let plan = plan(&one_arm("alpha", tree, json!([])), Attendance::Unattended);
    let host = arm()
        .answer(
            "find",
            vec![
                Answer::now(found()),
                Answer::now(found()),
                Answer::now(a_cup()),
                Answer::now(a_cup()),
            ],
        )
        .answer("scan", vec![Answer::now(scanned_three())]);
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    let looked: Vec<String> = host
        .event_kinds()
        .into_iter()
        .filter(|(kind, step)| *kind == EventKind::StepStarts && step.starts_with("alpha.look"))
        .map(|(_, step)| step)
        .collect();
    assert_eq!(looked, ["alpha.look#0", "alpha.look#1", "alpha.look#2"]);
    let loops: Vec<(String, u32, u32, u32)> = result
        .loops
        .iter()
        .map(|count| {
            (
                count.step.clone(),
                count.passes,
                count.failed,
                count.fallback,
            )
        })
        .collect();
    assert_eq!(loops, [("alpha.each".to_owned(), 3, 0, 2)]);
}

#[tokio::test(start_paused = true)]
async fn an_abort_while_a_lane_opens_its_lease_and_another_closes_closes_both() {
    // alpha fails at once and suspends at 5 s, as its lease takes 5 s to
    // open; beta fails at 3 s and opens its lease until 8 s; the abort at 6 s
    // closes alpha's lease, which takes 5 s, while beta's opens.
    let value = with_beta(
        one_arm("alpha", rest("rest"), json!([])),
        json!({ "id": "look", "timeout_s": 30, "call": { "member": "arm.find", "args": { "description": "block" } } }),
    );
    let plan = plan(&value, Attendance::Attended);
    let late_failure = Answer {
        after: Duration::from_secs(3),
        ..Answer::failing("unreachable")
    };
    let host = ScriptedHost::new()
        .answer("find", vec![Answer::now(found()), late_failure])
        .answer("home", vec![Answer::failing("unreachable")])
        .opens_leases_after(Duration::from_secs(5))
        .closes_leases_after(Duration::from_secs(5));
    let (result, _) = run(&plan, &host, vec![(6, RunCommand::Abort)]).await;
    assert_eq!(result.ending, Ending::Aborted, "{result:#?}");
    let leases = host.leases.lock().unwrap().clone();
    assert!(
        leases.contains(&("beta".to_owned(), false)),
        "the lease that opened during the abort closes: {leases:?}"
    );
    assert!(leases.contains(&("alpha".to_owned(), false)), "{leases:?}");
}

#[tokio::test(start_paused = true)]
async fn the_safe_state_of_a_suspension_counts_no_time_of_the_bounds_around_it() {
    // `grab` fails at 10 s with 2 s left of the bound of `carry`; the safe
    // state takes 5 s, and the resume at 60 s runs `grab` again within what
    // is left.
    let mut grab = rest("grab");
    grab["timeout_s"] = json!(11);
    let tree = json!({ "id": "carry", "timeout_s": 12, "sequence": [grab] });
    let plan = plan(&one_arm("alpha", tree, home()), Attendance::Attended);
    let failing_late = Answer {
        after: Duration::from_secs(10),
        ..Answer::failing("unreachable")
    };
    let at_home = json!({ "at_home": true });
    let host = arm().answer(
        "home",
        vec![
            failing_late,
            Answer::after(5, at_home.clone()),
            Answer::now(at_home),
        ],
    );
    let (reply, resumed) = oneshot::channel();
    let commands = vec![(60, RunCommand::Resume { reply }), (200, RunCommand::Abort)];
    let (result, _) = run(&plan, &host, commands).await;
    assert_eq!(resumed.await.unwrap(), Ok(()));
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    assert_eq!(count_of(&host, EventKind::LaneSuspends), 1);
    assert_eq!(result.incidents.len(), 1, "{:?}", result.incidents);
}

#[tokio::test(start_paused = true)]
async fn a_fault_during_the_last_read_of_a_lane_fails_the_unattended_lane() {
    // The alert comes at 1 s, while `done_when` reads `again`, which answers
    // at 2 s; the lane then has no step left to meet it.
    let mut tree = rest("rest");
    tree["call"]["done_when"] = json!("again.found");
    let plan = plan(&reading_again(tree), Attendance::Unattended);
    let host = arm().answer(
        "find",
        vec![Answer::now(found()), Answer::after(2, found())],
    );
    let (result, _) = run(&plan, &host, vec![(1, hot_gripper())]).await;
    assert_eq!(result.ending, Ending::Failed, "{result:#?}");
    assert_eq!(
        result
            .failed
            .as_ref()
            .map(|failed| failed.failure_kind.as_str()),
        Some("alert")
    );
    assert_eq!(result.incidents.len(), 1, "{:?}", result.incidents);
    assert_eq!(result.incidents[0].step, "alpha.rest");
}

#[tokio::test(start_paused = true)]
async fn a_fault_after_the_lanes_ended_is_an_incident_of_the_run() {
    // Every lane completed at once; the alert comes at 1 s, while `success`
    // reads `again`, which answers at 2 s.
    let mut value = reading_again(rest("rest"));
    value["success"] = json!("again.found");
    let plan = plan(&value, Attendance::Unattended);
    let host = arm().answer(
        "find",
        vec![Answer::now(found()), Answer::after(2, found())],
    );
    let (result, _) = run(&plan, &host, vec![(1, hot_gripper())]).await;
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    assert_eq!(result.incidents.len(), 1, "{:?}", result.incidents);
    assert_eq!(result.incidents[0].failure_kind, "alert");
    assert_eq!(result.incidents[0].step, "alpha.rest");
}

#[tokio::test(start_paused = true)]
async fn a_halt_during_a_safe_state_cancels_its_call_and_sends_no_more() {
    // `rest` fails at once; the first call of the safe state takes 10 s, and
    // the halt comes at 3 s.
    let safe_state = json!([
        { "id": "home", "timeout_s": 30, "call": { "member": "arm.home", "args": { "duration_s": 2 } } },
        { "id": "again", "timeout_s": 30, "call": { "member": "arm.home", "args": { "duration_s": 3 } } },
    ]);
    let plan = plan(
        &one_arm("alpha", rest("rest"), safe_state),
        Attendance::Unattended,
    );
    let host = arm().answer(
        "home",
        vec![
            Answer::failing("unreachable"),
            Answer::after(10, json!({ "at_home": true })),
        ],
    );
    let halt = RunCommand::Stop {
        halted: true,
        reason: "the stack is halted".to_owned(),
    };
    let (result, _) = run(&plan, &host, vec![(3, halt)]).await;
    assert_eq!(result.ending, Ending::Halted, "{result:#?}");
    assert_eq!(
        durations_of_home(&host),
        [(json!(1), false), (json!(2), true)],
        "the halt cancels the call of the safe state, and the next is not sent"
    );
}

#[tokio::test(start_paused = true)]
async fn a_run_whose_lanes_ended_is_ending_and_takes_no_suspension() {
    // Every lane completed at once; `success` reads `again`, which answers at
    // 2 s, and the suspension at 1 s finds no lane to suspend.
    let mut value = reading_again(rest("rest"));
    value["success"] = json!("again.found");
    let plan = plan(&value, Attendance::Attended);
    let host = arm().answer(
        "find",
        vec![Answer::now(found()), Answer::after(2, found())],
    );
    let (result, phases) = run(&plan, &host, vec![(1, RunCommand::Suspend)]).await;
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    assert_eq!(phases.last(), Some(&Phase::Ending), "{phases:?}");
    assert!(
        !phases
            .iter()
            .any(|phase| matches!(phase, Phase::Suspended(_))),
        "{phases:?}"
    );
}

#[tokio::test(start_paused = true)]
async fn the_poll_ticks_that_a_slow_read_passed_merge_into_the_next() {
    // Each read of `again` takes 2 s, longer than the poll of 0.5 s: the wait
    // reads at the next tick after each read.
    let tree = json!({ "id": "idle", "wait_until": "again.found", "poll_s": 0.5, "timeout_s": 20 });
    let plan = plan(&reading_again(tree), Attendance::Unattended);
    let host = arm().answer(
        "find",
        vec![
            Answer::now(found()),
            Answer::after(2, nothing()),
            Answer::after(2, nothing()),
            Answer::after(2, found()),
        ],
    );
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    let asked: Vec<f64> = host.calls_of("find").iter().map(|sent| sent.at_s).collect();
    assert_eq!(asked, [0.0, 0.0, 2.5, 5.0]);
}

#[tokio::test(start_paused = true)]
async fn two_lanes_that_read_one_observation_at_one_instant_share_its_read() {
    let wait = json!({ "id": "idle", "wait_until": "again.found", "poll_s": 0.5, "timeout_s": 20 });
    let plan = plan(
        &with_beta(reading_again(wait.clone()), wait),
        Attendance::Unattended,
    );
    let host = arm().answer(
        "find",
        vec![Answer::now(found()), Answer::after(1, found())],
    );
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    assert_eq!(
        host.calls_of("find").len(),
        2,
        "the check of the assumption, and one read for both lanes"
    );
}

/// `rest` on `alpha`, with the assumption `idle` whose check reads the topic
/// `state`, of `max_age_s`.
fn reading_state(max_age_s: u64) -> Json {
    let mut value = one_arm("alpha", rest("rest"), json!([]));
    value["observations"]["state"] =
        json!({ "topic": "arm.state", "role": "alpha", "max_age_s": max_age_s });
    value["assumptions"] = json!({ "idle": { "says": "The arm is idle", "check": "!state.busy" } });
    value
}

#[tokio::test(start_paused = true)]
async fn a_read_before_the_first_message_of_a_topic_waits_for_it() {
    // The topic gives its first message 2 s after the run starts, within its
    // max_age of 5 s: the check reads it then.
    let plan = plan(&reading_state(5), Attendance::Unattended);
    let host = arm();
    let first = async {
        tokio::time::sleep(Duration::from_secs(2)).await;
        host.publish("state", json!({ "busy": false, "holding": false }));
    };
    let ((result, _), ()) = tokio::join!(run(&plan, &host, Vec::new()), first);
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    let rest = &host.calls_of("home")[0];
    assert!((rest.at_s - 2.0).abs() < 0.1, "{rest:?}");
}

#[tokio::test(start_paused = true)]
async fn an_abort_during_the_wait_for_the_first_message_of_a_topic_ends_the_run_at_once() {
    // The topic gives no message, and its max_age of 600 s is far: the abort
    // at 5 s ends the wait.
    let plan = plan(&reading_state(600), Attendance::Unattended);
    let host = arm();
    let (result, _) = run(&plan, &host, vec![(5, RunCommand::Abort)]).await;
    assert_eq!(result.ending, Ending::Aborted, "{result:#?}");
    assert!(
        (result.duration.run_s - 5.0).abs() < 0.5,
        "{:?}",
        result.duration
    );
    assert!(host.calls_of("home").is_empty());
}

#[tokio::test(start_paused = true)]
async fn an_abort_of_two_suspended_lanes_closes_both_leases_before_the_run_ends() {
    // Both lanes fail at once and suspend; each close of a lease takes 5 s.
    let value = with_beta(
        one_arm("alpha", rest("rest"), json!([])),
        json!({ "id": "look", "timeout_s": 30, "call": { "member": "arm.find", "args": { "description": "block" } } }),
    );
    let plan = plan(&value, Attendance::Attended);
    let host = ScriptedHost::new()
        .answer(
            "find",
            vec![Answer::now(found()), Answer::failing("unreachable")],
        )
        .answer("home", vec![Answer::failing("unreachable")])
        .closes_leases_after(Duration::from_secs(5));
    let (result, _) = run(&plan, &host, vec![(10, RunCommand::Abort)]).await;
    assert_eq!(result.ending, Ending::Aborted, "{result:#?}");
    let leases = host.leases.lock().unwrap().clone();
    for robot in ["alpha", "beta"] {
        assert!(
            leases.contains(&(robot.to_owned(), false)),
            "the lease of {robot} closes: {leases:?}"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn a_safe_state_call_that_a_leader_stream_refuses_in_a_park_goes_again_each_second() {
    // `rest` fails at once; the safe state of the park is refused once while
    // a leader streams, and goes again a second later, while lane time stands.
    let plan = plan(
        &one_arm("alpha", rest("rest"), home()),
        Attendance::Attended,
    );
    let host = arm().answer(
        "home",
        vec![
            Answer::failing("unreachable"),
            leader_streams(Duration::from_millis(300)),
            Answer::now(json!({ "at_home": true })),
        ],
    );
    let (result, _) = run(&plan, &host, vec![(60, RunCommand::Abort)]).await;
    assert_eq!(result.ending, Ending::Aborted, "{result:#?}");
    assert_eq!(
        result.incidents[0].safe_state[0].outcome,
        SafeStateOutcome::Completed,
        "{:?}",
        result.incidents
    );
    let asked: Vec<f64> = host.calls_of("home").iter().map(|sent| sent.at_s).collect();
    assert_eq!(asked.len(), 3, "{asked:?}");
    assert!((asked[2] - 1.3).abs() < 0.1, "{asked:?}");
}

#[tokio::test(start_paused = true)]
async fn a_safe_state_call_that_hangs_in_a_park_fails_at_its_bound_on_the_run_clock() {
    // The lane time of the park stands; the bound of 10 s of the safe-state
    // call passes on the run clock, and the lane suspends.
    let plan = plan(
        &one_arm("alpha", rest("rest"), home()),
        Attendance::Attended,
    );
    let host = arm().answer(
        "home",
        vec![Answer::failing("unreachable"), Answer::hangs()],
    );
    let ran = tokio::time::timeout(
        Duration::from_secs(300),
        run(&plan, &host, vec![(60, RunCommand::Abort)]),
    )
    .await;
    let (result, phases) = ran.expect("the bound of the safe-state call passes");
    assert_eq!(result.ending, Ending::Aborted, "{result:#?}");
    assert!(
        phases
            .iter()
            .any(|phase| matches!(phase, Phase::Suspended(_))),
        "{phases:?}"
    );
    assert_eq!(
        result.incidents[0].safe_state[0].outcome,
        SafeStateOutcome::Failed {
            failure_kind: "timeout".to_owned()
        }
    );
}

/// `one_arm` of `alpha` whose lane is `tree`, with the topic `state` of
/// `max_age_s` beside the observation `target` of its assumption.
fn with_state(tree: Json, max_age_s: u64) -> Json {
    let mut value = one_arm("alpha", tree, json!([]));
    value["observations"]["state"] =
        json!({ "topic": "arm.state", "role": "alpha", "max_age_s": max_age_s });
    value
}

/// `rest` under the invariant `!state.busy`, of `duration_s`, within
/// `timeout_s`.
fn rest_while_idle(duration_s: u64, timeout_s: u64) -> Json {
    let mut step = rest("rest");
    step["invariant"] = json!("!state.busy");
    step["timeout_s"] = json!(timeout_s);
    step["call"]["args"]["duration_s"] = json!(duration_s);
    step
}

#[tokio::test(start_paused = true)]
async fn an_invariant_that_is_false_at_the_start_fails_the_step_with_no_call() {
    let plan = plan(
        &with_state(rest_while_idle(1, 30), 5),
        Attendance::Unattended,
    );
    let host = arm();
    host.publish("state", json!({ "busy": true, "holding": false }));
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Failed, "{result:#?}");
    let failed = result.failed.as_ref().unwrap();
    assert_eq!(
        (failed.step.as_str(), failed.failure_kind.as_str()),
        ("alpha.rest", "invariant_violated")
    );
    assert!(host.calls_of("home").is_empty(), "{:?}", host.members());
}

#[tokio::test(start_paused = true)]
async fn an_invariant_that_turns_false_at_a_tick_cancels_the_call_and_fails_the_step() {
    // The arm turns busy at 2 s, while `rest` runs a goal that does not end.
    let plan = plan(
        &with_state(rest_while_idle(9, 30), 5),
        Attendance::Unattended,
    );
    let host = arm().answer("home", vec![Answer::hangs()]).publishes_at(
        2,
        "state",
        json!({ "busy": true, "holding": false }),
    );
    host.publish("state", json!({ "busy": false, "holding": false }));
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Failed, "{result:#?}");
    assert_eq!(
        result
            .failed
            .as_ref()
            .map(|failed| failed.failure_kind.as_str()),
        Some("invariant_violated")
    );
    let homes = host.calls_of("home");
    assert!(
        homes[0].cancelled,
        "the call under the invariant is cancelled: {homes:?}"
    );
    assert!(
        (result.duration.run_s - 2.0).abs() < 0.6,
        "{:?}",
        result.duration
    );
}

#[tokio::test(start_paused = true)]
async fn an_invariant_read_that_waits_for_a_first_message_ends_at_the_bound_of_its_step() {
    // The topic gives no message, and its max_age of 600 s is far: the read
    // of the invariant at the start of `rest` ends at its bound of 5 s.
    let plan = plan(
        &with_state(rest_while_idle(1, 5), 600),
        Attendance::Unattended,
    );
    let host = arm();
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Failed, "{result:#?}");
    let failed = result.failed.as_ref().unwrap();
    assert_eq!(
        (failed.step.as_str(), failed.failure_kind.as_str()),
        ("alpha.rest", "timeout")
    );
    assert!(
        (result.duration.run_s - 5.0).abs() < 0.5,
        "{:?}",
        result.duration
    );
}

/// An `if` whose read waits for the first message of a topic, of max_age
/// 600 s, at the start of an attended lane.
fn checking_the_state() -> Plan {
    let tree = json!({ "id": "check", "if": "state.busy", "then": rest("rest") });
    plan(&with_state(tree, 600), Attendance::Attended)
}

#[tokio::test(start_paused = true)]
async fn a_suspension_during_a_read_that_waits_for_a_first_message_parks_the_lane() {
    let host = arm();
    let commands = vec![(5, RunCommand::Suspend), (60, RunCommand::Abort)];
    let (result, phases) = run(&checking_the_state(), &host, commands).await;
    assert_eq!(result.ending, Ending::Aborted, "{result:#?}");
    assert!(
        phases
            .iter()
            .any(|phase| matches!(phase, Phase::Suspended(_))),
        "the suspension parks the lane during the read: {phases:?}"
    );
    assert!(result.incidents.is_empty(), "{:?}", result.incidents);
}

#[tokio::test(start_paused = true)]
async fn an_alert_during_a_read_that_waits_for_a_first_message_suspends_the_lane() {
    let host = arm();
    let commands = vec![(5, hot_gripper()), (60, RunCommand::Abort)];
    let (result, _) = run(&checking_the_state(), &host, commands).await;
    assert_eq!(result.ending, Ending::Aborted, "{result:#?}");
    assert_eq!(count_of(&host, EventKind::LaneSuspends), 1);
    assert_eq!(result.incidents.len(), 1, "{:?}", result.incidents);
    assert_eq!(
        (
            result.incidents[0].step.as_str(),
            result.incidents[0].failure_kind.as_str()
        ),
        ("alpha.check", "alert")
    );
}

#[tokio::test(start_paused = true)]
async fn an_alert_during_a_done_when_check_that_waits_for_a_first_message_ends_the_step() {
    // `rest` fails `attempt_failed`, so its `done_when` is read before the
    // retry; `state` gives no message, and the alert at 2 s ends that wait.
    let mut tree = rest("rest");
    tree["timeout_s"] = json!(30);
    tree["retry"] = json!(1);
    tree["call"]["done_when"] = json!("!state.busy");
    let plan = plan(&with_state(tree, 600), Attendance::Unattended);
    let host = arm().answer("home", vec![Answer::failing("attempt_failed")]);
    let (result, _) = run(&plan, &host, vec![(2, hot_gripper())]).await;
    assert_eq!(result.ending, Ending::Failed, "{result:#?}");
    assert_eq!(
        result
            .failed
            .as_ref()
            .map(|failed| failed.failure_kind.as_str()),
        Some("alert")
    );
    assert_eq!(result.incidents.len(), 1, "{:?}", result.incidents);
    assert_eq!(host.calls_of("home").len(), 1, "the alert sends no retry");
}

#[tokio::test(start_paused = true)]
async fn a_suspension_of_a_step_under_an_invariant_parks_its_running_child_once() {
    // `carry` holds `lift`, done at once, then `move`, which runs from 0 s to
    // 10 s; the suspension comes at 5 s, at a tick of the invariant of
    // `carry`, and the resume at 60 s runs `move` again.
    let mut moving = rest("move");
    moving["timeout_s"] = json!(30);
    moving["call"]["args"]["duration_s"] = json!(9);
    let tree = json!({ "id": "carry", "timeout_s": 120, "invariant": "!state.busy", "sequence": [rest("lift"), moving] });
    let plan = plan(&with_state(tree, 600), Attendance::Attended);
    let at_home = json!({ "at_home": true });
    let host = arm().answer(
        "home",
        vec![
            Answer::now(at_home.clone()),
            Answer::after(10, at_home.clone()),
            Answer::now(at_home),
        ],
    );
    host.publish("state", json!({ "busy": false, "holding": false }));
    let (reply, resumed) = oneshot::channel();
    let commands = vec![
        (5, RunCommand::Suspend),
        (60, RunCommand::Resume { reply }),
        (200, RunCommand::Abort),
    ];
    let (result, _) = run(&plan, &host, commands).await;
    assert_eq!(resumed.await.unwrap(), Ok(()));
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    assert_eq!(count_of(&host, EventKind::LaneSuspends), 1);
    assert_eq!(
        durations_of_home(&host),
        [(json!(1), false), (json!(9), true), (json!(9), false)],
        "`lift` goes once, and the resume sends `move` again"
    );
}

#[tokio::test(start_paused = true)]
async fn a_suspension_during_the_test_of_a_loop_keeps_its_passes() {
    // The clock moves between the reads of `again`, so each test of the
    // loop reads it itself. The second test's read takes 2 s, and the
    // suspension at 1 s comes during it: the read answers, and the pass
    // parks at `place`. The resume at 60 s reads the reach check of
    // `target`, then goes on with the pass.
    let tree = json!({ "id": "fill", "repeat_until": "again.found", "max_iterations": 3, "body": rest("place") });
    let plan = plan(&reading_again(tree), Attendance::Attended);
    let host = arm().moving_at_each_reading().answer(
        "find",
        vec![
            Answer::now(found()),
            Answer::now(nothing()),
            Answer::after(2, nothing()),
            Answer::now(found()),
            Answer::now(nothing()),
            Answer::now(found()),
        ],
    );
    let (reply, resumed) = oneshot::channel();
    let commands = vec![
        (1, RunCommand::Suspend),
        (60, RunCommand::Resume { reply }),
        (200, RunCommand::Abort),
    ];
    let (result, _) = run(&plan, &host, commands).await;
    assert_eq!(resumed.await.unwrap(), Ok(()));
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    let loops: Vec<(String, u32, u32)> = result
        .loops
        .iter()
        .map(|count| (count.step.clone(), count.passes, count.failed))
        .collect();
    assert_eq!(loops, [("alpha.fill".to_owned(), 3, 0)]);
    assert_eq!(host.calls_of("home").len(), 3, "one `place` per pass");
}

/// The plan of a rest of `alpha` that watches `loose`, the count of blocks
/// that `find` gives, against `validation`.
fn watching_loose(validation: Option<workflow_documents::Validation>) -> Plan {
    let mut plan = plan(
        &one_arm("alpha", rest("rest"), home()),
        Attendance::Attended,
    );
    plan.watch = Watch {
        observations: [(
            name("loose"),
            serde_json::from_value(json!("target.count")).unwrap(),
        )]
        .into(),
        validation,
    };
    plan
}

/// The validation whose envelope tests `loose` from `min` to `max`.
fn loose_tested(min: f64, max: f64) -> workflow_documents::Validation {
    validation(
        json!({ "loose": { "unit": "items", "kind": "watch", "observation": "target.count" } }),
        json!({ "loose": [min, max] }),
    )
}

/// A run reads each watch parameter through the robots before its
/// assumptions, keeps its value in the run result, and names a value that
/// no envelope covers in the event `uncovered`, before its initialization.
#[tokio::test(start_paused = true)]
async fn a_run_reads_its_watch_values_before_its_assumptions_and_names_each_uncovered() {
    let host = arm();
    let (result, _) = run(&watching_loose(None), &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    assert_eq!(result.watch, [(name("loose"), 1.0)].into());
    let [uncovered] = &result.uncovered[..] else {
        panic!("{:?}", result.uncovered)
    };
    assert_eq!(
        uncovered.to_string(),
        "`loose` is 1, and no envelope gives it a range"
    );
    let kinds: Vec<EventKind> = host
        .event_kinds()
        .into_iter()
        .map(|(kind, _)| kind)
        .collect();
    assert_eq!(
        kinds[..2],
        [EventKind::Uncovered, EventKind::InitializationStarts],
        "{kinds:?}"
    );
    let event = &host.events.lock().unwrap()[0];
    assert_eq!(
        event.details[0]["why"],
        json!("no_envelope"),
        "{:?}",
        event.details
    );
}

/// A watch value inside the envelope of the bundle is covered: no event names it.
#[tokio::test(start_paused = true)]
async fn a_watch_value_inside_the_envelope_is_covered() {
    let host = arm();
    let (result, _) = run(
        &watching_loose(Some(loose_tested(0.0, 3.0))),
        &host,
        Vec::new(),
    )
    .await;
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    assert!(result.uncovered.is_empty(), "{:?}", result.uncovered);
    assert!(
        !host
            .event_kinds()
            .iter()
            .any(|(kind, _)| *kind == EventKind::Uncovered)
    );
}

/// The values of the work cell that the director named come first in the
/// event `uncovered` and in the run result, then each watch value outside
/// its range.
#[tokio::test(start_paused = true)]
async fn the_work_cell_values_and_the_watch_values_no_test_covered_go_together() {
    let plan = watching_loose(Some(loose_tested(2.0, 3.0)));
    let host = arm();
    let missing = workflow_documents::Uncovered {
        parameter: name("belt_speed_mps"),
        role: None,
        value: None,
        why: workflow_documents::work_cell::NotCovered::Missing,
    };
    let mut base = crate::director::empty_result();
    base.uncovered = vec![missing.clone()];
    let (commands, commands_rx) = mpsc::unbounded_channel::<RunCommand>();
    let (phase, _) = watch::channel(Phase::Preparing);
    let result = drive(
        &plan,
        &host,
        ResultBase { result: base },
        commands_rx,
        phase,
        host.now(),
    )
    .await;
    drop(commands);
    let named: Vec<String> = result.uncovered.iter().map(ToString::to_string).collect();
    assert_eq!(
        named,
        [
            "`belt_speed_mps` has no value in the work cell block",
            "`loose` is 1, outside the tested range [2, 3]",
        ]
    );
    let events = host.events.lock().unwrap();
    let uncovered = events
        .iter()
        .find(|event| event.kind == EventKind::Uncovered)
        .expect("the event uncovered");
    assert_eq!(uncovered.details.as_array().map(Vec::len), Some(2));
}

/// A watch value that does not read refuses the run before its assumptions,
/// naming the watch parameter.
#[tokio::test(start_paused = true)]
async fn a_watch_value_that_does_not_read_refuses_the_run_naming_it() {
    let host = arm().answer("find", vec![Answer::failing("unreachable")]);
    let (result, _) = run(&watching_loose(None), &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Refused, "{result:#?}");
    let refusal = result.refusal.expect("a refusal");
    assert!(
        refusal
            .message
            .starts_with("the watch parameter `loose` did not read: "),
        "{}",
        refusal.message
    );
    assert!(result.assumptions.is_empty(), "no assumption was checked");
}

/// An unattended run on a physical robot runs only with each watch value
/// inside the envelope of its bundle: a value outside it, or with no
/// envelope, refuses the run before its assumptions, naming the value. The
/// same values let an attended run go on.
#[tokio::test(start_paused = true)]
async fn an_unattended_run_on_a_physical_robot_is_refused_on_a_watch_value_no_test_covered() {
    for validation in [Some(loose_tested(2.0, 3.0)), None] {
        let mut plan = watching_loose(validation);
        plan.attendance = Attendance::Unattended;
        plan.roles
            .values_mut()
            .for_each(|role| role.physical = true);
        let host = arm();
        let (result, _) = run(&plan, &host, Vec::new()).await;
        assert_eq!(result.ending, Ending::Refused, "{result:#?}");
        let refusal = result.refusal.expect("a refusal");
        assert!(
            refusal.message.starts_with(
                "an unattended run on a physical robot runs inside the envelope of its bundle, and no test covered `loose` is 1"
            ),
            "{}",
            refusal.message
        );
        assert!(result.assumptions.is_empty(), "no assumption was checked");
        assert_eq!(result.watch, [(name("loose"), 1.0)].into());
    }
}

/// The plan of a run of a trial of a rest of `alpha`, whose reach check
/// reads `find`.
fn of_a_trial() -> Plan {
    let mut plan = plan(
        &one_arm("alpha", rest("rest"), home()),
        Attendance::Unattended,
    );
    plan.roles
        .values_mut()
        .for_each(|role| role.physical = true);
    plan.of_a_trial = true;
    plan
}

/// The checks that a run of a trial gave to judge, from its phases.
fn judged_checks(phases: &[Phase]) -> Vec<workflow_documents::result::CheckToJudge> {
    phases
        .iter()
        .find_map(|phase| match phase {
            Phase::Judging(checks) => Some(checks.clone()),
            _ => None,
        })
        .expect("the run waits for the judgement of its checks")
}

/// A run of a trial gives each check with its value, a false one included,
/// and waits for the judgement of the operator: a judgement that it starts
/// runs it to its end.
#[tokio::test(start_paused = true)]
async fn a_run_of_a_trial_waits_for_the_judgement_of_its_checks_and_starts_on_it() {
    let host = arm();
    let judged = super::ChecksJudged::Starts;
    let (result, phases) = run(
        &of_a_trial(),
        &host,
        vec![(5, RunCommand::JudgeChecks { judged })],
    )
    .await;
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    let checks = judged_checks(&phases);
    assert_eq!(checks.len(), 1);
    assert_eq!(
        (
            checks[0].assumption.as_str(),
            checks[0].check.as_str(),
            checks[0].value
        ),
        ("in_reach", "target.found", true)
    );
    let calls = host.calls_of("home");
    assert_eq!(calls[0].at_s, 5.0, "the lane starts at the judgement");
    let kinds: Vec<EventKind> = host
        .event_kinds()
        .into_iter()
        .map(|(kind, _)| kind)
        .collect();
    assert_eq!(
        kinds[..2],
        [EventKind::ChecksToJudge, EventKind::InitializationStarts]
    );
}

/// A false check does not refuse a run of a trial: the operator judges it.
/// When the operator agrees with it, the work cell is not ready; when the
/// operator names a check wrong, the check is false. Each refuses the run,
/// naming the checks.
#[tokio::test(start_paused = true)]
async fn a_judgement_that_the_work_cell_is_not_ready_or_a_check_is_wrong_refuses_the_run() {
    let not_found = json!({ "found": false, "item_id": "b1", "item_point": { "frame": LINKS[0], "timestamp": FOUND_AT, "position": [0.3, 0.0, 0.1] }, "kind": "block", "count": "1" });
    let host = arm().answer("find", vec![Answer::now(not_found)]);
    let judged = super::ChecksJudged::NotReady;
    let (result, phases) = run(
        &of_a_trial(),
        &host,
        vec![(1, RunCommand::JudgeChecks { judged })],
    )
    .await;
    assert!(!judged_checks(&phases)[0].value);
    assert_eq!(result.ending, Ending::Refused, "{result:#?}");
    assert_eq!(
        result.refusal.unwrap().message,
        "the work cell is not ready: the check of `in_reach` is false, and the operator agrees with each value"
    );
    assert!(host.calls_of("home").is_empty(), "the run moved no robot");
    let judged = super::ChecksJudged::FalseCheck {
        wrong: vec![name("in_reach")],
    };
    let (result, _) = run(
        &of_a_trial(),
        &arm(),
        vec![(1, RunCommand::JudgeChecks { judged })],
    )
    .await;
    assert_eq!(
        result.refusal.unwrap().message,
        "the operator names the check of `in_reach` wrong: its value differs from the work cell"
    );
}

/// An abort of a run of a trial that waits for the judgement of its checks
/// ends it aborted.
#[tokio::test(start_paused = true)]
async fn an_abort_of_a_run_of_a_trial_that_waits_for_its_judgement_ends_it_aborted() {
    let host = arm();
    let (result, _) = run(&of_a_trial(), &host, vec![(3, RunCommand::Abort)]).await;
    assert_eq!(result.ending, Ending::Aborted, "{result:#?}");
    assert!(host.calls_of("home").is_empty());
}

/// The judgement of the checks: a wrong check first, then a false check,
/// else the run starts.
#[test]
fn the_judgement_of_the_checks_names_a_wrong_check_first_then_a_false_one() {
    use super::ChecksJudged;
    use workflow_documents::result::CheckToJudge;
    let check = |value: bool| CheckToJudge {
        assumption: name("in_reach"),
        says: "The block is in reach".to_owned(),
        check: "target.found".to_owned(),
        value,
    };
    assert_eq!(
        ChecksJudged::of(&[check(true)], Vec::new()),
        ChecksJudged::Starts
    );
    assert_eq!(
        ChecksJudged::of(&[check(true), check(false)], Vec::new()),
        ChecksJudged::NotReady
    );
    let wrong = vec![name("in_reach")];
    assert_eq!(
        ChecksJudged::of(&[check(false)], wrong.clone()),
        ChecksJudged::FalseCheck { wrong }
    );
    assert_eq!(ChecksJudged::Starts.outcome(), "starts");
    assert_eq!(ChecksJudged::NotReady.outcome(), "not_ready");
}

/// A workflow on test_arm:v1 of the stages `stages`, each the lanes of one
/// stage: a role and its tree. The stage at the index `n` has the id
/// `stage_<n>`.
fn staged(stages: &[&[(&str, Json)]]) -> Json {
    let roles: serde_json::Map<String, Json> = stages
        .iter()
        .flat_map(|lanes| lanes.iter())
        .map(|(role, _)| ((*role).to_owned(), json!({})))
        .collect();
    let stages: Vec<Json> = stages
        .iter()
        .enumerate()
        .map(|(index, lanes)| {
            let actions: serde_json::Map<String, Json> = lanes
                .iter()
                .map(|(role, tree)| ((*role).to_owned(), json!({ "tree": tree })))
                .collect();
            json!({ "id": format!("stage_{index}"), "label": format!("Do part {index}"), "actions": actions })
        })
        .collect();
    json!({
        "workflow_schema": "workflow/v1",
        "manifest": { "name": "relay", "revision": 1 },
        "task": { "objective": "The arms rest in turns" },
        "contracts": { "arm": "test_arm:v1" },
        "roles": roles,
        "success": "true",
        "stages": stages,
    })
}

/// The role of each lane that ended, in the order of the events.
fn lanes_ended(host: &ScriptedHost) -> Vec<String> {
    host.events
        .lock()
        .unwrap()
        .iter()
        .filter(|event| event.kind == EventKind::LaneEnds)
        .map(|event| event.role.clone())
        .collect()
}

/// The stages of a run go in their order: a stage starts once each lane of
/// the stage before it has completed, a role runs one lane in each stage it
/// takes part in, and each lane ends with its own event.
#[tokio::test(start_paused = true)]
async fn the_stages_of_a_run_go_in_their_order_each_once_the_stage_before_it_completed() {
    // Each rest takes 2 s. In the first stage alpha rests once and beta
    // twice, so the stage ends at 4 s; alpha rests in the second stage then.
    let beta = json!({ "id": "both", "sequence": [rest("one"), rest("two")] });
    let value = staged(&[
        &[("alpha", rest("first")), ("beta", beta)],
        &[("alpha", rest("second"))],
    ]);
    let plan = plan(&value, Attendance::Unattended);
    let host =
        ScriptedHost::new().answer("home", vec![Answer::after(2, json!({ "at_home": true }))]);
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    let sent: Vec<(String, f64)> = host
        .calls_of("home")
        .into_iter()
        .map(|sent| (sent.role, sent.at_s))
        .collect();
    assert_eq!(
        sent,
        [
            ("alpha".to_owned(), 0.0),
            ("beta".to_owned(), 0.0),
            ("beta".to_owned(), 2.0),
            ("alpha".to_owned(), 4.0),
        ]
    );
    assert_eq!(lanes_ended(&host), ["alpha", "beta", "alpha"]);
    assert_eq!(count_of(&host, EventKind::ActionsStart), 1);
    assert!(
        result
            .lanes
            .iter()
            .all(|lane| lane.state == LaneState::Completed),
        "{:#?}",
        result.lanes
    );
}

/// A stage starts with no signal of the stage before it: a wait of the
/// second stage hears the signal that a lane of the second stage emits, and
/// not the one of the same name that the first stage emitted.
#[tokio::test(start_paused = true)]
async fn a_stage_starts_with_no_signal_of_the_stage_before_it() {
    // In the first stage alpha tells at once and beta hears it. In the
    // second stage alpha tells after its 2 s rest, and beta rests once it
    // hears that.
    let hears = |id: &str| json!({ "id": id, "wait_for": ["ready"], "timeout_s": 30 });
    let value = staged(&[
        &[
            ("alpha", json!({ "id": "tell", "signal": "ready" })),
            ("beta", hears("hear")),
        ],
        &[
            (
                "alpha",
                json!({ "id": "later", "sequence": [rest("rest"), { "id": "tell_again", "signal": "ready" }] }),
            ),
            (
                "beta",
                json!({ "id": "then", "sequence": [hears("hear_again"), rest("after")] }),
            ),
        ],
    ]);
    let plan = plan(&value, Attendance::Unattended);
    let host =
        ScriptedHost::new().answer("home", vec![Answer::after(2, json!({ "at_home": true }))]);
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    let sent: Vec<(String, f64)> = host
        .calls_of("home")
        .into_iter()
        .map(|sent| (sent.role, sent.at_s))
        .collect();
    assert_eq!(
        sent,
        [("alpha".to_owned(), 0.0), ("beta".to_owned(), 2.0)],
        "beta rests once alpha told it in the second stage"
    );
}

/// A lane that fails ends the run at its stage: the safe state of its role,
/// which the workflow gives once for every stage, runs, and no later stage
/// starts.
#[tokio::test(start_paused = true)]
async fn a_lane_that_fails_in_a_stage_runs_the_safe_state_of_its_role_and_no_later_stage() {
    let mut value = staged(&[
        &[("alpha", rest("first"))],
        &[("alpha", rest("second"))],
        &[("alpha", rest("third"))],
    ]);
    value["safe_state"] = json!({ "alpha": home() });
    let plan = plan(&value, Attendance::Unattended);
    let at_home = json!({ "at_home": true });
    let host = ScriptedHost::new().answer(
        "home",
        vec![
            Answer::now(at_home.clone()),
            Answer::failing("unreachable"),
            Answer::now(at_home),
        ],
    );
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Failed, "{result:#?}");
    let failed = result.failed.as_ref().expect("a failed step");
    assert_eq!(
        (failed.step.as_str(), failed.failure_kind.as_str()),
        ("alpha.second", "unreachable")
    );
    // The rests of the first two stages ask for 1 s, and the safe state for 2 s.
    assert_eq!(
        durations_of_home(&host),
        [(json!(1), false), (json!(1), false), (json!(2), false)]
    );
    assert_eq!(lanes_ended(&host), ["alpha", "alpha"]);
}

/// The step `id`: a look for the block, within 30 s. Its answers are those
/// of `find`, so a test fails or holds it apart from the rests and the safe
/// states, which call `home`.
fn look(id: &str) -> Json {
    json!({ "id": id, "timeout_s": 30, "call": { "member": "arm.find", "args": { "description": "block" } } })
}

/// A workflow of two stages with the safe state `home()` of each role. In
/// the first stage alpha looks, and beta and delta rest. In the second stage
/// alpha, beta and gamma rest. So in a run that ends at its first stage,
/// alpha, beta and gamma have a lane in a stage that does not start, and
/// delta has none.
fn a_look_beside_rests_then_rests() -> Json {
    let mut value = staged(&[
        &[
            ("alpha", look("look")),
            ("beta", rest("first")),
            ("delta", rest("only")),
        ],
        &[
            ("alpha", rest("after")),
            ("beta", rest("second")),
            ("gamma", rest("third")),
        ],
    ]);
    value["safe_state"] =
        json!({ "alpha": home(), "beta": home(), "gamma": home(), "delta": home() });
    value
}

/// Each call of `home` that asks for `duration_s`, in the order of the
/// calls: its role, its time and whether it was cancelled. A rest asks for
/// 1 s, and the safe state `home()` for 2 s.
fn homes_of(host: &ScriptedHost, duration_s: u64) -> Vec<(String, f64, bool)> {
    host.calls_of("home")
        .into_iter()
        .filter(|sent| sent.request["duration_s"] == json!(duration_s))
        .map(|sent| (sent.role, sent.at_s, sent.cancelled))
        .collect()
}

/// The calls of the safe states of a run ([`homes_of`]).
fn safe_states_of(host: &ScriptedHost) -> Vec<(String, f64, bool)> {
    homes_of(host, 2)
}

fn sent_at(role: &str, at_s: f64) -> (String, f64, bool) {
    (role.to_owned(), at_s, false)
}

fn cancelled_at(role: &str, at_s: f64) -> (String, f64, bool) {
    (role.to_owned(), at_s, true)
}

/// A run that fails at a stage brings each role that waits for a later stage
/// to its safe state, once the lanes of the stage ended: a role whose lane
/// of the stage completed, and a role with no lane in the stage. The role of
/// the failed lane runs its safe state once, when its lane fails, and a role
/// with no lane in a later stage runs none.
#[tokio::test(start_paused = true)]
async fn a_run_that_fails_runs_the_safe_state_of_each_role_that_waits_for_a_later_stage() {
    // The look of alpha fails at once, and each call of `home` takes 3 s: the
    // lanes of the first stage end at 3 s.
    let plan = plan(&a_look_beside_rests_then_rests(), Attendance::Unattended);
    let host = ScriptedHost::new()
        .answer("find", vec![Answer::failing("unreachable")])
        .answer("home", vec![Answer::after(3, json!({ "at_home": true }))]);
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Failed, "{result:#?}");
    assert_eq!(
        safe_states_of(&host),
        [
            sent_at("alpha", 0.0),
            sent_at("beta", 3.0),
            sent_at("gamma", 3.0)
        ]
    );
    assert_eq!(
        homes_of(&host, 1),
        [sent_at("beta", 0.0), sent_at("delta", 0.0)],
        "the second stage does not start"
    );
    let incidents: Vec<&str> = result
        .incidents
        .iter()
        .map(|incident| incident.step.as_str())
        .collect();
    assert_eq!(
        incidents,
        ["alpha.look"],
        "a safe state that completes is no incident"
    );
    let lanes: Vec<(&str, LaneState)> = result
        .lanes
        .iter()
        .map(|lane| (lane.role.as_str(), lane.state))
        .collect();
    assert_eq!(
        lanes,
        [
            ("alpha", LaneState::Failed),
            ("beta", LaneState::Completed),
            ("delta", LaneState::Completed),
            ("gamma", LaneState::Waiting),
        ]
    );
}

/// A safe state call of a role that waits, which fails, is an incident of
/// the role at that call, with the end of each call of that safe state: a
/// call that fails with the kind that the skill gives, and a call whose
/// bound passes. The failed step of the run stays that of the failed lane.
#[tokio::test(start_paused = true)]
async fn a_failed_safe_state_call_of_a_role_that_waits_is_an_incident_of_the_role() {
    // The look of alpha fails at once. The first three calls of `home` (the
    // safe state of alpha and the two rests) complete at once. Then the safe
    // state call of beta fails, and that of gamma hangs up to its bound of
    // 10 s.
    let plan = plan(&a_look_beside_rests_then_rests(), Attendance::Unattended);
    let at_home = json!({ "at_home": true });
    let host = ScriptedHost::new()
        .answer("find", vec![Answer::failing("unreachable")])
        .answer(
            "home",
            vec![
                Answer::now(at_home.clone()),
                Answer::now(at_home.clone()),
                Answer::now(at_home),
                Answer::failing("joint_fault"),
                Answer::hangs(),
            ],
        );
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Failed, "{result:#?}");
    assert_eq!(
        safe_states_of(&host),
        [
            sent_at("alpha", 0.0),
            sent_at("beta", 0.0),
            cancelled_at("gamma", 0.0)
        ]
    );
    let incidents: Vec<(&str, &str, &str, &[SafeStateResult])> = result
        .incidents
        .iter()
        .map(|incident| {
            (
                incident.lane.as_str(),
                incident.step.as_str(),
                incident.failure_kind.as_str(),
                incident.safe_state.as_slice(),
            )
        })
        .collect();
    let failed = |step: &str, failure_kind: &str| SafeStateResult {
        step: step.to_owned(),
        outcome: SafeStateOutcome::Failed {
            failure_kind: failure_kind.to_owned(),
        },
    };
    let completed = SafeStateResult {
        step: "alpha.home".to_owned(),
        outcome: SafeStateOutcome::Completed,
    };
    assert_eq!(
        incidents,
        [
            ("alpha", "alpha.look", "unreachable", &[completed][..]),
            (
                "beta",
                "beta.home",
                "joint_fault",
                &[failed("beta.home", "joint_fault")][..]
            ),
            (
                "gamma",
                "gamma.home",
                "timeout",
                &[failed("gamma.home", "timeout")][..]
            ),
        ]
    );
    assert_eq!(count_of(&host, EventKind::Incident), 3);
    let failed = result.failed.as_ref().expect("a failed step");
    assert_eq!(failed.step, "alpha.look");
}

/// An abort brings each role that waits for a later stage to its safe state
/// too, once the lanes that ran have run theirs.
#[tokio::test(start_paused = true)]
async fn an_abort_runs_the_safe_state_of_each_role_that_waits_for_a_later_stage() {
    // The look of alpha hangs, and each call of `home` takes 1 s. The abort
    // at 5 s cancels the look: alpha runs its safe state, which ends at 6 s.
    let plan = plan(&a_look_beside_rests_then_rests(), Attendance::Unattended);
    let host = ScriptedHost::new()
        .answer("find", vec![Answer::hangs()])
        .answer("home", vec![Answer::after(1, json!({ "at_home": true }))]);
    let (result, _) = run(&plan, &host, vec![(5, RunCommand::Abort)]).await;
    assert_eq!(result.ending, Ending::Aborted, "{result:#?}");
    assert_eq!(
        safe_states_of(&host),
        [
            sent_at("alpha", 5.0),
            sent_at("beta", 6.0),
            sent_at("gamma", 6.0)
        ]
    );
}

/// An abort of a suspended run runs no safe state of the suspended lane,
/// which ran it when it suspended, and brings each role that waits for a
/// later stage to its safe state.
#[tokio::test(start_paused = true)]
async fn an_abort_of_a_suspended_run_runs_the_safe_state_of_each_role_that_waits() {
    // The look of alpha fails at once: its lane runs its safe state and
    // suspends. The abort comes at 60 s.
    let plan = plan(&a_look_beside_rests_then_rests(), Attendance::Attended);
    let host = ScriptedHost::new()
        .answer("find", vec![Answer::failing("unreachable")])
        .answer("home", vec![Answer::after(1, json!({ "at_home": true }))]);
    let (result, phases) = run(&plan, &host, vec![(60, RunCommand::Abort)]).await;
    assert_eq!(result.ending, Ending::Aborted, "{result:#?}");
    assert_eq!(
        safe_states_of(&host),
        [
            sent_at("alpha", 0.0),
            sent_at("beta", 60.0),
            sent_at("gamma", 60.0)
        ]
    );
    // The run is suspended up to the abort, and runs while the roles that
    // wait run their safe state.
    let states: Vec<RunState> = phases
        .iter()
        .map(Phase::state)
        .skip_while(|state| *state != RunState::Suspended)
        .collect();
    assert_eq!(
        states,
        [RunState::Suspended, RunState::Running, RunState::Ending]
    );
}

/// A halt cancels the safe state call of each role that waits, as it does
/// the one of a lane.
#[tokio::test(start_paused = true)]
async fn a_halt_cancels_the_safe_state_of_each_role_that_waits_for_a_later_stage() {
    // The look of alpha fails at once. The first three calls of `home` (the
    // safe state of alpha and the two rests) take 1 s, and each later one
    // takes 10 s: the safe states of beta and gamma start at 1 s, and the
    // halt comes at 3 s.
    let plan = plan(&a_look_beside_rests_then_rests(), Attendance::Unattended);
    let at_home = json!({ "at_home": true });
    let host = ScriptedHost::new()
        .answer("find", vec![Answer::failing("unreachable")])
        .answer(
            "home",
            vec![
                Answer::after(1, at_home.clone()),
                Answer::after(1, at_home.clone()),
                Answer::after(1, at_home.clone()),
                Answer::after(10, at_home),
            ],
        );
    let halt = RunCommand::Stop {
        halted: true,
        reason: "the stack is halted".to_owned(),
    };
    let (result, _) = run(&plan, &host, vec![(3, halt)]).await;
    assert_eq!(result.ending, Ending::Halted, "{result:#?}");
    assert_eq!(
        safe_states_of(&host),
        [
            sent_at("alpha", 0.0),
            cancelled_at("beta", 1.0),
            cancelled_at("gamma", 1.0)
        ]
    );
    let incidents: Vec<&str> = result
        .incidents
        .iter()
        .map(|incident| incident.step.as_str())
        .collect();
    assert_eq!(
        incidents,
        ["alpha.look"],
        "a safe state call that the halt cancels is no incident"
    );
}

/// A halt that ends the lanes of a stage sends no safe state call: not for a
/// lane, and not for a role that waits for a later stage.
#[tokio::test(start_paused = true)]
async fn a_halted_run_sends_no_safe_state_of_a_role_that_waits_for_a_later_stage() {
    // The look of alpha hangs, and the halt comes at 3 s.
    let plan = plan(&a_look_beside_rests_then_rests(), Attendance::Unattended);
    let host = ScriptedHost::new()
        .answer("find", vec![Answer::hangs()])
        .answer("home", vec![Answer::after(1, json!({ "at_home": true }))]);
    let halt = RunCommand::Stop {
        halted: true,
        reason: "the stack is halted".to_owned(),
    };
    let (result, _) = run(&plan, &host, vec![(3, halt)]).await;
    assert_eq!(result.ending, Ending::Halted, "{result:#?}");
    assert_eq!(safe_states_of(&host), []);
}

/// A run whose stages all complete runs no safe state.
#[tokio::test(start_paused = true)]
async fn a_run_that_completes_runs_no_safe_state() {
    let plan = plan(&a_look_beside_rests_then_rests(), Attendance::Unattended);
    let host = arm();
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    assert_eq!(safe_states_of(&host), []);
    assert_eq!(homes_of(&host, 1).len(), 5);
}

/// A run that fails at its initialization brings each role that has a lane
/// in a stage to its safe state: a role with no initialization, and a role
/// whose initialization completed. The role whose initialization failed runs
/// its safe state once.
#[tokio::test(start_paused = true)]
async fn a_run_that_fails_at_its_initialization_runs_the_safe_state_of_each_role_with_a_lane() {
    // The look of alpha fails at once, and each call of `home` takes 3 s: the
    // initialization of beta ends at 3 s.
    let mut value = a_look_beside_rests_then_rests();
    value["initialization"] = json!({ "alpha": look("warm"), "beta": rest("ready") });
    let plan = plan(&value, Attendance::Unattended);
    let host = ScriptedHost::new()
        .answer("find", vec![Answer::failing("unreachable")])
        .answer("home", vec![Answer::after(3, json!({ "at_home": true }))]);
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Failed, "{result:#?}");
    assert_eq!(
        safe_states_of(&host),
        [
            sent_at("alpha", 0.0),
            sent_at("beta", 3.0),
            sent_at("delta", 3.0),
            sent_at("gamma", 3.0),
        ]
    );
    assert_eq!(
        homes_of(&host, 1),
        [sent_at("beta", 0.0)],
        "no stage starts"
    );
}

/// A role waits, at no step, until the first stage that has its lane: the
/// result of a run that ends before that stage gives the lane of the role as
/// waiting, also when the role ran an initialization.
#[tokio::test(start_paused = true)]
async fn a_role_waits_at_no_step_until_the_first_stage_that_has_its_lane() {
    let mut value = staged(&[&[("alpha", rest("first"))], &[("beta", rest("second"))]]);
    value["initialization"] = json!({ "beta": rest("warm") });
    let plan = plan(&value, Attendance::Unattended);
    // The initialization of beta is at home, then the rest of alpha fails.
    let host = ScriptedHost::new().answer(
        "home",
        vec![
            Answer::now(json!({ "at_home": true })),
            Answer::failing("unreachable"),
        ],
    );
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Failed, "{result:#?}");
    let lanes: Vec<(&str, LaneState, Option<&str>)> = result
        .lanes
        .iter()
        .map(|lane| (lane.role.as_str(), lane.state, lane.step.as_deref()))
        .collect();
    assert_eq!(
        lanes,
        [
            ("alpha", LaneState::Failed, Some("alpha.first")),
            ("beta", LaneState::Waiting, None),
        ]
    );
}

/// A stop of the clock fails the steps that run. For a role with no lane in
/// the stage that runs it is an incident at once, and the lane of that role
/// in a later stage does not meet it.
#[tokio::test(start_paused = true)]
async fn a_stopped_clock_is_no_fault_of_the_later_lane_of_a_role_with_no_lane_in_the_stage() {
    // Alpha rests for 10 s in the first stage, and the clock stops at 2 s.
    // The resume at 20 s runs the rest again, then beta rests in the second
    // stage. The abort at 200 s ends a run that a second suspension holds.
    let value = staged(&[&[("alpha", rest("first"))], &[("beta", rest("second"))]]);
    let plan = plan(&value, Attendance::Attended);
    let at_home = json!({ "at_home": true });
    let host = ScriptedHost::new().answer(
        "home",
        vec![
            Answer::after(10, at_home.clone()),
            Answer::now(at_home.clone()),
            Answer::now(at_home),
        ],
    );
    let (reply, resumed) = oneshot::channel();
    let commands = vec![
        (2, clock_stopped("alpha")),
        (2, clock_stopped("beta")),
        (20, RunCommand::Resume { reply }),
        (200, RunCommand::Abort),
    ];
    let (result, _) = run(&plan, &host, commands).await;
    assert_eq!(resumed.await.unwrap(), Ok(()));
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    assert_eq!(
        count_of(&host, EventKind::LaneSuspends),
        1,
        "the lane of beta does not suspend"
    );
    let mut incidents: Vec<(String, &str, &str)> = result
        .incidents
        .iter()
        .map(|incident| {
            (
                incident.lane.to_string(),
                incident.step.as_str(),
                incident.failure_kind.as_str(),
            )
        })
        .collect();
    incidents.sort();
    assert_eq!(
        incidents,
        [
            ("alpha".to_owned(), "alpha.first", "clock_stopped"),
            ("beta".to_owned(), "", "clock_stopped"),
        ]
    );
}

/// A run is suspended while the initialization of one role is, also once the
/// initialization of another role completed: a resume runs the failed step
/// again and the run goes on to its stage.
#[tokio::test(start_paused = true)]
async fn a_run_suspends_at_an_initialization_once_that_of_another_role_completed() {
    let mut value = staged(&[&[("alpha", rest("first")), ("beta", rest("second"))]]);
    value["initialization"] = json!({ "alpha": look("warm"), "beta": rest("ready") });
    let plan = plan(&value, Attendance::Attended);
    // The initialization of beta ends at once. The look of alpha fails after
    // 2 s, and the resume at 20 s runs it again.
    let fails_after_2_s = Answer {
        after: Duration::from_secs(2),
        ..Answer::failing("unreachable")
    };
    let host = ScriptedHost::new()
        .answer("find", vec![fails_after_2_s, Answer::now(found())])
        .answer("home", vec![Answer::now(json!({ "at_home": true }))]);
    let (reply, resumed) = oneshot::channel();
    let commands = vec![(20, RunCommand::Resume { reply }), (200, RunCommand::Abort)];
    let (result, _) = run(&plan, &host, commands).await;
    assert_eq!(resumed.await.unwrap(), Ok(()));
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    assert_eq!(count_of(&host, EventKind::RunSuspends), 1);
    assert_eq!(host.calls_of("find").len(), 2, "the failed look runs again");
}

/// An initialization that completed is a tree that ended: a stop of the
/// clock while the initialization of another role runs is an incident of the
/// role at once, at the last step of its initialization, and its lane of the
/// first stage does not meet it.
#[tokio::test(start_paused = true)]
async fn a_stopped_clock_is_no_fault_of_the_lane_of_a_role_whose_initialization_completed() {
    // The initialization of beta ends at once and that of alpha takes 10 s.
    // The clock stops at 2 s, and the resume at 20 s runs the look of alpha
    // again. Then each role rests in the stage. The abort at 200 s ends a
    // run that a second suspension holds.
    let mut value = staged(&[&[("alpha", rest("first")), ("beta", rest("second"))]]);
    value["initialization"] = json!({ "alpha": look("warm"), "beta": rest("ready") });
    let plan = plan(&value, Attendance::Attended);
    let host = ScriptedHost::new()
        .answer(
            "find",
            vec![Answer::after(10, found()), Answer::now(found())],
        )
        .answer("home", vec![Answer::now(json!({ "at_home": true }))]);
    let (reply, resumed) = oneshot::channel();
    let commands = vec![
        (2, clock_stopped("alpha")),
        (2, clock_stopped("beta")),
        (20, RunCommand::Resume { reply }),
        (200, RunCommand::Abort),
    ];
    let (result, _) = run(&plan, &host, commands).await;
    assert_eq!(resumed.await.unwrap(), Ok(()));
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    assert_eq!(
        count_of(&host, EventKind::LaneSuspends),
        1,
        "the lane of beta does not suspend"
    );
    let mut incidents: Vec<(String, &str, &str)> = result
        .incidents
        .iter()
        .map(|incident| {
            (
                incident.lane.to_string(),
                incident.step.as_str(),
                incident.failure_kind.as_str(),
            )
        })
        .collect();
    incidents.sort();
    assert_eq!(
        incidents,
        [
            ("alpha".to_owned(), "alpha.warm", "clock_stopped"),
            ("beta".to_owned(), "beta.ready", "clock_stopped"),
        ]
    );
}

/// An alert of a robot waits for the lane of its role: when the role has no
/// lane in the stage that runs, its lane of a later stage meets the alert at
/// its first step.
#[tokio::test(start_paused = true)]
async fn an_alert_of_a_role_with_no_lane_in_the_stage_fails_its_lane_of_a_later_stage() {
    // Alpha rests for 2 s in the first stage, and the alert of the robot of
    // beta comes at 1 s.
    let value = staged(&[&[("alpha", rest("first"))], &[("beta", rest("second"))]]);
    let plan = plan(&value, Attendance::Unattended);
    let host =
        ScriptedHost::new().answer("home", vec![Answer::after(2, json!({ "at_home": true }))]);
    let (result, _) = run(&plan, &host, vec![(1, hot_gripper_of("beta"))]).await;
    assert_eq!(result.ending, Ending::Failed, "{result:#?}");
    let failed = result.failed.as_ref().expect("a failed step");
    assert_eq!(
        (failed.step.as_str(), failed.failure_kind.as_str()),
        ("beta.second", "alert")
    );
    assert_eq!(lanes_ended(&host), ["alpha", "beta"]);
}

/// A workflow of two stages of alpha. The lane of the first stage reads
/// `target`, which finds no block, for its `if`, and ends there, at no wait
/// and no call. The lane of the second stage is the rest `second`.
fn a_read_then_a_rest() -> Json {
    let maybe = json!({ "id": "maybe", "if": "target.found", "then": rest("never") });
    let mut value = staged(&[&[("alpha", maybe)], &[("alpha", rest("second"))]]);
    value["observations"] = json!({
        "target": { "member": "arm.find", "role": "alpha", "args": { "description": "block" } },
    });
    value
}

/// The answer of a `find` that finds no block.
fn no_block() -> Json {
    let mut absent = found();
    absent["found"] = json!(false);
    absent
}

/// The lanes of each suspension of the run, each with its step.
fn suspended_lanes(phases: &[Phase]) -> Vec<Vec<(String, String)>> {
    phases
        .iter()
        .filter_map(|phase| match phase {
            Phase::Suspended(suspension) => Some(
                suspension
                    .lanes
                    .iter()
                    .map(|lane| (lane.role.to_string(), lane.step.clone()))
                    .collect(),
            ),
            _ => None,
        })
        .collect()
}

/// A lane can end in the poll that resumes it, before the commands of the
/// run read the change of its state. The run is then running, not suspended,
/// while the next stage runs.
#[tokio::test(start_paused = true)]
async fn a_run_whose_stage_ends_at_its_resume_is_running_in_the_next_stage() {
    // The lane of the first stage reads `target` up to 5 s. The alert of its
    // robot comes at 2 s, so the lane suspends at its end, and the resume at
    // 20 s ends it at once. Alpha then rests for 2 s in the second stage.
    let plan = plan(&a_read_then_a_rest(), Attendance::Attended);
    let host = ScriptedHost::new()
        .answer("find", vec![Answer::after(5, no_block())])
        .answer("home", vec![Answer::after(2, json!({ "at_home": true }))]);
    let (reply, resumed) = oneshot::channel();
    let commands = vec![
        (2, hot_gripper_of("alpha")),
        (20, RunCommand::Resume { reply }),
    ];
    let (result, phases) = run(&plan, &host, commands).await;
    assert_eq!(resumed.await.unwrap(), Ok(()));
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    assert_eq!(
        suspended_lanes(&phases),
        [[("alpha".to_owned(), "alpha.maybe".to_owned())]]
    );
    let after_the_suspension = phases
        .iter()
        .skip_while(|phase| !matches!(phase, Phase::Suspended(_)))
        .nth(1);
    assert!(
        matches!(after_the_suspension, Some(Phase::Running)),
        "the second stage runs in a run that is running: {phases:?}"
    );
    let rests = host.calls_of("home");
    assert_eq!(rests.len(), 1, "{rests:?}");
    assert!(rests[0].at_s >= 20.0, "{rests:?}");
}

/// A suspension asked while the lanes of a stage are at no wait and no call,
/// and that they end without, holds the next stage: its lane parks at its
/// first step, and runs it after the resume.
#[tokio::test(start_paused = true)]
async fn a_suspension_that_the_lanes_of_a_stage_did_not_serve_parks_the_lanes_of_the_next_stage() {
    // The lane of the first stage reads `target` up to 5 s and ends there.
    // The run asks it to suspend at 2 s.
    let plan = plan(&a_read_then_a_rest(), Attendance::Attended);
    let host = ScriptedHost::new()
        .answer("find", vec![Answer::after(5, no_block())])
        .answer("home", vec![Answer::now(json!({ "at_home": true }))]);
    let (reply, resumed) = oneshot::channel();
    let commands = vec![(2, RunCommand::Suspend), (60, RunCommand::Resume { reply })];
    let (result, phases) = run(&plan, &host, commands).await;
    assert_eq!(resumed.await.unwrap(), Ok(()));
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    assert_eq!(
        suspended_lanes(&phases),
        [[("alpha".to_owned(), "alpha.second".to_owned())]]
    );
    assert_eq!(lanes_ended(&host), ["alpha", "alpha"]);
    let rests = host.calls_of("home");
    assert_eq!(rests.len(), 1, "{rests:?}");
    assert!(
        rests[0].at_s >= 60.0,
        "the rest waits for the resume: {rests:?}"
    );
}

/// A suspension that a run served is not owed again: after the resume, the
/// lanes of the next stage run with no new suspension.
#[tokio::test(start_paused = true)]
async fn a_suspension_that_a_stage_served_does_not_park_the_lanes_of_the_next_stage() {
    // Alpha rests for 10 s in the first stage, and the run asks it to
    // suspend at 2 s. The resume at 20 s runs the rest again, then alpha
    // rests in the second stage.
    let value = staged(&[&[("alpha", rest("first"))], &[("alpha", rest("second"))]]);
    let plan = plan(&value, Attendance::Attended);
    let at_home = json!({ "at_home": true });
    let host = ScriptedHost::new().answer(
        "home",
        vec![
            Answer::after(10, at_home.clone()),
            Answer::now(at_home.clone()),
            Answer::now(at_home),
        ],
    );
    let (reply, resumed) = oneshot::channel();
    let commands = vec![
        (2, RunCommand::Suspend),
        (20, RunCommand::Resume { reply }),
        (200, RunCommand::Abort),
    ];
    let (result, phases) = run(&plan, &host, commands).await;
    assert_eq!(resumed.await.unwrap(), Ok(()));
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    assert_eq!(
        suspended_lanes(&phases),
        [[("alpha".to_owned(), "alpha.first".to_owned())]]
    );
}

/// A step with `retry` calls again after a failure of the kind
/// `attempt_failed`, `not_found` or `timeout`, within its bound.
#[tokio::test(start_paused = true)]
async fn a_call_that_fails_with_a_kind_that_passes_goes_again_while_its_retries_last() {
    for kind in ["attempt_failed", "not_found", "timeout"] {
        let mut look = rest("look");
        look["retry"] = json!(2);
        let plan = plan(&staged(&[&[("alpha", look)]]), Attendance::Unattended);
        let host = ScriptedHost::new().answer(
            "home",
            vec![
                Answer::failing(kind),
                Answer::failing(kind),
                Answer::now(json!({ "at_home": true })),
            ],
        );
        let (result, _) = run(&plan, &host, Vec::new()).await;
        assert_eq!(result.ending, Ending::Completed, "{kind}: {result:#?}");
        assert_eq!(host.calls_of("home").len(), 3, "{kind}");
    }
}

/// The retries of a step last only as long as its bound: a call that fails
/// again and again is sent again until the bound of its step passes, and the
/// step then fails with `timeout`.
#[tokio::test(start_paused = true)]
async fn the_retries_of_a_step_end_at_its_bound() {
    // Each call fails `not_found` after 2 s, and the step has 5 s: the
    // calls go at 0 s, 2 s and 4 s, and the bound passes during the third.
    let mut look = rest("look");
    look["retry"] = json!(10);
    look["timeout_s"] = json!(5);
    let plan = plan(&staged(&[&[("alpha", look)]]), Attendance::Unattended);
    let not_found = Answer {
        after: Duration::from_secs(2),
        ..Answer::failing("not_found")
    };
    let host = ScriptedHost::new().answer("home", vec![not_found]);
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Failed, "{result:#?}");
    let failed = result.failed.as_ref().expect("a failed step");
    assert_eq!(
        (failed.step.as_str(), failed.failure_kind.as_str()),
        ("alpha.look", "timeout")
    );
    let sent: Vec<f64> = host.calls_of("home").iter().map(|sent| sent.at_s).collect();
    assert_eq!(sent, [0.0, 2.0, 4.0]);
}

/// In a pass of a loop, the failure of a step goes to the step around it,
/// which runs again with its `retry` when the failure is retryable. The bound
/// of a step ends its attempts for the steps around it also: a step with
/// `retry` does not run again a step whose bound passed, and it runs again a
/// step whose call the skill fails with `timeout`.
#[tokio::test(start_paused = true)]
async fn a_step_with_retry_does_not_run_again_a_step_whose_bound_passed() {
    let mut look = rest("look");
    look["timeout_s"] = json!(5);
    let twice = json!({ "id": "twice", "retry": 2, "sequence": [look] });
    let once = json!({ "id": "once", "timeout_s": 60, "repeat_until": "false", "max_iterations": 1, "body": twice });
    let plan = plan(&staged(&[&[("alpha", once)]]), Attendance::Unattended);

    // The call never ends, so the bound of `look` passes at 5 s and the
    // pass fails.
    let host = ScriptedHost::new().answer("home", vec![Answer::hangs()]);
    let (result, _) = run(&plan, &host, Vec::new()).await;
    let sent: Vec<f64> = host.calls_of("home").iter().map(|sent| sent.at_s).collect();
    assert_eq!(sent, [0.0], "{result:#?}");
    assert_eq!((result.loops[0].passes, result.loops[0].failed), (1, 1));

    // The skill fails the first call with `timeout`: `twice` runs again, and
    // the pass completes.
    let host = ScriptedHost::new().answer(
        "home",
        vec![
            Answer::failing("timeout"),
            Answer::now(json!({ "at_home": true })),
        ],
    );
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(host.calls_of("home").len(), 2, "{result:#?}");
    assert_eq!((result.loops[0].passes, result.loops[0].failed), (1, 0));
}

/// The place `find` gives for the block after a failed grab pushed it.
const PUSHED_TO: [f64; 3] = [0.35, 0.05, 0.1];

/// The answer of `find` for the block at [`PUSHED_TO`].
fn found_where_it_was_pushed() -> Json {
    let mut seen = found();
    seen["item_point"]["position"] = json!(PUSHED_TO);
    seen
}

/// The lane of `alpha` looks for the block, then grabs it, in the sequence
/// `pick` with `retry`. The reach assumption of the workflow reads `find`
/// before the lane starts, so the first answer of `find` is for it.
fn a_pick_with_retry(retry: u32, attendance: Attendance) -> Plan {
    let mut pick = find_then_grab(grab(0, "grabbed.success"));
    pick["retry"] = json!(retry);
    plan(&one_arm("alpha", pick, home()), attendance)
}

/// The position each grab of `host` went to, in the order of the calls.
fn grab_positions(host: &ScriptedHost) -> Vec<Json> {
    host.calls_of("grab")
        .iter()
        .map(|sent| sent.request["target"]["position"].clone())
        .collect()
}

fn grabbed() -> Answer {
    Answer::now(json!({ "success": true, "item_id": "b1" }))
}

/// A `sequence` with `retry` runs again from its first step after a
/// retryable failure of one of its steps, and each `as` of it takes the
/// result of the new attempt: the grab that goes again goes to the place
/// that the new look gives, not to the place of the look before the failure.
#[tokio::test(start_paused = true)]
async fn a_sequence_with_retry_runs_again_from_its_first_step_with_the_result_of_the_new_look() {
    for kind in ["attempt_failed", "not_found", "timeout"] {
        let plan = a_pick_with_retry(1, Attendance::Unattended);
        let host = arm()
            .answer(
                "find",
                vec![
                    Answer::now(found()),
                    Answer::now(found()),
                    Answer::now(found_where_it_was_pushed()),
                ],
            )
            .answer("grab", vec![Answer::failing(kind), grabbed()]);
        let (result, _) = run(&plan, &host, Vec::new()).await;
        assert_eq!(result.ending, Ending::Completed, "{kind}: {result:#?}");
        assert_eq!(
            host.members(),
            ["find", "find", "grab", "find", "grab"],
            "{kind}: the sequence runs again from its look"
        );
        assert_eq!(
            grab_positions(&host),
            [json!([0.3, 0.0, 0.1]), json!(PUSHED_TO)],
            "{kind}: the second grab takes the point of the second look"
        );
        assert!(result.incidents.is_empty(), "{kind}: {result:#?}");
    }
}

/// A retryable failure of the first step of a `sequence` with `retry` runs
/// the sequence again also: a look that finds nothing goes again, and the
/// grab takes the point of the look that found the block.
#[tokio::test(start_paused = true)]
async fn a_sequence_with_retry_runs_again_after_a_failure_of_its_first_step() {
    let plan = a_pick_with_retry(1, Attendance::Unattended);
    let host = arm()
        .answer(
            "find",
            vec![
                Answer::now(found()),
                Answer::failing("not_found"),
                Answer::now(found_where_it_was_pushed()),
            ],
        )
        .answer("grab", vec![grabbed()]);
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    assert_eq!(host.members(), ["find", "find", "find", "grab"]);
    assert_eq!(grab_positions(&host), [json!(PUSHED_TO)]);
}

/// When the retries of a `sequence` are used up, the incident is at the
/// sequence, not at the step of it that failed last: an unattended run fails
/// there, and the resume of an attended run runs the sequence again from its
/// first step, so the grab after the resume takes the point of a new look.
#[tokio::test(start_paused = true)]
async fn a_sequence_whose_retries_are_used_up_is_an_incident_at_the_sequence() {
    let looks = vec![
        Answer::now(found()),
        Answer::now(found()),
        Answer::now(found()),
        Answer::now(found_where_it_was_pushed()),
    ];

    let plan = a_pick_with_retry(1, Attendance::Unattended);
    let host = arm()
        .answer("find", looks.clone())
        .answer("grab", vec![Answer::failing("attempt_failed")]);
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Failed, "{result:#?}");
    let failed = result.failed.as_ref().expect("a failed step");
    assert_eq!(
        (failed.step.as_str(), failed.failure_kind.as_str()),
        ("alpha.pick", "attempt_failed")
    );
    assert_eq!(
        host.members(),
        ["find", "find", "grab", "find", "grab", "home"]
    );

    let plan = a_pick_with_retry(1, Attendance::Attended);
    let host = arm().answer("find", looks).answer(
        "grab",
        vec![
            Answer::failing("attempt_failed"),
            Answer::failing("attempt_failed"),
            grabbed(),
        ],
    );
    let (reply, resumed) = oneshot::channel();
    let (result, _) = run(&plan, &host, vec![(60, RunCommand::Resume { reply })]).await;
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    assert_eq!(resumed.await.unwrap(), Ok(()));
    let steps: Vec<&str> = result
        .incidents
        .iter()
        .map(|incident| incident.step.as_str())
        .collect();
    assert_eq!(steps, ["alpha.pick"]);
    assert_eq!(
        grab_positions(&host),
        [
            json!([0.3, 0.0, 0.1]),
            json!([0.3, 0.0, 0.1]),
            json!(PUSHED_TO)
        ],
        "the grab after the resume takes the point of the look after the resume"
    );
}

/// A failure that is not retryable does not run a `sequence` with `retry`
/// again, and the incident is at the step that failed: a kind that passes
/// with no retry, a kind that no table names, and the passed bound of the
/// step.
#[tokio::test(start_paused = true)]
async fn a_sequence_with_retry_does_not_run_again_after_a_failure_that_is_not_retryable() {
    let ends = [
        (Answer::failing("unreachable"), "unreachable"),
        (Answer::failing("start_in_collision"), "start_in_collision"),
        (Answer::hangs(), "timeout"),
    ];
    for (end, kind) in ends {
        let plan = a_pick_with_retry(3, Attendance::Unattended);
        let host = arm().answer("grab", vec![end]);
        let (result, _) = run(&plan, &host, Vec::new()).await;
        assert_eq!(result.ending, Ending::Failed, "{kind}: {result:#?}");
        let failed = result.failed.as_ref().expect("a failed step");
        assert_eq!(
            (failed.step.as_str(), failed.failure_kind.as_str()),
            ("alpha.grab", kind)
        );
        assert_eq!(host.calls_of("grab").len(), 1, "{kind}");
    }
}

/// A step with no `retry` calls once: a failure of a kind that passes ends
/// it.
#[tokio::test(start_paused = true)]
async fn a_step_with_no_retry_calls_once() {
    let plan = plan(
        &staged(&[&[("alpha", rest("look"))]]),
        Attendance::Unattended,
    );
    let host = ScriptedHost::new().answer("home", vec![Answer::failing("not_found")]);
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Failed, "{result:#?}");
    assert_eq!(host.calls_of("home").len(), 1);
}

/// The events of the stages of a run (`stage_starts`, `stage_ends` and
/// `stage_skipped`), each with its kind, its stage and its failure kind, in
/// order.
fn stage_events(host: &ScriptedHost) -> Vec<(EventKind, String, String)> {
    host.events
        .lock()
        .unwrap()
        .iter()
        .filter(|event| event.kind.is_of_a_stage())
        .map(|event| (event.kind, event.step.clone(), event.failure_kind.clone()))
        .collect()
}

fn stage_event(kind: EventKind, stage: &str, failure_kind: &str) -> (EventKind, String, String) {
    (kind, stage.to_owned(), failure_kind.to_owned())
}

/// The relay of [`staged`] of the three stages `stage_0`, `stage_1` and
/// `stage_2`, each a rest of `alpha` (`rest_0`, `rest_1` and `rest_2`),
/// with the safe state [`home`].
fn three_stages() -> Json {
    let mut value = staged(&[
        &[("alpha", rest("rest_0"))],
        &[("alpha", rest("rest_1"))],
        &[("alpha", rest("rest_2"))],
    ]);
    value["safe_state"] = json!({ "alpha": home() });
    value
}

/// The answer of get_state of item_manipulation:v1 for the grippers `left`
/// and `right`, of which those of `holding` hold an item.
fn gripper_state(holding: [bool; 2]) -> Json {
    json!({
        "current_action": "",
        "gripper_names": ["left", "right"],
        "holding": holding,
        "held_item_ids": holding.map(|held| if held { "b1" } else { "" }),
        "gripper_openings": [0.0, 0.0],
    })
}

/// A host that answers each call of the reset at once, with no gripper
/// that holds an item, and each `home` with `homes`.
fn with_a_reset(homes: Vec<Answer>) -> ScriptedHost {
    ScriptedHost::new()
        .answer("home", homes)
        .answer(
            "get_state",
            vec![Answer::now(gripper_state([false, false]))],
        )
        .answer("move_to_ready", vec![Answer::now(json!({}))])
        .answer("forget", vec![Answer::now(json!({ "item_ids": [] }))])
}

fn at_home() -> Answer {
    Answer::now(json!({ "at_home": true }))
}

/// The members of the reset, in the order the director calls them.
const THE_RESET: [&str; 3] = ["get_state", "move_to_ready", "forget"];

#[tokio::test(start_paused = true)]
async fn each_stage_starts_and_ends_with_its_id_and_its_label_and_a_failed_stage_names_its_failure()
{
    let plan = plan(&three_stages(), Attendance::Unattended);
    let host = ScriptedHost::new().answer("home", vec![at_home()]);
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    let expected: Vec<_> = ["stage_0", "stage_1", "stage_2"]
        .into_iter()
        .flat_map(|stage| {
            [
                stage_event(EventKind::StageStarts, stage, ""),
                stage_event(EventKind::StageEnds, stage, ""),
            ]
        })
        .collect();
    assert_eq!(stage_events(&host), expected);
    let events = host.events.lock().unwrap().clone();
    let starts = &events[events
        .iter()
        .position(|event| event.kind == EventKind::StageStarts)
        .unwrap()];
    assert_eq!(starts.role, "", "an event of a stage names no role");
    assert_eq!(starts.message, "Do part 0");
    assert_eq!(
        starts.details,
        json!({ "id": "stage_0", "label": "Do part 0" })
    );
    let kinds: Vec<EventKind> = events.iter().map(|event| event.kind).collect();
    let actions_start = kinds
        .iter()
        .position(|kind| *kind == EventKind::ActionsStart);
    let first_stage = kinds
        .iter()
        .position(|kind| *kind == EventKind::StageStarts);
    let first_step = kinds.iter().position(|kind| *kind == EventKind::StepStarts);
    assert!(
        actions_start < first_stage && first_stage < first_step,
        "{kinds:?}"
    );

    // The rest of stage_1 fails: the stage ends with its failure kind, and
    // no later stage starts.
    let host = ScriptedHost::new().answer(
        "home",
        vec![at_home(), Answer::failing("unreachable"), at_home()],
    );
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Failed, "{result:#?}");
    assert_eq!(
        stage_events(&host),
        [
            stage_event(EventKind::StageStarts, "stage_0", ""),
            stage_event(EventKind::StageEnds, "stage_0", ""),
            stage_event(EventKind::StageStarts, "stage_1", ""),
            stage_event(EventKind::StageEnds, "stage_1", "unreachable"),
        ]
    );
}

#[tokio::test(start_paused = true)]
async fn a_run_with_no_start_stage_resets_no_robot() {
    // The host scripts no call of the reset: a call of one would panic.
    let plan = plan_with_a_reset(&three_stages(), Attendance::Attended, None);
    assert_eq!(
        plan.reset.get_state.len(),
        1,
        "the robot has the contracts of the reset"
    );
    let host = ScriptedHost::new().answer("home", vec![at_home()]);
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    assert_eq!(host.members(), ["home", "home", "home"]);
}

#[tokio::test(start_paused = true)]
async fn a_run_with_a_start_stage_resets_its_robots_then_skips_the_earlier_stages() {
    let plan = plan_with_a_reset(&three_stages(), Attendance::Attended, Some("stage_1"));
    let host = with_a_reset(vec![at_home()]);
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    assert_eq!(
        host.members(),
        ["get_state", "move_to_ready", "forget", "home", "home"]
    );
    assert_eq!(
        host.calls_of("move_to_ready")[0].request,
        json!({ "duration_s": 0.0 }),
        "the arms go to ready as fast as the robot can"
    );
    assert_eq!(
        homes_of(&host, 1)
            .into_iter()
            .map(|(role, ..)| role)
            .collect::<Vec<_>>(),
        ["alpha", "alpha"],
        "the rests of stage_1 and stage_2 alone run"
    );
    assert_eq!(
        stage_events(&host),
        [
            stage_event(EventKind::StageSkipped, "stage_0", ""),
            stage_event(EventKind::StageStarts, "stage_1", ""),
            stage_event(EventKind::StageEnds, "stage_1", ""),
            stage_event(EventKind::StageStarts, "stage_2", ""),
            stage_event(EventKind::StageEnds, "stage_2", ""),
        ]
    );
    let kinds: Vec<EventKind> = host
        .event_kinds()
        .into_iter()
        .map(|(kind, _)| kind)
        .collect();
    let actions_start = kinds
        .iter()
        .position(|kind| *kind == EventKind::ActionsStart);
    let skipped = kinds
        .iter()
        .position(|kind| *kind == EventKind::StageSkipped);
    assert!(actions_start < skipped, "{kinds:?}");
}

#[tokio::test(start_paused = true)]
async fn a_held_item_refuses_a_run_with_a_start_stage_with_no_move_and_no_forget() {
    let plan = plan_with_a_reset(&three_stages(), Attendance::Attended, Some("stage_1"));
    let host = with_a_reset(vec![at_home()])
        .answer("get_state", vec![Answer::now(gripper_state([true, false]))]);
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Refused, "{result:#?}");
    let refusal = result.refusal.expect("a refusal");
    assert_eq!(refusal.cause, RefusalCause::Reset);
    assert_eq!(
        refusal.message,
        "the reset of the robots before the stage `stage_1` did not complete"
    );
    assert_eq!(refusal.errors.len(), 1);
    assert_eq!(refusal.errors[0].at, "alpha");
    assert!(
        refusal.errors[0]
            .message
            .starts_with("`alpha` holds an item in its gripper `left`, as get_state of `alpha_brain` says; the director calls no move and no forget"),
        "{}",
        refusal.errors[0].message
    );
    assert_eq!(host.members(), ["get_state"]);
    assert!(stage_events(&host).is_empty(), "no stage starts");
    assert!(host.leases.lock().unwrap().is_empty());
}

#[tokio::test(start_paused = true)]
async fn a_failed_call_of_the_reset_refuses_the_run_and_names_the_call() {
    let plan = plan_with_a_reset(&three_stages(), Attendance::Attended, Some("stage_2"));
    let host =
        with_a_reset(vec![at_home()]).answer("move_to_ready", vec![Answer::failing("unreachable")]);
    let (result, _) = run(&plan, &host, Vec::new()).await;
    assert_eq!(result.ending, Ending::Refused, "{result:#?}");
    let refusal = result.refusal.expect("a refusal");
    assert_eq!(refusal.cause, RefusalCause::Reset);
    assert_eq!(
        refusal.errors[0].message,
        "the reset call `postures:v1.move_to_ready` on `alpha_brain` of `alpha` failed with unreachable: scripted unreachable"
    );
    assert_eq!(
        host.members(),
        ["get_state", "move_to_ready"],
        "no forget after a failed move"
    );
}

/// An alert that comes while the reset reads the grippers refuses the moves:
/// the run with a start stage is refused, and a jump stays suspended.
#[tokio::test(start_paused = true)]
async fn an_alert_that_comes_during_the_reset_refuses_the_moves() {
    let alert = "an alert of severity 2 or 3 stands on `alpha`: gripper_left (overheat)";
    let plan = plan_with_a_reset(&three_stages(), Attendance::Attended, Some("stage_1"));
    let host = with_a_reset(vec![at_home()]).answer(
        "get_state",
        vec![Answer::after(2, gripper_state([false, false]))],
    );
    let alerts = standing_on_alpha(&["gripper_left (overheat)"]);
    let (result, _) = run(&plan, &host, vec![(1, alerts)]).await;
    assert_eq!(result.ending, Ending::Refused, "{result:#?}");
    let refusal = result.refusal.expect("a refusal");
    assert_eq!(refusal.cause, RefusalCause::Reset);
    assert_eq!(
        refusal.errors[0].message,
        format!("{alert}; run again once it clears")
    );
    assert_eq!(host.members(), ["get_state"]);

    let plan = plan_with_a_reset(&three_stages(), Attendance::Attended, None);
    let host = with_a_reset(vec![Answer::failing("unreachable"), at_home()]).answer(
        "get_state",
        vec![Answer::after(2, gripper_state([false, false]))],
    );
    let (jump, jumped) = jump_to("stage_1");
    let alerts = standing_on_alpha(&["gripper_left (overheat)"]);
    let commands = vec![(60, jump), (61, alerts), (120, RunCommand::Abort)];
    let (result, _) = run(&plan, &host, commands).await;
    let Err(JumpRefusal::Check(refusal)) = jumped.await.unwrap() else {
        panic!("the jump is refused");
    };
    assert_eq!(refusal.message, format!("{alert}; jump once it clears"));
    assert_eq!(result.ending, Ending::Aborted, "{result:#?}");
    assert_eq!(host.members(), ["home", "home", "get_state"]);
}

/// A host with a reset whose `move_to_ready` answers after 5 s, so that a
/// command meets it, and each `home` answers `homes`.
fn with_a_slow_move(homes: Vec<Answer>) -> ScriptedHost {
    with_a_reset(homes).answer("move_to_ready", vec![Answer::after(5, json!({}))])
}

/// An alert of severity 2 that comes during a move of the reset before the
/// start stage cancels the move and refuses the run, with no forget; the
/// fault, which no lane met, is an incident of the run.
#[tokio::test(start_paused = true)]
async fn a_fault_during_a_move_of_the_reset_cancels_it_and_refuses_the_run() {
    let plan = plan_with_a_reset(&three_stages(), Attendance::Attended, Some("stage_1"));
    let host = with_a_slow_move(vec![at_home()]);
    let (result, _) = run(&plan, &host, vec![(1, hot_gripper())]).await;
    assert_eq!(result.ending, Ending::Refused, "{result:#?}");
    let refusal = result.refusal.expect("a refusal");
    assert_eq!(refusal.cause, RefusalCause::Reset);
    assert_eq!(
        refusal.errors[0].message,
        "a fault of `alpha` stops the reset of the robots, alert: the left gripper is hot; run again once it clears"
    );
    assert_eq!(host.members(), ["get_state", "move_to_ready"]);
    assert!(
        host.calls_of("move_to_ready")[0].cancelled,
        "the move stops"
    );
    assert_eq!(result.incidents.len(), 1, "{:#?}", result.incidents);
}

/// A stop of the simulation clock during a move of the reset of a jump
/// cancels the move and refuses the jump: the run stays suspended.
#[tokio::test(start_paused = true)]
async fn a_stopped_clock_during_the_reset_of_a_jump_refuses_it() {
    let plan = plan_with_a_reset(&three_stages(), Attendance::Attended, None);
    let host = with_a_slow_move(vec![Answer::failing("unreachable"), at_home()]);
    let (jump, jumped) = jump_to("stage_1");
    let commands = vec![
        (60, jump),
        (61, clock_stopped("alpha")),
        (120, RunCommand::Abort),
    ];
    let (result, _) = run(&plan, &host, commands).await;
    let Err(JumpRefusal::Check(refusal)) = jumped.await.unwrap() else {
        panic!("the jump is refused");
    };
    assert_eq!(refusal.at, "alpha");
    assert_eq!(
        refusal.message,
        "a fault of `alpha` stops the reset of the robots, clock_stopped: the simulation clock gave no tick for 10 s of wall time; jump once it clears"
    );
    assert_eq!(
        host.members(),
        ["home", "home", "get_state", "move_to_ready"]
    );
    assert!(
        host.calls_of("move_to_ready")[0].cancelled,
        "the move stops"
    );
    assert_eq!(result.ending, Ending::Aborted, "{result:#?}");
}

/// A stop of the simulation clock that comes while a jump closes the leases
/// refuses its reset before any call of it.
#[tokio::test(start_paused = true)]
async fn a_stopped_clock_while_a_jump_closes_the_leases_refuses_its_reset() {
    let plan = plan_with_a_reset(&three_stages(), Attendance::Attended, None);
    let host = with_a_reset(vec![Answer::failing("unreachable"), at_home()])
        .closes_leases_after(Duration::from_secs(5));
    let (jump, jumped) = jump_to("stage_1");
    let commands = vec![
        (60, jump),
        (61, clock_stopped("alpha")),
        (120, RunCommand::Abort),
    ];
    let (result, _) = run(&plan, &host, commands).await;
    let Err(JumpRefusal::Check(refusal)) = jumped.await.unwrap() else {
        panic!("the jump is refused");
    };
    assert!(
        refusal
            .message
            .starts_with("a fault of `alpha` stops the reset of the robots, clock_stopped"),
        "{}",
        refusal.message
    );
    assert!(
        !host
            .members()
            .iter()
            .any(|member| THE_RESET.contains(&member.as_str())),
        "{:?}",
        host.members()
    );
    assert_eq!(result.ending, Ending::Aborted, "{result:#?}");
}

/// A stop of the clock that refused a jump is an incident of the run, and
/// leaves no fault to the parked lane: the resume once the clock runs again
/// runs the run to its end.
#[tokio::test(start_paused = true)]
async fn a_clock_stop_that_refused_a_jump_leaves_no_fault_to_the_resume() {
    let plan = plan_with_a_reset(&three_stages(), Attendance::Attended, None);
    let host = with_a_slow_move(vec![Answer::failing("unreachable"), at_home()]);
    let (jump, jumped) = jump_to("stage_1");
    let (reply, resumed) = oneshot::channel();
    let commands = vec![
        (60, jump),
        (61, clock_stopped("alpha")),
        (90, RunCommand::Resume { reply }),
        (300, RunCommand::Abort),
    ];
    let (result, _) = run(&plan, &host, commands).await;
    assert!(matches!(jumped.await.unwrap(), Err(JumpRefusal::Check(_))));
    assert_eq!(resumed.await.unwrap(), Ok(()));
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    let kinds: Vec<&str> = result
        .incidents
        .iter()
        .map(|incident| incident.failure_kind.as_str())
        .collect();
    assert_eq!(kinds, ["unreachable", "clock_stopped"]);
}

/// An alert that stands once the moves of the reset ended refuses the
/// forget after them.
#[tokio::test(start_paused = true)]
async fn an_alert_that_stands_after_the_moves_refuses_the_forget() {
    let plan = plan_with_a_reset(&three_stages(), Attendance::Attended, Some("stage_1"));
    let host = with_a_slow_move(vec![at_home()]);
    let alerts = standing_on_alpha(&["gripper_left (overheat)"]);
    let (result, _) = run(&plan, &host, vec![(1, alerts)]).await;
    assert_eq!(result.ending, Ending::Refused, "{result:#?}");
    let refusal = result.refusal.expect("a refusal");
    assert_eq!(
        refusal.errors[0].message,
        "an alert of severity 2 or 3 stands on `alpha`: gripper_left (overheat); run again once it clears"
    );
    assert_eq!(host.members(), ["get_state", "move_to_ready"]);
    assert!(
        !host.calls_of("move_to_ready")[0].cancelled,
        "the move ends"
    );
}

/// The run runs while it resets its robots before its start stage. A
/// suspend then lets the reset go on, and the lane of the start stage
/// suspends before its first call.
#[tokio::test(start_paused = true)]
async fn a_suspend_during_the_reset_before_the_start_stage_suspends_the_run_at_its_first_call() {
    let plan = plan_with_a_reset(&three_stages(), Attendance::Attended, Some("stage_1"));
    let host = with_a_slow_move(vec![at_home()]);
    let commands = vec![(1, RunCommand::Suspend), (60, RunCommand::Abort)];
    let (result, phases) = run(&plan, &host, commands).await;
    assert!(
        matches!(phases.first(), Some(Phase::Running)),
        "the run runs during the reset: {phases:#?}"
    );
    assert!(
        phases
            .iter()
            .any(|phase| matches!(phase, Phase::Suspended(_))),
        "{phases:#?}"
    );
    assert_eq!(
        host.members(),
        ["get_state", "move_to_ready", "forget", "home"]
    );
    assert!(homes_of(&host, 1).is_empty(), "no rest runs");
    assert_eq!(
        safe_states_of(&host).len(),
        1,
        "the suspension runs the safe state"
    );
    assert_eq!(result.ending, Ending::Aborted, "{result:#?}");
}

/// A stop that the run has when its reset refuses ends the run as the stop
/// says. The abort comes with the last confirmation, so it waits in the
/// commands until the reset, which refuses at once on a contract whose
/// document did not read.
#[tokio::test(start_paused = true)]
async fn a_stop_that_comes_with_the_refusal_of_the_reset_ends_the_run_as_the_stop_says() {
    let mut value = three_stages();
    value["assumptions"] = json!({ "clear": { "says": "The table is clear" } });
    let mut plan = plan_with_a_reset(&value, Attendance::Attended, Some("stage_1"));
    plan.reset.unresolved.push(workflow_documents::Located {
        at: "alpha".to_owned(),
        message: "the document of postures:v1 did not read".to_owned(),
    });
    let host = with_a_reset(vec![at_home()]);
    let (commands_tx, commands) = mpsc::unbounded_channel();
    let (phase, mut phases) = watch::channel(Phase::Preparing);
    let base = ResultBase {
        result: crate::director::empty_result(),
    };
    let confirm_and_abort = async move {
        phases
            .wait_for(|phase| matches!(phase, Phase::Confirming(_)))
            .await
            .unwrap();
        let confirm = RunCommand::Confirm {
            assumption: name("clear"),
        };
        commands_tx.send(confirm).unwrap();
        commands_tx.send(RunCommand::Abort).unwrap();
        // The caller of the run stays until the run ends.
        commands_tx
    };
    let (result, _caller) = tokio::join!(
        drive(&plan, &host, base, commands, phase, host.now()),
        confirm_and_abort
    );
    assert_eq!(result.ending, Ending::Aborted, "{result:#?}");
    assert!(result.refusal.is_none(), "{result:#?}");
    assert!(host.members().is_empty(), "{:?}", host.members());
}

#[tokio::test(start_paused = true)]
async fn an_abort_or_a_halt_during_the_reset_ends_the_run_and_the_move_settles_first() {
    let plan = plan_with_a_reset(&three_stages(), Attendance::Attended, Some("stage_1"));
    let stops = [
        (RunCommand::Abort, Ending::Aborted),
        (
            RunCommand::Stop {
                halted: true,
                reason: "the stack is halted".to_owned(),
            },
            Ending::Halted,
        ),
    ];
    for (stop, ending) in stops {
        let host = with_a_reset(vec![at_home()]).answer("move_to_ready", vec![Answer::hangs()]);
        let (result, _) = run(&plan, &host, vec![(5, stop)]).await;
        assert_eq!(result.ending, ending, "{result:#?}");
        assert!(host.calls_of("move_to_ready")[0].cancelled, "{ending:?}");
        assert_eq!(host.members(), ["get_state", "move_to_ready"], "{ending:?}");
        assert!(stage_events(&host).is_empty(), "{ending:?}");
        assert!(result.duration.run_s < 10.0, "{:?}", result.duration);
    }
}

/// A move of the reset that its robot refuses with `halted`, or that another
/// client cancelled while the stack is halted, ends the run halted, as a halt
/// during the reset does, and the reset calls nothing more.
#[tokio::test(start_paused = true)]
async fn a_reset_move_refused_halted_or_cancelled_in_a_halt_ends_the_run_halted() {
    let plan = plan_with_a_reset(&three_stages(), Attendance::Attended, Some("stage_1"));
    let ends = [
        Answer::refusing("halted"),
        Answer::cancelled_by_another_client("the stack is halted"),
    ];
    for ended in ends {
        let host = with_a_reset(vec![at_home()])
            .answer("move_to_ready", vec![ended.clone()])
            .with_the_stack_halted();
        let (result, _) = run(&plan, &host, Vec::new()).await;
        assert_eq!(result.ending, Ending::Halted, "{ended:?}: {result:#?}");
        assert_eq!(result.refusal, None, "{ended:?}");
        assert_eq!(host.members(), ["get_state", "move_to_ready"], "{ended:?}");
        assert!(stage_events(&host).is_empty(), "{ended:?}");
    }
}

/// The jump of the run to `stage`, with its reply.
fn jump_to(stage: &str) -> (RunCommand, oneshot::Receiver<Result<(), JumpRefusal>>) {
    let (reply, answer) = oneshot::channel();
    let command = RunCommand::JumpToStage {
        stage: name(stage),
        reply,
    };
    (command, answer)
}

#[tokio::test(start_paused = true)]
async fn a_jump_back_resets_the_robots_and_runs_again_from_the_target_stage_with_no_second_safe_state()
 {
    // The rest of stage_1 fails and the lane suspends; the jump at 60 s goes
    // back to stage_0.
    let plan = plan_with_a_reset(&three_stages(), Attendance::Attended, None);
    let host = with_a_reset(vec![at_home(), Answer::failing("unreachable"), at_home()]);
    let (jump, jumped) = jump_to("stage_0");
    let (result, _) = run(&plan, &host, vec![(60, jump)]).await;
    assert_eq!(jumped.await.unwrap(), Ok(()));
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    assert_eq!(
        host.members(),
        [
            "home",
            "home",
            "home",
            "get_state",
            "move_to_ready",
            "forget",
            "home",
            "home",
            "home"
        ]
    );
    assert_eq!(
        safe_states_of(&host),
        [sent_at("alpha", 0.0)],
        "the safe state runs at the suspension alone"
    );
    assert_eq!(
        stage_events(&host),
        [
            stage_event(EventKind::StageStarts, "stage_0", ""),
            stage_event(EventKind::StageEnds, "stage_0", ""),
            stage_event(EventKind::StageStarts, "stage_1", ""),
            stage_event(EventKind::StageEnds, "stage_1", "run_suspended"),
            stage_event(EventKind::StageStarts, "stage_0", ""),
            stage_event(EventKind::StageEnds, "stage_0", ""),
            stage_event(EventKind::StageStarts, "stage_1", ""),
            stage_event(EventKind::StageEnds, "stage_1", ""),
            stage_event(EventKind::StageStarts, "stage_2", ""),
            stage_event(EventKind::StageEnds, "stage_2", ""),
        ]
    );
    assert_eq!(
        *host.leases.lock().unwrap(),
        [("alpha".to_owned(), true), ("alpha".to_owned(), false)],
        "the lease opens at the suspension and closes at the jump"
    );
    assert_eq!(result.incidents.len(), 1);
}

/// A suspend while a jump resets the robots suspends the target stage at its
/// first call: the jump goes, and its lanes park before the rest of
/// `stage_1`.
#[tokio::test(start_paused = true)]
async fn a_suspend_during_a_jump_suspends_the_stage_that_it_goes_to() {
    let plan = plan_with_a_reset(&three_stages(), Attendance::Attended, None);
    let host = with_a_reset(vec![Answer::failing("unreachable"), at_home()]).answer(
        "get_state",
        vec![Answer::after(2, gripper_state([false, false]))],
    );
    let (jump, jumped) = jump_to("stage_1");
    let commands = vec![
        (60, jump),
        (61, RunCommand::Suspend),
        (120, RunCommand::Abort),
    ];
    let (result, phases) = run(&plan, &host, commands).await;
    assert_eq!(jumped.await.unwrap(), Ok(()));
    assert_eq!(result.ending, Ending::Aborted, "{result:#?}");
    assert_eq!(
        host.members(),
        [
            "home",
            "home",
            "get_state",
            "move_to_ready",
            "forget",
            "home"
        ]
    );
    assert_eq!(
        homes_of(&host, 1).len(),
        1,
        "the lane of stage_1 parks before its rest"
    );
    assert_eq!(
        safe_states_of(&host),
        [sent_at("alpha", 0.0), sent_at("alpha", 62.0)],
        "each suspension runs the safe state"
    );
    let suspensions = phases
        .iter()
        .filter(|phase| matches!(phase, Phase::Suspended(_)))
        .count();
    assert_eq!(suspensions, 2, "{phases:#?}");
    assert_eq!(
        stage_events(&host),
        [
            stage_event(EventKind::StageStarts, "stage_0", ""),
            stage_event(EventKind::StageEnds, "stage_0", "run_suspended"),
            stage_event(EventKind::StageStarts, "stage_1", ""),
            stage_event(EventKind::StageEnds, "stage_1", ""),
        ],
        "the abort ends the suspended stage_1, with no failure kind"
    );
}

/// A suspend during a jump that a held item refuses leaves no suspension
/// owed: the resume after it runs `stage_0` again, and the stages after it
/// run to the end.
#[tokio::test(start_paused = true)]
async fn a_suspend_during_a_refused_jump_leaves_no_suspension_for_the_resume() {
    let plan = plan_with_a_reset(&three_stages(), Attendance::Attended, None);
    let host = with_a_reset(vec![Answer::failing("unreachable"), at_home(), at_home()]).answer(
        "get_state",
        vec![Answer::after(2, gripper_state([true, false]))],
    );
    let (jump, jumped) = jump_to("stage_1");
    let (reply, resumed) = oneshot::channel();
    let commands = vec![
        (60, jump),
        (61, RunCommand::Suspend),
        (90, RunCommand::Resume { reply }),
        (300, RunCommand::Abort),
    ];
    let (result, _) = run(&plan, &host, commands).await;
    assert!(matches!(jumped.await.unwrap(), Err(JumpRefusal::Check(_))));
    assert_eq!(resumed.await.unwrap(), Ok(()));
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
}

#[tokio::test(start_paused = true)]
async fn a_jump_forward_skips_the_stages_between() {
    let plan = plan_with_a_reset(&three_stages(), Attendance::Attended, None);
    let host = with_a_reset(vec![Answer::failing("unreachable"), at_home()]);
    let (jump, jumped) = jump_to("stage_2");
    let (result, _) = run(&plan, &host, vec![(60, jump)]).await;
    assert_eq!(jumped.await.unwrap(), Ok(()));
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    assert_eq!(
        host.members(),
        [
            "home",
            "home",
            "get_state",
            "move_to_ready",
            "forget",
            "home"
        ]
    );
    assert_eq!(
        stage_events(&host),
        [
            stage_event(EventKind::StageStarts, "stage_0", ""),
            stage_event(EventKind::StageEnds, "stage_0", "run_suspended"),
            stage_event(EventKind::StageSkipped, "stage_1", ""),
            stage_event(EventKind::StageStarts, "stage_2", ""),
            stage_event(EventKind::StageEnds, "stage_2", ""),
        ]
    );
}

#[tokio::test(start_paused = true)]
async fn a_held_item_refuses_a_jump_and_the_run_stays_suspended_with_its_lease_open() {
    let plan = plan_with_a_reset(&three_stages(), Attendance::Attended, None);
    let host = with_a_reset(vec![Answer::failing("unreachable"), at_home()]).answer(
        "get_state",
        vec![Answer::after(2, gripper_state([true, true]))],
    );
    let (jump, jumped) = jump_to("stage_1");
    let (result, phases) = run(&plan, &host, vec![(60, jump), (120, RunCommand::Abort)]).await;
    let Err(JumpRefusal::Check(refusal)) = jumped.await.unwrap() else {
        panic!("the jump is refused");
    };
    let states: Vec<&str> = phases
        .iter()
        .filter_map(|phase| match phase {
            Phase::Running => Some("running"),
            Phase::Suspended(_) => Some("suspended"),
            _ => None,
        })
        .collect();
    assert!(
        states
            .windows(3)
            .any(|states| states == ["suspended", "running", "suspended"]),
        "the run runs while the jump resets the robots: {states:?}"
    );
    assert_eq!(refusal.at, "alpha");
    assert!(
        refusal
            .message
            .starts_with("`alpha` holds an item in its grippers `left` and `right`"),
        "{}",
        refusal.message
    );
    assert_eq!(result.ending, Ending::Aborted, "{result:#?}");
    assert_eq!(host.members(), ["home", "home", "get_state"]);
    assert_eq!(
        *host.leases.lock().unwrap(),
        [
            ("alpha".to_owned(), true),
            ("alpha".to_owned(), false),
            ("alpha".to_owned(), true),
            ("alpha".to_owned(), false),
        ],
        "the refused jump opens the lease again, and the abort closes it"
    );
    let suspends = host.event_details(EventKind::RunSuspends);
    assert_eq!(suspends.len(), 2, "the refused jump suspends the run again");
    assert_eq!(suspends[1]["resume_refusal"]["at"], "alpha");
}

/// An abort while a jump closes the leases ends the jump and the run: no
/// stage starts after it, and no safe state runs again, also with no call of
/// the reset (the robot has none of its contracts).
#[tokio::test(start_paused = true)]
async fn an_abort_while_a_jump_closes_the_leases_ends_the_run_where_it_stands() {
    let plan = plan(&three_stages(), Attendance::Attended);
    let host = ScriptedHost::new()
        .answer("home", vec![Answer::failing("unreachable"), at_home()])
        .closes_leases_after(Duration::from_secs(5));
    let (jump, jumped) = jump_to("stage_1");
    let (result, _) = run(&plan, &host, vec![(60, jump), (62, RunCommand::Abort)]).await;
    assert!(
        jumped.await.is_err(),
        "a stop of the run gives the jump no reply"
    );
    assert_eq!(result.ending, Ending::Aborted, "{result:#?}");
    assert_eq!(homes_of(&host, 1).len(), 1, "no lane of stage_1 runs");
    assert_eq!(safe_states_of(&host), [sent_at("alpha", 0.0)]);
    assert_eq!(
        stage_events(&host)
            .into_iter()
            .map(|(kind, stage, _)| (kind, stage))
            .collect::<Vec<_>>(),
        [
            (EventKind::StageStarts, "stage_0".to_owned()),
            (EventKind::StageEnds, "stage_0".to_owned()),
        ]
    );
}

#[tokio::test(start_paused = true)]
async fn an_alert_on_any_bound_robot_refuses_a_jump_before_the_reset() {
    // Only alpha suspends at stage_0; the alert stands on beta, which waits
    // for stage_1.
    let mut value = staged(&[&[("alpha", rest("rest_0"))], &[("beta", rest("rest_1"))]]);
    value["safe_state"] = json!({ "alpha": home(), "beta": home() });
    let plan = plan_with_a_reset(&value, Attendance::Attended, None);
    let host = with_a_reset(vec![Answer::failing("unreachable"), at_home()]);
    let (jump, jumped) = jump_to("stage_1");
    let standing_on_beta = RunCommand::Alerts {
        role: name("beta"),
        source: "gripper_inst".to_owned(),
        standing: vec!["gripper_left (overheat)".to_owned()],
    };
    let commands = vec![(30, standing_on_beta), (60, jump), (120, RunCommand::Abort)];
    let (result, _) = run(&plan, &host, commands).await;
    let Err(JumpRefusal::Check(refusal)) = jumped.await.unwrap() else {
        panic!("the jump is refused");
    };
    assert_eq!(refusal.at, "beta");
    assert_eq!(
        refusal.message,
        "an alert of severity 2 or 3 stands on `beta`: gripper_left (overheat); jump once it clears"
    );
    assert_eq!(result.ending, Ending::Aborted, "{result:#?}");
    assert!(
        !host
            .members()
            .iter()
            .any(|member| THE_RESET.contains(&member.as_str())),
        "{:?}",
        host.members()
    );
}

/// The message of a jump that a precondition refused.
fn precondition(answer: Result<(), JumpRefusal>) -> String {
    match answer {
        Err(JumpRefusal::Precondition(message)) => message,
        other => panic!("a precondition refuses the jump: {other:?}"),
    }
}

#[tokio::test(start_paused = true)]
async fn a_jump_of_a_run_that_is_not_suspended_or_is_unattended_is_refused() {
    // The rest of stage_0 takes 8 s; the jump comes at 5 s.
    for (attendance, refusal) in [
        (
            Attendance::Attended,
            "only a suspended run jumps to a stage",
        ),
        (
            Attendance::Unattended,
            "an unattended run does not jump: a person watches the reset of the robots before a jump",
        ),
    ] {
        let plan = plan_with_a_reset(&three_stages(), attendance, None);
        let host = with_a_reset(vec![Answer::after(8, json!({ "at_home": true }))]);
        let (jump, jumped) = jump_to("stage_1");
        let (result, _) = run(&plan, &host, vec![(5, jump)]).await;
        assert_eq!(precondition(jumped.await.unwrap()), refusal);
        assert_eq!(result.ending, Ending::Completed, "{result:#?}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_jump_to_an_unknown_stage_or_from_the_initialization_is_refused() {
    let plan = plan_with_a_reset(&three_stages(), Attendance::Attended, None);
    let host = with_a_reset(vec![Answer::failing("unreachable"), at_home()]);
    let (jump, jumped) = jump_to("away");
    run(&plan, &host, vec![(60, jump), (120, RunCommand::Abort)]).await;
    assert_eq!(
        precondition(jumped.await.unwrap()),
        "the workflow has no stage `away`"
    );

    let mut value = three_stages();
    value["initialization"] = json!({ "alpha": rest("warm") });
    let plan = plan_with_a_reset(&value, Attendance::Attended, None);
    let host = with_a_reset(vec![Answer::failing("unreachable"), at_home()]);
    let (jump, jumped) = jump_to("stage_1");
    run(&plan, &host, vec![(60, jump), (120, RunCommand::Abort)]).await;
    assert!(
        precondition(jumped.await.unwrap())
            .starts_with("the run is suspended in its initialization"),
    );
}

#[tokio::test(start_paused = true)]
async fn a_second_jump_and_a_resume_are_refused_while_a_jump_resets_the_robots() {
    let plan = plan_with_a_reset(&three_stages(), Attendance::Attended, None);
    let host = with_a_reset(vec![Answer::failing("unreachable"), at_home()])
        .answer("move_to_ready", vec![Answer::after(20, json!({}))]);
    let (first, first_jumped) = jump_to("stage_1");
    let (second, second_jumped) = jump_to("stage_2");
    let (reply, resumed) = oneshot::channel();
    let commands = vec![
        (60, first),
        (65, second),
        (66, RunCommand::Resume { reply }),
    ];
    let (result, _) = run(&plan, &host, commands).await;
    assert_eq!(first_jumped.await.unwrap(), Ok(()));
    assert_eq!(
        precondition(second_jumped.await.unwrap()),
        "another jump of the run to a stage runs"
    );
    assert_eq!(resumed.await.unwrap(), Err(ResumeRefusal::Jumping));
    assert_eq!(result.ending, Ending::Completed, "{result:#?}");
}

#[tokio::test(start_paused = true)]
async fn an_abort_during_the_reset_of_a_jump_ends_the_run_once_the_move_settles() {
    let plan = plan_with_a_reset(&three_stages(), Attendance::Attended, None);
    let host = with_a_reset(vec![Answer::failing("unreachable"), at_home()])
        .answer("move_to_ready", vec![Answer::hangs()]);
    let (jump, jumped) = jump_to("stage_1");
    let (result, _) = run(&plan, &host, vec![(60, jump), (70, RunCommand::Abort)]).await;
    assert!(
        jumped.await.is_err(),
        "a stop of the run gives the jump no reply"
    );
    assert_eq!(result.ending, Ending::Aborted, "{result:#?}");
    assert!(host.calls_of("move_to_ready")[0].cancelled);
    assert_eq!(
        host.members(),
        ["home", "home", "get_state", "move_to_ready"]
    );
    assert_eq!(safe_states_of(&host), [sent_at("alpha", 0.0)]);
}
