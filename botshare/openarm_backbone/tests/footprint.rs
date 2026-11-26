//! base_state's parts_within_footprint on the platform (criterion 13): the
//! arms at Home with their grippers closed stand within the base's footprint,
//! and an arm raised out to its side does not, in base_states and in the
//! leader's drive_states.

use peppygen::fixtures::exposed_actions::limb_motion::move_arm_joints;
use peppygen::fixtures::exposed_actions::postures::move_to_home;
use peppygen::mock::pairings::leader_base;
use robot_description::states;

mod helpers;
use helpers::{ANSWER_BUDGET, Rig, posture};

/// The left arm's shoulder joint that raises it out to its side, about -x:
/// the arm, which hangs at Home, points out along +y at -1 rad.
const SHOULDER: usize = 1;
const RAISED_OUT_RAD: f64 = -1.0;

/// Wait until a base_states and a drive_states each report
/// parts_within_footprint `within`.
async fn reports_within(
    rig: &mut Rig,
    drive_states: &mut leader_base::drive_states::Subscription,
    within: bool,
) {
    tokio::time::timeout(ANSWER_BUDGET, async {
        loop {
            let state = rig
                .harness
                .emitted
                .base_state_base_states
                .next()
                .await
                .expect("base_states receive")
                .expect("base_states open");
            if state.parts_within_footprint == within {
                return;
            }
        }
    })
    .await
    .unwrap_or_else(|_| panic!("base_states report parts_within_footprint {within}"));
    tokio::time::timeout(ANSWER_BUDGET, async {
        loop {
            let state = drive_states
                .next()
                .await
                .expect("drive_states receive")
                .expect("drive_states open");
            if state.parts_within_footprint == within {
                return;
            }
        }
    })
    .await
    .unwrap_or_else(|_| panic!("drive_states report parts_within_footprint {within}"));
}

async fn move_home(rig: &Rig) {
    let goal = move_to_home::send_goal(
        &rig.harness,
        &move_to_home::GoalRequestData { duration_s: 1.0 },
        peppygen::DEFAULT_FEEDBACK_BOUND,
        ANSWER_BUDGET,
    )
    .await
    .expect("move_to_home answers");
    assert!(goal.refusal.is_none(), "{:?}", goal.refusal);
    let result = goal.get_result(ANSWER_BUDGET).await.expect("a result");
    assert!(
        matches!(result.outcome, move_to_home::ResultOutcome::Completed(_)),
        "{:?}",
        result.outcome
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_arm_raised_past_the_footprint_reads_false_and_home_reads_true() {
    let (mut rig, _wheels, parts) = Rig::start().await;
    let leader_base::Mock {
        mut drive_states, ..
    } = parts.leaders.base;
    parts.left_arm.took(1).await;
    parts.right_arm.took(1).await;
    move_home(&rig).await;
    reports_within(&mut rig, &mut drive_states, true).await;

    let mut raised: [f64; 7] = posture("left_arm", states::HOME)
        .try_into()
        .expect("seven joints");
    raised[SHOULDER] = RAISED_OUT_RAD;
    let goal = move_arm_joints::send_goal(
        &rig.harness,
        &move_arm_joints::GoalRequestData {
            arm_name: "left_arm".to_string(),
            joint_positions: raised,
            duration_s: 1.0,
            settle_tolerances_rad: [0.05; 7],
            settle_timeout_s: 5.0,
            contact_gap_m: 0.0,
        },
        peppygen::DEFAULT_FEEDBACK_BOUND,
        ANSWER_BUDGET,
    )
    .await
    .expect("move_arm_joints answers");
    assert!(goal.refusal.is_none(), "{:?}", goal.refusal);
    let result = goal.get_result(ANSWER_BUDGET).await.expect("a result");
    assert!(
        matches!(result.outcome, move_arm_joints::ResultOutcome::Completed(_)),
        "{:?}",
        result.outcome
    );
    reports_within(&mut rig, &mut drive_states, false).await;

    move_home(&rig).await;
    reports_within(&mut rig, &mut drive_states, true).await;
    rig.shutdown().await;
}
