//! base_state's parts_within_footprint on the platform (criterion 13): the
//! arms at Home with their grippers closed stand within the base's footprint,
//! and an arm raised out to its side does not, in base_states and in the
//! leader's drive_states.

use peppygen::fixtures::exposed_actions::limb_motion::move_arm_joints;
use peppygen::fixtures::exposed_actions::postures::move_to_home;
use robot_description::states;

mod helpers;
use helpers::{ARM_SETTLE_TIMEOUT_S, Rig, joints_at, left_arm_goal, left_arm_outcome};

/// The left arm's shoulder joint that raises it out to its side, about -x:
/// the arm, which hangs at Home, points out along +y at -1 rad.
const SHOULDER: usize = 1;
const RAISED_OUT_RAD: f64 = -1.0;

/// How long (s) each move of the test takes.
const DURATION_S: f64 = 1.0;

/// Step at the host's pace until a base_states and a drive_states each
/// report parts_within_footprint `within` of the limbs where they stand: the
/// loop judges the limbs on the tick that takes their states, which their
/// listeners deliver on the host's time, and the base's states of each later
/// step read that flag at their timestamp.
async fn reports_within(rig: &mut Rig, within: bool) {
    rig.pace_until(
        format!("base_states and drive_states report parts_within_footprint {within}"),
        |world| {
            (world.base().parts_within_footprint == within
                && world.drive().parts_within_footprint == within)
                .then_some(())
        },
    )
    .await;
}

/// Move both arms to Home with move_to_home, which closes the grippers
/// first, and step until it completes: a posture ends once the coordination
/// loop gives it the arms' grasp poses, on a tick the host picks.
async fn move_home(rig: &mut Rig) {
    let goal = rig
        .node
        .send_to_home(&move_to_home::GoalRequestData {
            duration_s: DURATION_S,
        })
        .await;
    assert!(goal.refusal.is_none(), "{:?}", goal.refusal);
    let outcome = rig.outcome_at_the_hosts_pace(&goal).await;
    assert!(
        matches!(outcome, move_to_home::ResultOutcome::Completed(_)),
        "{outcome:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_arm_raised_past_the_footprint_reads_false_and_home_reads_true() {
    let mut rig = Rig::start(0.0).await;
    move_home(&mut rig).await;
    reports_within(&mut rig, true).await;

    let mut raised = joints_at("left_arm", states::HOME);
    raised[SHOULDER] = RAISED_OUT_RAD;
    let outcome = left_arm_outcome(
        &mut rig,
        &left_arm_goal(raised, DURATION_S, ARM_SETTLE_TIMEOUT_S),
    )
    .await;
    assert!(
        matches!(outcome, move_arm_joints::ResultOutcome::Completed(_)),
        "{outcome:?}"
    );
    reports_within(&mut rig, false).await;

    move_home(&mut rig).await;
    reports_within(&mut rig, true).await;
    rig.shutdown().await;
}
