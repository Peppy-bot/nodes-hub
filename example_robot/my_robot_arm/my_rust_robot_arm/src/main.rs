use peppygen::clock::PeppyClock;
use peppygen::emitted_topics::joint_states;
use peppygen::exposed_actions::move_arm;
use peppygen::{NodeBuilder, NodeRunner, Parameters, Result};
use peppylib::runtime::CancellationToken;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// How often the arm publishes its joint states, on the machine's clock as a
/// device's state stream. Each is stamped with the instance's time.
const JOINT_STATES_PERIOD: Duration = Duration::from_millis(500);

async fn publish_joint_states(
    node_runner: Arc<peppygen::NodeRunner>,
    clock: PeppyClock,
    current_position: Arc<Mutex<[i32; 3]>>,
) {
    let token = node_runner.cancellation_token().clone();
    let publisher = match joint_states::declare_publisher(&node_runner).await {
        Ok(publisher) => publisher,
        Err(e) => {
            eprintln!("[arm] declare joint_states publisher error: {e:?}");
            return;
        }
    };
    tokio::select! {
        _ = token.cancelled() => return,
        _ = clock.started() => {}
    }
    let mut steps = PeppyClock::wall()
        .steps(JOINT_STATES_PERIOD)
        .expect("JOINT_STATES_PERIOD is longer than zero");
    loop {
        let now = clock.now().expect("the clock has started");
        let positions = {
            let p = *current_position
                .lock()
                .expect("current_position lock poisoned");
            [p[0] as f64, p[1] as f64, p[2] as f64]
        };
        let velocities = [0.0, 0.0, 0.0];
        let payload = match joint_states::build_message(positions, velocities, now) {
            Ok(payload) => payload,
            Err(e) => {
                eprintln!("[arm] build joint_states message error: {e:?}");
                break;
            }
        };
        if let Err(e) = publisher.publish(payload).await {
            eprintln!("[arm] publish joint_states error: {e:?}");
            break;
        }
        println!("[arm] published joint_states: positions={positions:.3?}");
        tokio::select! {
            _ = token.cancelled() => break,
            _ = steps.next_step() => {}
        }
    }
}

async fn run_action(
    node_runner: Arc<peppygen::NodeRunner>,
    clock: PeppyClock,
    current_position: Arc<Mutex<[i32; 3]>>,
) -> Result<()> {
    println!("[arm] move_arm action handler started");
    let mut action = move_arm::ActionHandle::expose(&node_runner).await?;
    let token = node_runner.cancellation_token().clone();
    // Single arm per instance, so just one in-flight goal at a time.
    let busy: Arc<Mutex<bool>> = Arc::new(Mutex::new(false));

    loop {
        let busy_for_decider = Arc::clone(&busy);
        let next = tokio::select! {
            _ = token.cancelled() => break,
            next = action.handle_goal_next_request(move |request| {
                println!(
                    "[arm] received move_arm goal: {:?}",
                    request.data.desired_position
                );
                let mut flag = busy_for_decider.lock().expect("busy lock poisoned");
                if *flag {
                    Ok(move_arm::GoalDecision::refuse(
                        move_arm::FailureKind::PreconditionFailed,
                        "arm is already moving",
                    ))
                } else {
                    *flag = true;
                    Ok(move_arm::GoalDecision::accept())
                }
            }) => next?,
        };
        let Some(ctx) = next else {
            println!("[arm] move_arm action handler closed");
            break;
        };
        let position = Arc::clone(&current_position);
        let busy_clone = Arc::clone(&busy);
        let goal_token = token.clone();
        let goal_clock = clock.clone();
        tokio::spawn(async move {
            drive_goal(ctx, goal_clock, position, busy_clone, goal_token).await;
        });
    }
    Ok(())
}

/// How a goal of the arm ends.
enum GoalEnd {
    /// The arm reached the target of the goal, at this position.
    Reached([i32; 3]),
    /// The goal was cancelled, for this reason: the cause of its cancel
    /// signal, or the arm's own words when the node stops.
    Cancelled(&'static str),
}

async fn drive_goal(
    ctx: move_arm::GoalContext,
    clock: PeppyClock,
    current_position: Arc<Mutex<[i32; 3]>>,
    busy: Arc<Mutex<bool>>,
    token: CancellationToken,
) {
    let target = ctx.request().data.desired_position;
    let start = *current_position
        .lock()
        .expect("current_position lock poisoned");
    let duration = choose_action_duration();

    let end = tokio::select! {
        final_position = execute_goal(&ctx, &clock, start, target, duration, Arc::clone(&current_position)) => GoalEnd::Reached(final_position),
        _ = ctx.cancel_signal() => GoalEnd::Cancelled(ctx.cancel_cause().map_or("cancelled", |cause| cause.reason())),
        _ = token.cancelled() => GoalEnd::Cancelled("the arm is shutting down"),
    };

    match end {
        GoalEnd::Reached(final_position) => {
            println!("[arm] move_arm completed at position: {final_position:?}");
            if let Err(e) = ctx.complete(final_position).await {
                eprintln!("[arm] complete error: {e:?}");
            }
        }
        GoalEnd::Cancelled(reason) => {
            let last_known = *current_position
                .lock()
                .expect("current_position lock poisoned");
            println!("[arm] move_arm cancelled ({reason}) at position: {last_known:?}");
            if let Err(e) = ctx.complete_cancelled(reason, last_known).await {
                eprintln!("[arm] complete_cancelled error: {e:?}");
            }
        }
    }

    *busy.lock().expect("busy lock poisoned") = false;
}

/// Moves the arm to `target` over `duration` of the instance's clock, one
/// feedback per step of the move.
async fn execute_goal(
    ctx: &move_arm::GoalContext,
    clock: &PeppyClock,
    start: [i32; 3],
    target: [i32; 3],
    duration: Duration,
    current_position: Arc<Mutex<[i32; 3]>>,
) -> [i32; 3] {
    let (count, step_duration) = feedback_plan(duration);
    let mut steps = clock
        .steps(step_duration)
        .expect("feedback_plan gives a step of at least 1 ms");
    for step in 1..=count {
        steps.next_step().await;
        let ratio = step as f32 / count as f32;
        let current = interpolate_position(start, target, ratio);
        *current_position
            .lock()
            .expect("current_position lock poisoned") = current;
        let _ = ctx.publish_feedback(current).await;
    }
    target
}

/// A duration between 1 s and 3 s, picked by the digits of the machine's clock
/// below a second.
fn choose_action_duration() -> Duration {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or_default();
    let millis = 1_000 + (nanos % 2_000) as u64;
    Duration::from_millis(millis)
}

fn feedback_plan(duration: Duration) -> (u32, Duration) {
    let total_ms = duration.as_millis().max(1);
    let steps = (total_ms / 200).max(1) as u32;
    let step_ms = (total_ms / steps as u128).max(1) as u64;
    (steps, Duration::from_millis(step_ms))
}

fn interpolate_position(start: [i32; 3], target: [i32; 3], ratio: f32) -> [i32; 3] {
    [
        lerp_i32(start[0], target[0], ratio),
        lerp_i32(start[1], target[1], ratio),
        lerp_i32(start[2], target[2], ratio),
    ]
}

fn lerp_i32(start: i32, target: i32, ratio: f32) -> i32 {
    let delta = (target - start) as f32;
    (start as f32 + delta * ratio).round() as i32
}

async fn setup(_args: Parameters, node_runner: Arc<NodeRunner>) -> Result<()> {
    // The instance's clock, which a move plays on and the joint states are
    // stamped with.
    let clock = peppygen::clock::init(&node_runner).await?;
    let current_position: Arc<Mutex<[i32; 3]>> = Arc::new(Mutex::new([0; 3]));
    let states_runner = Arc::clone(&node_runner);
    let states_position = Arc::clone(&current_position);
    let action_runner = Arc::clone(&node_runner);
    let action_position = Arc::clone(&current_position);

    tokio::spawn(publish_joint_states(
        states_runner,
        clock.clone(),
        states_position,
    ));
    tokio::spawn(async move {
        if let Err(error) = run_action(action_runner, clock, action_position).await {
            tracing::error!("move_arm action error: {error:?}");
        }
    });

    // Log when the shutdown/cancel signal is received so it is visible in
    // the node's stdout.
    node_runner.on_shutdown(async move {
        println!("[arm] Shutdown signal received");
    });
    Ok(())
}

fn main() -> Result<()> {
    NodeBuilder::<Parameters>::new().run(setup)
}

#[cfg(test)]
mod tests {
    use super::*;
    use peppygen::fixtures::exposed_actions::move_arm::{
        GoalHandle, GoalRequestData, ResultOutcome, send_goal,
    };
    use peppygen::fixtures::harness::{Config, Harness};
    use peppylib::messaging::DEFAULT_FEEDBACK_BOUND;
    use peppylib::testing::HarnessClock;

    /// Bounds every wait for an answer. Generous: the tests are about what
    /// arrives, never about how fast.
    const TIMEOUT: Duration = Duration::from_secs(20);

    /// The first tick of the instance's clock.
    const FIRST_TICK_NS: u64 = 1_000_000_000_000;

    /// A tick every 10 ms of simulated time.
    const TICK_NS: u64 = 10_000_000;

    /// The ticks that pass the longest move `choose_action_duration` gives,
    /// 2.999 s.
    const LONGEST_MOVE_TICKS: u64 = 300;

    /// The ticks a test sends while the instance's clock stands still.
    const STANDING_TICKS: usize = 3_000;

    const TARGET: [i32; 3] = [10, 20, 30];

    /// The arm, on a simulated clock at its first tick, and a move to
    /// [`TARGET`] it accepted.
    async fn moving_arm() -> Result<(Harness, GoalHandle)> {
        let config = Config {
            clock: HarnessClock::Consumer,
            ..Config::default()
        };
        let (harness, _mocks) = Harness::start_with(config, setup).await?;
        harness.clock.tick(FIRST_TICK_NS).await?;
        let request = GoalRequestData {
            desired_position: TARGET,
        };
        let goal = send_goal(&harness, &request, DEFAULT_FEEDBACK_BOUND, TIMEOUT).await?;
        assert!(goal.accepted, "{:?}", goal.refusal);
        Ok((harness, goal))
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn joint_states_keep_coming_on_the_machines_clock_at_the_instances_time() -> Result<()> {
        let config = Config {
            clock: HarnessClock::Consumer,
            ..Config::default()
        };
        let (mut harness, _mocks) = Harness::start_with(config, setup).await?;
        // The instance's clock stands still at its first tick.
        harness.clock.tick(FIRST_TICK_NS).await?;
        for _ in 0..2 {
            let state = tokio::time::timeout(TIMEOUT, harness.emitted.joint_states.next())
                .await
                .expect("a joint state within the timeout")?
                .expect("the joint_states subscription is open");
            assert_eq!(state.positions, [0.0; 3]);
            assert_eq!(
                state.timestamp,
                UNIX_EPOCH + Duration::from_nanos(FIRST_TICK_NS)
            );
        }
        harness.shutdown().await
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_move_takes_no_step_while_the_instances_clock_stands_still() -> Result<()> {
        let (harness, goal) = moving_arm().await?;
        for _ in 0..STANDING_TICKS {
            harness.clock.tick(FIRST_TICK_NS).await?;
        }
        goal.cancel_goal(TIMEOUT).await?;
        match goal.get_result(TIMEOUT).await?.outcome {
            ResultOutcome::Cancelled { data, .. } => assert_eq!(data.final_position, [0; 3]),
            other => panic!("the move ends cancelled, not {other:?}"),
        }
        harness.shutdown().await
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_move_reaches_its_target_as_the_instances_clock_passes_its_duration() -> Result<()> {
        let (harness, goal) = moving_arm().await?;
        for tick in 1..=LONGEST_MOVE_TICKS {
            harness.clock.tick(FIRST_TICK_NS + tick * TICK_NS).await?;
        }
        match goal.get_result(TIMEOUT).await?.outcome {
            ResultOutcome::Completed(data) => assert_eq!(data.final_position, TARGET),
            other => panic!("the move completes, not {other:?}"),
        }
        harness.shutdown().await
    }
}
