//! Ambient following of a streamed gripper opening fraction: drive the motor
//! toward the latest streamed setpoint; with none yet, hold (the motor keeps
//! its last setpoint, so we simply do not re-command). The loop ticks at each
//! setpoint as it arrives, and every cycle period while the next is overdue.
//! Either way it receives and refreshes the motor state every tick and
//! publishes each reading it receives, stamped with the time of the receive, so
//! every consumer has a live reading from bring-up on, with a writer or without
//! one (the arm control loop ticks, reads and publishes its state the same way).
//! The opening is commanded directly; the motor eases to it. Which control mode
//! carries that command, and whether the effort cap reaches the wire, is the
//! gripper's own business (hardware.rs), so this loop is the same for both
//! generations.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use control_core::fault::Fault;
use control_core::motor_health::NotDriving;
use control_core::setpoint_steps::SetpointSteps;
use control_core::sync::lock_ignoring_poison;
use openarm_can::{CanErrorThrottle, ReceivePass};
use peppylib::runtime::CancellationToken;
use tokio::sync::{oneshot, watch};
use tracing::error;

use crate::drive::{self, Verdict};
use crate::hardware::Gripper;
use crate::stream::{GripperSetpoint, StatePublisher};

/// Set when the loop stops on a hard fault: is_ready answers not ready from then
/// on, while the fault the loop raises ends the node.
pub static HARD_FAULT: AtomicBool = AtomicBool::new(false);

const CONTEXT: &str = "gripper follow";

pub struct FollowConfig {
    pub cycle_period: Duration,
}

pub async fn run(
    gripper: Arc<Mutex<Gripper>>,
    setpoints: watch::Receiver<Option<GripperSetpoint>>,
    states: StatePublisher,
    cfg: FollowConfig,
    token: CancellationToken,
    started_tx: oneshot::Sender<()>,
    fault: Fault,
) {
    // Readiness gates on this: the loop is entered, not merely spawned.
    let _ = started_tx.send(());
    let mut steps = SetpointSteps::new(setpoints, cfg.cycle_period);
    let receive = ReceivePass::new(cfg.cycle_period);
    let mut throttle = CanErrorThrottle::new(cfg.cycle_period);
    let mut not_driving = NotDriving::default();

    loop {
        let setpoint = tokio::select! {
            _ = token.cancelled() => return,
            setpoint = steps.next_step() => setpoint,
        };

        // The tick's reading, read under the lock and published after it.
        let (state, reading, captured) = {
            // Drive even if the mutex was poisoned by a panic
            // elsewhere, so a transient fault doesn't strand the follow loop.
            let mut g = lock_ignoring_poison(&gripper);
            // Checked under the lock the disable hook shares: cancellation
            // precedes the hooks, so a tick that passed the select before
            // shutdown cannot issue CAN work the hook would then race.
            if token.is_cancelled() {
                return;
            }
            // Receive first and unconditionally, consuming the replies solicited
            // by the previous tick's refresh: the decode pass is what stamps the
            // state the silence is judged by, and counts the passes without one.
            let received = g.recv_all(receive);
            let state = g.get_state();
            let captured = peppygen::clock::now();
            let reading = g.wire_state();
            match drive::assess(&state, &mut not_driving, Instant::now()) {
                Verdict::Continue => {}
                Verdict::Reenable => {
                    if let Err(e) = g.reenable() {
                        error!("re-enable motor: {e}");
                    }
                }
                Verdict::HardFault(reason) => {
                    // The motor is already limp or unaccounted for, so stop the
                    // node without commanding this tick. The shutdown hook
                    // disables the motor, and is_ready drops via the latch.
                    HARD_FAULT.store(true, Ordering::SeqCst);
                    fault.raise(format!("{reason}; stopping node"), || token.cancel());
                    return;
                }
            }

            // Command only when there is a target; refresh state every tick either way.
            let sent = (|| {
                if let Some(setpoint) = setpoint {
                    g.command(setpoint.opening, setpoint.max_effort)?;
                }
                g.refresh_all()
            })();
            // A driver fault costs this tick's frames, not the loop: the motor
            // holds its last commanded target, the next tick re-sends an absolute
            // command, and the disable that stopping would imply travels over the
            // same socket that just failed.
            match received.and(sent) {
                Ok(()) => throttle.success(CONTEXT),
                Err(e) => throttle.failure(CONTEXT, &e),
            }
            (state, reading, captured)
        };
        states.publish(&state, reading, captured).await;
    }
}
