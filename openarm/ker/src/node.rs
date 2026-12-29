//! Node composition: parses every parameter up front and takes the
//! single-instance lock, then, once the robot's initializer names the follower's
//! model, wires the reader thread to the publish tasks. All device and stream
//! logic lives in the sibling modules; this is only the assembly.

use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use control_core::fault::Fault;
use control_core::time::{DurationError, RateOutOfRange, duration_from_secs, period_from_hz};
use peppygen::{NodeRunner, Parameters, Result};
use robot_description::PerArm;
use tokio::sync::watch;
use tracing::{error, info};

use crate::engage::{EngageTriggerOpening, EngageTriggerOpeningOutOfRange};
use crate::identity;
use crate::mapping::{GripperOpenFraction, GripperOpenFractionOutOfRange};
use crate::publish;
use crate::reader::{self, ReaderConfig};
use crate::robot::{self, ARM_DOF, ARMS};
use crate::transport::{TransportConfig, TransportError};

/// One node instance per KER device: a second reader would fight for the USB
/// claim (or interleave on the serial port) in confusing ways, so fail fast.
const KER_DEVICE: &str = "openarm_ker";
/// The fastest this node streams the leader's pose. The KER reference loop
/// runs at 1 kHz; nothing downstream consumes faster.
const MAX_RATE_HZ: u32 = 1_000;
/// The shortest stale window worth running: five frame periods of the KER's
/// 1 kHz stream. Both consumers of the window (the engage latch and the
/// publisher) age against frame arrival, so this is the quantity that binds,
/// and a window this tight already disengages on a five-frame hiccup.
const MIN_STALE_TIMEOUT: Duration = Duration::from_millis(5);

/// A task whose stop ends the node.
#[derive(Clone, Copy)]
pub enum Task {
    Reader,
    Publisher,
}

impl Task {
    fn name(self) -> &'static str {
        match self {
            Self::Reader => "reader",
            Self::Publisher => "publisher",
        }
    }
}

impl fmt::Display for Task {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// The quoted name, which is how the error `main` returns prints a task.
impl fmt::Debug for Task {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self.name(), f)
    }
}

/// Everything this node refuses to run on, or stops for: a parameter or the
/// device lock, which `setup` refuses, and the follower's model, the reader
/// thread's spawn or a task that stops, which end the node with a [`Fault`]
/// after `setup` has returned.
///
/// Named rather than stringly typed so each refusal keeps its source, and so
/// this list names every refusal the node raises (a device the channel map does
/// not describe is refused by the reader and arrives as
/// [`NodeError::TaskStopped`], with the reason in the log).
#[derive(Debug, thiserror::Error)]
pub enum NodeError {
    #[error("parameter command_rate_hz")]
    CommandRate(#[source] RateOutOfRange),

    #[error("parameter stale_timeout_s")]
    StaleTimeout(#[source] DurationError),

    #[error(
        "stale_timeout_s {given} is under the {floor} s floor, five frame periods of the \
         KER's 1 kHz stream: a window this tight disengages both arms on ordinary frame \
         jitter. Raise it to at least {floor}, or leave the 0.25 default"
    )]
    StaleTimeoutUnderFloor { given: f64, floor: f64 },

    #[error("the model the robot's initializer serves")]
    Model(#[source] robot_description::UndrivenModel),

    #[error(transparent)]
    Transport(#[from] TransportError),

    #[error(transparent)]
    EngageTriggerOpening(#[from] EngageTriggerOpeningOutOfRange),

    #[error(transparent)]
    GripperOpenFraction(#[from] GripperOpenFractionOutOfRange),

    #[error(transparent)]
    Claim(#[from] instance_lock::Error),

    #[error("spawn the KER reader thread")]
    ReaderThread(#[source] std::io::Error),

    #[error("the KER {0} stopped this node; the log has its reason")]
    TaskStopped(Task),

    /// The runtime's own failures pass through unchanged rather than being
    /// re-wrapped, so a messaging or config error keeps the variant it was
    /// raised as.
    #[error(transparent)]
    Runtime(#[from] peppygen::Error),
}

/// This node's own results, distinct from `peppygen::Result`, which the runtime
/// takes at the boundary and which is what bare `Result` means in this crate.
type NodeResult<T = ()> = std::result::Result<T, NodeError>;

impl From<NodeError> for peppygen::Error {
    /// The one place this node's refusals meet the runtime's error type.
    ///
    /// A runtime error passes back unchanged; everything else is this node's own
    /// and travels as `Error::Node`, which keeps the wrapped error reachable
    /// through `Error::source` rather than flattening it to a message.
    fn from(e: NodeError) -> Self {
        match e {
            NodeError::Runtime(e) => e,
            other => peppygen::Error::Node(Box::new(other)),
        }
    }
}

/// What the launch parameters resolve to, parsed once before any device or
/// stack contact.
#[derive(Debug)]
struct Config {
    command_period: Duration,
    stale_timeout: Duration,
    transport: TransportConfig,
    engage_trigger_opening: EngageTriggerOpening,
    gripper_open_fraction: GripperOpenFraction,
    log_raw: bool,
}

/// Parse every launch parameter, refusing the first that cannot drive a KER.
fn parse_config(params: &Parameters) -> NodeResult<Config> {
    let command_period =
        period_from_hz(params.command_rate_hz, MAX_RATE_HZ).map_err(NodeError::CommandRate)?;
    let stale_timeout =
        duration_from_secs(params.stale_timeout_s).map_err(NodeError::StaleTimeout)?;
    if stale_timeout < MIN_STALE_TIMEOUT {
        return Err(NodeError::StaleTimeoutUnderFloor {
            given: params.stale_timeout_s,
            floor: MIN_STALE_TIMEOUT.as_secs_f64(),
        });
    }
    Ok(Config {
        command_period,
        stale_timeout,
        transport: TransportConfig::parse(
            &params.transport,
            &params.device_path,
            params.serial_baud,
        )?,
        engage_trigger_opening: EngageTriggerOpening::try_from(params.engage_trigger_opening)?,
        gripper_open_fraction: GripperOpenFraction::try_from(params.gripper_open_fraction)?,
        log_raw: params.log_raw,
    })
}

/// Each follower arm's joint limits in the description of `model`, which clamp
/// the streamed joints: refused when the KER does not lead the model.
fn follower_limits(model: &str) -> NodeResult<PerArm<[[f64; 2]; ARM_DOF], ARMS>> {
    let driven = robot::LIMBS.model(model).map_err(NodeError::Model)?;
    Ok(driven.joint_limits())
}

/// The runtime's entry point, in the shape `NodeBuilder::run` (and a test
/// harness) take once `fault` is bound: the bring-up runs as [`NodeError`] and
/// is converted once, here, so every step inside can use `?` on its own
/// failures. The initializer that names the follower's model may start after
/// this node, so `setup` returns without its answer, and a refusal after it
/// raises `fault`.
pub async fn setup(params: Parameters, node_runner: Arc<NodeRunner>, fault: Fault) -> Result<()> {
    assemble(params, node_runner, fault)
        .await
        .map_err(Into::into)
}

async fn assemble(params: Parameters, node_runner: Arc<NodeRunner>, fault: Fault) -> NodeResult {
    // The setpoints are stamped with this instance's bound clock, so the
    // backbone ages them on one timeline.
    peppygen::clock::init(&node_runner).await?;

    // Parse every parameter up front (parse, don't validate): a bad launch
    // fails here with the reason, before touching the device or the stack.
    let config = parse_config(&params)?;

    info!(
        "config: transport {}, {} Hz, engage at trigger opening <= {}, released gripper \
         opening {}",
        config.transport,
        params.command_rate_hz,
        config.engage_trigger_opening.fraction(),
        config.gripper_open_fraction.fraction(),
    );

    // The claim is an exclusive lock on a file the kernel releases when this
    // process exits by any route, including SIGKILL, so a crashed instance
    // leaves the device free for the next start, and of two starts that race
    // exactly one takes it. The shutdown hook holds the claim for the node's
    // whole run and drops it on every stop path.
    let ker_claim = instance_lock::claim(KER_DEVICE, node_runner.processor().bound_instance_id())
        .inspect_err(|e| error!("{e}"))?;
    node_runner.on_shutdown(async move {
        drop(ker_claim);
    });
    let token = node_runner.cancellation_token().clone();
    let run = run_once_identified(node_runner, config, fault.clone());
    tokio::spawn(
        fault.raise_on_panic("the start for the follower's model", run, move || {
            token.cancel()
        }),
    );
    Ok(())
}

/// Asks the robot's initializer for the follower's model until it answers,
/// then reads the KER for it. A model the KER does not lead, or a task that
/// stops on its own, raises `fault`.
async fn run_once_identified(node_runner: Arc<NodeRunner>, config: Config, fault: Fault) {
    let Some(model) = identity::model(&node_runner).await else {
        return;
    };
    let token = node_runner.cancellation_token().clone();
    if let Err(refusal) = run(&node_runner, config, &model, fault.clone()) {
        fault.raise(refusal, || token.cancel());
    }
}

/// Spawns the reader thread on the follower limits of `model` and the publish
/// tasks, under the supervisor that raises `fault` when one stops on its own.
fn run(node_runner: &Arc<NodeRunner>, config: Config, model: &str, fault: Fault) -> NodeResult {
    let limits = follower_limits(model)?;
    info!("leading a {model} follower");
    let token = node_runner.cancellation_token().clone();

    // The reader thread owns the device and keeps the newest mapped sample
    // on the watch channel; the publish tasks stream it.
    let (sample_tx, sample_rx) = watch::channel(None);
    let Config {
        command_period,
        stale_timeout,
        transport,
        engage_trigger_opening,
        gripper_open_fraction,
        log_raw,
    } = config;
    let reader_exited = reader::spawn(
        ReaderConfig {
            transport,
            limits,
            engage_trigger_opening,
            gripper_open_fraction,
            stale_timeout,
            log_raw,
        },
        sample_tx,
        token.clone(),
    )
    .map_err(NodeError::ReaderThread)?;
    let publisher = tokio::spawn(publish::run(
        node_runner.clone(),
        sample_rx,
        command_period,
        stale_timeout,
        token,
    ));

    // The supervisor is the one place a task's death becomes the node's:
    // either one dead leaves the followers holding their last setpoints with
    // nothing driving them, and no other task here would notice. The tasks
    // report their outcome and never cancel the token themselves, so a fatal
    // stop cannot masquerade as a shutdown already under way.
    {
        let token = node_runner.cancellation_token().clone();
        tokio::spawn(async move {
            let stopped: Option<Task> = tokio::select! {
                exit = reader_exited => match exit {
                    Ok(reader::ReaderExit::Cancelled) => None,
                    // Fatal reports and a reader panic (closed channel) alike.
                    Ok(reader::ReaderExit::Fatal) | Err(_) => Some(Task::Reader),
                },
                joined = publisher => match joined {
                    Ok(Ok(())) => None,
                    Ok(Err(stop)) => {
                        error!("publisher stopped: {stop}");
                        Some(Task::Publisher)
                    }
                    Err(join) => {
                        error!("publisher panicked: {join}");
                        Some(Task::Publisher)
                    }
                },
            };
            match stopped {
                Some(task) => fault.raise(NodeError::TaskStopped(task), || token.cancel()),
                None => token.cancel(),
            }
        });
    }
    Ok(())
}

/// The launch this crate's tests share.
#[cfg(test)]
pub(crate) mod fixtures {
    use super::*;

    /// A launch the node accepts, one field per parameter the manifest names.
    pub(crate) fn params() -> Parameters {
        Parameters {
            command_rate_hz: 100,
            device_path: "/dev/openarm/ker".to_string(),
            engage_trigger_opening: 0.2,
            gripper_open_fraction: 0.5,
            log_raw: false,
            serial_baud: 2_000_000,
            stale_timeout_s: 0.25,
            transport: "usb".to_string(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::fixtures::params;
    use super::*;

    fn refusal(params: Parameters) -> String {
        let error = parse_config(&params).expect_err("refused");
        // The source carries the reason; the variant names the parameter.
        match std::error::Error::source(&error) {
            Some(source) => format!("{error}: {source}"),
            None => error.to_string(),
        }
    }

    // Both OpenArm models give the follower limits of their description, and a
    // model of other arms is refused naming the served model and the models the
    // KER leads.
    #[test]
    fn the_follower_limits_are_those_of_a_model_the_ker_leads() {
        for model in ["openarm_v1", "openarm_v2"] {
            let limits = follower_limits(model).unwrap_or_else(|error| panic!("{model}: {error}"));
            assert_eq!(
                limits,
                robot::LIMBS
                    .model(model)
                    .expect("an OpenArm")
                    .joint_limits(),
                "{model}"
            );
        }
        let refused = follower_limits("so101").expect_err("the SO-101 is not two arms");
        assert_eq!(
            refused.to_string(),
            "the model the robot's initializer serves"
        );
        let reason = std::error::Error::source(&refused)
            .expect("the reason")
            .to_string();
        assert!(
            reason.starts_with("model so101 describes")
                && reason
                    .ends_with("the models of that shape are \"openarm_v1\" and \"openarm_v2\""),
            "{reason}"
        );
    }

    #[test]
    fn a_stopped_task_is_named_by_its_word() {
        let stopped = NodeError::TaskStopped(Task::Publisher);
        assert_eq!(
            stopped.to_string(),
            "the KER publisher stopped this node; the log has its reason"
        );
        assert_eq!(
            format!("{:?}", NodeError::TaskStopped(Task::Reader)),
            r#"TaskStopped("reader")"#
        );
    }

    #[test]
    fn the_command_rate_ceiling_is_the_devices_own() {
        let config = parse_config(&Parameters {
            command_rate_hz: MAX_RATE_HZ,
            ..params()
        })
        .expect("the ceiling itself parses");
        assert_eq!(config.command_period, Duration::from_millis(1));
    }

    #[test]
    fn a_launch_with_every_parameter_set_parses() {
        let config = parse_config(&params()).expect("parses");
        assert_eq!(config.command_period, Duration::from_millis(10));
        assert_eq!(config.stale_timeout, Duration::from_millis(250));
        assert_eq!(config.engage_trigger_opening.fraction(), 0.2);
        assert_eq!(config.gripper_open_fraction.fraction(), 0.5);
        assert_eq!(config.transport.to_string(), "usb (303a:4002)");
    }

    #[test]
    fn every_refusal_names_its_parameter() {
        let cases = [
            (
                "command_rate_hz",
                Parameters {
                    command_rate_hz: 0,
                    ..params()
                },
            ),
            (
                "command_rate_hz",
                Parameters {
                    command_rate_hz: MAX_RATE_HZ + 1,
                    ..params()
                },
            ),
            (
                "stale_timeout_s",
                Parameters {
                    stale_timeout_s: 0.0,
                    ..params()
                },
            ),
            (
                "stale_timeout_s",
                Parameters {
                    stale_timeout_s: f64::NAN,
                    ..params()
                },
            ),
            (
                "transport",
                Parameters {
                    transport: "spi".into(),
                    ..params()
                },
            ),
            (
                "serial_baud",
                Parameters {
                    transport: "serial".into(),
                    serial_baud: 0,
                    ..params()
                },
            ),
            (
                "engage_trigger_opening",
                Parameters {
                    engage_trigger_opening: 1.0,
                    ..params()
                },
            ),
            (
                "gripper_open_fraction",
                Parameters {
                    gripper_open_fraction: 0.0,
                    ..params()
                },
            ),
        ];
        for (parameter, params) in cases {
            let refused = refusal(params);
            assert!(
                refused.contains(parameter),
                "a refusal must name {parameter}: {refused}"
            );
        }
    }

    #[test]
    fn a_stale_timeout_under_the_device_frame_period_is_refused() {
        // A 1 ms window against a 1 kHz stream ages every frame out on arrival.
        let refused = refusal(Parameters {
            stale_timeout_s: 0.001,
            ..params()
        });
        assert!(refused.contains("stale_timeout_s"), "{refused}");
        assert!(
            refused.contains("1 kHz"),
            "names the device rate: {refused}"
        );
        assert!(
            refused.contains("0.005"),
            "names the floor to type: {refused}"
        );

        // Just under the floor is refused, and says which parameter.
        let refused = refusal(Parameters {
            stale_timeout_s: 0.004,
            ..params()
        });
        assert!(refused.contains("stale_timeout_s"), "{refused}");

        // The floor itself parses, and a slow command rate stays legal: the
        // window is about frame arrival, not the publisher's tick.
        assert!(
            parse_config(&Parameters {
                stale_timeout_s: MIN_STALE_TIMEOUT.as_secs_f64(),
                ..params()
            })
            .is_ok()
        );
        assert!(
            parse_config(&Parameters {
                command_rate_hz: 1,
                ..params()
            })
            .is_ok(),
            "a 1 Hz command rate with the default window is a legal launch"
        );
    }
}
