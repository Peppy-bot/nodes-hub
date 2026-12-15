"""Wiring: parse parameters, bring up the device thread, and run one task per
stream: measured state out, setpoints in, health and alerts out, readiness."""

from __future__ import annotations

from collections.abc import Callable

import asyncio
import contextlib
import time

import peppygen.clock
from control_core_py import runtime
from control_core_py.runtime import CancellationToken
from peppygen import NodeBuilder, NodeRunner
from peppygen.emitted_topics.alerts import alerts as alerts_topic
from peppygen.emitted_topics.motor_health import motor_health as motor_health_topic
from peppygen.exposed_services.ready import is_ready as is_ready_svc
from peppygen.exposed_services.ready import set_model as set_model_svc
from peppygen.paired_topics.arm import joint_setpoints, joint_states
from peppygen.paired_topics.gripper import gripper_setpoints, gripper_states
from peppygen.parameters import Parameters
from so101 import units
from so101.device import PositionSample
from so101.setpoints import parse_gripper_setpoint, parse_joint_setpoints
from so101.staleness import WIRE_AGE_LIMIT_S

from so101_follower import params as params_mod
from so101_follower.device import DeviceLoop, LerobotFollower
from so101_follower.health import (
    EWMA_TAU_S,
    HEALTH_RATE_HZ,
    SILENT_AFTER_MISSED_READS,
    AlertSet,
    AlertTracker,
    Bands,
    SustainedLoads,
    assess,
)

runtime.configure("so101_follower")

# A health snapshot older than this many health periods means the device
# thread is wedged; the stream then goes silent rather than republishing
# stale readings under fresh timestamps.
_HEALTH_FRESH_PERIODS = 2.0
# A state read this old means the serial bus is not serving: readiness is
# revoked (an orchestrator must not gate onto an arm nobody can read), and
# past the exit horizon the node dies loudly so the daemon records the
# failure and supervision can restart it instead of a healthy-looking
# process idling on a dead bus.
_BUS_SILENT_READY_S = 2.0
_BUS_DEAD_EXIT_S = 10.0
_BUS_WATCH_PERIOD_S = 1.0

# The model this follower drives, as robot_identity names it: the robot's
# initializer tells it the robot's model (component_ready's set_model).
MODEL = "so101"


class UndrivenModel(ValueError):
    """The robot's initializer names a model this follower does not drive."""


def _undriven(model: str) -> UndrivenModel | None:
    """The refusal of `model`, in robot_description's words, or None for the
    model this follower drives."""
    if model == MODEL:
        return None
    return UndrivenModel(f'model {model} is no model this node drives; it drives "{MODEL}"')


async def end_on_refusal(refused: asyncio.Future) -> None:
    """Ends the node with the refusal `refused` holds, once a `set_model`
    call names a model this follower does not drive: a returned task that
    raises records its error and cancels the node."""
    raise await refused


def _captured_timestamp_s(captured_monotonic: float) -> float:
    """The wire stamp naming when the bus read happened, not when this tick
    published it."""
    return runtime.wire_timestamp_s(peppygen.clock.now_ns(), captured_monotonic)


def _captures_into(
    loop: asyncio.AbstractEventLoop, queues: tuple[asyncio.Queue, ...]
) -> Callable[[PositionSample], None]:
    """The device thread's hand-over of each capture to every queue, on
    `loop`."""

    def hand_over(sample: PositionSample) -> None:
        # The loop is closed once a device thread outlives the shutdown.
        with contextlib.suppress(RuntimeError):
            for queue in queues:
                loop.call_soon_threadsafe(queue.put_nowait, sample)

    return hand_over


async def _stream_states(
    node_runner: NodeRunner,
    topic_module,
    build,
    captures: asyncio.Queue,
    token: CancellationToken,
):
    """One measured-state stream: publish build(sample) once for every
    sample the device thread captures, in order. A wedged or silent device
    captures nothing, and the stream goes silent."""
    publisher = await topic_module.declare_publisher(node_runner)
    failing = runtime.Latch()
    while True:
        captured, sample = await runtime.unless_cancelled(captures.get, token)
        if not captured:
            return
        try:
            await publisher.publish(build(sample))
            failing.clear()
        except Exception as e:
            failing.trip(f"{topic_module.TOPIC_NAME} publish failing: {e!r}")


async def _consume_setpoints(
    node_runner: NodeRunner,
    topic_module,
    label: str,
    parse_and_submit,
    token: CancellationToken,
):
    """One setpoint stream over the shared gated consume, which drops a
    violating message with its own edge-triggered log; the alert surface
    carries motor conditions only."""
    subscription = await topic_module.subscribe(node_runner)
    await runtime.consume_gated(
        subscription, token, label, peppygen.clock.now, WIRE_AGE_LIMIT_S, parse_and_submit,
    )


class _AlertBus:
    """The publisher of this node's active alert set."""

    def __init__(self, publisher):
        self._publisher = publisher
        self._failing = runtime.Latch()

    async def emit(self, owed: AlertSet) -> bool:
        """Publishes the set; False when the publish failed."""
        try:
            await self._publisher.publish(
                alerts_topic.build_message(
                    peppygen.clock.now(),
                    [
                        alerts_topic.MessageActiveItem(
                            source=alert.source,
                            kind=alert.kind,
                            severity=alert.severity,
                            message=alert.message,
                        )
                        for alert in owed.alerts
                    ],
                )
            )
            self._failing.clear()
            return True
        except Exception as e:
            self._failing.trip(f"alert publish failing: {e!r}")
            return False


async def _stream_health(
    node_runner: NodeRunner,
    device: DeviceLoop,
    config: params_mod.Config,
    alert_bus: _AlertBus,
    token: CancellationToken,
):
    publisher = await motor_health_topic.declare_publisher(node_runner)
    sustained = SustainedLoads(EWMA_TAU_S)
    bands = Bands()
    tracker = AlertTracker(f"so101_follower {config.robot_id}")
    period_s = 1.0 / HEALTH_RATE_HZ
    failing = runtime.Latch()
    last_readings_stamp = 0.0
    steps = peppygen.clock.PeppyClock.wall().steps(period_s)
    async for _ in runtime.steps(steps, token):
        now = time.monotonic()
        snapshot = device.latest_health()
        # A snapshot the device thread stopped refreshing must not be
        # republished under fresh timestamps: silence is what lets the
        # contract's cadence mandate expose a dead producer.
        if snapshot is None or now - snapshot.captured_monotonic > _HEALTH_FRESH_PERIODS * period_s:
            continue
        assert len(snapshot.temps_c) == len(units.MOTOR_NAMES), (
            "bringup verifies a full-length health read before the loop ticks"
        )
        bus_silent = snapshot.consecutive_missed_reads >= SILENT_AFTER_MISSED_READS
        # The EWMA advances only on new readings, spaced by their capture
        # stamps, so failed reads and phase drift never re-feed a sample or
        # misstate dt.
        if not bus_silent and snapshot.readings_captured_monotonic != last_readings_stamp:
            dt_s = snapshot.readings_captured_monotonic - last_readings_stamp
            sustained.update(snapshot.load_fractions, dt_s)
            last_readings_stamp = snapshot.readings_captured_monotonic
        report = assess(
            snapshot.temps_c,
            snapshot.load_fractions,
            snapshot.torque_enabled,
            snapshot.fault_bits,
            sustained.current(),
            bus_silent,
            bands,
        )
        try:
            await publisher.publish(
                motor_health_topic.build_message(
                    _captured_timestamp_s(snapshot.readings_captured_monotonic),
                    bytes(report.levels),
                    # The STS3215 publishes no continuous rating, so the
                    # rated fractions stay empty; the trip-point-relative
                    # peak below carries the load signal instead.
                    [],
                    [],
                    list(report.peak_fractions()),
                    # No driver temperature sensor exists on this servo.
                    [],
                    list(report.winding_temp_c),
                )
            )
            failing.clear()
        except Exception as e:
            failing.trip(f"motor_health publish failing: {e!r}")

        owed = tracker.due(report)
        if owed is not None and await alert_bus.emit(owed):
            tracker.mark_sent(owed)


def _bus_age_s(device: DeviceLoop) -> float:
    """Seconds since the last successful state read."""
    sample = device.latest_sample()
    assert sample is not None, "bringup verifies a first read before the watcher starts"
    return time.monotonic() - sample.captured_monotonic


async def _watch_bus(
    device: DeviceLoop, token: CancellationToken, request_shutdown: Callable[[], None]
):
    """Stop the node once the bus stays dead past the exit horizon. The torque
    release is attempted first; on a dead bus it can only fail fast.

    Shutdown is requested, not taken: the runtime owns process lifecycle, and
    exiting from here would skip the shutdown hooks and the task teardown that
    release the arm. A cancelled token still leaves the node in a terminal
    state for supervision to act on."""
    steps = peppygen.clock.PeppyClock.wall().steps(_BUS_WATCH_PERIOD_S)
    async for _ in runtime.steps(steps, token):
        if _bus_age_s(device) > _BUS_DEAD_EXIT_S:
            runtime.log(
                f"serial bus has served no state read for {_BUS_DEAD_EXIT_S:.0f}s; "
                "requesting shutdown for supervised restart"
            )
            await asyncio.to_thread(device.stop)
            request_shutdown()
            return


def _lerobot_hardware(config: params_mod.Config) -> LerobotFollower:
    return LerobotFollower(
        device_path=config.device_path,
        calibration_dir=config.calibration_dir,
        robot_id=config.robot_id,
    )


def make_setup(hardware_factory=_lerobot_hardware):
    """The node's setup, with the hardware seam injectable for harness tests."""

    async def setup(params: Parameters, node_runner: NodeRunner) -> list[asyncio.Task]:
        config = params_mod.parse(params)
        await peppygen.clock.init(node_runner)

        hardware = hardware_factory(config)
        joint_captures: asyncio.Queue[PositionSample] = asyncio.Queue()
        gripper_captures: asyncio.Queue[PositionSample] = asyncio.Queue()
        device = DeviceLoop(
            hardware,
            control_rate_hz=config.control_rate_hz,
            on_capture=_captures_into(
                asyncio.get_running_loop(), (joint_captures, gripper_captures)
            ),
        )
        # Raises on connect, calibration, or first-read failure, failing the
        # launch loudly.
        device.start()
        runtime.log(f"connected and calibrated ({config.robot_id} on {config.device_path})")

        async def release_device():
            # Off the event loop: joining the device thread must not stall
            # the rest of shutdown inside the daemon's grace window.
            await asyncio.to_thread(device.stop)

        node_runner.on_shutdown(release_device)

        alert_publisher = await alerts_topic.declare_publisher(node_runner)
        alert_bus = _AlertBus(alert_publisher)

        def submit_joints(message):
            positions_rad = parse_joint_setpoints(
                message.positions, message.velocities, message.efforts
            )
            device.submit_arm_target(units.joints_deg_from_rad(positions_rad))

        def submit_gripper(message):
            opening = parse_gripper_setpoint(message.opening, message.max_effort)
            device.submit_gripper_target(units.gripper_percent_from_fraction(opening))

        def build_joint_states(sample: PositionSample):
            positions = list(units.joints_rad_from_deg(sample.positions_deg))
            stamp = _captured_timestamp_s(sample.captured_monotonic)
            return joint_states.build_message(stamp, positions, [], [])

        def build_gripper_states(sample: PositionSample):
            opening = units.gripper_fraction_from_percent(sample.gripper_percent)
            # The gripper's load reading has no torque constant to convert it
            # to the wire's opening-frame effort, and the firmware ceiling is
            # not per-command, so effort and max_effort ride 0 per the contract.
            stamp = _captured_timestamp_s(sample.captured_monotonic)
            return gripper_states.build_message(stamp, opening, 0.0, 0.0)

        token = node_runner.cancellation_token()

        refused = asyncio.get_running_loop().create_future()

        async def model_handler(request):
            # The model the robot's initializer names: one this follower
            # does not drive gets an error reply naming it, and ends the node.
            refusal = _undriven(request.data.model)
            if refusal is not None:
                if not refused.done():
                    refused.set_result(refusal)
                return set_model_svc.Failure(set_model_svc.FailureKind.REJECTED, str(refusal))
            return None

        async def ready_handler(request):
            # Readiness is live, not a bringup latch: a bus that stopped
            # serving reads is not ready however healthy the process looks,
            # and a node mid-shutdown is already releasing torque.
            return is_ready_svc.Response(
                ready=device.ready()
                and _bus_age_s(device) <= _BUS_SILENT_READY_S
                and not token.is_cancelled()
            )

        return [
            asyncio.create_task(
                _stream_states(
                    node_runner, joint_states, build_joint_states, joint_captures, token
                )
            ),
            asyncio.create_task(
                _stream_states(
                    node_runner, gripper_states, build_gripper_states, gripper_captures,
                    token,
                )
            ),
            asyncio.create_task(
                _consume_setpoints(
                    node_runner, joint_setpoints, "joint_setpoints",
                    submit_joints, token,
                )
            ),
            asyncio.create_task(
                _consume_setpoints(
                    node_runner, gripper_setpoints, "gripper_setpoints",
                    submit_gripper, token,
                )
            ),
            asyncio.create_task(
                _stream_health(node_runner, device, config, alert_bus, token)
            ),
            asyncio.create_task(
                runtime.serve(node_runner, set_model_svc, model_handler, "set_model")
            ),
            asyncio.create_task(
                runtime.serve(node_runner, is_ready_svc, ready_handler, "is_ready")
            ),
            asyncio.create_task(_watch_bus(device, token, token.cancel)),
            asyncio.create_task(end_on_refusal(refused)),
        ]

    return setup


setup = make_setup()


def main():
    NodeBuilder().run(setup)


if __name__ == "__main__":
    main()
