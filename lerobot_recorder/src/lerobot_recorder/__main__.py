"""Wiring: parse parameters, discover the limbs and the cameras, run one drain
task per stream of the limb and camera slots into the latest-value cache, and
serve record_episode.

Drain rule: a drain task only decodes and caches; anything slow (dataset
writes, uploads) lives elsewhere, so a stalled sink can never block message
reception.
"""

from __future__ import annotations

import asyncio
import datetime
import json
from dataclasses import replace
from functools import partial
from pathlib import Path

import peppygen.clock
from peppygen import NodeBuilder, NodeRunner
from peppygen.consumed_topics.color_cameras import (
    video_stream as color_cameras_video_stream,
)
from peppygen.consumed_topics.grippers import gripper_setpoints, gripper_states
from peppygen.consumed_topics.joints import joint_setpoints, joint_states
from peppygen.consumed_topics.rgbd_cameras import (
    depth_stream as rgbd_cameras_depth_stream,
)
from peppygen.consumed_topics.rgbd_cameras import (
    video_stream as rgbd_cameras_video_stream,
)
from peppygen.exposed_services.recording import finish_session as finish_session_svc
from peppygen.exposed_services.recording import resume_session as resume_session_svc
from peppygen.parameters import Parameters
from peppylib import ProducerRef

from . import params as params_mod
from . import plan as plan_mod
from . import recording, storage
from .episode import Recorder, Session
from .log import log
from .recording import Cache, CameraFrame, LimbSamples, timestamp_to_ns
from .sink import Sink

# Backoff after a failed receive or service request, so a persistently
# failing endpoint logs at a readable rate instead of spinning.
_RECEIVE_RETRY_S = 0.1
_SERVICE_RETRY_S = 1.0


async def _drain(topic_module, route, token, label: str) -> None:
    """Route every (source, message) from one held subscription into the
    cache; the generated subscription fans in every producer linked to the
    slot, tagging each message with the one it belongs to. One bad message never
    kills the drain: a decode or route error is logged and the next message is
    served. The drain returns when the node shuts down."""
    subscription = await topic_module.subscribe(token.node_runner)
    cancelled = asyncio.ensure_future(token.cancelled())
    try:
        while not token.is_cancelled():
            receive = asyncio.ensure_future(subscription.next())
            await asyncio.wait([cancelled, receive], return_when=asyncio.FIRST_COMPLETED)
            if not receive.done():
                receive.cancel()
                return
            try:
                received = receive.result()
            except Exception as e:
                log(f"{label} receive error: {e!r}")
                await asyncio.sleep(_RECEIVE_RETRY_S)
                continue
            if received is None:
                return  # subscription closed: node shutting down
            tag, message = received
            try:
                route(tag, message)
            except Exception as e:
                # One bad message must not kill the drain for the stream.
                log(f"{label} route error: {e!r}")
    finally:
        cancelled.cancel()


class _DrainToken:
    """The cancellation token plus the runner _drain needs to subscribe."""

    def __init__(self, node_runner: NodeRunner):
        self.node_runner = node_runner
        self._token = node_runner.cancellation_token()

    def is_cancelled(self) -> bool:
        return self._token.is_cancelled()

    async def cancelled(self) -> None:
        await self._token.cancelled()


def _route_link(cache: Cache, unpinned: set[ProducerRef], parse_sample, store):
    def route(device, message):
        limb = cache.limbs.get(device)
        if limb is None:
            if device not in unpinned:
                unpinned.add(device)
                log(
                    f"{_address_of(device)} was linked after the start, so it has no name and "
                    f"no dataset columns: its messages are not recorded"
                )
            return
        sample = parse_sample(message)
        if sample is not None:
            store(limb, replace(sample, steps_back=cache.steps_back()))

    return route


def _link_routes(cache: Cache, staleness_s: float) -> list:
    """Per stream of the limb slots, the (topic module, route, label) its drain
    runs with; built as data so tests can check which parser each stream was
    wired to without running a drain."""
    unpinned: set[ProducerRef] = set()

    def measure(limb: LimbSamples, sample) -> None:
        limb.measure(sample, staleness_s)

    return [
        (
            topic_module,
            _route_link(cache, unpinned, partial(parse, kind), store),
            f"{kind.slot} {stream}",
        )
        for kind, states, setpoints in (
            (plan_mod.LinkKind.JOINT, joint_states, joint_setpoints),
            (plan_mod.LinkKind.GRIPPER, gripper_states, gripper_setpoints),
        )
        for topic_module, parse, store, stream in (
            (states, recording.state_sample, measure, "states"),
            (setpoints, recording.command_sample, LimbSamples.command, "setpoints"),
        )
    ]


def _route_frames(
    cache: Cache, slots: list[CameraFrame | None], index: dict[ProducerRef, int]
):
    def route(producer, m):
        slot = index.get(producer)
        if slot is None:
            return
        timestamp = timestamp_to_ns(m.header.timestamp)
        if timestamp is None:
            return
        slots[slot] = CameraFrame(
            encoding=m.encoding,
            width=m.width,
            height=m.height,
            data=m.data,
            timestamp_ns=timestamp,
            steps_back=cache.steps_back(),
        )

    return route


def _address_of(producer: ProducerRef) -> str:
    return f"{producer.core_node}/{producer.link_target()}"


def _recorded_limbs(plan: plan_mod.RecordingPlan) -> dict[str, str]:
    """Which device fed which limb, as the session records it. The address is
    full: two devices that differ only in their core node or in their endpoint
    stay two, or a swap between them would not show."""
    return {limb.name: _address_of(limb.device) for limb in plan.limbs}


def _check_same_limbs(session_dir: Path, plan: plan_mod.RecordingPlan) -> None:
    """Refuse a session whose limbs were fed by different devices than this
    launch links, with `precondition_failed`. The dataset's own features
    cannot catch a swap: the launcher names the limbs, so a launch that links
    the devices in another order keeps every name and shape while one arm's
    motion lands in the columns of the other. Every session this node opens
    records its limbs, so a session without them is not one of ours, and is
    refused with `rejected`."""
    provenance = session_dir / "session.json"
    try:
        was = json.loads(provenance.read_text()).get("limbs")
    except (OSError, json.JSONDecodeError) as e:
        raise resume_session_svc.Failure(
            resume_session_svc.FailureKind.REJECTED, f"session.json unreadable: {e}"
        ) from e
    if was is None:
        raise resume_session_svc.Failure(
            resume_session_svc.FailureKind.REJECTED,
            "session.json records no limbs; not a session this node wrote",
        )
    linked = _recorded_limbs(plan)
    if was != linked:
        raise resume_session_svc.Failure(
            resume_session_svc.FailureKind.PRECONDITION_FAILED,
            f"session recorded the limbs {was}, this launch links {linked}; "
            f"appending would cross the limbs already in the dataset",
        )


def _resolve_existing_session(
    target: storage.StorageTarget, name: str, plan: plan_mod.RecordingPlan
) -> Path:
    """The one path where an operator-supplied name reaches the filesystem:
    parsed before it touches a path, then checked against the session's
    recorded provenance. Raises resume_session's Failure: `rejected` for a
    name that names no session of this node, and as _check_same_limbs
    does."""
    try:
        name = storage.parse_session_name(name)
    except ValueError as e:
        raise resume_session_svc.Failure(resume_session_svc.FailureKind.REJECTED, str(e)) from None
    session_dir = target.root / name
    if not session_dir.is_dir():
        raise resume_session_svc.Failure(
            resume_session_svc.FailureKind.REJECTED,
            f"no session named {name} under this storage target",
        )
    _check_same_limbs(session_dir, plan)
    return session_dir


def _write_session_json(session_dir: Path, params: Parameters, plan: plan_mod.RecordingPlan) -> None:
    provenance = {
        "robot_type": params.robot_type,
        "fps": params.fps,
        "storage_root": params.storage_root,
        "s3_uri": params.s3_uri,
        "limbs": _recorded_limbs(plan),
        "color_cameras": [_address_of(e.producer) for e in plan.color_cameras],
        "rgbd_cameras": [_address_of(e.producer) for e in plan.rgbd_cameras],
    }
    (session_dir / "session.json").write_text(json.dumps(provenance, indent=2) + "\n")


async def setup(
    params: Parameters,
    node_runner: NodeRunner,
    *,
    read_sources=plan_mod.read_bound_sources,
    clock_init=peppygen.clock.init,
) -> list[asyncio.Task]:
    config = params_mod.parse(params)
    target = config.storage
    storage.ensure_mounted(target)
    await asyncio.to_thread(storage.probe_credentials, target)
    if target.s3 is not None:
        # The full resolved destination, so a wrong or missing endpoint
        # environment is visible at launch instead of at the first upload.
        log(
            f"mirroring to {storage.resolved_endpoint()}, "
            f"bucket {target.s3.bucket!r}, prefix {target.s3.prefix!r}"
        )

    # Staleness ages producer timestamps against this daemon-resolved clock (sim
    # time under a simulated clock); producers stamp from the same clock, and
    # the frame grid steps on it.
    clock = await clock_init(node_runner)

    # The boot config seeds every slot with the launch's membership, so the
    # robot's shape is readable right here in setup.
    plan = plan_mod.discover(read_sources(node_runner), config.limb_names)
    log(
        f"limbs {', '.join(limb.label for limb in plan.limbs)}; "
        f"{len(plan.color_cameras)} color camera(s), {len(plan.rgbd_cameras)} rgbd camera(s)"
    )

    def session_at(session_dir: Path, session_name: str) -> Session:
        sink = Sink(
            root=session_dir / "dataset",
            repo_id=f"{plan_mod.sanitize_key(params.robot_type)}/session",
            robot_type=params.robot_type,
            fps=config.fps,
            image_writer_threads=config.image_writer_threads,
            streaming_encoding=params.streaming_encoding,
        )
        mirror = (
            storage.Mirror(dest=target.s3, session_dir=session_dir, session_name=session_name)
            if target.s3 is not None
            else None
        )
        return Session(directory=session_dir, sink=sink, mirror=mirror)

    def open_session() -> Session:
        session_name = datetime.datetime.now(datetime.UTC).strftime(storage.SESSION_NAME_FORMAT)
        session_dir = target.root / session_name
        # exist_ok=False: two sessions opened in the same second must not
        # interleave into one directory.
        session_dir.mkdir(parents=True, exist_ok=False)
        log(f"session at {session_dir}")
        _write_session_json(session_dir, params, plan)
        return session_at(session_dir, session_name)

    def open_existing(name: str) -> Session:
        return session_at(_resolve_existing_session(target, name, plan), name)

    session = open_session()
    cache = Cache.for_plan(plan, clock.steps_back)
    recorder = Recorder(
        plan,
        cache,
        session,
        config.max_staleness_s,
        params.min_remaining_disk_bytes,
        open_session,
        open_existing,
        clock=clock,
    )
    recorder_task = asyncio.create_task(recorder.run(node_runner))
    warmup_task = asyncio.create_task(recorder.warm_up(node_runner))
    finish_task = asyncio.create_task(
        _serve(node_runner, finish_session_svc, _finish_session_handler(recorder), "finish_session")
    )
    resume_task = asyncio.create_task(
        _serve(
            node_runner,
            resume_session_svc,
            _resume_session_handler(node_runner, recorder),
            "resume_session",
        )
    )

    # One hook so the order is guaranteed: the in-flight episode saves and
    # completes, in-flight uploads land, the writers close (parquet footers),
    # and only then does the final mirror pass upload the now-valid files.
    async def close_session():
        warmup_task.cancel()
        finish_task.cancel()
        resume_task.cancel()
        # Awaited, not just cancelled: a warm-up mid-create or an in-flight
        # finish or resume must be out of the recorder before finalize runs
        # under it.
        await asyncio.gather(warmup_task, finish_task, resume_task, return_exceptions=True)
        try:
            await recorder_task
        except Exception as e:
            log(f"recorder task failed: {e!r}")
        await recorder.close_for_shutdown()

    node_runner.on_shutdown(close_session)

    token = _DrainToken(node_runner)
    camera_drains = [
        _drain(topic_module, _route_frames(cache, slots, index), token, label)
        for topic_module, slots, index, label in (
            (color_cameras_video_stream, cache.color, plan.color_index, "color camera"),
            (rgbd_cameras_video_stream, cache.rgbd_video, plan.rgbd_index, "rgbd camera"),
            (rgbd_cameras_depth_stream, cache.rgbd_depth, plan.rgbd_index, "rgbd depth"),
        )
    ]
    link_drains = [
        _drain(topic_module, route, token, label)
        for topic_module, route, label in _link_routes(cache, config.max_staleness_s)
    ]
    return [
        asyncio.create_task(coro) for coro in link_drains + camera_drains
    ] + [recorder_task]


async def _serve(
    node_runner: NodeRunner, svc, handler, label: str, retry_s: float = _SERVICE_RETRY_S
) -> None:
    """Answer one exposed service until the node shuts down. When the service
    stops, its request stream ended or it could not listen, the log says why
    and the loop listens again `retry_s` later, so a service that stops at
    once cannot hot-spin it."""
    token = node_runner.cancellation_token()
    while not token.is_cancelled():
        try:
            await svc.handle_requests(node_runner, handler)
        except Exception as e:
            # CancelledError is a BaseException, so shutdown's cancel passes.
            log(f"{label} service error: {e!r}")
        else:
            log(f"{label} service: its request stream ended")
        await asyncio.sleep(retry_s)


def _resume_session_handler(node_runner: NodeRunner, recorder: Recorder):
    """The resume_session handler: the resumed session, or the error reply
    of the Failure that the recorder raises."""

    async def handler(request):
        session, episodes = await recorder.resume_session(request.data.session, node_runner)
        return resume_session_svc.Response(session=session, episodes=episodes)

    return handler


def _finish_session_handler(recorder: Recorder):
    """The finish_session handler: the finished session, or the error reply
    of the Failure that the recorder raises."""

    async def handler(_request):
        return finish_session_svc.Response(session=await recorder.finish_session())

    return handler


def main():
    NodeBuilder().run(setup)


if __name__ == "__main__":
    main()
