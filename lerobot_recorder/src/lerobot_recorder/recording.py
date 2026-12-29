"""Latest-value cache keyed by linked device, the source schema captured at
the first episode, and the pure zero-order-hold sampler.

Every cached sample carries its producer timestamp; producers stamp from the
daemon-resolved peppy clock and staleness is measured against the recorder's
reading of that same clock, so freshness holds across hosts and under sim
time only when both sides honor that convention. The sampler never waits for
a fresher value, so no future data leaks into a frame.
Link vector layouts (joint counts, which optional vectors a source delivers)
come from each source's first measurement and are locked into the schema; a wire
message that no longer fits ends the episode.
Camera frames are cached and sampled undecoded; `decode_images` then decodes
a frame's color (rgb8, bgr8, yuyv, mjpeg) and depth (z16) payloads into
images, off the event loop.
Throughout this module "action" is LeRobot's action feature (the commanded
setpoints recorded per frame), not a peppy action.

The action of a limb is the last command its device took, because the device
keeps following it: while the writer is silent, after the writer's turn, and
until the first command of the next writer. Before any command it is the
measured position.
A device that restarts, and a simulated robot that detaches, lose their last
command, and nothing on a link tells a reader so. The recorder infers it from
the measurements. When they stop for longer than the staleness limit, or the
clock steps back between two of them, the device was away, and the commands
from before that lapse are forgotten: the action is the measured position again
until the next command. The inference has two limits. A network cut longer than
the staleness limit looks the same as a restart, so the measured position is
recorded after it although the device still follows its command. A device that
is away for less than the limit is not noticed, so its lost command stays the
action until the next one.
"""

from __future__ import annotations

import io
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum

import cv2
import numpy as np
from peppylib import ProducerRef

from .plan import Limb, LinkKind, RecordingPlan, depth_image_key

# Episodes auto-stop at this length. The library stores frame timestamps as
# float32 k/fps and reads them back against a fixed 1e-4 s tolerance; float32
# rounding first exceeds that at 2048.03 s (30 fps), so 2000 keeps every
# frame loadable. It also bounds the open-episode cost: staged frame images
# only become video at save, and the tabular buffer lives in RAM until then.
MAX_EPISODE_S = 2000
# Free space is re-checked mid-episode on this cadence against the
# min_remaining_disk_bytes floor.
DISK_CHECK_PERIOD_S = 1.0
# An episode whose sampling falls this far behind the fps grid ends: its
# frames would claim k/fps spacing they no longer have.
MAX_SCHEDULE_LAG_S = 1.0
# Shorter episodes are discarded rather than saved. The library computes
# episode stats on two sides of a two-sample fork (compute_stats.py, `if
# reshaped.shape[0] < 2`) whose branches disagree on dtype for the integer
# columns, so a one-frame episode writes a schema every later episode is
# rejected against, wedging the session. Its depth encoder (HEVC, x265) sets
# the decode delay of a video at the third frame. A shorter video gets the
# delay from uninitialized memory: its own save fails, or the muxer refuses
# every later save into its file, or the next episode goes in, with or without
# frames that no longer load. A three-frame video always gets a delay of two
# frames, but its last key frame can still refer to its first frame. The
# library loads the first frame of the next episode from that key frame on, and
# the decoder then rejects the wanted frame as a duplicate. A longer video drops
# that reference before it ends.
MIN_EPISODE_FRAMES = 4


@dataclass(frozen=True)
class JointSample:
    positions: tuple[float, ...]
    velocities: tuple[float, ...]
    efforts: tuple[float, ...]
    timestamp_ns: int
    # How many times the instance's clock had stepped back at its arrival.
    steps_back: int = 0


@dataclass(frozen=True)
class GripperSample:
    opening: float
    effort: float
    timestamp_ns: int
    steps_back: int = 0


_LinkSample = JointSample | GripperSample


@dataclass(frozen=True)
class CameraFrame:
    encoding: str
    width: int
    height: int
    data: bytes
    timestamp_ns: int
    steps_back: int = 0


@dataclass
class LimbSamples:
    """What one limb last measured and the last command its device took."""

    measured: _LinkSample | None = None
    commanded: _LinkSample | None = None
    # The last measurement before the device was last away.
    before_lapse: _LinkSample | None = None

    def measure(self, sample: _LinkSample, staleness_s: float) -> None:
        if self.measured is not None and _stale_at(self.measured, sample, staleness_s):
            self.before_lapse = self.measured
        self.measured = sample

    def command(self, sample: _LinkSample) -> None:
        self.commanded = sample

    def held_command(self, staleness_s: float) -> _LinkSample | None:
        """The command that the device follows, None before the first one. The
        two streams of a device arrive in no common order, so the stamps tell
        whether a command came before the lapse or from within it."""
        if (
            self.commanded is not None
            and self.before_lapse is not None
            and not _stale_at(self.before_lapse, self.commanded, staleness_s)
        ):
            return None
        return self.commanded


def _stale_at(sample: _LinkSample, later: _LinkSample, staleness_s: float) -> bool:
    """Whether `sample` was stale at the time of `later`. A sample from before
    a step back of the clock is no later than one from after it."""
    if later.steps_back < sample.steps_back:
        return False
    return _stale_by(sample, later.timestamp_ns, later.steps_back, staleness_s) is not None


@dataclass
class Cache:
    """The latest samples of each limb and of each bound camera stream,
    written by the drain tasks and read by the sampler; all access stays on
    the event loop."""

    limbs: dict[ProducerRef, LimbSamples]
    color: list[CameraFrame | None]
    rgbd_video: list[CameraFrame | None]
    rgbd_depth: list[CameraFrame | None]
    # The instance's clock's count of its steps back, 0 on the machine's clock.
    steps_back: Callable[[], int]

    @staticmethod
    def for_plan(plan: RecordingPlan, steps_back: Callable[[], int]) -> Cache:
        return Cache(
            limbs={limb.device: LimbSamples() for limb in plan.limbs},
            color=[None] * len(plan.color_cameras),
            rgbd_video=[None] * len(plan.rgbd_cameras),
            rgbd_depth=[None] * len(plan.rgbd_cameras),
            steps_back=steps_back,
        )


def timestamp_to_ns(timestamp_s: float) -> int | None:
    """Producer timestamp (epoch seconds) as integer nanoseconds; None for a
    pre-epoch or non-finite timestamp a consumer must not anchor staleness on."""
    if not math.isfinite(timestamp_s) or timestamp_s <= 0:
        return None
    return int(timestamp_s * 1_000_000_000)


def state_sample(kind: LinkKind, message) -> _LinkSample | None:
    """Cacheable sample from one measured-stream message; None when it cannot
    anchor a frame (pre-epoch timestamp or non-finite values)."""
    if kind is LinkKind.JOINT:
        return _joint_sample(message)
    return _gripper_sample(message.timestamp, message.opening, message.effort)


def _joint_sample(message) -> JointSample | None:
    timestamp_ns = timestamp_to_ns(message.timestamp)
    if timestamp_ns is None:
        return None
    positions = tuple(message.positions)
    velocities = tuple(message.velocities)
    efforts = tuple(message.efforts)
    values = (*positions, *velocities, *efforts)
    if not all(math.isfinite(v) for v in values):
        return None
    return JointSample(
        positions=positions, velocities=velocities, efforts=efforts, timestamp_ns=timestamp_ns
    )


def command_sample(kind: LinkKind, message) -> _LinkSample | None:
    """Cacheable sample from one setpoint message. Joint setpoints share the
    state wire shape; gripper setpoints carry no effort (the cap is not the
    action), so the sample's effort stays 0 and is never recorded."""
    if kind is LinkKind.JOINT:
        return _joint_sample(message)
    return _gripper_sample(message.timestamp, message.opening, 0.0)


def _gripper_sample(timestamp: float, opening: float, effort: float) -> GripperSample | None:
    timestamp_ns = timestamp_to_ns(timestamp)
    if timestamp_ns is None or not (math.isfinite(opening) and math.isfinite(effort)):
        return None
    return GripperSample(opening=opening, effort=effort, timestamp_ns=timestamp_ns)


def _stale_by(
    sample: _LinkSample | CameraFrame, now_ns: int, steps_back: int, staleness_s: float
) -> str | None:
    """Why `sample` is stale at `now_ns`, a time after `steps_back` steps back
    of the clock: it arrived before the last of them, or its stamp lies more
    than `staleness_s` behind. None for a fresh one."""
    if sample.steps_back != steps_back:
        return "last sampled before the clock stepped back"
    age_s = (now_ns - sample.timestamp_ns) / 1e9
    return f"{age_s:.2f}s behind" if age_s > staleness_s else None


@dataclass(frozen=True)
class LinkLayout:
    """One link's locked vector shape: joint count and which optional vectors
    its first message delivered (empty on the wire means unsensed)."""

    dims: int
    has_velocities: bool
    has_efforts: bool


GRIPPER_LAYOUT = LinkLayout(dims=1, has_velocities=False, has_efforts=True)


@dataclass(frozen=True)
class SourceSchema:
    """Source shapes locked at the first episode; a mid-session change is a
    gap. layouts aligns 1:1 with the plan's limbs."""

    layouts: tuple[LinkLayout, ...]
    color_geometry: tuple[tuple[int, int], ...]
    rgbd_geometry: tuple[tuple[int, int], ...]
    depth_geometry: tuple[tuple[int, int], ...]
    # meters per z16 LSB, one per rgbd producer (from depth_stream_info).
    depth_units: tuple[float, ...]


def position_dim_names(plan: RecordingPlan, schema: SourceSchema) -> tuple[str, ...]:
    """The dimensions of the state and of the action, which hold the measured
    and the commanded positions of the same limbs."""
    return tuple(
        name
        for limb, layout in zip(plan.limbs, schema.layouts, strict=True)
        for name in _limb_dim_names(limb, layout)
    )


def velocities_dim_names(plan: RecordingPlan, schema: SourceSchema) -> tuple[str, ...]:
    return tuple(
        name
        for limb, layout in zip(plan.limbs, schema.layouts, strict=True)
        if layout.has_velocities
        for name in _limb_dim_names(limb, layout)
    )


def efforts_dim_names(plan: RecordingPlan, schema: SourceSchema) -> tuple[str, ...]:
    return tuple(
        name
        for limb, layout in zip(plan.limbs, schema.layouts, strict=True)
        if layout.has_efforts
        # A gripper's effort dimension carries force, not the opening its
        # state dimension carries, so it cannot share that name.
        for name in _limb_dim_names(limb, layout, gripper_quantity="effort")
    )


def _limb_dim_names(
    limb: Limb, layout: LinkLayout, *, gripper_quantity: str = "opening"
) -> tuple[str, ...]:
    """Dimension names for one link. A joint link names its joints, which are
    the same in every feature; a gripper link's single dimension names the
    quantity that feature carries."""
    if limb.kind is LinkKind.GRIPPER:
        return (f"{limb.name}_{gripper_quantity}",)
    return tuple(f"{limb.name}_j{i}" for i in range(layout.dims))


class NotReady(Exception):
    """A precondition for capturing the schema (or starting) is unmet."""


class SampleGap(Exception):
    """A source went missing, stale, or changed shape mid-episode: the episode
    ends with a save, and its goal ends cancelled for this reason."""


def _limb_samples(
    cache: Cache, limb: Limb, now_ns: int, staleness_s: float, gap: type[Exception]
) -> tuple[_LinkSample, _LinkSample]:
    """The state and the action of `limb`: its fresh measurement, and the
    command that its device holds, which age never gates. Before a command the
    measurement is the action too, as hold-in-place."""
    samples = cache.limbs[limb.device]
    measured = samples.measured
    if measured is None:
        raise gap(f"link {limb.label} has not produced yet")
    stale_by = _stale_by(measured, now_ns, cache.steps_back(), staleness_s)
    if stale_by is not None:
        raise gap(f"link {limb.label} stale ({stale_by})")
    command = samples.held_command(staleness_s)
    if command is None:
        return measured, measured
    if isinstance(command, JointSample) and len(command.positions) != len(measured.positions):
        raise gap(
            f"link {limb.label} is commanded {len(command.positions)} joints and measures "
            f"{len(measured.positions)}"
        )
    return measured, command


def _link_layout(limb: Limb, sample: _LinkSample) -> LinkLayout:
    if isinstance(sample, GripperSample):
        return GRIPPER_LAYOUT
    dims = len(sample.positions)
    if dims == 0:
        raise NotReady(f"link {limb.label} reports no joints")
    for what, values in (("velocities", sample.velocities), ("efforts", sample.efforts)):
        if len(values) not in (0, dims):
            raise NotReady(
                f"link {limb.label} reports {len(values)} {what} for {dims} joints"
            )
    return LinkLayout(
        dims=dims,
        has_velocities=len(sample.velocities) == dims,
        has_efforts=len(sample.efforts) == dims,
    )


def validate_depth_units(plan: RecordingPlan, depth_units: list[float]) -> None:
    """Every depth sample is scaled by its unit, so a camera reporting 0, NaN
    or inf would silently encode a whole dataset of meaningless metres.
    Checked where units enter from the wire, not inside every probe."""
    for entry, unit in zip(plan.rgbd_cameras, depth_units, strict=True):
        if not math.isfinite(unit) or unit <= 0:
            raise NotReady(f"rgbd camera {entry.name} reports depth_unit {unit}")


def capture_schema(
    cache: Cache,
    plan: RecordingPlan,
    depth_units: list[float] | None,
    now_ns: int,
    staleness_s: float,
) -> SourceSchema:
    """None depth_units marks a probe from before the units were polled; the
    result then carries no units and exists only for liveness and mismatch
    checks, which do not read them."""
    layouts = []
    for limb in plan.limbs:
        measured, _action = _limb_samples(cache, limb, now_ns, staleness_s, NotReady)
        layouts.append(_link_layout(limb, measured))

    def fresh_geometry(frames, entries, what):
        geometry = []
        for entry, frame in zip(entries, frames, strict=True):
            if (
                frame is None
                or _stale_by(frame, now_ns, cache.steps_back(), staleness_s) is not None
            ):
                raise NotReady(f"{what} {entry.name} has no fresh frame")
            if frame.width <= 0 or frame.height <= 0:
                raise NotReady(f"{what} {entry.name} reports {frame.width}x{frame.height}")
            geometry.append((frame.width, frame.height))
        return tuple(geometry)

    return SourceSchema(
        layouts=tuple(layouts),
        color_geometry=fresh_geometry(cache.color, plan.color_cameras, "camera"),
        rgbd_geometry=fresh_geometry(cache.rgbd_video, plan.rgbd_cameras, "rgbd camera"),
        depth_geometry=fresh_geometry(cache.rgbd_depth, plan.rgbd_cameras, "rgbd depth"),
        depth_units=() if depth_units is None else tuple(depth_units),
    )


def schema_mismatch(locked: SourceSchema, probe: SourceSchema) -> str | None:
    """Refusal reason when live sources no longer fit the dataset schema
    locked at creation."""
    if probe.layouts != locked.layouts:
        return "a source changed shape since the dataset was created"
    locked_geometry = (locked.color_geometry, locked.rgbd_geometry, locked.depth_geometry)
    probe_geometry = (probe.color_geometry, probe.rgbd_geometry, probe.depth_geometry)
    if probe_geometry != locked_geometry:
        return "a camera changed resolution since the dataset was created"
    return None


@dataclass
class FrameRow:
    state: np.ndarray
    # The commanded positions, in the dimensions of the state.
    action: np.ndarray
    # None when no source delivers the vector (feature absent from the dataset).
    velocities: np.ndarray | None
    efforts: np.ndarray | None
    images: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass(frozen=True)
class _PendingImage:
    """One camera frame sampled fresh, awaiting decode. Kept undecoded so
    `sample` stays cheap on the event loop; `decode_images` runs elsewhere."""

    # Dataset image key this decode fills; `camera` names the source in errors.
    name: str
    camera: str
    frame: CameraFrame
    geometry: tuple[int, int]
    # None decodes color; set, it scales z16 depth to meters.
    depth_unit_m: float | None


def sample(
    cache: Cache,
    schema: SourceSchema,
    plan: RecordingPlan,
    now_ns: int,
    staleness_s: float,
) -> tuple[FrameRow, tuple[_PendingImage, ...]]:
    """Assemble one frame: vectors filled, camera frames freshness-checked but
    undecoded; `decode_images` finishes the row off the event loop."""
    state: list[float] = []
    action: list[float] = []
    velocities: list[float] = []
    efforts: list[float] = []
    for limb, layout in zip(plan.limbs, schema.layouts, strict=True):
        s, commanded = _limb_samples(cache, limb, now_ns, staleness_s, SampleGap)
        if isinstance(s, JointSample):
            if len(s.positions) != layout.dims:
                raise SampleGap(
                    f"link {limb.label} carries {len(s.positions)} joints, "
                    f"schema locked {layout.dims}"
                )
            state.extend(s.positions)
            action.extend(commanded.positions)
            if layout.has_velocities:
                if len(s.velocities) != layout.dims:
                    raise SampleGap(f"link {limb.label} dropped velocities")
                velocities.extend(s.velocities)
            if layout.has_efforts:
                if len(s.efforts) != layout.dims:
                    raise SampleGap(f"link {limb.label} dropped efforts")
                efforts.extend(s.efforts)
        else:
            state.append(s.opening)
            action.append(commanded.opening)
            efforts.append(s.effort)

    row = FrameRow(
        state=np.asarray(state, dtype=np.float32),
        action=np.asarray(action, dtype=np.float32),
        velocities=np.asarray(velocities, dtype=np.float32) if velocities else None,
        efforts=np.asarray(efforts, dtype=np.float32) if efforts else None,
    )

    def pend(frame: CameraFrame | None, geometry, entry, name, depth_unit_m=None):
        if frame is None:
            raise SampleGap(f"camera {entry.name} stopped producing")
        stale_by = _stale_by(frame, now_ns, cache.steps_back(), staleness_s)
        if stale_by is not None:
            raise SampleGap(f"camera {entry.name} silent ({stale_by})")
        if (frame.width, frame.height) != geometry:
            raise SampleGap(f"camera {entry.name} changed resolution")
        return _PendingImage(
            name=name,
            camera=entry.name,
            frame=frame,
            geometry=geometry,
            depth_unit_m=depth_unit_m,
        )

    pending = [
        pend(cache.color[i], schema.color_geometry[i], entry, entry.name)
        for i, entry in enumerate(plan.color_cameras)
    ]
    for i, entry in enumerate(plan.rgbd_cameras):
        pending.append(pend(cache.rgbd_video[i], schema.rgbd_geometry[i], entry, entry.name))
        pending.append(
            pend(
                cache.rgbd_depth[i],
                schema.depth_geometry[i],
                entry,
                depth_image_key(entry.name),
                depth_unit_m=schema.depth_units[i],
            )
        )
    return row, tuple(pending)


def decode_images(row: FrameRow, pending: tuple[_PendingImage, ...]) -> FrameRow:
    """Decode the sampled camera frames into `row.images`. Split from `sample`
    so the decode cost lands off the event loop, which must stay free for the
    drain tasks that keep the cache fresh."""
    for p in pending:
        try:
            if p.depth_unit_m is None:
                image = decode_color(p.frame)
            else:
                image = decode_depth(p.frame, p.depth_unit_m)
        except Exception as e:
            raise SampleGap(f"camera {p.camera}: {e}") from e
        # Self-describing payloads (mjpeg) can disagree with the header.
        width, height = p.geometry
        if image.shape[:2] != (height, width):
            raise SampleGap(
                f"camera {p.camera} payload {image.shape[1]}x{image.shape[0]} "
                f"does not match header {width}x{height}"
            )
        row.images[p.name] = image
    return row


class _Encoding(StrEnum):
    """The camera payload encodings this recorder decodes."""

    RGB8 = "rgb8"
    BGR8 = "bgr8"
    YUYV = "yuyv"
    MJPEG = "mjpeg"
    Z16 = "z16"


def _parse_encoding(frame: CameraFrame) -> _Encoding | None:
    """The frame's encoding, or None for one this recorder does not decode."""
    try:
        return _Encoding(frame.encoding)
    except ValueError:
        return None


def decode_color(frame: CameraFrame) -> np.ndarray:
    """Camera payload as HxWx3 RGB uint8."""
    h, w = frame.height, frame.width
    match _parse_encoding(frame):
        case _Encoding.RGB8:
            return np.frombuffer(frame.data, dtype=np.uint8).reshape(h, w, 3)
        case _Encoding.BGR8:
            return np.frombuffer(frame.data, dtype=np.uint8).reshape(h, w, 3)[:, :, ::-1]
        case _Encoding.YUYV:
            return _yuyv_to_rgb(np.frombuffer(frame.data, dtype=np.uint8).reshape(h, w, 2))
        case _Encoding.MJPEG:
            from PIL import Image

            return np.asarray(Image.open(io.BytesIO(frame.data)).convert("RGB"))
        case _:
            raise ValueError(f"unsupported color encoding {frame.encoding!r}")


def decode_depth(frame: CameraFrame, depth_unit_m: float) -> np.ndarray:
    """z16 payload as HxWx1 float32 meters (what lerobot's depth encoder
    quantizes)."""
    if _parse_encoding(frame) is not _Encoding.Z16:
        raise ValueError(f"unsupported depth encoding {frame.encoding!r}")
    z16 = np.frombuffer(frame.data, dtype="<u2").reshape(frame.height, frame.width)
    return (z16.astype(np.float32) * depth_unit_m)[:, :, np.newaxis]


def _yuyv_to_rgb(yuyv: np.ndarray) -> np.ndarray:
    """Limited-range BT.601 YUYV 4:2:2 to RGB via OpenCV, the conversion the
    hub's other camera consumers apply. UVC sources are limited range per
    V4L2's default quantization."""
    return cv2.cvtColor(np.ascontiguousarray(yuyv), cv2.COLOR_YUV2RGB_YUY2)
