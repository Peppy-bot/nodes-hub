"""The in-headset status panel: node state drawn onto a synthetic track.

A headset has no console, so anything the node only logs is invisible to the
operator wearing it. This carries the chosen robot and who holds it, the
state that decides whether a hand can drive at all, why the robot's base
does not follow, how the steps of its lift go, the alerts the robot is
raising about itself, and each motor's health. teleop_xr renders every
declared view as a floating panel, so nothing in the web stack needs to know
this one is not a camera.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from xr_commander import motor_health
from xr_commander.alerts import ActiveAlerts, Alert
from xr_commander.base import (
    NOT_REPORTING,
    BaseReport,
    BaseReports,
    FollowState,
    NotedStops,
    follows_now,
)
from xr_commander.bus import REAL_CLOCK, CancellationToken, Clock, Latch, ticks
from xr_commander.clutch import HandClutch
from xr_commander.config import Settings
from xr_commander.devices import (
    POSTURE_HAND,
    FrameSource,
    Hand,
    XrFrame,
    fresh_frame,
    hand_squeezing,
)
from xr_commander.drive import GripStatus, RobotLine
from xr_commander.grip_world import Engaged, Slot, driven_pins, pin_on
from xr_commander.lift import LiftLine
from xr_commander.motor_health import Level
from xr_commander.publish import MeasuredPoses
from xr_commander.record import RecorderStatus
from xr_commander.video import FrameSink

TRACK_ID = "status"

# The track's timestamps advance a fixed 1/30 s per delivered frame, so the
# panel is published at that rate whatever it says; the content is re-drawn
# only when it changes, which is a few times a session.
_PUBLISH_HZ = 30.0

# The headset stretches this track into its fixed panel quad whatever the
# frame shape, so the canvas keeps the camera tracks' 16:9 aspect and the
# sections budget its height; the type stays large because VP8 blurs fine
# strokes at arm's length.
_WIDTH = 1024
_HEIGHT = 576
_MARGIN_X = 36
_STATE_X = 340
_TITLE_BASELINE = 48
_LINK_BASELINE = 92
_FIRST_ROW_BASELINE = 148
_ROW_STEP = 40

# The status rows: the robot's, one per hand, the base's and the recorder's,
# four at most, as the snapshot asserts. The alert section sits below the
# space they can occupy, so it does not shift when the recorder binds
# mid-session.
_MAX_STATUS_ROWS = 4
_RULE_Y = _FIRST_ROW_BASELINE + _MAX_STATUS_ROWS * _ROW_STEP - 20
_RULE_HEIGHT = 2
_ALERTS_TITLE_BASELINE = _RULE_Y + 36
_FIRST_ALERT_BASELINE = _ALERTS_TITLE_BASELINE + 34
_ALERT_STEP = 28
# What the alert band holds; further alerts collapse into the last line.
_MAX_ALERT_LINES = 2
# Room below a baseline for the glyphs that hang under it.
_DESCENDER = 12

# The motor health section sits below the alert band's tallest case.
_MOTORS_RULE_Y = (
    _FIRST_ALERT_BASELINE + (_MAX_ALERT_LINES - 1) * _ALERT_STEP + _DESCENDER + 8
)
_MOTORS_TITLE_BASELINE = _MOTORS_RULE_Y + 30
_FIRST_HEALTH_BASELINE = _MOTORS_TITLE_BASELINE + 32
_HEALTH_STEP = 24
# A collapsed line per component plus a detail row; further rows fold into
# the last line.
_MAX_HEALTH_LINES = 5

_FONT = cv2.FONT_HERSHEY_SIMPLEX
_TITLE_SCALE = 1.1
_BODY_SCALE = 0.9
_ALERT_SCALE = 0.7
_HEALTH_SCALE = 0.7
_STROKE = 2

_BACKGROUND = (24, 24, 24)
_HEADING = (210, 210, 210)
_RULE = (70, 70, 70)
# BGR: green drives, amber waits, grey rests, red records.
_DRIVING = (120, 220, 120)
_WAITING = (60, 200, 250)
_RESTING = (170, 170, 170)
_RECORDING = (70, 70, 235)
_CRITICAL_RED = (70, 70, 235)
_FAULT_RED = (90, 90, 255)
# Magenta for a producer or motor gone quiet: its state is unknown, which is
# neither healthy grey nor alert red.
_NOT_REPORTING_MAGENTA = (230, 120, 230)
# Alert text and health rows by level: amber warns, red demands a stop. A
# None level is a source-name heading.
_LEVEL_COLOURS = {
    Level.NOMINAL: _RESTING,
    Level.WARNING: _WAITING,
    Level.CRITICAL: _CRITICAL_RED,
    Level.FAULT: _FAULT_RED,
    Level.NOT_REPORTING: _NOT_REPORTING_MAGENTA,
    None: _HEADING,
}

assert (
    _FIRST_HEALTH_BASELINE + (_MAX_HEALTH_LINES - 1) * _HEALTH_STEP + _DESCENDER
    <= _HEIGHT
)


@dataclass(frozen=True)
class HandSource:
    """Everything the panel reads for one hand, in display order.

    Carried together so a hand cannot be described from another hand's clutch,
    and so an unbound arm shows as a state of its own. The peer
    callables answer the chosen robot's pair on the hand's slots, read live
    each snapshot: the pairs follow the stack's joins and the choice.
    """

    handedness: Hand
    clutch: HandClutch
    # The hand's grip as the world holds it: its phase, whether a squeeze
    # must be released first, and its note.
    grip: Callable[[], GripStatus]
    measured: MeasuredPoses
    arm_peer: Callable[[], object | None]
    gripper_peer: Callable[[], object | None]

    def bound(self) -> HandBinding:
        """This tick's view of what listens to the hand. Read once and
        carried, because the peer callables go live to the daemon and a
        second read could describe a row the filter would not have admitted."""
        return HandBinding(hand=self, arm=self.arm_peer(), gripper=self.gripper_peer())


@dataclass(frozen=True)
class BaseSource:
    """Everything the panel reads for the base: its grip, the bases' reports,
    the headset's stops, the chosen robot's pair on the base slot, and the
    line of the steps of the lift, read live each snapshot."""

    grip: Callable[[], GripStatus]
    reports: BaseReports
    stops: NotedStops
    peer: Callable[[], object | None]
    lift: Callable[[], LiftLine | None]


@dataclass(frozen=True)
class HandBinding:
    """One hand with the chosen robot's pairs on its slots as read for this
    snapshot, None where it holds none."""

    hand: HandSource
    arm: object | None
    gripper: object | None

    @property
    def wired(self) -> bool:
        """Whether anything downstream listens. A side with a gripper but no
        pose_link still grips, so either slot counts."""
        return self.arm is not None or self.gripper is not None

    def label(self, *, lone: bool) -> str:
        """The row's name. A single wired hand is the robot's one limb, so it
        drops the handedness and says which slot it actually drives."""
        if not lone:
            return self.hand.handedness.upper()
        return "ARM" if self.arm is not None else "GRIPPER"


@dataclass(frozen=True)
class Row:
    """One hand's row: what it is doing, and the colour that says so."""

    label: str
    state: str
    colour: tuple[int, int, int]


@dataclass(frozen=True)
class PanelLine:
    """One list line as the panel says it, in the colour of its meaning."""

    text: str
    colour: tuple[int, int, int]


@dataclass(frozen=True)
class PanelState:
    """Everything drawn this tick; compared to decide whether to re-draw."""

    headset_live: bool
    hands: tuple[Row, ...]
    # The chosen robot and who holds it; None draws no robot row.
    robot: Row | None = None
    # The base's row; None while the chosen robot pairs no base.
    base: Row | None = None
    # Worst first, capped at what the canvas holds.
    alerts: tuple[PanelLine, ...] = ()
    # Whether anything is wired to the alert slot at all.
    alerts_bound: bool = True
    # Per-motor health in source order, capped at what the canvas holds.
    health: tuple[PanelLine, ...] = ()
    # Whether anything is wired to the motor_health slot at all.
    health_bound: bool = True
    # The recorder's row; None when no recorder is bound.
    recorder: Row | None = None
    # The task line as drawn; None when no recorder is bound. With one bound
    # it always draws, so an unset label is visible rather than absent.
    task: str | None = None


def alert_lines(active: Sequence[Alert]) -> tuple[PanelLine, ...]:
    """The alert section's lines, worst first.

    Past what the canvas holds the last line counts the remainder instead of
    dropping it silently, so the panel never understates how much is wrong.
    """
    if len(active) <= _MAX_ALERT_LINES:
        return tuple(PanelLine(a.text, _LEVEL_COLOURS[a.severity]) for a in active)
    shown = active[: _MAX_ALERT_LINES - 1]
    hidden = active[_MAX_ALERT_LINES - 1 :]
    return tuple(PanelLine(a.text, _LEVEL_COLOURS[a.severity]) for a in shown) + (
        PanelLine(f"+{len(hidden)} more", _LEVEL_COLOURS[hidden[0].severity]),
    )


def health_lines(rows: Sequence[motor_health.HealthRow]) -> tuple[PanelLine, ...]:
    """The motor section's lines, in the store's source order.

    Past what the canvas holds the last line counts the remainder, wearing
    the highest hidden level so a buried fault still colours the panel.
    """
    lines = tuple(PanelLine(row.text, _LEVEL_COLOURS[row.level]) for row in rows)
    if len(lines) <= _MAX_HEALTH_LINES:
        return lines
    hidden = rows[_MAX_HEALTH_LINES - 1 :]
    worst = max((row.level for row in hidden if row.level is not None), default=None)
    return lines[: _MAX_HEALTH_LINES - 1] + (
        PanelLine(f"+{len(hidden)} more", _LEVEL_COLOURS[worst]),
    )


def hand_line(
    label: str,
    *,
    arm_bound: bool,
    gripper_bound: bool,
    tracked: bool,
    squeezing: bool,
    must_release: bool,
    follower_fresh: bool,
    engaged: bool,
    note: str | None = None,
) -> Row:
    """Read one hand's row off the same conditions the clutch gates on, in the
    order the operator hits them: a bound slot, a controller, a grip, a grip
    released since an interruption, a follower, a snapshot. The earliest
    unmet one is what to fix. `note`, why a squeeze was refused, a posture
    move, its outcome or why a press was ignored, takes the row while it
    stands, on a hand with a binding.
    """
    if not arm_bound and not gripper_bound:
        return Row(label, "nothing bound", _RESTING)
    if note:
        return Row(label, note, _WAITING)
    if not tracked:
        return Row(label, "no controller", _RESTING)
    if not squeezing:
        return Row(label, "grip released", _RESTING)
    if must_release:
        return Row(label, "release the grip, then squeeze again", _WAITING)
    if not arm_bound:
        # A gripper-only hand's grip is the whole story: no pose to anchor,
        # so the clutch's follower and engagement gates do not apply.
        return Row(label, "gripping", _DRIVING)
    if not follower_fresh:
        return Row(label, "waiting for arm", _WAITING)
    if not engaged:
        return Row(label, "re-anchoring", _WAITING)
    return Row(label, "driving", _DRIVING)


_BASE_LABEL = "BASE"

# Why the base does not follow, by each follow_state other than following.
_HOLD_TEXTS = {
    FollowState.BASE_SILENCE: (
        "the base's motion sensing is silent: it rests until it reports and"
        " 0.5 s pass with no setpoint"
    ),
    FollowState.ROBOT_STOP: "a robot stop holds the base",
    FollowState.FOLLOWER_GOAL: (
        "a goal of the base's node holds it: cancel it or let it end"
    ),
    FollowState.BASE_MODE: (
        "base {mode}, no velocity: release its hold, such as its e-stop"
    ),
}
_NOT_REPORTING = f"{NOT_REPORTING}: check its base node"
_DROPPED = "drive_states unreadable ({reason}): check its base node"


def base_line(
    *,
    dropped: str | None,
    report: BaseReport | None,
    tracked: bool,
    squeezing: bool,
    must_release: bool,
    engaged: bool,
    following: bool,
    note: str | None = None,
    lift: LiftLine | None = None,
) -> Row:
    """The base's row, the first that holds: the base grip's note; the line
    of the steps of the lift; a dropped drive_states; a base that does not
    report; each hold its report gives; no controller; no grip held; a
    squeeze to release first; a take, or the burst's end, pending; a base
    that does not follow yet; driving."""
    if note:
        return Row(_BASE_LABEL, note, _WAITING)
    if lift is not None:
        return Row(_BASE_LABEL, lift.text, _DRIVING if lift.moving else _WAITING)
    if dropped is not None:
        text = _DROPPED.format(reason=dropped)
        return Row(_BASE_LABEL, text, _NOT_REPORTING_MAGENTA)
    if report is None:
        return Row(_BASE_LABEL, _NOT_REPORTING, _NOT_REPORTING_MAGENTA)
    if report.follow_state is not FollowState.FOLLOWING:
        text = _HOLD_TEXTS[report.follow_state].format(mode=report.mode)
        return Row(_BASE_LABEL, text, _WAITING)
    if not tracked:
        return Row(_BASE_LABEL, "no controller", _RESTING)
    if not squeezing:
        return Row(_BASE_LABEL, "grip released", _RESTING)
    if must_release:
        return Row(_BASE_LABEL, "release the grip, then squeeze again", _WAITING)
    if not engaged:
        return Row(_BASE_LABEL, "taking the robot", _WAITING)
    if not following:
        return Row(_BASE_LABEL, "waiting for the base", _WAITING)
    return Row(_BASE_LABEL, "driving", _DRIVING)


def _row_of_base(base: BaseSource, chosen_pair, frame: XrFrame | None) -> Row:
    """The base's row as `base` and `frame` give it, on the pair of the base
    grip's phase while it has one, else the chosen robot's."""
    status = base.grip()
    phase_pair = pin_on(driven_pins(status.phase), Slot.BASE)
    pair = phase_pair if phase_pair is not None else chosen_pair
    report = base.reports.newest(pair)
    squeezing_hands = frozenset(hand for hand in Hand if hand_squeezing(frame, hand))
    tracked = frame is not None and bool(frame.hands)
    engaged = isinstance(status.phase, Engaged)
    return base_line(
        dropped=base.reports.dropped(pair),
        report=report,
        tracked=tracked,
        squeezing=bool(squeezing_hands),
        must_release=bool(squeezing_hands) and squeezing_hands <= status.must_release,
        engaged=engaged,
        following=engaged
        and follows_now(
            report,
            stops_in_flight=base.stops.in_flight(status.phase.robot),
            stop_ended_ns=base.stops.ended_at(status.phase.robot),
        ),
        note=status.note or None,
        lift=base.lift(),
    )


_ROBOT_COLOURS = {"driving": _DRIVING, "waiting": _WAITING, "resting": _RESTING}


def robot_row(line: RobotLine) -> Row:
    """The robot's row: the chosen robot and who holds it, or why the
    headset let go of it or cannot ask the fleet."""
    return Row("ROBOT", line.text, _ROBOT_COLOURS[line.tone])


def recorder_row(status: RecorderStatus | None) -> Row | None:
    """The recorder's row: red while an episode runs, amber while it saves;
    None hides the row.

    Outcomes (saved, finished, refused) flash on the row for a few seconds;
    recording state stays visible through them.
    """
    if status is None:
        return None
    note = status.note()
    if status.saving:
        # The frame counter freezes here; without this the row reads as a
        # stuck recording for however long the save takes.
        return Row("REC", "saving...", _WAITING)
    if status.recording:
        state = f"recording {status.frames}"
        return Row("REC", f"{state}, {note}" if note else state, _RECORDING)
    if note:
        return Row("REC", note, _WAITING)
    if status.finish_held:
        return Row("REC", "finishing...", _WAITING)
    return Row("REC", "idle", _RESTING)


def task_line(label: str | None) -> str:
    """The task line for a bound recorder. An unset label reads as missing
    rather than showing the placeholder like a chosen one, so the operator
    can tell an unnamed session from a named one at a glance."""
    return f"task: {label}" if label is not None else "task: NOT SET (unnamed)"


def snapshot(
    session: FrameSource,
    hands: Sequence[HandSource],
    stale_timeout_s: float,
    alerts: ActiveAlerts,
    health: motor_health.MotorHealthReports,
    recorder: RecorderStatus | None = None,
    task: str | None = None,
    posture: Callable[[], str | None] | None = None,
    robot: RobotLine | None = None,
    base: BaseSource | None = None,
    clock: Clock = REAL_CLOCK,
) -> PanelState:
    """This tick's panel content, read from the sources the streams read.
    The posture buttons are the right controller's, so their state goes on
    the right hand's row, or on the only row when the right hand has none.
    A hand's own note, why its squeeze was refused, comes first. The base
    gets a row while the chosen robot pairs one."""
    frame = fresh_frame(session, stale_timeout_s, clock)
    base_peer = base.peer() if base is not None else None
    # Only hands something listens to get a row; with nothing wired at all,
    # every hand shows so a misconfigured stack says why nothing drives.
    bound = [hand.bound() for hand in hands]
    wired = [binding for binding in bound if binding.wired]
    shown = wired if wired or base_peer is not None else bound
    has_posture_hand = any(b.hand.handedness == POSTURE_HAND for b in shown)
    noted = (
        POSTURE_HAND
        if has_posture_hand
        else (shown[0].hand.handedness if shown else None)
    )
    rows = []
    for binding in shown:
        hand = binding.hand
        sample = frame.hand(hand.handedness) if frame else None
        posture_note = (
            posture() if posture is not None and hand.handedness == noted else None
        )
        status = hand.grip()
        rows.append(
            hand_line(
                binding.label(lone=len(wired) == 1),
                arm_bound=binding.arm is not None,
                gripper_bound=binding.gripper is not None,
                tracked=sample is not None,
                squeezing=bool(sample and sample.squeezing),
                must_release=hand.handedness in status.must_release,
                follower_fresh=hand.measured.fresh(binding.arm, stale_timeout_s)
                is not None,
                engaged=hand.clutch.engaged,
                note=status.note or posture_note,
            )
        )
    recorder_line = recorder_row(recorder)
    robot_line = robot_row(robot) if robot is not None else None
    base_row = _row_of_base(base, base_peer, frame) if base_peer is not None else None
    extra_rows = (recorder_line, robot_line, base_row)
    assert len(rows) + sum(row is not None for row in extra_rows) <= _MAX_STATUS_ROWS
    return PanelState(
        headset_live=frame is not None,
        hands=tuple(rows),
        robot=robot_line,
        base=base_row,
        alerts=alert_lines(alerts.active()),
        alerts_bound=alerts.producers_bound,
        health=health_lines(motor_health.health_rows(health.by_instance())),
        health_bound=health.producers_bound,
        recorder=recorder_line,
        # The recorder's presence is what decides the line exists; the label's
        # own absence is a state drawn on it.
        task=task_line(task) if recorder is not None else None,
    )


def _text(
    frame: np.ndarray,
    body: str,
    origin: tuple[int, int],
    scale: float,
    colour: tuple[int, int, int],
) -> None:
    cv2.putText(frame, body, origin, _FONT, scale, colour, _STROKE, cv2.LINE_AA)


# Below this fraction of the intended scale the glyphs stop surviving VP8,
# which blurs fine strokes. Past it the text is truncated rather than shrunk
# further: a readable prefix naming the joint beats an unreadable smear of
# the whole message.
_MIN_SCALE_FRACTION = 0.55
_ELLIPSIS = "..."


# Memoized: the status panel refits its rows on every redraw, and the
# truncation branch measures once per dropped character. The result is
# pure in the arguments, so a re-drawn row costs one cache lookup.
@lru_cache(maxsize=256)
def fit_text(
    text: str, font: int, scale: float, thickness: int, available_px: int
) -> tuple[str, float]:
    """`text` and the scale to draw it at, fitted inside `available_px`.

    Shrinks first, then truncates once shrinking would cost legibility.
    """
    if available_px <= 0:
        return "", scale
    if cv2.getTextSize(text, font, scale, thickness)[0][0] <= available_px:
        return text, scale
    floor = scale * _MIN_SCALE_FRACTION
    if cv2.getTextSize(text, font, floor, thickness)[0][0] > available_px:
        # Even the legibility floor cannot hold the whole text: keep the
        # floor and drop characters off the end instead.
        kept = text
        while kept and (
            cv2.getTextSize(kept + _ELLIPSIS, font, floor, thickness)[0][0]
            > available_px
        ):
            kept = kept[:-1]
        return (kept + _ELLIPSIS if kept else ""), floor
    # The whole text fits at the floor but not at full scale, so the largest
    # fitting scale lies between them. Rendered widths are a stair-stepped
    # function of scale (glyph widths round up), which defeats proportional
    # estimation near the boundary; bisection pins it in a dozen passes.
    lo, hi = floor, scale
    for _ in range(12):
        mid = (lo + hi) / 2.0
        if cv2.getTextSize(text, font, mid, thickness)[0][0] <= available_px:
            lo = mid
        else:
            hi = mid
    return text, lo


def _fitted(body: str, scale: float, width: int) -> tuple[str, float]:
    """`body` and the scale to draw it at, fitted inside the margins.

    An alert that runs off the edge loses the joint or the number the operator
    needs, so long messages shrink before they lose their tail.
    """
    return fit_text(body, _FONT, scale, _STROKE, width)


def render(state: PanelState) -> np.ndarray:
    """The panel as one BGR frame, ready for the encoder."""
    frame = np.full((_HEIGHT, _WIDTH, 3), _BACKGROUND, dtype=np.uint8)
    _text(frame, "xr_commander", (_MARGIN_X, _TITLE_BASELINE), _TITLE_SCALE, _HEADING)
    live = state.headset_live
    link, colour = ("headset live", _DRIVING) if live else ("headset stale", _WAITING)
    _text(frame, link, (_MARGIN_X, _LINK_BASELINE), _BODY_SCALE, colour)
    # Session-wide context like the link state, so it shares that line rather
    # than a status row: the row band is full at _MAX_STATUS_ROWS, and the
    # sections below are laid out from it.
    if state.task is not None:
        fitted, scale = _fitted(state.task, _BODY_SCALE, _WIDTH - _MARGIN_X - _STATE_X)
        _text(frame, fitted, (_STATE_X, _LINK_BASELINE), scale, _HEADING)
    rows = (
        ((state.robot,) if state.robot else ())
        + state.hands
        + ((state.base,) if state.base else ())
        + ((state.recorder,) if state.recorder else ())
    )
    for index, row in enumerate(rows):
        baseline = _FIRST_ROW_BASELINE + index * _ROW_STEP
        _text(frame, row.label, (_MARGIN_X, baseline), _BODY_SCALE, _HEADING)
        body, scale = _fitted(row.state, _BODY_SCALE, _WIDTH - _MARGIN_X - _STATE_X)
        _text(frame, body, (_STATE_X, baseline), scale, row.colour)
    _render_alerts(frame, state.alerts, state.alerts_bound)
    _render_health(frame, state.health, state.health_bound)
    return frame


def _render_alerts(
    frame: np.ndarray, alerts: tuple[PanelLine, ...], bound: bool
) -> None:
    """The alert section, headed even when empty so a quiet robot reads as
    quiet; absent while nothing is wired to the slot.
    """
    if not alerts and not bound:
        return
    cv2.rectangle(
        frame,
        (_MARGIN_X, _RULE_Y),
        (_WIDTH - _MARGIN_X, _RULE_Y + _RULE_HEIGHT),
        _RULE,
        thickness=-1,
    )
    _text(frame, "ALERTS", (_MARGIN_X, _ALERTS_TITLE_BASELINE), _BODY_SCALE, _HEADING)
    if not alerts:
        _text(frame, "none", (_STATE_X, _ALERTS_TITLE_BASELINE), _BODY_SCALE, _RESTING)
        return
    usable = _WIDTH - 2 * _MARGIN_X
    for index, line in enumerate(alerts):
        baseline = _FIRST_ALERT_BASELINE + index * _ALERT_STEP
        body, scale = _fitted(line.text, _ALERT_SCALE, usable)
        _text(frame, body, (_MARGIN_X, baseline), scale, line.colour)


def _render_health(
    frame: np.ndarray, health: tuple[PanelLine, ...], bound: bool
) -> None:
    """The motor health section, headed even when empty like the alerts, and
    absent like them while nothing is wired.

    An empty section with producers wired reads "no reports" in the quiet
    colour: the contract mandates a report per 500 ms, so a wired slot that
    has heard nothing is itself a finding. Sources never received draw no
    rows at all.
    """
    if not health and not bound:
        return
    cv2.rectangle(
        frame,
        (_MARGIN_X, _MOTORS_RULE_Y),
        (_WIDTH - _MARGIN_X, _MOTORS_RULE_Y + _RULE_HEIGHT),
        _RULE,
        thickness=-1,
    )
    _text(frame, "MOTORS", (_MARGIN_X, _MOTORS_TITLE_BASELINE), _BODY_SCALE, _HEADING)
    if not health:
        _text(
            frame,
            "no reports",
            (_STATE_X, _MOTORS_TITLE_BASELINE),
            _BODY_SCALE,
            _NOT_REPORTING_MAGENTA,
        )
        return
    usable = _WIDTH - 2 * _MARGIN_X
    for index, line in enumerate(health):
        baseline = _FIRST_HEALTH_BASELINE + index * _HEALTH_STEP
        body, scale = _fitted(line.text, _HEALTH_SCALE, usable)
        _text(frame, body, (_MARGIN_X, baseline), scale, line.colour)


async def stream_status(
    sink: FrameSink,
    *,
    session: FrameSource,
    hands: Sequence[HandSource],
    settings: Settings,
    token: CancellationToken,
    alerts: ActiveAlerts,
    health: motor_health.MotorHealthReports,
    recorder: Callable[[], RecorderStatus | None],
    read_task: Callable[[], str | None],
    posture: Callable[[], str | None],
    robot: Callable[[], RobotLine],
    base: BaseSource,
    clock: Clock = REAL_CLOCK,
) -> None:
    """Publish the panel until shutdown, re-drawing only on a change.

    `recorder`, `read_task` and `robot` are read per frame: the chosen robot
    decides whether a recorder row and a task line are drawn, and what the
    robot row says.

    Latched: a failing render would repeat every frame, and the panel going
    dark is not worth killing a session over.
    """
    failing = Latch()
    drawn: PanelState | None = None
    frame: np.ndarray | None = None
    async for _ in ticks(1.0 / _PUBLISH_HZ, token, clock):
        try:
            state = snapshot(
                session,
                hands,
                settings.stale_timeout_s,
                alerts,
                health,
                recorder(),
                read_task(),
                posture=posture,
                robot=robot(),
                base=base,
                clock=clock,
            )
            if state != drawn or frame is None:
                frame, drawn = render(state), state
            sink.put_frame(frame)
            failing.clear()
        except Exception as e:
            failing.trip(f"status panel frame failed: {e!r}")
