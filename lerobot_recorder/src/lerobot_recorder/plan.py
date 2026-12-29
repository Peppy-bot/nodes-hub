"""What this launch records: the limbs and the cameras that the launcher links,
read once at startup.

The limb slots are `zero_or_more`, so the robot's shape comes from the launcher
rather than this node: it links the device that measures each limb, a driver or
one endpoint of a simulation, and names the links in order in `joint_names` and
`gripper_names`. joint_link and gripper_link messages carry no joint names, so
dataset dimension names derive from the limb's name plus joint index
(left_arm_j0, left_gripper_opening): a physical robot and a simulated one that
get the same names record dimensions of the same names, whatever their nodes
are called.
Joint counts and which optional vectors a device delivers are discovered from
its first message and locked into the schema at the first episode. Each camera
producer becomes one dataset image key derived from its instance id, in link
order.

The set of a slot is live: when a copy joins or leaves, the daemon replaces the
whole set, in the order of the new plan. So a place in the set says nothing
about a limb. The plan pins each name to the full address of its device (core
node, instance and endpoint), and nothing reads the set again.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum

from peppylib import ProducerRef


class LinkKind(Enum):
    """A kind of limb: the slot that links its devices, and the launch
    parameter that names them."""

    JOINT = ("joints", "joint_names")
    GRIPPER = ("grippers", "gripper_names")

    def __init__(self, slot: str, names_parameter: str) -> None:
        self.slot = slot
        self.names_parameter = names_parameter


@dataclass(frozen=True)
class Limb:
    """One recorded limb: the device that measures it and takes its commands,
    and the name its dataset dimensions start with."""

    device: ProducerRef
    kind: LinkKind
    name: str

    @property
    def label(self) -> str:
        """How this limb is named in operator-facing messages."""
        return f"{self.name} ({self.device.link_target()})"


# The part of a dataset key that a limb gives: at least one letter or digit.
_LIMB_NAME = re.compile(r"_*[a-z0-9][a-z0-9_]*")


def parse_limb_names(texts: Mapping[LinkKind, str]) -> dict[LinkKind, tuple[str, ...]]:
    """The names of each kind of limb, in link order, from the text of its
    launch parameter. ValueError for a name no dataset key can hold, and for
    one that two limbs would share."""
    used: dict[str, LinkKind] = {}
    names = {}
    for kind, text in texts.items():
        names[kind] = tuple(text.split(" ")) if text else ()
        for name in names[kind]:
            if _LIMB_NAME.fullmatch(name) is None:
                raise ValueError(
                    f"{kind.names_parameter} is {text!r}, and {name!r} in it is no limb name: "
                    f"write one name for each link of `{kind.slot}`, in link order, of lowercase "
                    f"letters, digits and underscores, with one space between two names"
                )
            if name in used:
                raise ValueError(
                    f"{kind.names_parameter} names a link of `{kind.slot}` {name!r}, and "
                    f"{used[name].names_parameter} names another limb so: write a name of its "
                    f"own for each link of `joints` and `grippers`"
                )
            used[name] = kind
    return names


def sanitize_key(instance_id: str) -> str:
    """Dataset feature keys allow [a-z0-9_] only."""
    key = re.sub(r"[^a-z0-9_]", "_", instance_id.lower())
    return key or "source"


def depth_image_key(name: str) -> str:
    """The dataset image key of rgbd camera `name`'s depth stream."""
    return f"{name}_depth"


def assign_camera_names(
    used_names: set[str], instance_ids: list[str], *, with_depth: bool
) -> list[str]:
    """Unique dataset image keys for one camera slot, in binding order. An
    rgbd camera also reserves its derived '<name>_depth' key, so a camera
    named x_depth can never collide with rgbd camera x."""
    names = []
    for instance_id in instance_ids:
        name = sanitize_key(instance_id)
        while name in used_names or (with_depth and depth_image_key(name) in used_names):
            name = f"{name}_cam"
        used_names.add(name)
        if with_depth:
            used_names.add(depth_image_key(name))
        names.append(name)
    return names


@dataclass(frozen=True)
class CameraEntry:
    producer: ProducerRef
    name: str


@dataclass(frozen=True)
class RecordingPlan:
    limbs: tuple[Limb, ...]
    color_cameras: tuple[CameraEntry, ...]
    rgbd_cameras: tuple[CameraEntry, ...]
    color_index: dict[ProducerRef, int]
    rgbd_index: dict[ProducerRef, int]


@dataclass(frozen=True)
class BoundSources:
    """One read of everything the launcher linked, in link order: the only
    input `discover` consumes. The boot config seeds every slot with the
    launch's membership, so this answers the robot's shape from setup onward."""

    limbs: Mapping[LinkKind, tuple[ProducerRef, ...]]
    color_producers: tuple[ProducerRef, ...]
    rgbd_producers: tuple[ProducerRef, ...]


def read_bound_sources(node_runner) -> BoundSources:
    """Reads every slot. The generated modules are imported on call, so the
    pure planning logic stays importable without them."""
    from peppygen.consumed_topics.color_cameras import (
        video_stream as color_cameras_video_stream,
    )
    from peppygen.consumed_topics.rgbd_cameras import (
        video_stream as rgbd_cameras_video_stream,
    )
    from peppygen.write_access import grippers, joints

    return BoundSources(
        limbs={
            LinkKind.JOINT: tuple(joints.bound_producers(node_runner)),
            LinkKind.GRIPPER: tuple(grippers.bound_producers(node_runner)),
        },
        color_producers=tuple(color_cameras_video_stream.bound_producers(node_runner)),
        rgbd_producers=tuple(rgbd_cameras_video_stream.bound_producers(node_runner)),
    )


def _pin_limbs(
    kind: LinkKind, devices: tuple[ProducerRef, ...], names: tuple[str, ...]
) -> tuple[Limb, ...]:
    """The limbs of one slot, name N at link N."""
    if len(names) != len(devices):
        linked = ", ".join(device.link_target() for device in devices) or "none"
        raise ValueError(
            f"{kind.names_parameter} holds {len(names)} name(s) ({' '.join(names) or 'none'}) "
            f"for the {len(devices)} link(s) of `{kind.slot}` ({linked}): write one name for "
            f"each link, in link order, with one space between two names, and \"\" for a slot "
            f"with no link"
        )
    return tuple(
        Limb(device=device, kind=kind, name=name)
        for device, name in zip(devices, names, strict=True)
    )


def discover(
    bound: BoundSources, limb_names: Mapping[LinkKind, tuple[str, ...]]
) -> RecordingPlan:
    limbs = tuple(
        limb for kind in LinkKind for limb in _pin_limbs(kind, bound.limbs[kind], limb_names[kind])
    )
    if not limbs:
        raise ValueError(
            "no limb is linked; a dataset with no observation.state and no action "
            "records nothing a policy can be trained on: link the robot's limbs on "
            "`joints` and `grippers`"
        )

    used_names: set[str] = set()

    def camera_entries(producers, *, with_depth: bool) -> tuple[CameraEntry, ...]:
        ids = [p.instance_id for p in producers]
        names = assign_camera_names(used_names, ids, with_depth=with_depth)
        return tuple(
            CameraEntry(producer=p, name=name)
            for p, name in zip(producers, names, strict=True)
        )

    color = camera_entries(bound.color_producers, with_depth=False)
    rgbd = camera_entries(bound.rgbd_producers, with_depth=True)

    return RecordingPlan(
        limbs=limbs,
        color_cameras=color,
        rgbd_cameras=rgbd,
        color_index={e.producer: i for i, e in enumerate(color)},
        rgbd_index={e.producer: i for i, e in enumerate(rgbd)},
    )
