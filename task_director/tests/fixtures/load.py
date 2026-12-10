"""Loads the recorded table-top scenes of tests/fixtures as `Frame`s (tests only).

`load_ground_truth` reads the evaluator-only ground truth; production code never
sees it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from brainlib.frame import Frame, Intrinsics
from brainlib.geometry import make_transform

FIXTURES = Path(__file__).resolve().parent
SCENES = ("a", "b", "c")


def scene_dir(scene: str) -> Path:
    path = FIXTURES / f"scene_{scene}"
    if not path.is_dir():
        raise FileNotFoundError(path)
    return path


def load_meta(scene: str) -> dict:
    return json.loads((scene_dir(scene) / "meta.json").read_text())


def load_frame(scene: str, camera: str = "chest") -> Frame:
    """The recorded capture of `camera` ("chest", "wrist_left" or "wrist_right") in `scene`."""
    root = scene_dir(scene)
    meta = load_meta(scene)
    name = camera if camera != "chest" else "chest_color"
    header = meta[name]["header"]
    rgb = np.asarray(Image.open(root / f"{camera}{'_color' if camera == 'chest' else ''}.jpg").convert("RGB"), dtype=np.uint8)
    pose = meta[f"{camera}_T_base"]
    T = make_transform(pose["position"], pose["orientation"])
    depth = depth_intr = None
    if camera == "chest":
        color_intr = Intrinsics.from_wire(meta["chest_color_intrinsics"])
        depth_intr = Intrinsics.from_wire(meta["chest_depth_intrinsics"])
        raw = np.asarray(Image.open(root / "chest_depth.png"), dtype=np.uint16)
        unit = float(meta["chest_depth_info"]["depth_unit"])
        depth = raw.astype(np.float32) * np.float32(unit)
        depth[raw == 0] = np.nan
        assert meta["chest_depth"]["header"]["capture_index"] == header["capture_index"]
    else:
        color_intr = Intrinsics.from_wire(meta[f"{camera}_intrinsics"])
    assert rgb.shape[:2] == (color_intr.height, color_intr.width)
    return Frame(
        camera=camera,
        frame_id=header["frame"],
        robot_frame=pose["frame"],
        timestamp=header["timestamp"],
        capture_index=int(header["capture_index"]),
        rgb=rgb,
        color_intrinsics=color_intr,
        T_base_camera=T,
        depth=depth,
        depth_intrinsics=depth_intr,
    )


@dataclass(frozen=True)
class TruthObject:
    name: str
    asset_id: str
    position_base: np.ndarray  # the asset's origin in the robot frame (m)
    orientation_world: np.ndarray  # [x, y, z, w]; the robot base has identity orientation in these scenes


def load_ground_truth(scene: str) -> dict:
    """Ground truth in the robot frame: `{"robot_position_world", "objects": [TruthObject]}`.

    The scenes' robot base has identity orientation in the world, so
    `p_base = p_world - robot_position`. The table and the robot's riser are left out.
    """
    data = json.loads((scene_dir(scene) / "ground_truth.json").read_text())
    robot = next(r for r in data["robots"]["robots"] if r["robot"] == "alpha")
    assert np.allclose(robot["orientation"], [0, 0, 0, 1], atol=1e-6)
    origin = np.asarray(robot["position"], dtype=np.float64)
    objects = [
        TruthObject(
            name=o["name"],
            asset_id=o["asset_id"],
            position_base=np.asarray(o["position"], dtype=np.float64) - origin,
            orientation_world=np.asarray(o["orientation"], dtype=np.float64),
        )
        for o in data["objects"]["objects"]
        if o["name"] not in ("table",) and o["source"] != "riser"
    ]
    return {"robot_position_world": origin, "objects": objects}
