"""Split the test units of the repository into the shards of the node tests.

A test unit is a project that owns tests: a cargo workspace, or the directory
of the pyproject.toml that pytest runs a suite from. Each shard is a job of
its own, on a runner of its own, with a sticky disk of its own. So a spot
interruption stops one shard, and the attempt that follows runs that shard
again, not the full set.

The split is over every unit of the checkout, never over the units that one
change selects. A unit is then always in the same shard, and the sticky disk
of that shard holds its caches (its test image and its cargo target dir) for
each run that tests it.

SHARD_COUNT is 4. On the 20 most recent full runs of the push to main, to
2026-12-02, the job that ran every unit one after the other took 84 minutes
(median), and the units in it took 85 minutes added together. Four shards of
about 21 minutes of units each, with the setup and the checks of each job
(about 3 minutes for a quarter of the units: peppy, the daemon, the
interface generation, the lockfile check and the manifest check), keep each
shard near 25 minutes. A job of 15 to 30 minutes had 4.6% of its spot
runs interrupted in the 30 days to 2026-12-02, and a job of 30 minutes or
more 11.2%.
"""

from collections.abc import Iterable, Mapping

SHARD_COUNT = 4

# The median minutes that each unit took in the 20 most recent full runs of
# the push to main, to 2026-12-02: from the start of its first log group
# (the build of its test image, `cargo test: <unit>` or `pytest: <unit>`) to
# the start of the next unit. Measure them again when the balance of the
# shards drifts. A unit that is not here is put after the recorded ones (see
# assign_shards), so that a new unit moves no other unit to another shard.
RECORDED_MINUTES: Mapping[str, float] = {
    "openarm/backbone": 8.5,
    "motion_planner": 6.6,
    "base_navigator": 5.1,
    "botshare/backbone": 4.0,
    "rerun_viewer": 4.0,
    "robot_initializer": 3.4,
    "lerobot_recorder": 3.2,
    "openarm/web_commander": 2.9,
    "workflow_director": 2.9,
    "camera_geometry_check": 2.7,
    "example_robot/my_robot_backbone/my_rust_robot_backbone": 2.5,
    "openarm/ker": 2.5,
    "uvc_camera/linux": 2.5,
    "example_robot/my_robot_arm/my_rust_robot_arm": 2.4,
    "openarm/arm": 2.4,
    "example_robot/my_robot_brain/my_rust_robot_brain": 2.3,
    "realsense_d4xx": 2.3,
    "so101/backbone": 2.3,
    "uvc_camera/mock_rust": 2.2,
    "uvc_camera_controls_tests": 2.2,
    "openarm/gripper": 2.1,
    "sim_rgb_camera": 2.1,
    "sim_rgbd_camera": 2.1,
    "transform_server": 2.1,
    "uvc_camera_video_reconstruction/rust": 2.0,
    "zed_camera": 2.0,
    "xr_commander": 1.1,
    "sim_isaac/tests": 0.9,
    "sim_mujoco/tests": 0.7,
    "so101/follower": 0.7,
    "so101/leader": 0.5,
    "ai_brain_vla": 0.4,
    "uvc_camera/mock_python": 0.4,
    "vlm_router_brain": 0.2,
    "example_robot/my_robot_backbone/my_python_robot_backbone": 0.1,
    "example_robot/my_robot_brain/my_python_robot_brain": 0.1,
    "example_robot/reactive_policy": 0.1,
    "isaac_webviewer/tests": 0.1,
    "scene_commander/tests": 0.1,
}

# The minutes given to a unit that RECORDED_MINUTES does not name: about the
# median of a Rust node.
UNRECORDED_MINUTES = 2.5


class StaleRecordError(ValueError):
    """RECORDED_MINUTES names a unit that the checkout does not hold."""


def assign_shards(
    units: Iterable[str], shard_count: int, recorded_minutes: Mapping[str, float]
) -> dict[str, int]:
    """The shard, from 1 to *shard_count*, of each unit.

    Each unit goes to the shard with the fewest minutes so far, the lowest
    number first when two shards have the same minutes. The recorded units go
    first, the longest first and then by name, so that each shard gets about
    the same minutes. The unrecorded units go after them, by name, with
    UNRECORDED_MINUTES each. The same units always give the same shards.

    A unit that *recorded_minutes* names and *units* does not is an error:
    its minutes would move other units to other shards for a unit that no
    run tests.
    """
    units = set(units)
    stale = sorted(set(recorded_minutes) - units)
    if stale:
        raise StaleRecordError(
            "RECORDED_MINUTES of .github/scripts/shard_plan.py names units that "
            f"the checkout does not hold: {', '.join(stale)}. Remove them."
        )
    recorded = sorted(
        (unit for unit in units if unit in recorded_minutes),
        key=lambda unit: (-recorded_minutes[unit], unit),
    )
    unrecorded = sorted(unit for unit in units if unit not in recorded_minutes)

    minutes = [0.0] * shard_count
    shards = {}
    for unit in [*recorded, *unrecorded]:
        index = min(range(shard_count), key=lambda shard: (minutes[shard], shard))
        shards[unit] = index + 1
        minutes[index] += recorded_minutes.get(unit, UNRECORDED_MINUTES)
    return shards
