from types import SimpleNamespace

import pytest
from so101.device import BUS_MAX_RATE_HZ

from so101_backbone import params as params_mod
from so101_backbone.params import UpstreamMode

GOOD = {
    "upstream_mode": "joints",
    "control_rate_hz": 60,
    "max_joint_velocity_rad_s_1": 2.0,
    "max_joint_velocity_rad_s_2": 2.0,
    "max_joint_velocity_rad_s_3": 2.0,
    "max_joint_velocity_rad_s_4": 2.0,
    "max_joint_velocity_rad_s_5": 2.0,
    "max_joint_acceleration_rad_s2_1": 38.96,
    "max_joint_acceleration_rad_s2_2": 38.96,
    "max_joint_acceleration_rad_s2_3": 38.96,
    "max_joint_acceleration_rad_s2_4": 38.96,
    "max_joint_acceleration_rad_s2_5": 38.96,
    "max_stream_ee_velocity_m_s": 1.5,
    "max_gripper_rate_frac_s": 10.0,
    "start_tolerance_rad": 0.05,
    "lookup_timeout_s": 0.1,
    "stop_answer_timeout_s": 1.5,
    "follower_stale_timeout_s": 0.1,
}


def parse(**overrides):
    return params_mod.parse(SimpleNamespace(**{**GOOD, **overrides}))


def test_good_config_parses():
    config = parse()
    assert config.upstream_mode is UpstreamMode.JOINTS
    assert config.max_joint_velocity_rad_s == (2.0,) * 5


def test_the_joint_path_parameters_parse():
    config = parse()
    assert config.max_joint_acceleration_rad_s2 == (38.96,) * 5
    assert config.start_tolerance_rad == 0.05


def test_the_stop_answer_timeout_parses():
    assert parse().stop_answer_timeout_s == 1.5


def test_pose_mode_parses():
    assert parse(upstream_mode="pose").upstream_mode is UpstreamMode.POSE


@pytest.mark.parametrize("timeout_s", [0.0, 0.1, 1.0])
def test_a_lookup_timeout_from_0_to_1_s_parses(timeout_s):
    assert parse(lookup_timeout_s=timeout_s).lookup_timeout_s == timeout_s


@pytest.mark.parametrize("timeout_s", [-0.1, 1.5, float("nan"), float("inf")])
def test_a_lookup_timeout_transform_lookup_does_not_take_is_refused_naming_it(timeout_s):
    with pytest.raises(ValueError, match="^lookup_timeout_s is .*: set it from 0 to 1 s"):
        parse(lookup_timeout_s=timeout_s)


@pytest.mark.parametrize(
    ("control_rate_hz", "timeout_s"), [(60, 1 / 60), (60, 0.1), (60, 0.5), (10, 0.1)]
)
def test_a_follower_stale_timeout_from_one_control_period_to_half_a_second_parses(
    control_rate_hz, timeout_s
):
    config = parse(control_rate_hz=control_rate_hz, follower_stale_timeout_s=timeout_s)
    assert config.follower_stale_timeout_s == timeout_s


@pytest.mark.parametrize(
    ("control_rate_hz", "timeout_s", "period"),
    [
        (60, 0.016, "0.0166667"),
        (10, 0.05, "0.1"),
        (60, 0.51, "0.0166667"),
        (60, float("nan"), "0.0166667"),
        (60, float("inf"), "0.0166667"),
    ],
)
def test_a_follower_stale_timeout_outside_its_bounds_is_refused_naming_them(
    control_rate_hz, timeout_s, period
):
    with pytest.raises(
        ValueError,
        match=(
            rf"^follower_stale_timeout_s is .*: set it from {period} s, one period of "
            rf"control_rate_hz {control_rate_hz}, to 0\.5 s$"
        ),
    ):
        parse(control_rate_hz=control_rate_hz, follower_stale_timeout_s=timeout_s)


@pytest.mark.parametrize(
    "field,value",
    [
        ("upstream_mode", "cartesian"),
        ("control_rate_hz", 0),
        ("max_joint_velocity_rad_s_3", 0.0),
        ("max_gripper_rate_frac_s", -1.0),
        ("max_stream_ee_velocity_m_s", 0.0),
        ("stop_answer_timeout_s", 0.0),
        ("stop_answer_timeout_s", float("inf")),
        # The ceiling, not just the floor: one past BUS_MAX_RATE_HZ, so raising
        # the bound without revisiting this row cannot pass unnoticed.
        ("control_rate_hz", BUS_MAX_RATE_HZ + 1),
    ],
)
def test_bad_config_is_refused(field, value):
    with pytest.raises(ValueError):
        parse(**{field: value})


@pytest.mark.parametrize(
    "field,value",
    [
        ("max_joint_acceleration_rad_s2_2", 0.0),
        ("max_joint_acceleration_rad_s2_5", float("inf")),
        ("start_tolerance_rad", 0.0),
        ("start_tolerance_rad", float("nan")),
    ],
)
def test_a_bad_joint_path_parameter_is_refused(field, value):
    with pytest.raises(ValueError):
        parse(**{field: value})
