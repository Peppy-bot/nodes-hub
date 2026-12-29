"""The launch parameters the node refuses before it starts, in the order it
checks them."""

import pytest

from lerobot_recorder import params as params_mod
from lerobot_recorder.plan import LinkKind
from tests.support import make_params


def test_good_parameters_parse_into_the_config():
    config = params_mod.parse(make_params(fps=15, image_writer_threads=2, max_staleness_s=0.75))
    assert (config.fps, config.image_writer_threads, config.max_staleness_s) == (15, 2, 0.75)
    assert str(config.storage.root) == "/tmp/unused"
    assert config.storage.s3 is None


@pytest.mark.parametrize(
    ("overrides", "refusal"),
    [
        ({"fps": 0}, "fps must be positive"),
        ({"image_writer_threads": 0}, "image_writer_threads must be positive"),
        ({"max_staleness_s": 0.0}, "max_staleness_s must be positive, got 0.0"),
        ({"max_staleness_s": -1.0}, "max_staleness_s must be positive"),
        ({"max_staleness_s": float("nan")}, "max_staleness_s must be positive, got nan"),
        ({"max_staleness_s": float("inf")}, "max_staleness_s must be positive, got inf"),
        ({"storage_root": "relative"}, "storage_root must be an absolute path"),
        # Every parameter refused at once: the first checked names the fault.
        (
            {
                "fps": -1,
                "image_writer_threads": 0,
                "storage_root": "relative",
                "max_staleness_s": 0.0,
            },
            "fps must be positive",
        ),
        ({"image_writer_threads": 0, "storage_root": "relative"}, "image_writer_threads"),
        ({"storage_root": "relative", "max_staleness_s": 0.0}, "storage_root"),
    ],
)
def test_a_refused_parameter_is_named(overrides, refusal):
    with pytest.raises(ValueError, match=refusal):
        params_mod.parse(make_params(**overrides))


def test_the_limb_names_parse_in_link_order():
    config = params_mod.parse(
        make_params(joint_names="left_arm right_arm", gripper_names="gripper_2")
    )
    assert config.limb_names == {
        LinkKind.JOINT: ("left_arm", "right_arm"),
        LinkKind.GRIPPER: ("gripper_2",),
    }
    no_gripper = params_mod.parse(make_params(joint_names="arm", gripper_names=""))
    assert no_gripper.limb_names == {LinkKind.JOINT: ("arm",), LinkKind.GRIPPER: ()}


@pytest.mark.parametrize(
    ("text", "refused"),
    [
        ("Left_arm", "Left_arm"),
        ("left-arm", "left-arm"),
        ("left_arm,right_arm", "left_arm,right_arm"),
        ("left_arm\tright_arm", "left_arm\tright_arm"),
        ("left_arm\n", "left_arm\n"),
        ("___", "___"),
        # A space too many leaves an empty name between two spaces.
        (" ", ""),
        ("left_arm  right_arm", ""),
        (" left_arm", ""),
        ("left_arm ", ""),
    ],
)
@pytest.mark.parametrize(
    ("parameter", "slot"), [("joint_names", "joints"), ("gripper_names", "grippers")]
)
def test_a_name_that_no_dataset_column_can_start_with_is_refused(parameter, slot, text, refused):
    with pytest.raises(ValueError) as raised:
        params_mod.parse(make_params(**{"joint_names": "arm", parameter: text}))
    assert str(raised.value) == (
        f"{parameter} is {text!r}, and {refused!r} in it is no limb name: write one name for "
        f"each link of `{slot}`, in link order, of lowercase letters, digits and underscores, "
        f"with one space between two names"
    )


@pytest.mark.parametrize(
    ("names", "refusal"),
    [
        (
            {"joint_names": "arm arm"},
            "joint_names names a link of `joints` 'arm', and joint_names names another limb so",
        ),
        (
            {"joint_names": "arm", "gripper_names": "arm"},
            "gripper_names names a link of `grippers` 'arm', and joint_names names another limb so",
        ),
    ],
)
def test_a_name_that_two_limbs_share_is_refused(names, refusal):
    with pytest.raises(ValueError) as raised:
        params_mod.parse(make_params(**names))
    assert str(raised.value) == (
        f"{refusal}: write a name of its own for each link of `joints` and `grippers`"
    )
