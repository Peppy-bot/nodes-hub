"""The MuJoCo base image, the node's def and these suites hold one MuJoCo: the
version sim_base_images/requirements.mujoco.txt pins.

build_base_images.sh reads the version of the image's tag out of that file,
so the publisher runs here against a copy of the tree, with a docker that
records what it is asked for and builds nothing.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

_NODE_DIR = Path(__file__).resolve().parents[1]
# Where the base images of both simulation nodes are built from.
_IMAGES_DIR = _NODE_DIR.parent / "sim_base_images"
_REQUIREMENTS = (_IMAGES_DIR / "requirements.mujoco.txt").read_text()
_IMAGE = "ghcr.io/peppy-bot/sim-mujoco"

# What the publisher reads back from docker: the host-network entitlement of
# its builder, and the platforms that builder offers.
_FAKE_DOCKER = r"""import json
import os
import sys

with open(os.environ["MOCK_DOCKER_LOG"], "a") as log:
    log.write(json.dumps(sys.argv[1:]) + "\n")
print("network.host linux/amd64 linux/arm64")
"""


def _from_tags(definition: str) -> list[str]:
    return re.findall(r"^From:\s+(.*)$", definition, re.MULTILINE)


def _publish(
    tmp_path, requirements: str = _REQUIREMENTS, *, engine="mujoco",
    remote_digest=None, dirty=None, old_python=False,
):
    """Runs the publisher on a copy of the tree that
    holds `requirements`. Returns its result, the tags it asked docker to
    build and push, and the node's def as it left it."""
    images_dir = tmp_path / "sim_base_images"
    images_dir.mkdir()
    script = images_dir / "build_base_images.sh"
    shutil.copyfile(_IMAGES_DIR / script.name, script)
    (images_dir / "requirements.mujoco.txt").write_text(requirements)
    definition = tmp_path / f"sim_{engine}" / "apptainer.def"
    definition.parent.mkdir()
    shutil.copyfile(_NODE_DIR.parent / f"sim_{engine}" / definition.name, definition)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    docker = bin_dir / "docker"
    docker.write_text(f"#!{sys.executable}\n{_FAKE_DOCKER}")
    docker.chmod(0o755)
    docker_log = tmp_path / "docker.jsonl"
    secrets = {}
    if engine == "isaac":
        secrets = {"WALDO_R2_ACCESS_KEY_ID": "key", "WALDO_R2_SECRET_ACCESS_KEY": "secret"}
        digest = "sha256:" + "a" * 64
        (images_dir / "isaac_layers.py").write_text(f"print({digest!r})")
        python = bin_dir / "python3"
        if old_python:
            python.write_text("#!/bin/sh\nexit 1\n")
            python.chmod(0o755)
        else:
            python.symlink_to(sys.executable)
        (bin_dir / "zstd").symlink_to(docker)
        regctl = bin_dir / "regctl"
        regctl.write_text(
            "#!/bin/sh\n"
            'echo "$@" >> "$PWD/regctl.log"\n'
            f'if [ "$2" = digest ]; then echo "{remote_digest or digest}"; fi\n'
        )
        regctl.chmod(0o755)
    env = {
        "PATH": f"{bin_dir}{os.pathsep}{os.defpath}",
        "MOCK_DOCKER_LOG": str(docker_log),
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        **secrets,
    }

    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, env=env, check=True)

    git("init", "--quiet")
    git("add", "sim_base_images")
    git("-c", "user.name=test", "-c", "user.email=test@example.invalid",
        "commit", "--quiet", "-m", "Build inputs")
    if dirty in ("staged", "unstaged"):
        (images_dir / "requirements.mujoco.txt").write_text("# local edit")
        if dirty == "staged":
            git("add", "sim_base_images")
    elif dirty == "untracked":
        (images_dir / "untracked").touch()

    result = subprocess.run(
        ["bash", str(script), f"--{engine}-only"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    calls = (
        [json.loads(line) for line in docker_log.read_text().splitlines()]
        if docker_log.exists()
        else []
    )
    tags = [
        call[call.index("-t") + 1] for call in calls if call[:2] == ["buildx", "build"]
    ]
    return result, tags, definition.read_text()


@pytest.mark.parametrize("dirty", ["staged", "unstaged", "untracked"])
def test_uncommitted_inputs_stop_publication_before_docker(tmp_path, dirty):
    result, tags, _ = _publish(tmp_path, engine="isaac", dirty=dirty)
    assert result.returncode != 0
    assert "commit the sim_base_images inputs" in result.stderr
    assert not tags
    assert not (tmp_path / "docker.jsonl").exists()


def test_unsupported_python_stops_isaac_before_docker(tmp_path):
    result, tags, _ = _publish(tmp_path, engine="isaac", old_python=True)
    assert result.returncode != 0
    assert "Python 3.11" in result.stderr
    assert not tags
    assert not (tmp_path / "docker.jsonl").exists()


def test_isaac_publisher_checks_the_prepared_digest_before_stamping(tmp_path):
    result, tags, stamped = _publish(tmp_path, engine="isaac")
    assert result.returncode == 0, result.stderr
    assert tags == _from_tags(stamped)
    [tag] = tags
    assert tag.startswith("ghcr.io/peppy-bot/sim-isaac:")
    calls = [json.loads(line) for line in (tmp_path / "docker.jsonl").read_text().splitlines()]
    [build] = [call for call in calls if call[:2] == ["buildx", "build"]]
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=tmp_path, text=True).strip()
    assert f"org.opencontainers.image.revision={revision}" in build
    output = build[build.index("--output") + 1].split(",")
    assert output[:2] == ["type=oci", "tar=false"]
    assert "--provenance=false" in build
    assert "--push" not in build
    layout = output[2].removeprefix("dest=")
    assert (tmp_path / "regctl.log").read_text().splitlines() == [
        f"image copy ocidir://{layout}:{tag.split(':')[-1]} {tag}",
        f"image digest {tag}",
    ]
    assert Path(build[-1]) == Path(layout).parent / "context"
    assert not Path(layout).parent.exists()


def test_isaac_publisher_rejects_a_different_registry_digest(tmp_path):
    result, _, _ = _publish(tmp_path, engine="isaac", remote_digest="sha256:" + "b" * 64)
    assert result.returncode != 0
    assert "resolves to" in result.stderr
    assert "Syncing sim node" not in result.stdout


def test_image_tag_names_the_mujoco_the_image_installs(tmp_path):
    # Dockerfile.mujoco installs requirements.mujoco.txt, and the tag names
    # the version that file pins.
    result, tags, _ = _publish(tmp_path)
    assert result.returncode == 0, result.stderr
    [tag] = tags
    version = re.fullmatch(rf"{_IMAGE}:(.+)-[1-9][0-9]*", tag).group(1)
    assert f"mujoco=={version}" in _REQUIREMENTS.splitlines()


def test_node_builds_on_the_image_the_build_script_publishes(tmp_path):
    # The publisher stamps the tag it pushed into the node's def; a def that
    # drifts from it builds the node on another image.
    result, tags, stamped = _publish(tmp_path)
    assert result.returncode == 0, result.stderr
    assert _from_tags(stamped) == tags
    assert stamped == (_NODE_DIR / "apptainer.def").read_text()


def test_mujoco_bump_in_the_requirements_moves_the_tag_and_the_def(tmp_path):
    bumped = re.sub(r"^mujoco==.*$", "mujoco==9.8.7", _REQUIREMENTS, flags=re.MULTILINE)
    result, tags, stamped = _publish(tmp_path, bumped)
    assert result.returncode == 0, result.stderr
    [tag] = tags
    assert re.fullmatch(rf"{_IMAGE}:9\.8\.7-[1-9][0-9]*", tag)
    assert _from_tags(stamped) == [tag]


@pytest.mark.parametrize(
    "pin",
    [
        pytest.param("", id="no pin"),
        pytest.param("mujoco>=4.0.0", id="a range"),
        pytest.param("mujoco==4.0.0\nmujoco==4.0.1", id="two pins"),
    ],
)
def test_requirements_without_one_mujoco_version_stop_the_publisher(tmp_path, pin):
    # A tag needs one version to name: the publisher stops before it asks
    # docker for anything, and leaves the def as it was.
    requirements = re.sub(r"^mujoco==.*$", pin, _REQUIREMENTS, flags=re.MULTILINE)
    result, tags, stamped = _publish(tmp_path, requirements)
    assert result.returncode != 0
    assert "requirements.mujoco.txt must pin one mujoco version" in result.stderr
    assert tags == []
    assert not (tmp_path / "docker.jsonl").exists()
    assert stamped == (_NODE_DIR / "apptainer.def").read_text()


def test_suites_run_on_what_the_image_installs():
    # The scene these suites compile is compiled by the mujoco the node runs
    # on, with the numpy, the parser, the sim_robot_core, the
    # robot_description_py and the control_core_py the image carries.
    project = tomllib.loads((Path(__file__).parent / "pyproject.toml").read_text())
    installed = _REQUIREMENTS.splitlines()
    for package in ("mujoco", "numpy", "pyjson5"):
        [pin] = [
            dependency
            for dependency in project["project"]["dependencies"]
            if dependency.startswith(f"{package}==")
        ]
        assert pin in installed, package
    sources = project["tool"]["uv"]["sources"]
    assert [line for line in installed if "public-peppy-libs" in line] == [
        f"{package} @ git+https://github.com/Peppy-bot/public-peppy-libs.git"
        f"@{sources[package]['rev']}"
        f"#subdirectory={package}"
        for package in ("sim_robot_core", "robot_description_py", "control_core_py")
    ]


def test_the_image_bakes_the_pinned_release_of_waldos_catalogue_with_no_token():
    # The models come from the public store, so the image reads no secret and
    # the publisher above runs with no R2 token.
    dockerfile = (_IMAGES_DIR / "Dockerfile.mujoco").read_text()
    assert "RUN python3 /tmp/waldo_catalogue.py fetch /opt/robot_assets" in dockerfile
    assert "secret" not in dockerfile
