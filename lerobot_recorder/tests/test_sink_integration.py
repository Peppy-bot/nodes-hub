"""End-to-end against the real lerobot library: create a dataset from a
discovered-style schema, write frames, save the episode, and load it back.
Needs lerobot; skipped where it is absent. Every reload decodes through
PyAV, the library whose bundled FFmpeg encodes the videos, so the suite runs
on a host with no system FFmpeg."""

import asyncio

import numpy as np
import pytest

from lerobot_recorder.recording import MIN_EPISODE_FRAMES, FrameRow, LinkLayout, SourceSchema
from lerobot_recorder.sink import Sink
from tests.support import action_entry, joint_entry, make_plan

lerobot = pytest.importorskip("lerobot")

FPS = 10
FRAMES = 10
W, H = 32, 16
ARM_LAYOUT = LinkLayout(dims=7, has_velocities=True, has_efforts=False)


def schema_with_camera() -> SourceSchema:
    return SourceSchema(
        layouts=(ARM_LAYOUT,),
        action_layouts=(ARM_LAYOUT,),
        color_geometry=((W, H),),
        rgbd_geometry=(),
        depth_geometry=(),
        depth_units=(),
    )


# Keeps every recorded action clear of every recorded state.
ACTION_OFFSET = 100.0


def camera_plan():
    return make_plan(state=(joint_entry(),), action=(action_entry(),), color=1)


def row(i: int) -> FrameRow:
    image = np.full((H, W, 3), (i * 20) % 255, dtype=np.uint8)
    # State and action carry disjoint ranges so a feature that ends up holding
    # the other one's values is visible on reload.
    return FrameRow(
        state=np.linspace(0, 1, 7, dtype=np.float32) + i,
        action=np.linspace(0, 1, 7, dtype=np.float32) + i + ACTION_OFFSET,
        velocities=np.zeros(7, dtype=np.float32),
        efforts=None,
        images={"cam0": image},
    )


def test_record_two_episodes_finalize_reload(tmp_path):
    plan = camera_plan()
    sink = _sink(tmp_path)

    async def record():
        await sink.create(schema_with_camera(), plan)
        for _ in range(2):
            for i in range(FRAMES):
                sink.add_frame(row(i), task="smoke")
            await sink.save_episode()
        # Once per session: parquet footers are written here.
        await sink.finalize()

    asyncio.run(record())
    assert sink.episodes_saved == 2

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset("test/session", root=str(tmp_path / "dataset"), video_backend="pyav")
    assert ds.meta.total_episodes == 2
    assert len(ds) == 2 * FRAMES
    item = ds[0]
    assert item["observation.state"].shape == (7,)
    assert ds.meta.features["action"]["shape"] == (7,)
    assert "observation.velocities" in ds.meta.features
    assert tuple(item["observation.images.cam0"].shape) in {(3, H, W), (H, W, 3)}
    assert ds.meta.tasks is not None


def test_add_frame_refused_after_finalize(tmp_path):
    plan = camera_plan()
    sink = _sink(tmp_path)

    async def run():
        await sink.create(schema_with_camera(), plan)
        for i in range(FRAMES):
            sink.add_frame(row(i), task="smoke")
        await sink.save_episode()
        await sink.finalize()

    asyncio.run(run())
    with pytest.raises(AssertionError, match="finalized"):
        sink.add_frame(row(0), task="smoke")


def test_failed_save_recovers_via_discard(tmp_path):
    """The library's episode buffer is unusable after a failed save;
    discard_open_frames must bring the sink back for the next episode."""
    plan = camera_plan()
    sink = _sink(tmp_path)

    async def run():
        await sink.create(schema_with_camera(), plan)
        for i in range(FRAMES):
            sink.add_frame(row(i), task="smoke")

        def boom():
            raise OSError("simulated encode failure")

        real_save = sink._dataset.save_episode
        sink._dataset.save_episode = boom
        with pytest.raises(OSError):
            await sink.save_episode()
        sink._dataset.save_episode = real_save

        sink.discard_open_frames()
        for i in range(FRAMES):
            sink.add_frame(row(i), task="smoke")
        await sink.save_episode()
        await sink.finalize()

    asyncio.run(run())
    assert sink.episodes_saved == 1

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset("test/session", root=str(tmp_path / "dataset"), video_backend="pyav")
    assert ds.meta.total_episodes == 1
    assert len(ds) == FRAMES


def test_zero_frame_episode_discards(tmp_path):
    plan = make_plan(state=(joint_entry(),))
    sink = _sink(tmp_path)
    schema = SourceSchema(
        layouts=(ARM_LAYOUT,),
        action_layouts=(),
        color_geometry=(),
        rgbd_geometry=(),
        depth_geometry=(),
        depth_units=(),
    )

    async def run():
        await sink.create(schema, plan)
        sink.discard_open_frames()

    asyncio.run(run())
    assert sink.episodes_saved == 0


async def _resume_now(sink: Sink, schema, plan) -> None:
    """Resume reads its manifest through the preflight, so tests do too."""
    await sink.resume(await sink.preflight_resume(), schema, plan)


def _sink(tmp_path, streaming_encoding: bool = True) -> Sink:
    return Sink(
        root=tmp_path / "dataset",
        repo_id="test/session",
        robot_type="bot",
        fps=FPS,
        image_writer_threads=2,
        streaming_encoding=streaming_encoding,
    )


def _record_one_episode_and_finalize(sink: Sink) -> None:
    async def run():
        await sink.create(schema_with_camera(), camera_plan())
        for i in range(FRAMES):
            sink.add_frame(row(i), task="smoke")
        await sink.save_episode()
        await sink.finalize()

    asyncio.run(run())


def test_create_and_resume_name_the_decode_backend(tmp_path, monkeypatch):
    """The library probes torchcodec, which loads the system's FFmpeg
    libraries, only for a dataset opened without a decode backend. The sink
    names one at create and at resume, so the probe never runs."""
    from lerobot.datasets import lerobot_dataset

    def probe():
        raise AssertionError("the sink opened a dataset without a decode backend")

    monkeypatch.setattr(lerobot_dataset, "get_safe_default_video_backend", probe)
    _record_one_episode_and_finalize(_sink(tmp_path))
    resumed = _sink(tmp_path)

    async def resume():
        manifest = await resumed.preflight_resume()
        await resumed.resume(manifest, schema_with_camera(), camera_plan())
        await resumed.finalize()

    asyncio.run(resume())
    assert resumed.episodes_saved == 1


def test_resume_appends_to_a_finalized_session(tmp_path):
    """The core resume proof: record, finalize, reopen with a fresh Sink,
    record again, finalize again, and load both episodes back."""
    first = _sink(tmp_path)
    _record_one_episode_and_finalize(first)

    resumed = _sink(tmp_path)

    async def resume_and_record():
        manifest = await resumed.preflight_resume()
        assert manifest.total_episodes == 1
        await resumed.resume(manifest, schema_with_camera(), camera_plan())
        assert resumed.episodes_saved == 1
        # The private buffer-size knob resume() cannot set; pinned so an
        # upstream change fails loudly instead of silently reverting to 10.
        assert resumed._dataset.meta._metadata_buffer_size == 1
        for i in range(FRAMES):
            resumed.add_frame(row(i), task="smoke2")
        await resumed.save_episode()
        await resumed.finalize()

    asyncio.run(resume_and_record())
    assert resumed.episodes_saved == 2

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset("test/session", root=str(tmp_path / "dataset"), video_backend="pyav")
    assert ds.meta.total_episodes == 2
    assert len(ds) == 2 * FRAMES
    # Frames from both the original and the resumed episode decode (pyav
    # backend: decode must work wherever encode did).
    assert ds[0]["observation.state"].shape == (7,)
    assert ds[len(ds) - 1]["observation.state"].shape == (7,)
    # Each feature holds its own vector, not the other's.
    assert float(ds[0]["observation.state"][0]) < ACTION_OFFSET
    assert float(ds[0]["action"][0]) >= ACTION_OFFSET


def test_resume_refuses_a_session_without_episodes(tmp_path):
    """A zero-episode dataset must be refused BEFORE the library's metadata
    loader runs: its missing-table fallback is a Hugging Face Hub download.
    The suite runs with HF_HUB_OFFLINE=1 (conftest), so a preflight that
    reached the loader would raise the hub's offline error here instead of
    the recorder's own refusal."""
    sink = _sink(tmp_path)

    async def create_only():
        await sink.create(schema_with_camera(), camera_plan())
        await sink.finalize()

    asyncio.run(create_only())

    fresh = _sink(tmp_path)
    with pytest.raises(ValueError, match="no saved episodes"):
        asyncio.run(fresh.preflight_resume())


def test_resume_refuses_disagreeing_metadata(tmp_path):
    import json

    first = _sink(tmp_path)
    _record_one_episode_and_finalize(first)
    info_path = tmp_path / "dataset" / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    info["total_episodes"] += 1
    info_path.write_text(json.dumps(info))

    fresh = _sink(tmp_path)
    with pytest.raises(ValueError, match=r"disagrees with info\.json"):
        asyncio.run(fresh.preflight_resume())


def test_resume_refuses_an_unusable_fps(tmp_path):
    """A parseable info.json without a usable fps must still refuse with a
    named reason, not escape as a KeyError."""
    import json

    first = _sink(tmp_path)
    _record_one_episode_and_finalize(first)
    info_path = tmp_path / "dataset" / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    del info["fps"]
    info_path.write_text(json.dumps(info))

    fresh = _sink(tmp_path)
    with pytest.raises(ValueError, match="no usable fps"):
        asyncio.run(fresh.preflight_resume())


def test_resume_clears_stale_frame_staging(tmp_path):
    first = _sink(tmp_path)
    _record_one_episode_and_finalize(first)
    # An unclean death leaves the next episode's staged frames behind; they
    # would be mixed into that episode's video on the next save.
    stale = tmp_path / "dataset" / "images" / "observation.images.cam0" / "episode-000001"
    stale.mkdir(parents=True)
    (stale / "frame-000000.png").write_bytes(b"png")

    resumed = _sink(tmp_path)

    async def resume_then_close():
        await resumed.resume(await resumed.preflight_resume(), schema_with_camera(), camera_plan())
        cleared = not stale.exists()
        # Stop the resumed dataset's image-writer threads; they are
        # non-daemon and would otherwise outlive the test.
        await resumed.finalize()
        return cleared

    assert asyncio.run(resume_then_close())


def test_resume_removes_orphaned_encoder_scratch(tmp_path):
    """A hard stop mid-episode leaves the streaming encoder's scratch
    directory behind. Nothing in the library sweeps it, so resume does: it
    belongs to an episode that never saved, and the s3 mirror would upload it."""
    first = _sink(tmp_path)
    _record_one_episode_and_finalize(first)
    orphan = tmp_path / "dataset" / "tmpdeadbeef"
    orphan.mkdir(parents=True)
    (orphan / "observation.images.cam0_streaming.mp4").write_bytes(b"partial")
    # A scratch directory without an encoder file is not ours to delete.
    bystander = tmp_path / "dataset" / "tmpsomethingelse"
    bystander.mkdir(parents=True)
    (bystander / "notes.txt").write_bytes(b"keep me")

    resumed = _sink(tmp_path)

    async def resume_then_close():
        await resumed.resume(await resumed.preflight_resume(), schema_with_camera(), camera_plan())
        swept = not orphan.exists()
        await resumed.finalize()
        return swept

    assert asyncio.run(resume_then_close())
    assert bystander.exists(), "only the encoder's own scratch is swept"


def test_save_episode_reports_a_short_video(tmp_path):
    """A real save is checked against the metadata the library itself wrote,
    so a genuinely recorded episode misses no frame, and shortening that
    episode's video span reads exactly as an encoder that dropped the
    difference."""
    sink = _sink(tmp_path)
    key = "observation.images.cam0"

    async def record_then_shorten():
        await sink.create(schema_with_camera(), camera_plan())
        for i in range(FRAMES):
            sink.add_frame(row(i), task="smoke")
        whole = await sink.save_episode()
        latest = sink._dataset.meta.latest_episode
        start = latest[f"videos/{key}/from_timestamp"][0]
        latest[f"videos/{key}/to_timestamp"] = [start + (FRAMES - 3) / FPS]
        short = sink._video_shortfall()
        await sink.finalize()
        return whole, short

    whole, short = asyncio.run(record_then_shorten())
    assert whole.video_frames_missing == 0, "the episode as recorded covers every row"
    assert whole.warning() is None
    assert short.missing_by_camera == {key: 3}
    assert short.video_frames_missing == 3
    assert f"{key} 3" in short.warning()
    assert "should not be trained on" in short.warning()


# Large enough for the depth encoder (HEVC) to take the frame.
DEPTH_W, DEPTH_H = 64, 48
# Between the depths of two frames in a row; many times the step of the
# library's 12-bit depth codes, so a loaded depth names its frame.
DEPTH_STEP_M = 0.01


def rgbd_row(i: int) -> FrameRow:
    return FrameRow(
        state=np.zeros(7, dtype=np.float32) + i,
        action=np.zeros(7, dtype=np.float32) + i + ACTION_OFFSET,
        velocities=np.zeros(7, dtype=np.float32),
        efforts=None,
        images={
            "rgbd0": np.full((DEPTH_H, DEPTH_W, 3), (i * 20) % 255, dtype=np.uint8),
            "rgbd0_depth": np.full((DEPTH_H, DEPTH_W, 1), 0.5 + i * DEPTH_STEP_M, dtype=np.float32),
        },
    )


def rgbd_schema() -> SourceSchema:
    return SourceSchema(
        layouts=(ARM_LAYOUT,),
        action_layouts=(ARM_LAYOUT,),
        color_geometry=(),
        rgbd_geometry=((DEPTH_W, DEPTH_H),),
        depth_geometry=((DEPTH_W, DEPTH_H),),
        depth_units=(0.001,),
    )


def rgbd_plan():
    return make_plan(state=(joint_entry(),), action=(action_entry(),), rgbd=1)


def _frames_lost_after(tmp_path, first_frames: int, streaming_encoding: bool) -> list[int]:
    """Records an rgbd episode of `first_frames` frames and then one of
    FRAMES, reopens the dataset, and loads each frame at its own time. Returns
    the frames that the library cannot load. Each frame has a depth of its
    own, which shows that a loaded frame is the wanted one."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.datasets.video_utils import FrameTimestampError

    sink = _sink(tmp_path, streaming_encoding)
    rows = [rgbd_row(i) for i in range(first_frames + FRAMES)]

    async def record():
        await sink.create(rgbd_schema(), rgbd_plan())
        for episode in (rows[:first_frames], rows[first_frames:]):
            for frame in episode:
                sink.add_frame(frame, task="smoke")
            shortfall = await sink.save_episode()
            assert shortfall.video_frames_missing == 0
        await sink.finalize()

    asyncio.run(record())
    ds = LeRobotDataset(
        "test/session",
        root=str(tmp_path / "dataset"),
        video_backend="pyav",
        depth_output_unit="m",
    )
    assert len(ds) == len(rows)
    lost = []
    for i, recorded in enumerate(rows):
        try:
            depth = ds[i]["observation.images.rgbd0_depth"]
        except FrameTimestampError:
            lost.append(i)
            continue
        assert float(depth.mean()) == pytest.approx(
            float(recorded.images["rgbd0_depth"].mean()), abs=DEPTH_STEP_M / 4
        )
    return lost


@pytest.mark.parametrize("streaming_encoding", [True, False])
def test_the_shortest_saved_episode_leaves_every_frame_of_a_later_one_loadable(
    tmp_path, streaming_encoding
):
    """Pins MIN_EPISODE_FRAMES against the library: after the shortest episode
    that the recorder saves, every depth frame of both episodes loads at its
    own time. After an episode of one frame fewer, the depth video still takes
    the next episode, but the first frame of that episode does not load."""
    shortest = MIN_EPISODE_FRAMES
    assert _frames_lost_after(tmp_path / "floor", shortest, streaming_encoding) == []
    below = shortest - 1
    assert _frames_lost_after(tmp_path / "below", below, streaming_encoding) == [below]


def test_the_episode_after_a_discarded_two_frame_rgbd_episode_saves_whole(tmp_path):
    """The recorder discards an episode below MIN_EPISODE_FRAMES through
    discard_open_frames, which cancels the open episode in the streaming
    encoder. The next episode saves every frame into its videos, whether the
    discarded one opened the session or followed a saved episode."""
    short_frames = 2
    assert short_frames < MIN_EPISODE_FRAMES
    sink = _sink(tmp_path)

    async def record():
        await sink.create(rgbd_schema(), rgbd_plan())
        saved = []
        for _ in range(2):
            for i in range(short_frames):
                sink.add_frame(rgbd_row(i), task="smoke")
            sink.discard_open_frames()
            for i in range(FRAMES):
                sink.add_frame(rgbd_row(i), task="smoke")
            shortfall = await sink.save_episode()
            length = int(sink._dataset.meta.latest_episode["length"][0])
            saved.append((length, shortfall.video_frames_missing))
        await sink.finalize()
        return saved

    assert asyncio.run(record()) == [(FRAMES, 0), (FRAMES, 0)]
    assert sink.episodes_saved == 2


def test_staged_encoding_saves_a_whole_video(tmp_path):
    """Turning the option off puts the session back on the staged-PNG path,
    whose writer queue is unbounded and therefore cannot drop a frame. The
    same check covers it, because it reads the saved episode either way."""
    sink = _sink(tmp_path, streaming_encoding=False)

    async def record_staged():
        await sink.create(schema_with_camera(), camera_plan())
        for i in range(FRAMES):
            sink.add_frame(row(i), task="smoke")
        staged = sink._dataset.writer._streaming_encoder is None
        shortfall = await sink.save_episode()
        await sink.finalize()
        return staged, shortfall

    staged, shortfall = asyncio.run(record_staged())
    assert staged
    assert shortfall.video_frames_missing == 0


def test_resume_refuses_incompatible_live_sources(tmp_path):
    first = _sink(tmp_path)
    _record_one_episode_and_finalize(first)

    wrong_geometry = SourceSchema(
        layouts=(ARM_LAYOUT,),
        action_layouts=(ARM_LAYOUT,),
        color_geometry=((W * 2, H),),
        rgbd_geometry=(),
        depth_geometry=(),
        depth_units=(),
    )
    fresh = _sink(tmp_path)
    with pytest.raises(ValueError, match=r"observation\.images\.cam0 shape"):
        asyncio.run(_resume_now(fresh, wrong_geometry, camera_plan()))
    assert not fresh.created

    wrong_robot = Sink(
        root=tmp_path / "dataset", repo_id="test/session",
        robot_type="other-bot", fps=FPS, image_writer_threads=2,
        streaming_encoding=True,
    )
    with pytest.raises(ValueError, match="robot_type"):
        asyncio.run(_resume_now(wrong_robot, schema_with_camera(), camera_plan()))

    wrong_fps = Sink(
        root=tmp_path / "dataset", repo_id="test/session",
        robot_type="bot", fps=FPS * 2, image_writer_threads=2,
        streaming_encoding=True,
    )
    with pytest.raises(ValueError, match="fps"):
        asyncio.run(_resume_now(wrong_fps, schema_with_camera(), camera_plan()))


def test_dataset_added_features_mirror_upstream():
    """DATASET_ADDED_FEATURES is a hand copy of lerobot's DEFAULT_FEATURES
    keys (importing the real one drags torch into unit tests); fail loudly
    if upstream drifts."""
    from lerobot.utils.constants import DEFAULT_FEATURES

    from lerobot_recorder.sink import DATASET_ADDED_FEATURES

    assert set(DEFAULT_FEATURES.keys()) == DATASET_ADDED_FEATURES
