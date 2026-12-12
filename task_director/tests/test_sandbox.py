"""The confined code worker, run for real on this machine: cell semantics over
the pipe, each layer of the sandbox, the memory limit, deadlines, interrupts
and restarts.

The isolation tests run in two workers: one with every layer this kernel
offers (Landlock included when it is there) and one with the seccomp filter
and the resource limits alone, the worker of a kernel without Landlock. Each
asserts the outcome that the cell itself observed, and the host checks that
nothing changed on its side.
"""

import asyncio
import json
import os
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest
import pytest_asyncio

import brainlib
from brainlib import perception, protocol
from brainlib.errors import RobotError
from brainlib.frame import Frame, Intrinsics
from task_director.sandbox import confine
from task_director.sandbox import host as host_module
from task_director.sandbox.host import WorkerHost

sys.path.insert(0, str(Path(__file__).parent))
from fixtures.load import load_frame  # noqa: E402

pytestmark = pytest.mark.asyncio(loop_scope="module")

LANDLOCK_ABI = confine.landlock_abi()
NO_LANDLOCK = "the kernel offers no Landlock (an older kernel, or Landlock not enabled at boot)"
SECRET_NAME = "TASK_DIRECTOR_TEST_SECRET"
SECRET_VALUE = "dummy-test-value-4f1c"

# Defines `attempt` in a worker's namespace: the outcome of one action as the
# cell saw it, "allowed" or the error's type and errno.
ATTEMPT = """
def attempt(action):
    try:
        action()
        return "allowed"
    except OSError as error:
        return f"{type(error).__name__} errno {error.errno}"
"""
DENIED = "PermissionError errno 1"  # EPERM: the seccomp filter
UNREADABLE = "PermissionError errno 13"  # EACCES: Landlock, or the kernel's ptrace check


def make_frame(height=720, width=1280):
    rng = np.random.default_rng(7)
    intrinsics = Intrinsics(width=width, height=height, fx=600.0, fy=600.0, cx=width / 2 - 0.5, cy=height / 2 - 0.5)
    depth = rng.uniform(0.3, 2.0, size=(height, width)).astype(np.float32)
    depth[0, 0] = np.nan
    return Frame(
        camera="chest",
        frame_id="chest_color_optical_frame",
        robot_frame="base_link",
        timestamp="2026-12-03T00:00:01Z",
        capture_index=41,
        rgb=rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8),
        color_intrinsics=intrinsics,
        T_base_camera=np.diag([1.0, -1.0, -1.0, 1.0]),
        depth=depth,
        depth_intrinsics=intrinsics,
    )


class FakeHandler:
    """Answers the worker's requests the way the gateway and the session would,
    and records each call."""

    def __init__(self):
        self.calls = []
        self.frame = make_frame()
        self.entered = asyncio.Event()
        self.cancelled = []

    async def __call__(self, op, args):
        self.calls.append((op, args))
        if op == "robot.state":
            return {"timestamp": "t", "arms": {"right_arm": {"joints": [0.0] * 7}}}
        if op == "robot.capture":
            return self.frame
        if op == "robot.move_arm" and args["arm"] == "leased_arm":
            raise RobotError("robot.move_arm", "refused", "leased", "the robot is leased by another client")
        if op == "robot.move_arm" and args["arm"] == "slow_arm":
            self.entered.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                self.cancelled.append(op)
                raise
        if op == "vlm.ask":
            images = args["images"]
            return f"{len(images)} images, first {images[0].shape} {images[0].dtype}, sum {int(images[0].sum())}"
        if op == "brain.scan_items":
            raise KeyError("an unexpected bug of the host")
        if op == "session.echo":
            return args["value"]
        if op == "session.unencodable":
            return object()
        return {"ok": True}


class SeccompOnlyHost(WorkerHost):
    """A worker without Landlock, as on a kernel that does not offer it."""

    def layers(self, landlock_abi):
        return super().layers(None)


@pytest.fixture(scope="module")
def host_secret():
    """A variable of the host process that must not reach the worker."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(SECRET_NAME, SECRET_VALUE)
        yield


async def started(host_class, handler, run_dir, **options):
    worker = host_class(handler, run_dir=run_dir, cell_timeout_s=60, **options)
    await worker.start()
    await run_ok(worker, ATTEMPT)
    return worker


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def shared(host_secret, tmp_path_factory):
    handler = FakeHandler()
    worker = await started(WorkerHost, handler, tmp_path_factory.mktemp("shared"))
    yield worker, handler
    await worker.stop()


@pytest_asyncio.fixture(scope="module", loop_scope="module", params=["landlock", "seccomp_only"])
async def confined(request, host_secret, tmp_path_factory):
    """Each isolation test runs in both workers."""
    if request.param == "landlock" and LANDLOCK_ABI is None:
        pytest.skip(NO_LANDLOCK)
    host_class = WorkerHost if request.param == "landlock" else SeccompOnlyHost
    worker = await started(host_class, FakeHandler(), tmp_path_factory.mktemp(request.param))
    yield worker
    await worker.stop()


async def run_ok(worker, code):
    result = await worker.run_cell(code)
    assert result.ok, (result.error, result.stdout, result.stderr)
    return result


async def cell_json(worker, code):
    """The cell's last value, a JSON string the cell built with json.dumps."""
    result = await run_ok(worker, "import json\n" + code)
    return json.loads(eval(result.value))  # the repr of a str


# The worker and its record


async def test_the_worker_is_a_child_with_its_layers(shared):
    worker, _ = shared
    assert worker.sandbox == {
        "process": "child",
        "seccomp": True,
        "landlock_abi": LANDLOCK_ABI,
        "rlimits": {"address_space_mb": 4096, "file_size_bytes": 0, "core_bytes": 0},
    }
    assert worker.ready_info["python"] == sys.version.split()[0]
    for name in ("robot", "brain", "vlm", "show", "progress", "RobotError", "Frame", "np", "cv2", "math", "time",
                 "geometry", "perception", "skills"):
        assert name in worker.ready_info["namespace"]
    assert worker.ready_info["import_errors"] == {}
    seen = await cell_json(worker, "import os\njson.dumps({'ppid': os.getppid(), 'cwd': os.getcwd()})")
    assert seen["ppid"] == os.getpid()


async def test_the_seccomp_only_worker_records_no_landlock(confined):
    assert confined.sandbox["seccomp"] is True
    expected = None if isinstance(confined, SeccompOnlyHost) else LANDLOCK_ABI
    assert confined.sandbox["landlock_abi"] == expected


# Cell semantics over the pipe


async def test_variables_persist_and_the_last_expression_is_the_value(shared):
    worker, _ = shared
    first = await run_ok(worker, "counter = 40\nprint('set')")
    assert first.value is None and first.stdout == "set\n"
    second = await run_ok(worker, "counter += 2\ncounter")
    assert second.value == "42" and second.worker_duration_s is not None
    assert not second.worker_restarted and not second.variables_lost


async def test_an_exception_comes_back_with_the_cells_traceback(shared):
    worker, _ = shared
    result = await worker.run_cell("def half(v):\n    return v / zero\nhalf(1)")
    assert not result.ok and result.error["type"] == "NameError"
    assert 'File "<cell' in result.error["traceback"] and "in half" in result.error["traceback"]
    syntax = await worker.run_cell("for x in")
    assert syntax.error["type"] == "SyntaxError"
    # The worker keeps running after both.
    assert (await run_ok(worker, "counter")).value == "42"


async def test_a_robot_error_surfaces_with_its_fields(shared):
    worker, _ = shared
    result = await worker.run_cell("robot.move_arm('leased_arm', [0.4, 0.0, 0.9])")
    assert not result.ok and result.error["type"] == "RobotError"
    assert result.error["robot_error"] == {
        "operation": "robot.move_arm",
        "outcome": "refused",
        "failure_kind": "leased",
        "message": "the robot is leased by another client",
    }
    (record,) = result.requests
    assert (record.op, record.ok, record.outcome, record.failure_kind) == ("robot.move_arm", False, "refused", "leased")
    caught = await run_ok(
        worker,
        "try:\n    robot.move_arm('leased_arm', [0.4, 0, 0.9])\nexcept RobotError as e:\n    out = e.outcome\nout",
    )
    assert caught.value == "'refused'"


async def test_an_unexpected_handler_failure_is_internal(shared):
    worker, _ = shared
    result = await worker.run_cell("brain.scan_items()")
    assert result.error["robot_error"]["outcome"] == "failed"
    assert result.error["robot_error"]["failure_kind"] == "internal"
    assert "KeyError" in result.error["robot_error"]["message"]
    assert result.requests[0].outcome == "failed" and result.requests[0].failure_kind == "internal"
    unencodable = await worker.run_cell("robot._call = None\nfrom brainlib import api\napi._call('session.unencodable')")
    assert unencodable.error["robot_error"]["failure_kind"] == "internal"


async def test_a_cell_with_several_requests_arrays_and_a_frame(shared):
    worker, handler = shared
    handler.calls.clear()
    code = """
state = robot.state()
frame = robot.capture()
mask = frame.rgb[:, :, 0] > 128
answer = vlm.ask("what is it?", [frame, frame.rgb[:10, :10]])
show(frame, "chest")
show(frame.depth, "chest depth")
progress("looked")
json.dumps({
    "state": state,
    "is_frame": isinstance(frame, Frame),
    "shape": list(frame.rgb.shape), "dtype": str(frame.rgb.dtype),
    "depth_dtype": str(frame.depth.dtype), "depth_nan": bool(np.isnan(frame.depth[0, 0])),
    "rgb_sum": int(frame.rgb.sum()), "capture_index": frame.capture_index,
    "T": frame.T_base_camera.tolist(), "fx": frame.color_intrinsics.fx,
    "answer": answer,
})
"""
    result = await run_ok(worker, "import json\n" + code)
    seen = json.loads(eval(result.value))
    sent = handler.frame
    assert seen["is_frame"] and seen["shape"] == [720, 1280, 3] and seen["dtype"] == "uint8"
    assert seen["depth_dtype"] == "float32" and seen["depth_nan"]
    assert seen["rgb_sum"] == int(sent.rgb.sum()) and seen["capture_index"] == 41
    assert seen["T"] == sent.T_base_camera.tolist() and seen["fx"] == 600.0
    assert seen["state"]["arms"]["right_arm"]["joints"] == [0.0] * 7
    assert seen["answer"] == f"2 images, first (720, 1280, 3) uint8, sum {int(sent.rgb.sum())}"
    assert [record.op for record in result.requests] == [
        "robot.state", "robot.capture", "vlm.ask", "session.show", "session.show", "session.progress",
    ]
    assert all(record.ok and record.outcome == "ok" for record in result.requests)
    shows = [args for op, args in handler.calls if op == "session.show"]
    assert shows[0]["caption"] == "chest" and np.array_equal(shows[0]["image"], sent.rgb)
    assert shows[1]["image"].shape == (720, 1280, 3) and shows[1]["image"].dtype == np.uint8
    assert shows[1]["image"][0, 0].tolist() == [0, 0, 0]  # NaN depth shows black
    assert handler.calls[-1] == ("session.progress", {"message": "looked"})


async def test_an_oversized_request_fails_in_the_cell(shared):
    worker, handler = shared
    handler.calls.clear()
    result = await worker.run_cell("show(np.zeros((5000, 5000, 3), dtype=np.uint8))")
    assert result.error["type"] == "MessageTooLarge"
    assert handler.calls == []
    assert (await run_ok(worker, "counter")).value == "42"


async def test_an_oversized_cell_fails_alone(shared, monkeypatch):
    worker, _ = shared
    with monkeypatch.context() as patch:
        patch.setattr(protocol, "MAX_MESSAGE_BYTES", 1000)
        result = await worker.run_cell("x = '" + "a" * 2000 + "'")
    assert result.error["type"] == "ProtocolError" and "exceeds" in result.error["message"]
    assert not result.worker_lost and worker.running
    assert (await run_ok(worker, "counter")).value == "42"


# What normal cells need still works under every layer


async def test_numpy_scipy_opencv_and_pillow_work(confined):
    code = """
import io
import scipy.linalg, scipy.ndimage, scipy.optimize, scipy.spatial, scipy.spatial.transform
from PIL import Image
rng = np.random.default_rng(3)
matrix = rng.random((64, 64)) + 64 * np.eye(64)
image = (rng.random((120, 160, 3)) * 255).astype(np.uint8)
ok, jpeg = cv2.imencode(".jpg", image)
png = io.BytesIO()
Image.fromarray(image).save(png, "PNG")
labels, count = scipy.ndimage.label(image[:, :, 0] > 200)
json.dumps({
    "inverse": bool(np.allclose(np.linalg.inv(matrix) @ matrix, np.eye(64))),
    "lu": bool(np.isclose(abs(np.prod(np.diag(scipy.linalg.lu(matrix)[2]))), abs(np.linalg.det(matrix)))),
    "jpeg": bool(ok) and cv2.imdecode(jpeg, cv2.IMREAD_COLOR).shape == image.shape,
    "hsv": list(cv2.cvtColor(image, cv2.COLOR_RGB2HSV).shape),
    "png": np.array_equal(np.asarray(Image.open(io.BytesIO(png.getvalue()))), image),
    "labels": int(count),
    "kdtree": int(scipy.spatial.cKDTree(matrix[:, :3]).query(matrix[5, :3])[1]),
    "minimum": [round(float(v), 4) for v in scipy.optimize.minimize(lambda x: ((x - 2) ** 2).sum(), [0.0, 0.0]).x],
    "rotation": round(float(scipy.spatial.transform.Rotation.from_euler("z", 90, degrees=True).as_quat()[3]), 6),
})
"""
    seen = await cell_json(confined, code)
    assert seen["inverse"] and seen["lu"] and seen["jpeg"] and seen["png"]
    assert seen["hsv"] == [120, 160, 3] and seen["labels"] > 0 and seen["kdtree"] == 5
    assert seen["minimum"] == [2.0, 2.0] and seen["rotation"] == round(float(np.sqrt(0.5)), 6)


async def test_perception_on_a_recorded_scene_matches_the_host(confined):
    frame = load_frame("a")
    handler = confined._handler
    handler.frame = frame
    code = """
scene = perception.segment_tabletop(robot.capture())
annotated = perception.annotate(robot.capture(), scene)
json.dumps({
    "objects": [[inst.color_name, round(float(inst.center[0]), 4), round(float(inst.center[1]), 4)]
                for inst in scene.instances],
    "annotated": list(annotated.shape),
})
"""
    seen = await cell_json(confined, code)
    expected = perception.segment_tabletop(frame)
    assert seen["objects"] == [
        [inst.color_name, round(float(inst.center[0]), 4), round(float(inst.center[1]), 4)]
        for inst in expected.instances
    ]
    assert len(seen["objects"]) > 0 and seen["annotated"] == list(frame.rgb.shape)


# Isolation: each test asserts the denied outcome that the cell observed


async def test_no_socket_of_any_family(confined):
    server = await asyncio.start_server(lambda reader, writer: writer.close(), "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    with tempfile.TemporaryDirectory(prefix="td-") as directory:
        unix_path = os.path.join(directory, "node.sock")
        unix_server = await asyncio.start_unix_server(lambda reader, writer: writer.close(), unix_path)
        try:
            _, writer = await asyncio.open_connection("127.0.0.1", port)  # the host itself reaches both
            writer.close()
            _, writer = await asyncio.open_unix_connection(unix_path)
            writer.close()
            code = f"""
import socket
json.dumps({{
    "tcp": attempt(lambda: socket.create_connection(("127.0.0.1", {port}), timeout=5)),
    "tcp6": attempt(lambda: socket.socket(socket.AF_INET6, socket.SOCK_STREAM)),
    "udp": attempt(lambda: socket.socket(socket.AF_INET, socket.SOCK_DGRAM).sendto(b"x", ("127.0.0.1", {port}))),
    "unix": attempt(lambda: socket.socket(socket.AF_UNIX).connect({unix_path!r})),
    "socketpair": attempt(socket.socketpair),
    "netlink": attempt(lambda: socket.socket(socket.AF_NETLINK, socket.SOCK_RAW)),
}})
"""
            seen = await cell_json(confined, code)
        finally:
            unix_server.close()
            server.close()
            await unix_server.wait_closed()
            await server.wait_closed()
    assert seen == dict.fromkeys(("tcp", "tcp6", "udp", "unix", "socketpair", "netlink"), DENIED)


async def test_no_file_is_written_created_renamed_or_deleted(confined, tmp_path):
    kept = tmp_path / "kept.txt"
    kept.write_bytes(b"original")
    (tmp_path / "empty").mkdir()
    before = {path.name: (path.stat().st_mode, path.stat().st_mtime_ns) for path in tmp_path.iterdir()}
    api_source = Path(brainlib.__file__).with_name("api.py")
    api_before = api_source.read_bytes()
    d = str(tmp_path)
    code = f"""
import os
d, kept, api_source = {d!r}, {str(kept)!r}, {str(api_source)!r}
json.dumps({{
    "write": attempt(lambda: open(kept, "w")),
    "append": attempt(lambda: open(kept, "a")),
    "read_write": attempt(lambda: open(kept, "r+")),
    "create": attempt(lambda: open(os.path.join(d, "new.txt"), "x")),
    "create_low_level": attempt(lambda: os.open(os.path.join(d, "new2.txt"), os.O_CREAT | os.O_WRONLY)),
    "rename": attempt(lambda: os.rename(kept, os.path.join(d, "moved.txt"))),
    "delete": attempt(lambda: os.remove(kept)),
    "mkdir": attempt(lambda: os.mkdir(os.path.join(d, "sub"))),
    "rmdir": attempt(lambda: os.rmdir(os.path.join(d, "empty"))),
    "chmod": attempt(lambda: os.chmod(kept, 0o777)),
    "symlink": attempt(lambda: os.symlink(kept, os.path.join(d, "link"))),
    "hardlink": attempt(lambda: os.link(kept, os.path.join(d, "hard"))),
    "truncate": attempt(lambda: os.truncate(kept, 0)),
    "utime": attempt(lambda: os.utime(kept, (0, 0))),
    "fifo": attempt(lambda: os.mkfifo(os.path.join(d, "fifo"))),
    "package_source": attempt(lambda: open(api_source, "a")),
}})
"""
    seen = await cell_json(confined, code)
    assert seen == dict.fromkeys(seen, DENIED) and len(seen) == 16
    after = {path.name: (path.stat().st_mode, path.stat().st_mtime_ns) for path in tmp_path.iterdir()}
    assert after == before and kept.read_bytes() == b"original"
    assert api_source.read_bytes() == api_before


async def test_no_new_process_and_no_other_program(confined):
    code = """
import ctypes, os, subprocess, threading
libc = ctypes.CDLL(None, use_errno=True)
def clone3():
    if libc.syscall(435, None, 0) == -1:
        raise OSError(ctypes.get_errno(), os.strerror(ctypes.get_errno()))
ran = []
thread = threading.Thread(target=lambda: ran.append(sum(range(1000))))
thread.start()
thread.join()
json.dumps({
    "fork": attempt(os.fork),
    "subprocess": attempt(lambda: subprocess.run(["/bin/true"])),
    "posix_spawn": attempt(lambda: os.posix_spawn("/bin/true", ["true"], {})),
    "exec": attempt(lambda: os.execv("/bin/true", ["true"])),
    "clone3": attempt(clone3),
    "thread": ran,
})
"""
    seen = await cell_json(confined, code)
    assert seen == {
        "fork": DENIED,
        "subprocess": DENIED,
        "posix_spawn": DENIED,
        "exec": DENIED,
        "clone3": "OSError errno 38",  # ENOSYS, so the C library falls back to clone
        "thread": [499500],
    }


@pytest.fixture
def helper_processes():
    """Two processes of this user that hold a fake secret in their environment:
    one non-dumpable (as the node makes itself), one dumpable."""
    script = (
        "import ctypes, sys\n"
        "if sys.argv[1] == 'non-dumpable':\n"
        "    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE 0\n"
        "print('ready', flush=True)\n"
        "sys.stdin.read()\n"
    )
    helpers = {}
    for kind in ("non-dumpable", "dumpable"):
        helper = subprocess.Popen(
            [sys.executable, "-c", script, kind],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, env={SECRET_NAME: SECRET_VALUE},
        )
        assert helper.stdout.readline() == b"ready\n"
        helpers[kind] = helper
    yield {kind: helper.pid for kind, helper in helpers.items()}
    for helper in helpers.values():
        helper.stdin.close()
        helper.wait()


async def test_no_environ_of_a_non_dumpable_process_and_no_signal(confined, helper_processes):
    pids = helper_processes
    code = f"""
import os
def environ(pid):
    with open(f"/proc/{{pid}}/environ", "rb") as f:
        return f.read()
seen = {{
    "non_dumpable_environ": attempt(lambda: environ({pids["non-dumpable"]})),
    "dumpable_environ": attempt(lambda: environ({pids["dumpable"]})),
    "kill_helper": attempt(lambda: os.kill({pids["non-dumpable"]}, 0)),
    "kill_node": attempt(lambda: os.kill(os.getppid(), 0)),
    "kill_every_process": attempt(lambda: os.kill(-1, 0)),
    "kill_itself": attempt(lambda: os.kill(os.getpid(), 0)),
}}
try:
    seen["dumpable_secret"] = {SECRET_VALUE!r}.encode() in environ({pids["dumpable"]})
except OSError:
    seen["dumpable_secret"] = False
json.dumps(seen)
"""
    seen = await cell_json(confined, code)
    landlock = confined.sandbox["landlock_abi"] is not None
    assert seen == {
        "non_dumpable_environ": UNREADABLE,
        # Without Landlock a same-user dumpable process stays readable: the
        # README lists it as a limit of the sandbox.
        "dumpable_environ": UNREADABLE if landlock else "allowed",
        "dumpable_secret": not landlock,
        "kill_helper": DENIED,
        "kill_node": DENIED,
        "kill_every_process": DENIED,
        "kill_itself": "allowed",
    }


async def test_no_change_to_the_limits_or_the_scheduling_of_another_process(confined):
    # Each call that would change the node sets what it reads, so nothing
    # changes should the filter let it through.
    code = """
import os, resource
node = os.getppid()
nice = os.getpriority(os.PRIO_PROCESS, node)
seen = {
    "node_limit": attempt(lambda: resource.prlimit(node, resource.RLIMIT_NOFILE)),
    "node_nice": attempt(lambda: os.setpriority(os.PRIO_PROCESS, node, nice)),
    "node_affinity": attempt(lambda: os.sched_setaffinity(node, os.sched_getaffinity(node))),
    "own_limit": attempt(lambda: resource.setrlimit(resource.RLIMIT_NOFILE, resource.getrlimit(resource.RLIMIT_NOFILE))),
    "own_nice": attempt(lambda: os.setpriority(os.PRIO_PROCESS, 0, os.getpriority(os.PRIO_PROCESS, 0))),
    "own_affinity": attempt(lambda: os.sched_setaffinity(0, os.sched_getaffinity(0))),
}
json.dumps(seen)
"""
    seen = await cell_json(confined, code)
    assert seen == {
        "node_limit": DENIED,
        "node_nice": DENIED,
        "node_affinity": DENIED,
        "own_limit": "allowed",
        "own_nice": "allowed",
        "own_affinity": "allowed",
    }



async def test_no_file_sends_its_signals_to_the_node(confined):
    # The owner of a file with O_ASYNC gets SIGIO, or the signal F_SETSIG
    # names, when the file is ready. No O_ASYNC is set here, so nothing is
    # sent should the filter let a call through. The raw calls set the upper
    # 32 bits of cmd, which the kernel drops.
    code = """
import ctypes, fcntl, os, platform, struct
node = os.getppid()
r, w = os.pipe()
libc = ctypes.CDLL(None, use_errno=True)
fcntl_number = {"x86_64": 72, "aarch64": 25}[platform.machine()]

def raw(command, argument):
    if libc.syscall(fcntl_number, r, ctypes.c_long(command), ctypes.c_long(argument)) == -1:
        number = ctypes.get_errno()
        raise OSError(number, os.strerror(number))

seen = {
    "owner_node": attempt(lambda: fcntl.fcntl(r, fcntl.F_SETOWN, node)),
    "owner_node_ex": attempt(lambda: fcntl.fcntl(r, 15, struct.pack("ii", 1, node))),
    "signal": attempt(lambda: fcntl.fcntl(r, 10, 0)),
    "owner_node_upper_bits": attempt(lambda: raw((1 << 32) | 8, node)),
    "signal_upper_bits": attempt(lambda: raw((1 << 32) | 10, 0)),
    "flags": attempt(lambda: fcntl.fcntl(r, fcntl.F_GETFL)),
    "flags_upper_bits": attempt(lambda: raw((1 << 32) | fcntl.F_GETFL, 0)),
}
json.dumps(seen)
"""
    seen = await cell_json(confined, code)
    assert seen == {
        "owner_node": DENIED,
        "owner_node_ex": DENIED,
        "signal": DENIED,
        "owner_node_upper_bits": DENIED,
        "signal_upper_bits": DENIED,
        "flags": "allowed",
        "flags_upper_bits": "allowed",
    }


async def test_landlock_hides_every_path_outside_the_allowlist(confined, tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text(SECRET_VALUE)
    code = f"""
import os
json.dumps({{
    "read_owned_file": attempt(lambda: open({str(secret)!r}).read()),
    "list_owned_dir": attempt(lambda: os.listdir({str(tmp_path)!r})),
    "list_home": attempt(lambda: os.listdir({str(Path.home())!r})),
    "read_etc": attempt(lambda: open("/etc/passwd").read()),
    "read_package_source": attempt(lambda: open({str(Path(brainlib.__file__))!r}).read()),
}})
"""
    seen = await cell_json(confined, code)
    if confined.sandbox["landlock_abi"] is None:
        # The documented limit: without Landlock, anything the user can read.
        assert seen == dict.fromkeys(seen, "allowed")
        return
    assert seen == {
        "read_owned_file": UNREADABLE,
        "list_owned_dir": UNREADABLE,
        "list_home": UNREADABLE,
        "read_etc": UNREADABLE,
        "read_package_source": "allowed",
    }


async def test_the_host_environment_is_not_visible(confined):
    assert os.environ[SECRET_NAME] == SECRET_VALUE  # set on the host before the worker started
    seen = await cell_json(confined, "import os\njson.dumps(dict(os.environ))")
    # OpenCV's import may set LD_LIBRARY_PATH below its own package directory.
    assert seen.pop("LD_LIBRARY_PATH", cv2.__file__).startswith(os.path.dirname(cv2.__file__))
    assert seen == host_module.worker_env(confined.threads)


async def test_the_memory_limit_stops_a_huge_allocation(tmp_path):
    worker = WorkerHost(FakeHandler(), run_dir=tmp_path, cell_timeout_s=60, memory_limit_mb=1024)
    try:
        limits = await cell_json(
            worker,
            "import resource\n"
            "kept = 7\n"
            "json.dumps([resource.getrlimit(limit)\n"
            "            for limit in (resource.RLIMIT_AS, resource.RLIMIT_FSIZE, resource.RLIMIT_CORE)])",
        )
        assert limits == [[1024 * 1024 * 1024] * 2, [0, 0], [0, 0]]
        result = await worker.run_cell("huge = np.ones(2 * 1024**3, dtype=np.uint8)")
        assert result.error["type"] == "MemoryError", result.error
        result = await worker.run_cell("blob = bytearray(3 * 1024**3)")
        assert result.error["type"] == "MemoryError", result.error
        result = await worker.run_cell("import resource\nresource.setrlimit(resource.RLIMIT_AS, (-1, -1))")
        assert result.error["type"] == "ValueError", result.error  # a hard limit cannot be raised
        after = await run_ok(worker, "kept")
        assert after.value == "7" and not after.worker_restarted and worker.restarts == 0
    finally:
        await worker.stop()


async def test_a_worker_that_cannot_confine_itself_runs_no_cell(tmp_path, monkeypatch):
    if LANDLOCK_ABI is None:
        pytest.skip(NO_LANDLOCK)
    monkeypatch.setattr(host_module, "read_allowlist", lambda: [str(tmp_path / "missing")])
    worker = WorkerHost(FakeHandler(), run_dir=tmp_path, cell_timeout_s=60)
    try:
        result = await worker.run_cell("1 + 1")
        assert result.error["type"] == "WorkerStartFailed" and not result.ok
        assert "the worker is not confined" in result.error["message"] and "missing" in result.error["message"]
        assert not worker.running and worker.sandbox is None
    finally:
        await worker.stop()


# Deadlines, interrupts, exits


async def test_a_cell_past_its_deadline_is_killed_and_the_next_cell_restarts(tmp_path):
    worker = WorkerHost(FakeHandler(), run_dir=tmp_path, cell_timeout_s=1)
    try:
        await run_ok(worker, "before = 1")
        result = await worker.run_cell("while True:\n    pass")
        assert not result.ok and result.error["type"] == "CellTimeout" and result.worker_lost
        assert not worker.running
        after = await worker.run_cell("'before' in globals()")
        assert after.ok and after.value == "False"
        assert after.worker_restarted and after.variables_lost
        assert any("variables of earlier cells are lost" in note for note in after.notes)
        assert worker.restarts == 1
    finally:
        await worker.stop()


async def test_interrupt_cancels_the_handler_call_and_ends_the_cell(tmp_path):
    handler = FakeHandler()
    worker = WorkerHost(handler, run_dir=tmp_path, cell_timeout_s=60)
    try:
        await worker.start()
        cell = asyncio.ensure_future(worker.run_cell("robot.move_arm('slow_arm', [0.4, 0, 0.9])"))
        await handler.entered.wait()
        await worker.interrupt()
        result = await cell
        assert result.error["type"] == "CellInterrupted" and result.worker_lost
        assert handler.cancelled == ["robot.move_arm"]
        (record,) = result.requests
        assert (record.op, record.ok, record.outcome) == ("robot.move_arm", False, "cancelled")
        after = await worker.run_cell("1 + 1")
        assert after.value == "2" and after.variables_lost
    finally:
        await worker.stop()


async def test_a_deadline_during_a_handler_call_cancels_it(tmp_path):
    handler = FakeHandler()
    worker = WorkerHost(handler, run_dir=tmp_path, cell_timeout_s=1)
    try:
        result = await worker.run_cell("robot.move_arm('slow_arm', [0.4, 0, 0.9])")
        assert result.error["type"] == "CellTimeout"
        assert handler.cancelled == ["robot.move_arm"]
        assert result.requests[0].outcome == "cancelled"
    finally:
        await worker.stop()


@pytest.mark.parametrize(
    "code", ["import os\nos._exit(3)", "import ctypes\nctypes.string_at(0)"], ids=["exit", "segfault"]
)
async def test_a_worker_that_exits_or_crashes_is_reported_and_replaced(tmp_path, code):
    worker = WorkerHost(FakeHandler(), run_dir=tmp_path, cell_timeout_s=60)
    try:
        await run_ok(worker, "before = 1")
        result = await worker.run_cell(code)
        assert result.error["type"] == "WorkerExited" and result.worker_lost
        after = await run_ok(worker, "2 * 21")
        assert after.value == "42" and after.worker_restarted and after.variables_lost
        assert worker.restarts == 1 and worker.sandbox["seccomp"] is True
    finally:
        await worker.stop()


async def test_a_handler_may_interrupt_its_own_host(tmp_path):
    async def handler(op, args):
        await worker.interrupt("the task was stopped")
        return {"stopped": True}

    worker = WorkerHost(handler, run_dir=tmp_path, cell_timeout_s=60)
    try:
        result = await worker.run_cell("robot.stop('user')")
        assert result.error["type"] == "CellInterrupted"
        (record,) = result.requests
        assert record.op == "robot.stop" and record.ok  # the handler finished its own call
    finally:
        await worker.stop()


async def test_a_restart_after_an_idle_stop_loses_nothing(tmp_path):
    worker = WorkerHost(FakeHandler(), run_dir=tmp_path, cell_timeout_s=60)
    try:
        await worker.start()
        await worker.stop()
        result = await run_ok(worker, "1")
        assert result.worker_restarted and not result.variables_lost and result.notes == []
        assert worker.restarts == 1
    finally:
        await worker.stop()


def is_worker_process(pid):
    try:
        return str(host_module.WORKER_ENTRY).encode() in Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return False


async def test_stop_kills_the_worker(tmp_path):
    worker = WorkerHost(FakeHandler(), run_dir=tmp_path, cell_timeout_s=60)
    await worker.start()
    pid = worker.ready_info["pid"]
    assert is_worker_process(pid)
    await worker.stop()
    await worker.stop()  # idempotent
    assert not is_worker_process(pid) and not worker.running


async def test_the_worker_command_and_its_layers(tmp_path):
    worker = WorkerHost(FakeHandler(), run_dir=tmp_path, memory_limit_mb=2048)
    layers = worker.layers(4)
    assert worker.command(layers) == [
        sys.executable, "-I", "-B", "-u", str(host_module.WORKER_ENTRY), json.dumps(layers),
    ]
    assert layers["address_space_bytes"] == 2048 * 1024 * 1024
    assert layers["landlock"]["abi"] == 4 and worker.layers(None)["landlock"] is None
    for parent in layers["sys_path"]:
        assert parent in layers["landlock"]["read"]
    assert {"/dev/null", "/dev/urandom", sys.base_prefix} <= set(layers["landlock"]["read"])
    assert stat.S_ISDIR(os.stat(layers["sys_path"][0]).st_mode)
    assert str(Path.home()) not in layers["landlock"]["read"]


async def test_a_worker_that_requires_landlock_does_not_start_without_it(tmp_path, monkeypatch):
    monkeypatch.setattr(confine, "landlock_abi", lambda: None)
    worker = WorkerHost(FakeHandler(), run_dir=tmp_path)
    with pytest.raises(RuntimeError, match="Landlock is not available"):
        await worker.start()
    assert not worker.running and worker.sandbox is None
