"""The worker in its real Apptainer container: cell semantics over the pipe,
isolation, the memory limit, deadlines and interrupts.

These tests start real containers from the cached worker image (built on first
use). Each isolation test asserts the denied outcome as the container saw it.
"""

import asyncio
import json
import os
import socket
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest
import pytest_asyncio

from brainlib import protocol
from brainlib.errors import RobotError
from brainlib.frame import Frame, Intrinsics
from task_director.sandbox import host as host_module
from task_director.sandbox.host import WorkerHost
from task_director.sandbox.image import SandboxUnavailable, ensure_worker_image, find_apptainer

pytestmark = pytest.mark.asyncio(loop_scope="module")

SECRET_NAME = "STUDIO_CHAT_ANTHROPIC_API_KEY"
SECRET_VALUE = "dummy-test-value"
SOURCE_TREE = Path(__file__).resolve().parents[3]  # the superproject


@pytest.fixture(scope="module")
def sif():
    try:
        apptainer = find_apptainer()
        return ensure_worker_image(apptainer)
    except SandboxUnavailable as error:
        pytest.skip(str(error))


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


@pytest.fixture(scope="module")
def host_env():
    """Variables of the host process that must not reach the container."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(SECRET_NAME, SECRET_VALUE)
        patch.setenv("APPTAINERENV_BRAIN_LEAK", SECRET_VALUE)
        patch.setenv("SINGULARITYENV_BRAIN_LEAK", SECRET_VALUE)
        yield


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def shared(sif, host_env, tmp_path_factory):
    handler = FakeHandler()
    worker = WorkerHost(handler, run_dir=tmp_path_factory.mktemp("shared"), cell_timeout_s=60, sif=sif)
    await worker.start()
    yield worker, handler
    await worker.stop()


async def run_ok(worker, code):
    result = await worker.run_cell(code)
    assert result.ok, (result.error, result.stdout, result.stderr)
    return result


def cell_value(result):
    """The cell's last value, a JSON string the cell built with json.dumps."""
    return json.loads(eval(result.value))  # the repr of a str


# Cell semantics over the pipe


async def test_worker_starts_with_the_namespace(shared):
    worker, _ = shared
    assert worker.ready_info["python"].startswith("3.12")
    for name in ("robot", "brain", "vlm", "show", "progress", "RobotError", "Frame", "np", "cv2", "math", "time"):
        assert name in worker.ready_info["namespace"]
    print(f"\nworker start: {worker.last_start_s:.3f} s; import errors {worker.ready_info['import_errors']}")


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
import json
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
    result = await run_ok(worker, code)
    seen = cell_value(result)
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


async def test_round_trip_latency_of_a_camera_sized_array(shared):
    worker, _ = shared
    code = """
import json, time
picture = np.zeros((720, 1280, 3), dtype=np.uint8)
times_in, times_out, times_echo = [], [], []
for _ in range(20):
    t = time.perf_counter(); frame = robot.capture(); times_in.append(time.perf_counter() - t)
    t = time.perf_counter(); show(picture); times_out.append(time.perf_counter() - t)
    t = time.perf_counter(); back = api._call("session.echo", {"value": picture}); times_echo.append(time.perf_counter() - t)
assert back.shape == picture.shape
json.dumps({"in": sorted(times_in)[10], "out": sorted(times_out)[10], "echo": sorted(times_echo)[10]})
"""
    result = await run_ok(worker, "from brainlib import api\n" + code)
    medians = cell_value(result)
    print(
        "\nmedian round trip, 1280x720x3 uint8: "
        f"capture (Frame with rgb + float32 depth, host to worker) {medians['in'] * 1000:.1f} ms, "
        f"show (worker to host) {medians['out'] * 1000:.1f} ms, "
        f"echo (both ways) {medians['echo'] * 1000:.1f} ms"
    )


# Isolation: each test asserts the denied outcome the container observed


async def test_no_tcp_to_the_hosts_loopback(shared):
    worker, _ = shared
    server = await asyncio.start_server(lambda reader, writer: writer.close(), "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        _, writer = await asyncio.open_connection("127.0.0.1", port)  # the host itself reaches it
        writer.close()
        code = f"""
import json, socket
seen = {{}}
for port in ({port}, 8900, 8902):
    try:
        socket.create_connection(("127.0.0.1", port), timeout=3).close()
        seen[port] = "connected"
    except OSError as error:
        seen[port] = type(error).__name__
json.dumps(seen)
"""
        seen = cell_value(await run_ok(worker, code))
    finally:
        server.close()
        await server.wait_closed()
    print(f"\ncontainer TCP to host loopback ports: {seen}")
    assert seen == {str(port): "ConnectionRefusedError", "8900": "ConnectionRefusedError",
                    "8902": "ConnectionRefusedError"}


def host_address_and_open_port():
    """The host's own non-loopback address and a TCP port the host reaches on it."""
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        probe.connect(("192.0.2.1", 9))  # no packet is sent
        address = probe.getsockname()[0]
    finally:
        probe.close()
    for port in (3000, 22, 80, 443):
        try:
            socket.create_connection((address, port), timeout=1).close()
            return address, port
        except OSError:
            continue
    return address, None


async def test_no_dns_no_internet_no_host_address(shared):
    worker, _ = shared
    address, port = host_address_and_open_port()
    code = f"""
import json, os, socket
seen = {{"interfaces": [name for _, name in socket.if_nameindex()], "host_sysfs": os.path.exists("/sys/class/net")}}
try:
    socket.getaddrinfo("example.com", 443)
    seen["dns"] = "resolved"
except OSError as error:
    seen["dns"] = type(error).__name__
for name, target in (("internet", ("1.1.1.1", 443)), ("host_address", ({address!r}, {port or 9}))):
    try:
        socket.create_connection(target, timeout=3).close()
        seen[name] = "connected"
    except OSError as error:
        seen[name] = f"{{type(error).__name__}} errno {{error.errno}}"
json.dumps(seen)
"""
    seen = cell_value(await run_ok(worker, code))
    print(f"\ncontainer network (host address {address}, port {port} open on the host): {seen}")
    assert seen["interfaces"] == ["lo"] and seen["host_sysfs"] is False
    assert seen["dns"] == "gaierror"
    assert seen["internet"].startswith("OSError errno 101")  # ENETUNREACH
    assert seen["host_address"].startswith("OSError errno 101")


async def test_subprocesses_have_no_network_and_no_capabilities(shared):
    worker, _ = shared
    code = """
import json, subprocess, sys
probe = (
    "import socket\\n"
    "for t in (('127.0.0.1', 8900), ('1.1.1.1', 443)):\\n"
    "    try:\\n"
    "        socket.create_connection(t, timeout=3); print('connected')\\n"
    "    except OSError as e:\\n"
    "        print(type(e).__name__, e.errno)\\n"
)
python = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, timeout=30)
shell = subprocess.run(["sh", "-c", "grep CapEff /proc/self/status; id -u; env"], capture_output=True, text=True, timeout=30)
json.dumps({"python": python.stdout, "shell": shell.stdout})
"""
    seen = cell_value(await run_ok(worker, code))
    print(f"\nsubprocess network: {seen['python']!r}; shell: {seen['shell'].splitlines()[:2]}")
    assert seen["python"].splitlines() == ["ConnectionRefusedError 111", "OSError 101"]
    assert "CapEff:\t0000000000000000" in seen["shell"]
    assert SECRET_VALUE not in seen["shell"]


async def test_host_environment_is_not_visible(shared):
    worker, _ = shared
    assert os.environ[SECRET_NAME] == SECRET_VALUE  # set on the host before the worker started
    seen = cell_value(await run_ok(worker, "import json, os\njson.dumps(dict(os.environ))"))
    print(f"\ncontainer environment names: {sorted(seen)}")
    assert SECRET_NAME not in seen and "BRAIN_LEAK" not in seen
    assert SECRET_VALUE not in seen.values()
    # No variable of the host process came through: a name both have holds a
    # value of the container's own.
    shared_values = {name for name, value in seen.items() if os.environ.get(name) == value}
    assert shared_values <= {"HOME", "LANG"}, shared_values


async def test_no_host_home_and_no_source_tree(shared):
    worker, _ = shared
    home = str(Path.home())
    # A directory that is there on the host for this test only.
    sentinel = Path(tempfile.mkdtemp(prefix=".intelligence-brain-sentinel-", dir=home))
    try:
        code = f"""
import json, os
home = {home!r}
json.dumps({{
    "home_entries": sorted(os.listdir(home)) if os.path.isdir(home) else None,
    "sentinel": os.path.exists({str(sentinel)!r}),
    "peppy_config": os.path.exists(os.path.join(home, ".config/peppy")),
    "source_tree": os.path.exists({str(SOURCE_TREE)!r}),
    "brainlib_host_path": os.path.exists({str(host_module.BRAINLIB_DIR)!r}),
    "workspace": os.path.exists(os.path.join(home, "workspace")),
}})
"""
        seen = cell_value(await run_ok(worker, code))
        assert sentinel.is_dir()
    finally:
        sentinel.rmdir()
    print(f"\ncontainer view of {home}: {seen}")
    assert seen["home_entries"] in (None, [])
    assert seen == {**seen, "sentinel": False, "peppy_config": False, "source_tree": False, "brainlib_host_path": False,
                    "workspace": False}


async def test_brainlib_is_read_only(shared):
    worker, _ = shared
    code = """
import json
seen = {}
for path in ("/opt/brainlib/brainlib/planted.py", "/opt/brainlib/brainlib/api.py", "/opt/brainlib/planted.py"):
    try:
        with open(path, "a") as f:
            f.write("x = 1\\n")
        seen[path] = "written"
    except OSError as error:
        seen[path] = f"{type(error).__name__} errno {error.errno}"
json.dumps(seen)
"""
    before = (host_module.BRAINLIB_DIR / "api.py").read_bytes()
    seen = cell_value(await run_ok(worker, code))
    print(f"\ncontainer writes into brainlib: {seen}")
    assert all(outcome.endswith("errno 30") for outcome in seen.values()), seen  # EROFS
    assert not (host_module.BRAINLIB_DIR / "planted.py").exists()
    assert (host_module.BRAINLIB_DIR / "api.py").read_bytes() == before


async def test_scratch_space_is_bounded(shared):
    worker, _ = shared
    code = """
import json
seen = {}
try:
    with open("/dev/shm/scratch", "wb") as f:
        f.write(b"x")
    seen["dev_shm"] = "written"
except OSError as error:
    seen["dev_shm"] = f"errno {error.errno}"
try:
    with open("/tmp/scratch", "wb") as f:
        for _ in range(200):
            f.write(bytes(1024 * 1024))
    seen["tmp"] = "200 MiB written"
except OSError as error:
    seen["tmp"] = f"errno {error.errno}"
finally:
    import os
    os.remove("/tmp/scratch")
json.dumps(seen)
"""
    seen = cell_value(await run_ok(worker, code))
    print(f"\ncontainer scratch: {seen}")
    assert seen == {"dev_shm": "errno 30", "tmp": "errno 28"}  # EROFS, ENOSPC (64 MiB session tmpfs)


async def test_the_process_limit_stops_a_fork_flood(shared):
    worker, _ = shared
    code = """
import subprocess
children = []
try:
    for _ in range(1000):
        children.append(subprocess.Popen(["sleep", "60"]))
    outcome = "started 1000"
except OSError as error:
    outcome = f"errno {error.errno} after {len(children)}"
finally:
    for child in children:
        child.kill()
        child.wait()
outcome
"""
    result = await run_ok(worker, code)
    print(f"\ncontainer fork flood: {result.value}")
    assert result.value.startswith("'errno 11 after")  # EAGAIN
    assert int(result.value.strip("'").split()[-1]) < worker.max_tasks


async def test_the_memory_limit_stops_a_huge_allocation(sif, tmp_path):
    worker = WorkerHost(FakeHandler(), run_dir=tmp_path, cell_timeout_s=60, memory_limit_mb=1024, sif=sif)
    try:
        await run_ok(worker, "kept = 7")
        result = await worker.run_cell("huge = np.ones(2 * 1024**3, dtype=np.uint8)")
        assert result.error["type"] == "MemoryError", result.error
        result = await worker.run_cell("blob = bytearray(3 * 1024**3)")
        assert result.error["type"] == "MemoryError", result.error
        after = await run_ok(worker, "kept")
        assert after.value == "7" and not after.worker_restarted and worker.restarts == 0
    finally:
        await worker.stop()


# Deadlines, interrupts, exits


async def test_a_cell_past_its_deadline_is_killed_and_the_next_cell_restarts(sif, tmp_path):
    worker = WorkerHost(FakeHandler(), run_dir=tmp_path, cell_timeout_s=3, sif=sif)
    try:
        await run_ok(worker, "before = 1")
        result = await worker.run_cell("while True:\n    pass")
        assert not result.ok and result.error["type"] == "CellTimeout"
        assert result.worker_lost and 3 <= result.duration_s < 30
        assert not worker.running
        after = await worker.run_cell("'before' in globals()")
        assert after.ok and after.value == "False"
        assert after.worker_restarted and after.variables_lost
        assert any("variables of earlier cells are lost" in note for note in after.notes)
        assert worker.restarts == 1
    finally:
        await worker.stop()


async def test_interrupt_cancels_the_handler_call_and_ends_the_cell(sif, tmp_path):
    handler = FakeHandler()
    worker = WorkerHost(handler, run_dir=tmp_path, cell_timeout_s=60, sif=sif)
    try:
        await worker.start()
        cell = asyncio.ensure_future(worker.run_cell("robot.move_arm('slow_arm', [0.4, 0, 0.9])"))
        await asyncio.wait_for(handler.entered.wait(), 30)
        await worker.interrupt()
        result = await asyncio.wait_for(cell, 30)
        assert result.error["type"] == "CellInterrupted" and result.worker_lost
        assert handler.cancelled == ["robot.move_arm"]
        (record,) = result.requests
        assert (record.op, record.ok, record.outcome) == ("robot.move_arm", False, "cancelled")
        after = await worker.run_cell("1 + 1")
        assert after.value == "2" and after.variables_lost
    finally:
        await worker.stop()


async def test_a_deadline_during_a_handler_call_cancels_it(sif, tmp_path):
    handler = FakeHandler()
    worker = WorkerHost(handler, run_dir=tmp_path, cell_timeout_s=3, sif=sif)
    try:
        result = await worker.run_cell("robot.move_arm('slow_arm', [0.4, 0, 0.9])")
        assert result.error["type"] == "CellTimeout"
        assert handler.cancelled == ["robot.move_arm"]
        assert result.requests[0].outcome == "cancelled"
    finally:
        await worker.stop()


async def test_a_worker_that_exits_is_reported_and_replaced(sif, tmp_path):
    worker = WorkerHost(FakeHandler(), run_dir=tmp_path, cell_timeout_s=60, sif=sif)
    try:
        result = await worker.run_cell("import os\nos._exit(3)")
        assert result.error["type"] == "WorkerExited" and result.worker_lost
        after = await run_ok(worker, "2 * 21")
        assert after.value == "42" and after.worker_restarted and after.variables_lost
    finally:
        await worker.stop()


async def test_a_handler_may_interrupt_its_own_host(sif, tmp_path):
    async def handler(op, args):
        await worker.interrupt("the task was stopped")
        return {"stopped": True}

    worker = WorkerHost(handler, run_dir=tmp_path, cell_timeout_s=60, sif=sif)
    try:
        result = await asyncio.wait_for(worker.run_cell("robot.stop('user')"), 30)
        assert result.error["type"] == "CellInterrupted"
        (record,) = result.requests
        assert record.op == "robot.stop" and record.ok  # the handler finished its own call
    finally:
        await worker.stop()


async def test_a_restart_after_an_idle_stop_loses_nothing(sif, tmp_path):
    worker = WorkerHost(FakeHandler(), run_dir=tmp_path, cell_timeout_s=60, sif=sif)
    try:
        await worker.start()
        await worker.stop()
        result = await run_ok(worker, "1")
        assert result.worker_restarted and not result.variables_lost and result.notes == []
        assert worker.restarts == 1
    finally:
        await worker.stop()


def host_processes(pattern):
    found = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True)
    return found.stdout.split()


async def test_stop_kills_every_process_of_the_worker(sif, tmp_path):
    worker = WorkerHost(FakeHandler(), run_dir=tmp_path, cell_timeout_s=60, sif=sif)
    marker = "4242.5"
    try:
        await run_ok(
            worker,
            f"import subprocess\nchild = subprocess.Popen(['sleep', '{marker}'], start_new_session=True)\nchild.pid",
        )
        assert host_processes(f"sleep {marker}"), "the cell's detached child runs before stop"
    finally:
        await worker.stop()
        await worker.stop()  # idempotent
    for _ in range(100):  # the kernel reaps the container's PID namespace after its init dies
        if not host_processes(f"sleep {marker}"):
            break
        await asyncio.sleep(0.1)
    assert host_processes(f"sleep {marker}") == []
    assert not worker.running


async def test_worker_command_isolation_flags(tmp_path):
    # The argv only: no image and no Apptainer needed.
    sif = tmp_path / "worker.sif"
    worker = WorkerHost(FakeHandler(), run_dir=tmp_path, sif=sif, memory_limit_mb=2048, max_tasks=128)
    argv = worker.command(Path(sif), "apptainer")
    for flag in ("--containall", "--no-home", "--cleanenv", "--net"):
        assert flag in argv
    assert argv[argv.index("--network") + 1] == "none"
    assert argv[argv.index("--no-mount") + 1] == "sys"
    binds = [argv[index + 1] for index, item in enumerate(argv) if item == "--bind"]
    assert binds == [f"{host_module.BRAINLIB_DIR}:/opt/brainlib/brainlib:ro", f"{tmp_path}/worker-empty:/dev/shm:ro"]
    assert argv[argv.index(str(sif)) + 1 :][:3] == ["prlimit", f"--as={2048 * 1024 * 1024}", "--nproc=128"]
