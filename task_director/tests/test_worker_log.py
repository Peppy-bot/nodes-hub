"""The worker's stderr in worker.log is bounded: a fake worker process (plain
Python, no container) floods fd 2 and the log keeps its head and its tail."""

import sys

from task_director.sandbox import host as host_module
from task_director.sandbox.host import WorkerHost

FLOOD = r"""
import os, sys
os.write(2, b"a" * 1000)
for _ in range(50):
    os.write(2, b"b" * 1000)
os.write(2, b"END-OF-STDERR\n")
sys.stdout.write('{"type": "ready", "pid": 1, "python": "3", "namespace": [], "import_errors": {}}\n')
sys.stdout.flush()
sys.stdin.read()
"""


class FakeWorkerHost(WorkerHost):
    def command(self, sif, apptainer):
        return [sys.executable, "-c", FLOOD]


async def no_handler(op, args):
    raise AssertionError("no request expected")


async def test_the_worker_log_keeps_the_head_and_tail_of_a_flood_of_stderr(tmp_path, monkeypatch):
    monkeypatch.setattr(host_module, "STDERR_HEAD_BYTES", 1000)
    monkeypatch.setattr(host_module, "STDERR_TAIL_BYTES", 200)
    worker = FakeWorkerHost(no_handler, run_dir=tmp_path, apptainer=sys.executable, sif=tmp_path / "unused.sif")
    await worker.start()
    await worker.stop()
    log = (tmp_path / "worker.log").read_bytes()
    stderr = b"a" * 1000 + b"b" * 50000 + b"END-OF-STDERR\n"
    note = f"the worker's stderr was cut: {len(stderr) - 1200} bytes after its first 1000 bytes; its last 200 bytes follow\n"
    head, _, rest = log.partition(note.encode())
    # The host's own lines share the log, so they may sit between the parts.
    assert stderr[:1000] in head and b"a" * 1001 not in head and b"b" * 10 not in head
    assert rest.startswith(stderr[-200:])
    assert len(log) < 1200 + 2000


async def test_a_short_stderr_is_kept_whole(tmp_path):
    worker = FakeWorkerHost(no_handler, run_dir=tmp_path, apptainer=sys.executable, sif=tmp_path / "unused.sif")
    await worker.start()
    await worker.stop()
    log = (tmp_path / "worker.log").read_bytes()
    assert b"a" * 1000 + b"b" * 50000 + b"END-OF-STDERR\n" in log
    assert b"was cut" not in log
