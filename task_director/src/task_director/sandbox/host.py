"""`WorkerHost`: the trusted side of the worker pipe.

It starts one worker container (README, "Trust zones"):

    apptainer exec --containall --no-home --cleanenv --net --network none \\
        --no-mount sys --pwd / \\
        --bind <brainlib>:/opt/brainlib/brainlib:ro --bind <empty dir>:/dev/shm:ro <sif> \\
        prlimit --as=<bytes> --nproc=<tasks> env PYTHONPATH=/opt/brainlib ... python3 -u -m brainlib.worker_main

as an asyncio subprocess in its own process group, with a minimal environment
of its own (`image.minimal_env`), so no variable of the host process reaches
Apptainer or the container. Only the `brainlib` directory is bound, read-only.
The container has its own network namespace with nothing but its own loopback,
no host sysfs, and a read-only /dev/shm (an unbounded tmpfs otherwise); its
writable scratch is Apptainer's 64 MiB session tmpfs (/tmp, /var/tmp). The
address-space limit bounds the worker's memory and the task limit (threads
included, counted in the container's own user namespace) bounds its processes;
both are hard limits the cell cannot raise.

`run_cell` sends one cell and serves the worker's requests through `handler`,
each in its own task, until the cell's result arrives. A cell that outlives its
deadline, an `interrupt()` and a worker that dies all end the worker: the cell
fails, and the next cell starts a new worker whose result says the variables
of the earlier cells are lost.

The worker's stderr (and anything a cell's subprocess writes to fd 1 or 2)
is a pipe that the host reads to its end and copies to `<run_dir>/worker.log`,
with the host's own lines about the worker. The log keeps at most the first
`STDERR_HEAD_BYTES` and the last `STDERR_TAIL_BYTES` of each worker's stderr,
and a host line says how many bytes between them were cut.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

import brainlib
from brainlib import protocol
from brainlib.errors import CANCELLED, FAILED, RobotError

from task_director.sandbox.image import ensure_worker_image, find_apptainer, minimal_env

Handler = Callable[[str, dict], Awaitable[Any]]

BRAINLIB_DIR = Path(brainlib.__file__).resolve().parent
CONTAINER_BRAINLIB_PARENT = "/opt/brainlib"

# Error types of a cell that the host, not the cell, ended.
CELL_TIMEOUT = "CellTimeout"
CELL_INTERRUPTED = "CellInterrupted"
WORKER_EXITED = "WorkerExited"
WORKER_START_FAILED = "WorkerStartFailed"
PROTOCOL_ERROR = "ProtocolError"

# What worker.log keeps of one worker's stderr: its first and its last bytes.
STDERR_HEAD_BYTES = 8 * 1024 * 1024
STDERR_TAIL_BYTES = 1024 * 1024
# How long the end of a worker waits for the rest of its stderr.
STDERR_DRAIN_TIMEOUT_S = 10.0


@dataclass
class RequestRecord:
    """One request of a cell: `outcome` is "ok" or the failure's outcome."""

    id: int
    op: str
    ok: bool
    outcome: str
    failure_kind: str
    message: str
    elapsed_s: float


@dataclass
class CellResult:
    """The result of one cell.

    `duration_s` is the host's wall time of the cell, `worker_duration_s` the
    worker's own measure (None when the worker did not answer).
    `worker_restarted`: a new worker started for this cell after an earlier
    one ended. `variables_lost`: the names earlier cells defined are gone.
    `worker_lost`: this cell ended its worker (timeout, interrupt, exit), so
    the next cell starts with a fresh namespace.
    """

    cell_id: int
    ok: bool
    stdout: str
    stderr: str
    error: dict | None
    value: str | None
    duration_s: float
    worker_duration_s: float | None
    requests: list[RequestRecord] = field(default_factory=list)
    worker_restarted: bool = False
    variables_lost: bool = False
    worker_lost: bool = False
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


class WorkerGone(Exception):
    """The worker's stdout ended."""


class WorkerHost:
    """Runs cells in one worker container and serves the worker's requests.

    `handler(op, args)` executes one request and returns its value or raises
    `RobotError`; any other exception becomes a reply with outcome "failed"
    and failure kind "internal". `run_cell` serializes cells. `restarts`
    counts the workers started after the first one.
    """

    def __init__(
        self,
        handler: Handler,
        *,
        run_dir: str | os.PathLike,
        cell_timeout_s: float = 120.0,
        memory_limit_mb: int = 4096,
        apptainer: str | os.PathLike | None = None,
        sif: str | os.PathLike | None = None,
        start_timeout_s: float = 60.0,
        threads: int = 4,
        max_tasks: int = 256,
    ):
        self._handler = handler
        self.run_dir = Path(run_dir)
        self.cell_timeout_s = float(cell_timeout_s)
        self.memory_limit_mb = int(memory_limit_mb)
        self._apptainer = apptainer
        self._sif = None if sif is None else Path(sif)
        self.start_timeout_s = float(start_timeout_s)
        self.threads = int(threads)
        self.max_tasks = int(max_tasks)
        self._empty_dir = self.run_dir / "worker-empty"

        self.restarts = 0
        self.last_start_s: float | None = None
        self.ready_info: dict | None = None

        self._proc: asyncio.subprocess.Process | None = None
        self._stderr_pump: asyncio.Task | None = None
        self._log = None
        self._write_lock = asyncio.Lock()
        self._cell_lock = asyncio.Lock()
        self._interrupt = asyncio.Event()
        self._tasks: set[asyncio.Task] = set()
        self._next_cell_id = 1
        self._started_before = False
        self._lost_reason: str | None = None
        self._cells_in_worker = 0

    # Lifecycle

    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.returncode is None

    def command(self, sif: Path, apptainer: str) -> list[str]:
        """The argv that starts the worker."""
        threads = str(self.threads)
        return [
            apptainer,
            "exec",
            "--containall",
            "--no-home",
            "--cleanenv",
            "--net",
            "--network",
            "none",
            "--no-mount",
            "sys",
            "--pwd",
            "/",
            "--bind",
            f"{BRAINLIB_DIR}:{CONTAINER_BRAINLIB_PARENT}/brainlib:ro",
            "--bind",
            f"{self._empty_dir}:/dev/shm:ro",
            str(sif),
            "prlimit",
            f"--as={self.memory_limit_mb * 1024 * 1024}",
            f"--nproc={self.max_tasks}",
            "env",
            f"PYTHONPATH={CONTAINER_BRAINLIB_PARENT}",
            "PYTHONDONTWRITEBYTECODE=1",
            f"OMP_NUM_THREADS={threads}",
            f"OPENBLAS_NUM_THREADS={threads}",
            f"MKL_NUM_THREADS={threads}",
            "python3",
            "-u",
            "-m",
            "brainlib.worker_main",
        ]

    async def start(self) -> None:
        """Start a worker and wait for its `ready` (idempotent while one runs).

        Builds the worker image first when it is not cached. Raises
        `RuntimeError` when the worker does not come up.
        """
        if self.running:
            return
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._empty_dir.mkdir(exist_ok=True)
        apptainer = find_apptainer(self._apptainer)
        if self._sif is None:
            self._sif = await asyncio.to_thread(ensure_worker_image, apptainer)
        if self._log is None:
            self._log = open(self.run_dir / "worker.log", "ab")
        began = time.monotonic()
        self._note(f"starting worker (memory limit {self.memory_limit_mb} MiB)")
        self._interrupt.clear()
        self._proc = await asyncio.create_subprocess_exec(
            *self.command(self._sif, apptainer),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=minimal_env(),
            cwd=self.run_dir,
            start_new_session=True,
            limit=protocol.MAX_MESSAGE_BYTES + 1024,
        )
        self._stderr_pump = asyncio.ensure_future(self._pump_stderr(self._proc.stderr))
        try:
            message = await asyncio.wait_for(self._read(), self.start_timeout_s)
        except (asyncio.TimeoutError, WorkerGone, protocol.ProtocolError) as error:
            await self._kill("start failed")
            detail = "no ready message in time" if isinstance(error, asyncio.TimeoutError) else str(error) or "exited"
            raise RuntimeError(f"the worker did not start ({detail}); see {self.run_dir / 'worker.log'}") from error
        if message["type"] != protocol.READY:
            await self._kill("start failed")
            raise RuntimeError(f"the worker's first message was {message['type']}, not ready")
        self.ready_info = message
        self.last_start_s = time.monotonic() - began
        if self._started_before:
            self.restarts += 1
        self._started_before = True
        self._cells_in_worker = 0
        self._note(f"worker ready in {self.last_start_s:.2f} s (pid {message['pid']} in the container)")

    async def stop(self) -> None:
        """Kill the worker's process group (idempotent)."""
        await self.interrupt("stopped")
        if self._log is not None:
            self._log.close()
            self._log = None

    async def interrupt(self, reason: str = "interrupted") -> None:
        """End the running cell and the worker now: cancel each in-flight
        handler call, kill the worker's process group, and wait for the
        cancelled calls to end (a handler may call this itself)."""
        self._interrupt.set()
        current = asyncio.current_task()
        tasks = [task for task in self._tasks if task is not current]
        for task in tasks:
            task.cancel()
        await self._kill(reason)
        if tasks:
            await asyncio.wait(tasks, timeout=10.0)

    async def _kill(self, reason: str) -> None:
        proc = self._proc
        if proc is None:
            return
        if proc.returncode is None:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(proc.pid, signal.SIGKILL)
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(proc.wait(), 10.0)
        pump = self._stderr_pump
        if pump is not None:
            # The rest of the worker's stderr reaches the log before the log's
            # last line is read or the log is closed.
            _, pending = await asyncio.wait({pump}, timeout=STDERR_DRAIN_TIMEOUT_S)
            for task in pending:
                task.cancel()
        if proc.stdin is not None:
            proc.stdin.close()
        if self._proc is proc:
            self._proc = None
            if self._stderr_pump is pump:
                self._stderr_pump = None
            if self._cells_in_worker:
                self._lost_reason = reason
            self._note(f"worker ended: {reason} (exit {proc.returncode})")

    # Cells

    async def run_cell(self, code: str, *, timeout_s: float | None = None) -> CellResult:
        """Run `code` in the worker's namespace and return its result.

        Starts the worker first when none runs. Never raises for a failure of
        the cell or of the worker: those are the result's `error`.
        """
        async with self._cell_lock:
            cell_id = self._next_cell_id
            self._next_cell_id += 1
            timeout = self.cell_timeout_s if timeout_s is None else float(timeout_s)
            began = time.monotonic()
            restarted = False
            lost = False
            notes: list[str] = []
            if not self.running:
                had_worker = self._started_before
                lost_reason = self._lost_reason
                try:
                    await self.start()
                except Exception as error:
                    return self._host_failure(
                        cell_id, began, WORKER_START_FAILED, str(error), [], False, False, notes, worker_lost=False
                    )
                if had_worker:
                    restarted = True
                    lost = lost_reason is not None
                    if lost:
                        notes.append(f"the worker restarted ({lost_reason}): variables of earlier cells are lost")
                    self._lost_reason = None
            try:
                line = protocol.dumps(protocol.cell(cell_id, code))
            except protocol.ProtocolError as error:
                return self._host_failure(
                    cell_id, began, PROTOCOL_ERROR, str(error), [], restarted, lost, notes, worker_lost=False
                )
            self._interrupt.clear()
            self._cells_in_worker += 1
            records: list[RequestRecord] = []
            serve = asyncio.ensure_future(self._serve(cell_id, line, records))
            stopper = asyncio.ensure_future(self._interrupt.wait())
            try:
                done, _ = await asyncio.wait({serve, stopper}, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
            finally:
                stopper.cancel()
            if serve in done:
                try:
                    message = serve.result()
                except WorkerGone:
                    await self._kill("the worker exited during a cell")
                    detail = self._log_tail()
                    return self._host_failure(
                        cell_id, began, WORKER_EXITED,
                        f"the worker exited during the cell{': ' + detail if detail else ''}",
                        records, restarted, lost, notes,
                    )
                except protocol.ProtocolError as error:
                    await self._kill("protocol error")
                    return self._host_failure(
                        cell_id, began, PROTOCOL_ERROR, str(error), records, restarted, lost, notes
                    )
                await self._finish_tasks()
                return CellResult(
                    cell_id=cell_id,
                    ok=message["ok"],
                    stdout=message["stdout"],
                    stderr=message["stderr"],
                    error=message.get("error"),
                    value=message.get("value"),
                    duration_s=time.monotonic() - began,
                    worker_duration_s=float(message["duration_s"]),
                    requests=sorted(records, key=lambda record: record.id),
                    worker_restarted=restarted,
                    variables_lost=lost,
                    notes=notes,
                )
            serve.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await serve
            if stopper in done:
                # interrupt() already cancelled the other calls; the call that
                # interrupted (a handler may) finishes its own work.
                await self._kill("interrupted")
                if self._tasks:
                    await asyncio.wait(list(self._tasks), timeout=10.0)
                return self._host_failure(
                    cell_id, began, CELL_INTERRUPTED, "the cell was interrupted and the worker killed",
                    records, restarted, lost, notes,
                )
            await self.interrupt(f"cell {cell_id} exceeded {timeout:g} s")
            return self._host_failure(
                cell_id, began, CELL_TIMEOUT,
                f"the cell ran longer than its deadline of {timeout:g} s and the worker was killed",
                records, restarted, lost, notes,
            )

    def _host_failure(
        self,
        cell_id: int,
        began: float,
        error_type: str,
        message: str,
        records: list[RequestRecord],
        restarted: bool,
        lost: bool,
        notes: list[str],
        *,
        worker_lost: bool = True,
    ) -> CellResult:
        if worker_lost:
            notes = notes + ["the worker was killed: the next cell starts with a fresh namespace"]
        return CellResult(
            cell_id=cell_id,
            ok=False,
            stdout="",
            stderr="",
            error={"type": error_type, "message": message, "traceback": ""},
            value=None,
            duration_s=time.monotonic() - began,
            worker_duration_s=None,
            requests=sorted(records, key=lambda record: record.id),
            worker_restarted=restarted,
            variables_lost=lost,
            worker_lost=worker_lost,
            notes=notes,
        )

    async def _serve(self, cell_id: int, line: bytes, records: list[RequestRecord]) -> dict:
        await self._write(line)
        while True:
            message = await self._read()
            kind = message["type"]
            if kind == protocol.REQUEST:
                task = asyncio.ensure_future(self._serve_request(message, records))
                self._tasks.add(task)
                task.add_done_callback(self._tasks.discard)
            elif kind == protocol.CELL_RESULT:
                if message["id"] != cell_id:
                    raise protocol.ProtocolError(f"a cell_result for cell {message['id']} during cell {cell_id}")
                return message
            else:
                raise protocol.ProtocolError(f"an unexpected {kind} message during a cell")

    async def _serve_request(self, message: dict, records: list[RequestRecord]) -> None:
        request_id = message["id"]
        op = message["op"]
        began = time.monotonic()
        record = RequestRecord(request_id, op, False, CANCELLED, "cancelled", "", 0.0)
        try:
            try:
                value = await self._handler(op, message["args"])
                line = protocol.dumps(protocol.reply_result(request_id, value))
                record.ok, record.outcome, record.failure_kind = True, "ok", ""
            except RobotError as error:
                line = protocol.dumps(
                    protocol.reply_error(
                        request_id,
                        kind="robot",
                        operation=error.operation or op,
                        outcome=error.outcome,
                        failure_kind=error.failure_kind,
                        message=error.message,
                    )
                )
                record.outcome, record.failure_kind, record.message = error.outcome, error.failure_kind, error.message
            except asyncio.CancelledError:
                raise
            except Exception as error:
                text = f"{type(error).__name__}: {error}"
                self._note(f"request {request_id} ({op}) failed inside the host: {text}\n{traceback.format_exc()}")
                line = protocol.dumps(
                    protocol.reply_error(
                        request_id, kind="internal", operation=op, outcome=FAILED, failure_kind="internal", message=text
                    )
                )
                record.outcome, record.failure_kind, record.message = FAILED, "internal", text
        finally:
            record.elapsed_s = time.monotonic() - began
            records.append(record)
        with contextlib.suppress(WorkerGone):
            await self._write(line)

    async def _finish_tasks(self) -> None:
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.wait(tasks, timeout=10.0)

    # Pipe

    async def _write(self, line: bytes) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None:
            raise WorkerGone("no worker")
        async with self._write_lock:
            try:
                proc.stdin.write(line)
                await proc.stdin.drain()
            except (BrokenPipeError, ConnectionResetError, RuntimeError) as error:
                raise WorkerGone("the worker's stdin closed") from error

    async def _read(self) -> dict:
        proc = self._proc
        if proc is None or proc.stdout is None:
            raise WorkerGone("no worker")
        try:
            line = await proc.stdout.readline()
        except ValueError as error:  # longer than the stream's limit
            raise protocol.MessageTooLarge(f"the worker sent a line over the bound: {error}") from error
        if not line:
            raise WorkerGone("the worker's stdout ended")
        return protocol.loads(line)

    # Log

    async def _pump_stderr(self, stream: asyncio.StreamReader) -> None:
        """Copy one worker's stderr to the log: its first STDERR_HEAD_BYTES as
        they come, its last STDERR_TAIL_BYTES at its end, and a host line with
        the count of the bytes cut between them. Reads to the end, so the
        worker never blocks on a full pipe."""
        kept = 0
        cut = 0
        tail = bytearray()
        while True:
            chunk = await stream.read(1 << 20)
            if not chunk:
                break
            if kept < STDERR_HEAD_BYTES:
                head = chunk[: STDERR_HEAD_BYTES - kept]
                self._write_log(head)
                kept += len(head)
                chunk = chunk[len(head) :]
            if chunk:
                tail += chunk
                if len(tail) > STDERR_TAIL_BYTES:
                    cut += len(tail) - STDERR_TAIL_BYTES
                    del tail[: len(tail) - STDERR_TAIL_BYTES]
        if cut:
            self._write_log(b"\n")
            self._note(f"the worker's stderr was cut: {cut} bytes after its first {kept} bytes; its last {len(tail)} bytes follow")
        if tail:
            self._write_log(bytes(tail))

    def _write_log(self, data: bytes) -> None:
        if self._log is not None and data:
            self._log.write(data)
            self._log.flush()

    def _note(self, text: str) -> None:
        if self._log is not None:
            stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
            self._log.write(f"[{stamp} host] {text}\n".encode())
            self._log.flush()

    def _log_tail(self, size: int = 600) -> str:
        path = self.run_dir / "worker.log"
        try:
            with open(path, "rb") as log:
                log.seek(0, os.SEEK_END)
                log.seek(max(0, log.tell() - size))
                return log.read().decode(errors="replace").strip().splitlines()[-1][:300]
        except (OSError, IndexError):
            return ""
