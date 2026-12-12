"""The confinement of the code worker: the layers that
`task_director.sandbox.worker` applies to its own process before it runs a
cell. Each layer is unprivileged and holds for every thread the worker starts
later; none can be lifted again from inside.

- `apply_rlimits`: hard resource limits (address space, file size, core).
- `apply_landlock`: a read-only view of an allowlist of paths, no TCP.
- `apply_seccomp`: a system call filter (sockets, processes, file changes).

`landlock_abi()` tells whether the kernel offers Landlock, and which version.
Every failure raises `ConfinementError`.
"""

from __future__ import annotations

import ctypes
import errno
import os
import resource
import stat

_libc = ctypes.CDLL(None, use_errno=True)
_libc.syscall.restype = ctypes.c_long

PR_SET_NO_NEW_PRIVS = 38


class ConfinementError(RuntimeError):
    """A layer of the worker's confinement could not be applied."""


def _check(result: int, what: str) -> int:
    if result < 0:
        number = ctypes.get_errno()
        raise ConfinementError(f"{what} failed: {os.strerror(number)} (errno {number})")
    return result


# Resource limits


def apply_rlimits(address_space_bytes: int) -> None:
    """Set the hard limits: the address space bounds the memory a cell can
    allocate (an allocation past it fails with MemoryError), a file size of 0
    stops every write into a regular file, and a core size of 0 stops core
    dumps of the worker's memory."""
    for limit, value in (
        (resource.RLIMIT_AS, address_space_bytes),
        (resource.RLIMIT_FSIZE, 0),
        (resource.RLIMIT_CORE, 0),
    ):
        try:
            resource.setrlimit(limit, (value, value))
        except (OSError, ValueError) as error:
            raise ConfinementError(f"setrlimit({limit}, {value}) failed: {error}") from error


def set_no_new_privs() -> None:
    """No execve can grant privileges again (setuid bits, file capabilities).
    The kernel requires it before an unprivileged process installs a seccomp
    filter or a Landlock ruleset."""
    _check(_libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0), "prctl(PR_SET_NO_NEW_PRIVS)")


# Landlock (linux/landlock.h). The system call numbers are the same on x86_64
# and aarch64.

SYS_LANDLOCK_CREATE_RULESET = 444
SYS_LANDLOCK_ADD_RULE = 445
SYS_LANDLOCK_RESTRICT_SELF = 446
LANDLOCK_CREATE_RULESET_VERSION = 1
LANDLOCK_RULE_PATH_BENEATH = 1

LANDLOCK_ACCESS_FS_READ_FILE = 1 << 2
LANDLOCK_ACCESS_FS_READ_DIR = 1 << 3
# ABI 4: bind and connect of TCP sockets.
LANDLOCK_ACCESS_NET_ALL = (1 << 0) | (1 << 1)


def _landlock_fs_rights(abi: int) -> int:
    """Every filesystem right that `abi` knows: execute, write, read, read a
    directory, remove, and make each kind of file (ABI 1), link or rename
    into another directory (2), truncate (3), ioctl on a device (5)."""
    rights = (1 << 13) - 1
    if abi >= 2:
        rights |= 1 << 13
    if abi >= 3:
        rights |= 1 << 14
    if abi >= 5:
        rights |= 1 << 15
    return rights


class _RulesetAttr(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64), ("handled_access_net", ctypes.c_uint64)]


class _PathBeneathAttr(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


def landlock_abi() -> int | None:
    """The kernel's Landlock ABI version, or None when Landlock is not
    available (an older kernel, Landlock not enabled at boot, or a seccomp
    profile of the container runtime that refuses its system calls)."""
    version = _libc.syscall(SYS_LANDLOCK_CREATE_RULESET, None, 0, LANDLOCK_CREATE_RULESET_VERSION)
    return int(version) if version >= 1 else None


def apply_landlock(abi: int, read_paths: list[str]) -> None:
    """Restrict the filesystem to reading files and listing directories below
    `read_paths`: every other path cannot be opened at all, and no path can be
    written, created, removed, renamed, linked or executed. With ABI 4 or
    later, no TCP socket can bind or connect either."""
    handled_net = LANDLOCK_ACCESS_NET_ALL if abi >= 4 else 0
    attr = _RulesetAttr(_landlock_fs_rights(abi), handled_net)
    # ABI 1 to 3 know only the first field of the attribute.
    size = ctypes.sizeof(attr) if abi >= 4 else ctypes.sizeof(ctypes.c_uint64)
    ruleset = _check(
        _libc.syscall(SYS_LANDLOCK_CREATE_RULESET, ctypes.byref(attr), ctypes.c_size_t(size), 0),
        "landlock_create_ruleset",
    )
    try:
        for path in read_paths:
            _allow_reading(ruleset, path)
        _check(_libc.syscall(SYS_LANDLOCK_RESTRICT_SELF, ruleset, 0), "landlock_restrict_self")
    finally:
        os.close(ruleset)


def _allow_reading(ruleset: int, path: str) -> None:
    try:
        fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
    except OSError as error:
        raise ConfinementError(f"the Landlock allowlist path {path} cannot be opened: {error}") from error
    try:
        is_dir = stat.S_ISDIR(os.fstat(fd).st_mode)
        access = LANDLOCK_ACCESS_FS_READ_FILE | (LANDLOCK_ACCESS_FS_READ_DIR if is_dir else 0)
        rule = _PathBeneathAttr(access, fd)
        _check(
            _libc.syscall(SYS_LANDLOCK_ADD_RULE, ruleset, LANDLOCK_RULE_PATH_BENEATH, ctypes.byref(rule), 0),
            f"landlock_add_rule({path})",
        )
    finally:
        os.close(fd)


# seccomp, through libseccomp

SCMP_ACT_ALLOW = 0x7FFF0000
SCMP_CMP_NE = 1
SCMP_CMP_MASKED_EQ = 7
SCMP_FLTATR_CTL_TSYNC = 4
CLONE_THREAD = 0x00010000


def SCMP_ACT_ERRNO(number: int) -> int:
    return 0x00050000 | (number & 0xFFFF)


class _ArgCmp(ctypes.Structure):
    _fields_ = [
        ("arg", ctypes.c_uint),
        ("op", ctypes.c_int),
        ("datum_a", ctypes.c_uint64),
        ("datum_b", ctypes.c_uint64),
    ]


# System calls that fail with EPERM whatever their arguments.
# ioprio_set's `which` for one process (linux/ioprio.h).
IOPRIO_WHO_PROCESS = 1
# The fcntl commands that make a process the owner of a file's signals, and
# set which signal it gets (asm-generic/fcntl.h, the same on x86_64 and
# aarch64): F_SETOWN, F_SETSIG, F_SETOWN_EX.
FCNTL_SIGNAL_OWNER_COMMANDS = (8, 10, 15)

DENIED_SYSCALLS = (
    # No network and no local socket: no TCP, UDP, UNIX (the node's or any
    # daemon's socket), netlink or raw socket.
    "socket", "socketpair",
    # No other program and no other process: what the worker runs stays in
    # this one process, under this filter.
    "execve", "execveat", "fork", "vfork",
    # No access to the memory or the file descriptors of another process.
    "ptrace", "process_vm_readv", "process_vm_writev", "pidfd_open", "pidfd_getfd", "pidfd_send_signal",
    "kcmp",
    # No signal to a thread of another process (see the signal rules below).
    "tkill",
    # io_uring runs file and socket operations outside this filter.
    "io_uring_setup", "io_uring_enter", "io_uring_register",
    # No change to any file or directory: create a file only through open,
    # which the rules below govern.
    "creat", "unlink", "unlinkat", "rename", "renameat", "renameat2", "mkdir", "mkdirat", "rmdir",
    "link", "linkat", "symlink", "symlinkat", "chmod", "fchmod", "fchmodat", "fchmodat2",
    "chown", "fchown", "fchownat", "lchown", "truncate", "ftruncate", "utime", "utimes", "utimensat",
    "futimesat", "mknod", "mknodat", "setxattr", "lsetxattr", "fsetxattr", "removexattr",
    "lremovexattr", "fremovexattr",
    # No new view of the system: mounts, namespaces, root changes.
    "mount", "umount2", "pivot_root", "chroot", "unshare", "setns",
    "open_tree", "move_mount", "fsopen", "fsconfig", "fsmount", "fspick", "mount_setattr",
    # Kernel interfaces with a history of exploits, or that read the user's
    # secrets (keyrings).
    "bpf", "perf_event_open", "keyctl", "add_key", "request_key", "userfaultfd",
    # No System V or POSIX IPC with another process of the same user.
    "shmget", "shmat", "shmctl", "msgget", "msgsnd", "msgrcv", "msgctl", "semget", "semop",
    "semtimedop", "semctl", "mq_open", "mq_unlink",
)

# System calls that fail with ENOSYS, so that the C library falls back to an
# older call that the filter can inspect (clone, openat).
UNSUPPORTED_SYSCALLS = ("clone3", "openat2")

# The open flags that ask for a change of a file.
WRITE_OPEN_FLAGS = (os.O_WRONLY, os.O_RDWR, os.O_CREAT, os.O_TRUNC, os.O_APPEND)

# Numbers of the system calls above that an older libseccomp may not know by
# name. Calls from number 424 on have the same number on x86_64 and aarch64.
_UNIFIED_SYSCALL_NUMBERS = {
    "pidfd_send_signal": 424, "io_uring_setup": 425, "io_uring_enter": 426, "io_uring_register": 427,
    "open_tree": 428, "move_mount": 429, "fsopen": 430, "fsconfig": 431, "fsmount": 432, "fspick": 433,
    "pidfd_open": 434, "clone3": 435, "openat2": 437, "pidfd_getfd": 438, "mount_setattr": 442,
    "fchmodat2": 452,
}


def apply_seccomp() -> None:
    """Install the system call filter (no_new_privs must be set).

    Everything not listed is allowed. Denied: each call of
    `DENIED_SYSCALLS`; `UNSUPPORTED_SYSCALLS` (ENOSYS); clone without
    CLONE_THREAD (a new process; threads stay allowed); open and openat with
    any flag of `WRITE_OPEN_FLAGS`; kill, tgkill, rt_sigqueueinfo and
    rt_tgsigqueueinfo aimed at another process than the worker itself (a
    signal to the node or to every process of the user); prlimit64, the
    sched_set* calls, setpriority and ioprio_set aimed at another process,
    group or user (a CPU limit kills the node as a signal does, and a
    priority, an affinity or a policy starves it); fcntl with F_SETOWN,
    F_SETOWN_EX or F_SETSIG (the owner of a file with O_ASYNC gets its
    signals). A call from another
    architecture (a 32-bit call on x86_64) kills the worker: libseccomp's
    default for a foreign architecture.
    """
    try:
        lib = ctypes.CDLL("libseccomp.so.2", use_errno=True)
    except OSError as error:
        raise ConfinementError(f"libseccomp.so.2 cannot be loaded: {error}") from error
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_attr_set.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32]
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    lib.seccomp_rule_add_array.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint, ctypes.POINTER(_ArgCmp),
    ]
    lib.seccomp_load.argtypes = [ctypes.c_void_p]
    lib.seccomp_release.argtypes = [ctypes.c_void_p]

    context = lib.seccomp_init(SCMP_ACT_ALLOW)
    if not context:
        raise ConfinementError("seccomp_init failed")
    try:
        # Every thread of the process gets the filter, should one exist already.
        _seccomp_check(lib.seccomp_attr_set(context, SCMP_FLTATR_CTL_TSYNC, 1), "seccomp_attr_set(TSYNC)")

        def deny(name: str, action: int, *conditions: tuple[int, int, int, int]) -> None:
            number = lib.seccomp_syscall_resolve_name(name.encode())
            if number < 0:
                number = _UNIFIED_SYSCALL_NUMBERS.get(name, number)
            if number < 0:
                return  # not a system call of this architecture (fork on aarch64)
            array = (_ArgCmp * len(conditions))(*(_ArgCmp(*condition) for condition in conditions))
            _seccomp_check(
                lib.seccomp_rule_add_array(context, action, number, len(conditions), array),
                f"seccomp_rule_add({name})",
            )

        eperm = SCMP_ACT_ERRNO(errno.EPERM)
        for name in DENIED_SYSCALLS:
            deny(name, eperm)
        for name in UNSUPPORTED_SYSCALLS:
            deny(name, SCMP_ACT_ERRNO(errno.ENOSYS))
        deny("clone", eperm, (0, SCMP_CMP_MASKED_EQ, CLONE_THREAD, 0))
        for flag in WRITE_OPEN_FLAGS:
            deny("open", eperm, (1, SCMP_CMP_MASKED_EQ, flag, flag))
            deny("openat", eperm, (2, SCMP_CMP_MASKED_EQ, flag, flag))
        own = os.getpid()
        for name in ("kill", "tgkill", "rt_sigqueueinfo", "rt_tgsigqueueinfo"):
            deny(name, eperm, (0, SCMP_CMP_NE, own, 0))
        # No change to the limits or the scheduling of another process: an
        # RLIMIT_CPU of 1 s on the node (os.getppid()) kills it. The C library
        # passes pid 0 for the worker itself, whose own limits are set before
        # this filter.
        for name in ("prlimit64", "sched_setaffinity", "sched_setscheduler", "sched_setparam", "sched_setattr"):
            deny(name, eperm, (0, SCMP_CMP_NE, 0, 0))
        # setpriority(which, who) and ioprio_set(which, who): only the worker
        # itself (who 0, which the one of a process), not a group or the user.
        deny("setpriority", eperm, (0, SCMP_CMP_NE, os.PRIO_PROCESS, 0))
        deny("ioprio_set", eperm, (0, SCMP_CMP_NE, IOPRIO_WHO_PROCESS, 0))
        for name in ("setpriority", "ioprio_set"):
            deny(name, eperm, (1, SCMP_CMP_NE, 0, 0))
        # No owner of a file's signals: with fcntl(F_SETOWN or F_SETOWN_EX)
        # aimed at the node and O_ASYNC, the kernel sends the node SIGIO,
        # whose default action ends it, or the signal F_SETSIG names, SIGKILL
        # among them, past the signal rules above and Landlock. cmd is an
        # unsigned int, so the kernel drops the upper 32 bits of the register:
        # the rule compares the lower 32 bits alone.
        for command in FCNTL_SIGNAL_OWNER_COMMANDS:
            deny("fcntl", eperm, (1, SCMP_CMP_MASKED_EQ, 0xFFFFFFFF, command))
        _seccomp_check(lib.seccomp_load(context), "seccomp_load")
    finally:
        lib.seccomp_release(context)


def _seccomp_check(result: int, what: str) -> None:
    # libseccomp returns a negative errno and leaves errno alone.
    if result < 0:
        raise ConfinementError(f"{what} failed: {os.strerror(-result)} (errno {-result})")
