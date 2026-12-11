"""The entry of the code worker, started by `WorkerHost` as

    <the node's python> -I -B -u <this file> '<layers JSON>'

`-I` keeps every PYTHON* variable and the user's site directory out, and adds
neither the current directory nor this file's directory to `sys.path`; `-B`
writes no bytecode. The layers JSON (`WorkerHost.layers`) holds:

- `sys_path`: the directories that hold `task_director` and `brainlib`, put
  first on `sys.path` (an installed package's directory is site-packages, a
  development checkout's is its `src`);
- `address_space_bytes`: the hard RLIMIT_AS;
- `landlock`: null, or {"abi": <version>, "read": [<paths>]}.

The entry applies the resource limits, sets no_new_privs, installs the
seccomp filter (always: the worker runs no cell without it) and applies
Landlock when the host asks for it, in that order, single-threaded, and only
then imports `brainlib.worker_main` and hands the process over to it: the
`ready` message on the pipe means every requested layer holds. When a layer
fails, it writes the reason to stderr (the host's worker log) and exits with
status 3 before any cell can run.
"""

from __future__ import annotations

import json
import sys

CONFINEMENT_FAILED = 3


def main(argv: list[str]) -> int:
    layers = json.loads(argv[1])
    sys.path[:0] = layers["sys_path"]
    from task_director.sandbox import confine

    try:
        confine.apply_rlimits(layers["address_space_bytes"])
        confine.set_no_new_privs()
        # The filter first: loading libseccomp needs a path Landlock may hide.
        confine.apply_seccomp()
        if layers["landlock"] is not None:
            confine.apply_landlock(layers["landlock"]["abi"], layers["landlock"]["read"])
    except confine.ConfinementError as error:
        print(f"task_director.sandbox.worker: the worker is not confined: {error}", file=sys.stderr)
        return CONFINEMENT_FAILED

    from brainlib import worker_main

    return worker_main.main()


if __name__ == "__main__":
    sys.exit(main(sys.argv))
