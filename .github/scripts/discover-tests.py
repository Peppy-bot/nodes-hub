#!/usr/bin/env python3
"""Discover the Rust and Python tests a change reaches, and the shard that runs each."""

from dataclasses import dataclass
import fnmatch
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys

import shard_plan
from tracked_files import SETTINGS_DIRECTORIES


EXCLUDED_DIRECTORIES = {
    ".git", ".github", ".peppy", "target", "node_modules", ".venv", "venv", "dist", "build",
    "__pycache__",
} | SETTINGS_DIRECTORIES

# The files under .github that .github/workflows/tests.yml runs or reads: the
# workflow, the lockfile that pins the commits of its actions, its scripts and
# the local actions. A name that ends with `/` is a directory.
TEST_HARNESS = (
    ".github/workflows/tests.yml",
    ".github/workflows/actions.lock",
    ".github/scripts/",
    ".github/actions/",
)

# The suffixes of the source files that a job reads under .github too:
# `python-syntax` compiles each tracked Python file, and
# `javascript-typescript` runs each tracked Node test with the modules that it
# imports. Such a file under .github is never metadata.
SOURCE_SUFFIXES = (".py", ".js", ".mjs", ".cjs", ".ts", ".mts", ".cts")

# The files that no build and no test reads, by their lowercase name: the
# licence, the notice and the MCP settings of the agents. A Markdown file is
# metadata too. `.gitignore` is not: `peppy repo index` reads it.
METADATA_FILES = {"license", "license.txt", "notice", "notice.txt", ".mcp.json"}


@dataclass(frozen=True)
class Inventory:
    """Every suite the repository holds, and the projects that own them.

    A project is a directory this repository tests as a unit: a cargo workspace
    or a node. Nothing finer, because a suite sits beside the project it covers
    rather than inside it (`sim_isaac/tests/`), and the project is what owns the
    image and the lockfile that suite runs against.
    """

    rust_projects: list[str]
    python_tests: list[str]
    projects: list[str]


@dataclass(frozen=True)
class Selection:
    """What this run tests, and the sentence its summary opens with.

    `reaches_code` is false when the change touches metadata alone: then no
    job of the workflow that builds, tests or indexes the repository runs.
    """

    scope: str
    rust_projects: list[str]
    python_tests: list[str]
    reaches_code: bool = True


def fail_walk(error: OSError) -> None:
    raise error


def write_lines(path: Path, lines: list[str]) -> None:
    path.write_text("".join(f"{line}\n" for line in lines))


def take_inventory(root: Path = Path(".")) -> Inventory:
    """Walk the checkout for suites and for the projects that own them.

    Cargo discovers all unit, integration and documentation tests in each
    workspace. Python files follow pytest's standard naming conventions.
    """
    rust_projects = []
    python_tests = []
    projects = set()

    for directory, subdirectories, filenames in os.walk(root, onerror=fail_walk):
        subdirectories[:] = [
            name for name in subdirectories if name not in EXCLUDED_DIRECTORIES
        ]
        project = Path(directory).relative_to(root)
        for filename in filenames:
            path = project / filename
            if (root / path).is_symlink() or not (root / path).is_file():
                continue
            if filename == "Cargo.toml":
                rust_projects.append(project.as_posix())
            if filename in ("Cargo.toml", "peppy.json5"):
                projects.add(project.as_posix())
            if fnmatch.fnmatchcase(filename, "test_*.py") or fnmatch.fnmatchcase(
                filename, "*_test.py"
            ):
                python_tests.append(path.as_posix())

    # Match the workflow's C-locale byte ordering independently of locale.
    return Inventory(
        rust_projects=sorted(rust_projects, key=os.fsencode),
        python_tests=sorted(python_tests, key=os.fsencode),
        projects=sorted(projects, key=os.fsencode),
    )


def owning_project(path: str, projects: set[str]) -> str | None:
    """The project a path belongs to: the longest of its ancestors, or itself,
    that is one.

    `None` for a path no project holds, which is what sends a root-level change
    to every project.
    """
    candidate = PurePosixPath(path)
    while True:
        name = candidate.as_posix()
        if name in projects:
            return name
        if name == ".":
            return None
        candidate = candidate.parent


def is_test_harness(path: str) -> bool:
    """Whether the test workflow runs or reads the file at `path`."""
    return any(
        path.startswith(entry) if entry.endswith("/") else path == entry
        for entry in TEST_HARNESS
    )


def is_metadata(path: str) -> bool:
    """Whether a path that no project holds is a file that no build and no
    test reads.

    Under .github, each file is metadata but the test harness and the source
    files (see `SOURCE_SUFFIXES`): the code owners, the templates and the
    other workflows. Outside it, documentation, the licence and each file in
    a directory of settings (see `SETTINGS_DIRECTORIES`), which no job reads,
    are. Each other file is not, so a file that no rule names puts every
    project in scope.
    """
    if path.startswith(".github/"):
        return not (is_test_harness(path) or path.lower().endswith(SOURCE_SUFFIXES))
    parts = PurePosixPath(path).parts
    if SETTINGS_DIRECTORIES.intersection(parts):
        return True
    name = parts[-1].lower()
    return name.endswith(".md") or name in METADATA_FILES


def changed_files() -> list[str] | None:
    """The paths a pull request touches, or `None` when this run covers
    everything.

    Only a pull request has a base to compare against; a push to main has none.
    A diff that fails and a diff that comes back empty read the same way, since
    a run that cannot tell what changed is a run that has to cover all of it.
    With no rename detection, a moved or deleted file counts at its old path
    too.
    """
    if os.environ.get("GITHUB_EVENT_NAME") != "pull_request":
        return None
    base = os.environ.get("BASE_SHA", "")
    if not base:
        return None
    diff = subprocess.run(
        ["git", "diff", "--no-renames", "--name-only", f"{base}...HEAD"],
        capture_output=True,
        text=True,
    )
    if diff.returncode:
        print(
            f"::warning::diffing against {base} failed, so this run covers every "
            f"project:\n{diff.stderr.strip()}",
            flush=True,
        )
        return None
    return [line for line in diff.stdout.splitlines() if line] or None


def everything(inventory: Inventory, scope: str) -> Selection:
    return Selection(scope, inventory.rust_projects, inventory.python_tests)


def select(inventory: Inventory, changed: list[str] | None) -> Selection:
    """Narrow the inventory to the projects a change reaches.

    A path no project holds reaches all of them: the test workflow, the
    scripts it runs, anything at the root. Metadata is the exception (see
    `is_metadata`), since nothing builds or tests it, so it is passed over
    rather than escalated.
    """
    if changed is None:
        return everything(inventory, "every project")

    reached: set[str] = set()
    projects = set(inventory.projects)
    for path in changed:
        project = owning_project(path, projects)
        if project:
            reached.add(project)
            continue
        if is_metadata(path):
            continue
        return everything(inventory, f"every project ({path} belongs to none of them)")

    if not reached:
        return Selection(
            "nothing: this pull request only changes metadata outside every project",
            [],
            [],
            reaches_code=False,
        )
    return Selection(
        scope="the projects this pull request touches",
        rust_projects=[
            project
            for project in inventory.rust_projects
            if owning_project(project, reached)
        ],
        python_tests=[
            test for test in inventory.python_tests if owning_project(test, reached)
        ],
    )


class MissingProjectError(ValueError):
    """A Python suite has no pyproject.toml above it to run pytest from."""


def python_project(test_file: str, root: Path = Path(".")) -> str:
    """The project pytest runs *test_file* from: the nearest directory above
    it that holds a pyproject.toml.

    A nested project owns its own tests, and a root pyproject.toml may own
    tests too. Keeping each file's exact owner avoids running it twice in
    different environments.
    """
    project = PurePosixPath(test_file).parent
    while not (root / project / "pyproject.toml").is_file():
        if project == PurePosixPath("."):
            raise MissingProjectError(
                f"{test_file} has no pyproject.toml above it to run pytest from"
            )
        project = project.parent
    return project.as_posix()


def python_projects(python_tests: list[str], root: Path = Path(".")) -> dict[str, str]:
    """The project of each Python suite, by its path."""
    return {test: python_project(test, root) for test in python_tests}


def projects_with_tests(inventory: Inventory, owners: dict[str, str]) -> list[str]:
    """Every project that owns tests: each Rust project, and the project of
    each Python suite."""
    return sorted(set(inventory.rust_projects) | set(owners.values()), key=os.fsencode)


def shard_selection(
    selection: Selection, owners: dict[str, str], shards: dict[str, int], shard: int
) -> Selection:
    """The part of *selection* that *shard* runs."""
    return Selection(
        scope=f"shard {shard} of {shard_plan.SHARD_COUNT}",
        rust_projects=[
            project for project in selection.rust_projects if shards[project] == shard
        ],
        python_tests=[
            test for test in selection.python_tests if shards[owners[test]] == shard
        ],
    )


def selected_shards(
    selection: Selection, owners: dict[str, str], shards: dict[str, int]
) -> list[int]:
    """The shards that run at least one suite of *selection*, in order."""
    return sorted(
        {shards[project] for project in selection.rust_projects}
        | {shards[owners[test]] for test in selection.python_tests}
    )


def write_list(title: str, paths: list[str], summary) -> None:
    summary.write(f"\n### {title}\n")
    summary.write("".join(f"- {path}\n" for path in paths) if paths else "_none selected_\n")


def write_plan(
    inventory: Inventory,
    selection: Selection,
    owners: dict[str, str],
    shards: dict[str, int],
) -> None:
    """Give the workflow the shards to run and whether the change reaches code
    and a suite, and name what each shard runs."""
    planned = selected_shards(selection, owners, shards)
    any_tests = "true" if selection.rust_projects or selection.python_tests else "false"
    reaches_code = "true" if selection.reaches_code else "false"
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
        output.write(f"shards={json.dumps(planned)}\nany={any_tests}\ncode={reaches_code}\n")
    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a") as summary:
        summary.write(f"Running {selection.scope}.\n")
        write_list("Rust test crates", selection.rust_projects, summary)
        write_list("Python test files", selection.python_tests, summary)
        # A scoped run never reads as full coverage: what it left out is named
        # beside what it ran.
        selected_crates = set(selection.rust_projects)
        skipped = [
            project for project in inventory.rust_projects if project not in selected_crates
        ]
        if skipped:
            summary.write("\n### Skipped crates (untouched by this change)\n")
            summary.write("".join(f"- {project}\n" for project in skipped))
        summary.write(f"\n### Shards (of {shard_plan.SHARD_COUNT})\n")
        for shard in planned:
            part = shard_selection(selection, owners, shards, shard)
            units = sorted(
                set(part.rust_projects) | {owners[test] for test in part.python_tests},
                key=os.fsencode,
            )
            summary.write(f"- Shard {shard}: {', '.join(units)}\n")
        if not planned:
            summary.write("_no shard runs_\n")


def write_shard_lists(
    output_dir: Path,
    inventory: Inventory,
    selection: Selection,
    owners: dict[str, str],
    shards: dict[str, int],
    shard: int,
) -> None:
    """Write the lists that the later steps of the shard read."""
    part = shard_selection(selection, owners, shards, shard)
    write_lines(output_dir / "rust-test-dirs.txt", part.rust_projects)
    # The Rust step removes the target dir of every project that is not in
    # this shard: the sticky disk of the shard keeps the target dirs of its
    # own projects only, the ones this run tests and the ones it does not.
    write_lines(
        output_dir / "shard-rust-projects.txt",
        [project for project in inventory.rust_projects if shards[project] == shard],
    )

    projects = sorted({owners[test] for test in part.python_tests}, key=os.fsencode)
    write_lines(output_dir / "python-test-projects.txt", projects)
    with (output_dir / "python-test-project-files.tsv").open("w") as ownership_file:
        for test in part.python_tests:
            relative_file = PurePosixPath(test).relative_to(owners[test]).as_posix()
            ownership_file.write(f"{owners[test]}\t{relative_file}\n")

    # Only tested nodes need generated interfaces. Their node dependencies
    # resolve through the daemon's registry directly from this checkout.
    write_lines(
        output_dir / "sync-dirs.txt",
        [
            project
            for project in sorted(set(part.rust_projects) | set(projects), key=os.fsencode)
            if (Path(project) / "peppy.json5").is_file()
        ],
    )
    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a") as summary:
        summary.write(f"Running {part.scope}.\n")
        write_list("Rust test crates", part.rust_projects, summary)
        write_list("Python test files", part.python_tests, summary)


def main() -> int:
    """Without TEST_SHARD, plan the shards of the run. With TEST_SHARD, write
    the lists of the suites that this shard runs.

    Both read the same commit and the same base, so a shard runs what the
    plan gave it.
    """
    inventory = take_inventory()
    selection = select(inventory, changed_files())
    try:
        owners = python_projects(inventory.python_tests)
        shards = shard_plan.assign_shards(
            projects_with_tests(inventory, owners),
            shard_plan.SHARD_COUNT,
            shard_plan.RECORDED_MINUTES,
        )
    except (MissingProjectError, shard_plan.StaleRecordError) as error:
        print(f"::error::{error}", flush=True)
        return 1

    shard = os.environ.get("TEST_SHARD", "")
    if not shard:
        write_plan(inventory, selection, owners, shards)
        return 0
    write_shard_lists(
        Path(os.environ["RUNNER_TEMP"]), inventory, selection, owners, shards, int(shard)
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
