#!/usr/bin/env python3
"""Tell which projects of this repository a change reaches.

A project is a directory that this repository tests as a unit: a cargo
workspace or a node. This file is the one definition of the projects and of
the reach of a change, and it has two readers:

- discover-tests.py imports it to choose the suites that a pull request runs.
- The merge-set bot (.github/merge-set/merge_set.py of peppy) runs it as a
  program to compare a pull request with the commits of `main` that its branch
  lacks. When both reach a common project, the CI of the pull request is out
  of date.

    project_reach.py < request.json

The request is {"files": [<path>, ...], "changes": [[<path>, ...], ...]}:
every regular file of a tree, and the paths that each change touches. The
answer is a JSON list that holds, for each change, the projects it reaches.

The bot runs the copy on `main`, in a job whose token can write to every
repository of a merge set. So this file has a code owner (see CODEOWNERS),
imports the standard library alone, and reads nothing but its input.
"""

from collections.abc import Collection, Iterable
from dataclasses import dataclass
import json
import os
from pathlib import PurePosixPath
import sys


# The directories of review, agent and editor settings, at any depth. No job
# builds, checks or tests a file in them, so a change of such a file reaches
# no code.
SETTINGS_DIRECTORIES = frozenset({".claude", ".opencodereview", ".vscode"})

# The directories that hold no project and no suite, at any depth.
EXCLUDED_DIRECTORIES = SETTINGS_DIRECTORIES | {
    ".git", ".github", ".peppy", "target", "node_modules", ".venv", "venv", "dist", "build",
    "__pycache__",
}

# The files that make the directory that holds them a project.
MANIFESTS = frozenset({"Cargo.toml", "peppy.json5"})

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
METADATA_FILES = frozenset({"license", "license.txt", "notice", "notice.txt", ".mcp.json"})


@dataclass(frozen=True)
class Reach:
    """The projects that a change reaches: none for a change of metadata
    alone. `unowned` is the path that sends the change to every project, since
    no project holds it and it is no metadata."""

    projects: frozenset[str]
    unowned: str | None = None


def byte_order(paths: Iterable[str]) -> list[str]:
    """Sorted by their bytes, as the C locale sorts, whatever the locale."""
    return sorted(paths, key=os.fsencode)


def projects_of(files: Iterable[str]) -> list[str]:
    """The projects of a tree, from the paths of its regular files."""
    manifests = (path for path in map(PurePosixPath, files) if path.name in MANIFESTS)
    return byte_order(
        {
            manifest.parent.as_posix()
            for manifest in manifests
            if EXCLUDED_DIRECTORIES.isdisjoint(manifest.parent.parts)
        }
    )


def owning_project(path: str, projects: Collection[str]) -> str | None:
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


def reach_of(changed: Iterable[str], projects: Iterable[str]) -> Reach:
    """What a change of the paths `changed` reaches.

    A path no project holds reaches all of them: the test workflow, the
    scripts it runs, anything at the root. Metadata is the exception (see
    `is_metadata`), since nothing builds or tests it, so it is passed over
    rather than escalated. A change of a project reaches the projects inside
    it too.
    """
    known = frozenset(projects)
    touched: set[str] = set()
    for path in changed:
        project = owning_project(path, known)
        if project:
            touched.add(project)
        elif not is_metadata(path):
            return Reach(known, unowned=path)
    return Reach(frozenset(project for project in known if owning_project(project, touched)))


def main() -> int:
    request = json.load(sys.stdin)
    projects = projects_of(request["files"])
    answer = [
        byte_order(reach_of(changed, projects).projects) for changed in request["changes"]
    ]
    json.dump(answer, sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
