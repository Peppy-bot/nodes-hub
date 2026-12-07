#!/usr/bin/env python3
"""What `discover-tests.py` selects, and what it refuses to leave out."""

import contextlib
import importlib.util
import io
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock


def load_discovery():
    """Import the entry point beside this file.

    Scripts the workflow runs are named with hyphens, which no import statement
    can spell, so the module is loaded by path.
    """
    path = Path(__file__).with_name("discover-tests.py")
    spec = importlib.util.spec_from_file_location("discover_tests", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


discovery = load_discovery()


def inventory(rust_projects=(), python_tests=(), projects=()):
    """An inventory with no filesystem behind it, so a case reads as the tree
    it describes."""
    return discovery.Inventory(
        rust_projects=list(rust_projects),
        python_tests=list(python_tests),
        projects=list(projects),
    )


REPOSITORY = inventory(
    rust_projects=["openarm/arm", "openarm/ker", "zed_camera"],
    python_tests=[
        "openarm/ai_brain/tests/test_smoke.py",
        "so101/leader/tests/test_params.py",
    ],
    projects=[
        "openarm/ai_brain",
        "openarm/arm",
        "openarm/ker",
        "so101/leader",
        "zed_camera",
    ],
)


class OwningProject(unittest.TestCase):
    def test_a_file_belongs_to_the_project_holding_it(self):
        self.assertEqual(
            discovery.owning_project("openarm/arm/src/main.rs", {"openarm/arm"}),
            "openarm/arm",
        )

    def test_a_project_owns_itself(self):
        self.assertEqual(
            discovery.owning_project("zed_camera", {"zed_camera"}), "zed_camera"
        )

    def test_the_longest_ancestor_wins(self):
        projects = {"openarm", "openarm/arm"}
        self.assertEqual(
            discovery.owning_project("openarm/arm/Cargo.toml", projects), "openarm/arm"
        )

    def test_a_path_no_project_holds_belongs_to_none(self):
        self.assertIsNone(
            discovery.owning_project(".github/workflows/tests.yml", {"openarm/arm"})
        )

    def test_a_project_at_the_root_holds_every_path(self):
        self.assertEqual(discovery.owning_project("scripts/run.sh", {"."}), ".")


class Select(unittest.TestCase):
    def test_a_run_with_no_diff_covers_every_project(self):
        selection = discovery.select(REPOSITORY, None)
        self.assertEqual(selection.rust_projects, REPOSITORY.rust_projects)
        self.assertEqual(selection.python_tests, REPOSITORY.python_tests)
        self.assertEqual(selection.scope, "every project")

    def test_a_change_inside_one_project_runs_that_project_alone(self):
        selection = discovery.select(REPOSITORY, ["openarm/arm/src/main.rs"])
        self.assertEqual(selection.rust_projects, ["openarm/arm"])
        self.assertEqual(selection.python_tests, [])

    def test_a_change_to_a_python_node_runs_its_tests_alone(self):
        selection = discovery.select(REPOSITORY, ["so101/leader/pyproject.toml"])
        self.assertEqual(selection.rust_projects, [])
        self.assertEqual(selection.python_tests, ["so101/leader/tests/test_params.py"])

    def test_a_test_file_selects_the_project_that_runs_it(self):
        selection = discovery.select(
            REPOSITORY, ["openarm/ai_brain/tests/test_smoke.py"]
        )
        self.assertEqual(
            selection.python_tests, ["openarm/ai_brain/tests/test_smoke.py"]
        )

    def test_several_changed_projects_all_run(self):
        selection = discovery.select(
            REPOSITORY, ["openarm/arm/src/main.rs", "zed_camera/Cargo.toml"]
        )
        self.assertEqual(selection.rust_projects, ["openarm/arm", "zed_camera"])

    def test_a_file_no_project_holds_runs_everything(self):
        selection = discovery.select(REPOSITORY, [".github/scripts/discover-tests.py"])
        self.assertEqual(selection.rust_projects, REPOSITORY.rust_projects)
        self.assertEqual(selection.python_tests, REPOSITORY.python_tests)
        self.assertIn(".github/scripts/discover-tests.py", selection.scope)

    def test_one_escalating_file_carries_the_whole_change(self):
        """A change that touches a project and the workflow runs everything,
        not just the project."""
        selection = discovery.select(
            REPOSITORY, ["openarm/arm/src/main.rs", "scripts/deploy.sh"]
        )
        self.assertEqual(selection.rust_projects, REPOSITORY.rust_projects)

    def test_documentation_outside_every_project_runs_nothing(self):
        selection = discovery.select(REPOSITORY, ["README.md", "docs/Guide.MD"])
        self.assertEqual(selection.rust_projects, [])
        self.assertEqual(selection.python_tests, [])
        self.assertIn("metadata", selection.scope)

    def test_documentation_inside_a_project_runs_that_project(self):
        selection = discovery.select(REPOSITORY, ["openarm/arm/README.md"])
        self.assertEqual(selection.rust_projects, ["openarm/arm"])

    def test_documentation_beside_an_escalating_file_still_escalates(self):
        selection = discovery.select(REPOSITORY, ["README.md", "Makefile"])
        self.assertEqual(selection.rust_projects, REPOSITORY.rust_projects)

    def test_metadata_alone_runs_nothing_and_reaches_no_code(self):
        selection = discovery.select(
            REPOSITORY,
            [
                ".github/CODEOWNERS",
                ".github/workflows/open-code-review.yml",
                ".github/workflows/pr-title.yml",
                ".opencodereview/rule.json",
                ".claude/settings.json",
                "LICENSE",
                "AGENTS.md",
            ],
        )
        self.assertEqual(selection.rust_projects, [])
        self.assertEqual(selection.python_tests, [])
        self.assertFalse(selection.reaches_code)
        self.assertIn("metadata", selection.scope)

    def test_metadata_beside_a_project_runs_that_project(self):
        selection = discovery.select(
            REPOSITORY, [".github/CODEOWNERS", "zed_camera/src/lib.rs"]
        )
        self.assertEqual(selection.rust_projects, ["zed_camera"])
        self.assertTrue(selection.reaches_code)

    def test_a_project_with_no_suite_still_reaches_code(self):
        """The index check reads each project, so a change to a node with no
        suite still runs the jobs that read the code."""
        selection = discovery.select(
            inventory(projects=["camera_geometry_check"]),
            ["camera_geometry_check/peppy.json5"],
        )
        self.assertEqual(selection.rust_projects, [])
        self.assertEqual(selection.python_tests, [])
        self.assertTrue(selection.reaches_code)

    def test_the_test_harness_runs_everything(self):
        for path in (
            ".github/workflows/tests.yml",
            ".github/workflows/actions.lock",
            ".github/scripts/run-rust-tests.py",
            ".github/actions/setup/action.yml",
        ):
            with self.subTest(path=path):
                selection = discovery.select(REPOSITORY, [".github/CODEOWNERS", path])
                self.assertEqual(selection.rust_projects, REPOSITORY.rust_projects)
                self.assertEqual(selection.python_tests, REPOSITORY.python_tests)
                self.assertIn(path, selection.scope)

    def test_an_unknown_root_file_runs_everything(self):
        for path in ("peppy_repository.json5", ".gitignore", "scripts/relock.sh"):
            with self.subTest(path=path):
                selection = discovery.select(REPOSITORY, ["README.md", path])
                self.assertEqual(selection.rust_projects, REPOSITORY.rust_projects)
                self.assertTrue(selection.reaches_code)

    def test_a_source_file_under_github_runs_everything(self):
        """python-syntax and javascript-typescript read each tracked source
        file under .github too."""
        for path in (".github/tools/check.py", ".github/tools/check.test.ts"):
            with self.subTest(path=path):
                selection = discovery.select(REPOSITORY, [".github/CODEOWNERS", path])
                self.assertEqual(selection.rust_projects, REPOSITORY.rust_projects)
                self.assertEqual(selection.python_tests, REPOSITORY.python_tests)
                self.assertTrue(selection.reaches_code)
                self.assertIn(path, selection.scope)

    def test_a_suite_in_a_settings_directory_runs_nothing(self):
        """No job reads a directory of settings: discovery, python-syntax and
        javascript-typescript leave it out."""
        selection = discovery.select(
            REPOSITORY,
            [
                ".claude/hooks/test_check.py",
                ".claude/hooks/pyproject.toml",
                ".claude/hooks/uv.lock",
                ".vscode/tools/check.test.ts",
            ],
        )
        self.assertEqual(selection.rust_projects, [])
        self.assertEqual(selection.python_tests, [])
        self.assertFalse(selection.reaches_code)

    def test_a_file_of_a_deleted_project_runs_everything(self):
        """A diff with no rename detection names the old path of a moved or
        deleted file, which no project of the checkout holds any more."""
        selection = discovery.select(
            REPOSITORY, ["old_camera/Cargo.toml", "old_camera/README.md"]
        )
        self.assertEqual(selection.rust_projects, REPOSITORY.rust_projects)


class IsMetadata(unittest.TestCase):
    def test_files_under_github_other_than_the_test_harness_are_metadata(self):
        for path in (
            ".github/CODEOWNERS",
            ".github/workflows/open-code-review.yml",
            ".github/workflows/pr-title.yml",
            ".github/pull_request_template.md",
            ".github/ISSUE_TEMPLATE/bug.yml",
            ".github/release.yml",
        ):
            with self.subTest(path=path):
                self.assertTrue(discovery.is_metadata(path))

    def test_the_test_harness_is_not_metadata(self):
        for path in (
            ".github/workflows/tests.yml",
            ".github/workflows/actions.lock",
            ".github/scripts/discover-tests.py",
            ".github/scripts/README.md",
            ".github/actions/setup/action.yml",
        ):
            with self.subTest(path=path):
                self.assertFalse(discovery.is_metadata(path))

    def test_documentation_licences_and_agent_settings_are_metadata(self):
        for path in (
            "README.md",
            "docs/Guide.MD",
            "CLAUDE.local.md",
            "LICENSE",
            "NOTICE",
            ".mcp.json",
            ".claude",
            ".claude/settings.json",
            "docs/.claude/commands/review.md",
            ".opencodereview/rule.json",
            ".vscode/settings.json",
        ):
            with self.subTest(path=path):
                self.assertTrue(discovery.is_metadata(path))

    def test_a_source_file_under_github_or_outside_settings_is_not_metadata(self):
        for path in (
            ".github/tools/report.py",
            ".github/tools/report.test.ts",
            ".github/hooks/run.cjs",
            ".github/Example.PY",
            "docs/example.mjs",
        ):
            with self.subTest(path=path):
                self.assertFalse(discovery.is_metadata(path))

    def test_each_file_in_a_settings_directory_is_metadata(self):
        for path in (
            ".claude/hooks/check.py",
            ".claude/hooks/pyproject.toml",
            ".claude/hooks/uv.lock",
            ".vscode/tools/check.test.ts",
            ".vscode/tools/package.json",
            "docs/.opencodereview/rule.mjs",
        ):
            with self.subTest(path=path):
                self.assertTrue(discovery.is_metadata(path))

    def test_files_that_a_build_or_a_check_can_read_are_not_metadata(self):
        for path in (
            "peppy_repository.json5",
            ".gitignore",
            "scripts/relock.sh",
            "license.py",
            "Makefile",
            "github/CODEOWNERS",
        ):
            with self.subTest(path=path):
                self.assertFalse(discovery.is_metadata(path))


def git(*arguments, cwd):
    """Run git in `cwd` with no configuration of the host, so a signing key
    or a hook of the machine that runs the tests changes nothing."""
    environment = {
        **os.environ,
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_AUTHOR_NAME": "CI",
        "GIT_AUTHOR_EMAIL": "ci@example.invalid",
        "GIT_COMMITTER_NAME": "CI",
        "GIT_COMMITTER_EMAIL": "ci@example.invalid",
    }
    return subprocess.run(
        ["git", *arguments], cwd=cwd, env=environment, check=True,
        capture_output=True, text=True,
    ).stdout.strip()


class ChangedFiles(unittest.TestCase):
    """The diff of a pull request, in a repository of its own."""

    def setUp(self):
        repository = tempfile.TemporaryDirectory()
        self.addCleanup(repository.cleanup)
        self.root = Path(repository.name)
        git("init", "--quiet", "--initial-branch=main", cwd=self.root)
        self.write("openarm/arm/Cargo.toml", "[package]\n")
        self.write("openarm/arm/src/main.rs", "fn main() {}\n" * 20)
        self.write("README.md", "# Nodes\n")
        self.base = self.commit("base")

    def write(self, relative, content):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)

    def commit(self, message):
        git("add", "--all", cwd=self.root)
        git("commit", "--quiet", "--allow-empty", "--message", message, cwd=self.root)
        return git("rev-parse", "HEAD", cwd=self.root)

    def changed(self, base, event="pull_request"):
        environment = {"GITHUB_EVENT_NAME": event, "BASE_SHA": base}
        with contextlib.chdir(self.root), mock.patch.dict(os.environ, environment):
            return discovery.changed_files()

    def test_a_moved_file_counts_at_its_old_and_its_new_path(self):
        (self.root / "docs").mkdir()
        git("mv", "openarm/arm/src/main.rs", "docs/main.rs", cwd=self.root)
        self.commit("move")
        self.assertEqual(
            sorted(self.changed(self.base)), ["docs/main.rs", "openarm/arm/src/main.rs"]
        )

    def test_a_deleted_file_counts_at_its_path(self):
        git("rm", "--quiet", "-r", "openarm", cwd=self.root)
        self.commit("delete")
        self.assertEqual(
            sorted(self.changed(self.base)),
            ["openarm/arm/Cargo.toml", "openarm/arm/src/main.rs"],
        )

    def test_only_a_pull_request_with_a_base_has_a_diff(self):
        self.write("README.md", "# Nodes of the hub\n")
        self.commit("edit")
        self.assertEqual(self.changed(self.base), ["README.md"])
        self.assertIsNone(self.changed(self.base, event="push"))
        self.assertIsNone(self.changed(""))

    def test_an_empty_diff_covers_everything(self):
        self.commit("nothing")
        self.assertIsNone(self.changed(self.base))

    def test_a_base_that_cannot_be_read_covers_everything(self):
        self.write("README.md", "# Nodes of the hub\n")
        self.commit("edit")
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            self.assertIsNone(self.changed("0" * 40))
        self.assertIn("::warning::", printed.getvalue())


class TakeInventory(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def write(self, relative: str, content: str = "") -> None:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)

    def test_it_finds_crates_nodes_and_suites(self):
        self.write("openarm/arm/Cargo.toml")
        self.write("openarm/arm/peppy.json5")
        self.write("openarm/ai_brain/peppy.json5")
        self.write("openarm/ai_brain/tests/test_smoke.py")
        self.write("so101/leader/tests/leader_test.py")
        found = discovery.take_inventory(self.root)
        self.assertEqual(found.rust_projects, ["openarm/arm"])
        self.assertEqual(found.projects, ["openarm/ai_brain", "openarm/arm"])
        self.assertEqual(
            found.python_tests,
            ["openarm/ai_brain/tests/test_smoke.py", "so101/leader/tests/leader_test.py"],
        )

    def test_it_looks_past_build_output_and_the_workflow_directory(self):
        self.write("zed_camera/Cargo.toml")
        self.write("zed_camera/target/debug/Cargo.toml")
        self.write("zed_camera/node_modules/pkg/test_vendored.py")
        self.write(".github/scripts/test_discover_tests.py")
        found = discovery.take_inventory(self.root)
        self.assertEqual(found.rust_projects, ["zed_camera"])
        self.assertEqual(found.python_tests, [])

    def test_it_looks_past_the_directories_of_settings(self):
        self.write(".claude/hooks/test_check.py")
        self.write(".claude/hooks/pyproject.toml")
        self.write(".vscode/tools/Cargo.toml")
        self.write("docs/.opencodereview/peppy.json5")
        found = discovery.take_inventory(self.root)
        self.assertEqual(found.rust_projects, [])
        self.assertEqual(found.projects, [])
        self.assertEqual(found.python_tests, [])

    def test_a_python_file_that_only_looks_like_a_suite_is_not_one(self):
        self.write("zed_camera/testing_helpers.py")
        self.write("zed_camera/contest_data.py")
        found = discovery.take_inventory(self.root)
        self.assertEqual(found.python_tests, [])


class PythonProject(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def write(self, relative: str) -> None:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("")

    def test_the_nearest_pyproject_owns_the_suite(self):
        self.write("pyproject.toml")
        self.write("so101/leader/pyproject.toml")
        self.assertEqual(
            discovery.python_project("so101/leader/tests/test_params.py", self.root),
            "so101/leader",
        )

    def test_a_pyproject_at_the_root_owns_a_suite_no_project_holds(self):
        self.write("pyproject.toml")
        self.assertEqual(discovery.python_project("tests/test_root.py", self.root), ".")

    def test_a_suite_without_a_pyproject_is_refused(self):
        with self.assertRaises(discovery.MissingProjectError):
            discovery.python_project("so101/leader/tests/test_params.py", self.root)


OWNERS = {
    "openarm/ai_brain/tests/test_smoke.py": "openarm/ai_brain",
    "so101/leader/tests/test_params.py": "so101/leader",
}
SHARDS = {"openarm/arm": 1, "openarm/ker": 2, "zed_camera": 1, "openarm/ai_brain": 2, "so101/leader": 3}


class Shards(unittest.TestCase):
    def test_the_units_are_the_rust_projects_and_the_python_projects(self):
        self.assertEqual(
            discovery.projects_with_tests(REPOSITORY, OWNERS),
            ["openarm/ai_brain", "openarm/arm", "openarm/ker", "so101/leader", "zed_camera"],
        )

    def test_a_shard_runs_the_selected_suites_of_its_units_alone(self):
        selection = discovery.select(REPOSITORY, None)
        part = discovery.shard_selection(selection, OWNERS, SHARDS, 2)
        self.assertEqual(part.rust_projects, ["openarm/ker"])
        self.assertEqual(part.python_tests, ["openarm/ai_brain/tests/test_smoke.py"])

    def test_the_shards_together_run_each_selected_suite_once(self):
        selection = discovery.select(REPOSITORY, None)
        parts = [
            discovery.shard_selection(selection, OWNERS, SHARDS, shard)
            for shard in discovery.selected_shards(selection, OWNERS, SHARDS)
        ]
        self.assertEqual(
            sorted(project for part in parts for project in part.rust_projects),
            selection.rust_projects,
        )
        self.assertEqual(
            sorted(test for part in parts for test in part.python_tests),
            selection.python_tests,
        )

    def test_only_the_shards_of_the_selected_units_run(self):
        selection = discovery.select(REPOSITORY, ["so101/leader/pyproject.toml"])
        self.assertEqual(discovery.selected_shards(selection, OWNERS, SHARDS), [3])

    def test_a_run_that_selects_nothing_runs_no_shard(self):
        selection = discovery.select(REPOSITORY, ["README.md"])
        self.assertEqual(discovery.selected_shards(selection, OWNERS, SHARDS), [])


class Main(unittest.TestCase):
    def setUp(self):
        checkout = tempfile.TemporaryDirectory()
        self.addCleanup(checkout.cleanup)
        self.checkout = Path(checkout.name)
        runner_temp = tempfile.TemporaryDirectory()
        self.addCleanup(runner_temp.cleanup)
        self.runner_temp = Path(runner_temp.name)
        for project in ("openarm/arm", "zed_camera"):
            (self.checkout / project).mkdir(parents=True)
            (self.checkout / project / "Cargo.toml").write_text("")

    def discover(self, changed, shard=""):
        """Run discovery with two shards and no recorded minutes: the units
        go to the shards in turn, by name."""
        environment = {
            "RUNNER_TEMP": str(self.runner_temp),
            "GITHUB_OUTPUT": str(self.runner_temp / "output"),
            "GITHUB_STEP_SUMMARY": str(self.runner_temp / "summary"),
            "TEST_SHARD": shard,
        }
        with (
            contextlib.chdir(self.checkout),
            mock.patch.dict(os.environ, environment),
            mock.patch.object(discovery, "changed_files", return_value=changed),
            mock.patch.object(discovery.shard_plan, "SHARD_COUNT", 2),
            mock.patch.object(discovery.shard_plan, "RECORDED_MINUTES", {}),
        ):
            return discovery.main()

    def written(self, name):
        return (self.runner_temp / name).read_text()

    def test_the_plan_names_the_shards_that_run(self):
        self.assertEqual(self.discover(["zed_camera/src/main.rs"]), 0)
        self.assertEqual(self.written("output"), "shards=[2]\nany=true\ncode=true\n")
        self.assertIn("- Shard 2: zed_camera\n", self.written("summary"))

    def test_a_metadata_change_runs_no_shard_and_reaches_no_code(self):
        self.assertEqual(self.discover([".github/CODEOWNERS", "README.md"]), 0)
        self.assertEqual(self.written("output"), "shards=[]\nany=false\ncode=false\n")

    def test_a_run_with_no_diff_runs_every_shard(self):
        self.assertEqual(self.discover(None), 0)
        self.assertEqual(self.written("output"), "shards=[1, 2]\nany=true\ncode=true\n")

    def test_a_shard_tests_its_selected_units_and_keeps_all_of_its_own(self):
        self.assertEqual(self.discover(["openarm/arm/src/main.rs"], shard="1"), 0)
        self.assertEqual(self.written("rust-test-dirs.txt"), "openarm/arm\n")
        self.assertEqual(self.written("shard-rust-projects.txt"), "openarm/arm\n")

    def test_a_shard_keeps_the_target_dirs_of_its_units_that_this_run_skips(self):
        self.assertEqual(self.discover(["openarm/arm/src/main.rs"], shard="2"), 0)
        self.assertEqual(self.written("rust-test-dirs.txt"), "")
        self.assertEqual(self.written("shard-rust-projects.txt"), "zed_camera\n")

    def test_a_shard_writes_the_project_of_each_python_suite(self):
        (self.checkout / "so101/leader/tests").mkdir(parents=True)
        (self.checkout / "so101/leader/pyproject.toml").write_text("")
        (self.checkout / "so101/leader/peppy.json5").write_text("")
        (self.checkout / "so101/leader/tests/test_params.py").write_text("")
        # By name, openarm/arm goes to shard 1, so101/leader to shard 2 and
        # zed_camera to shard 1.
        self.assertEqual(self.discover(None, shard="2"), 0)
        self.assertEqual(self.written("python-test-projects.txt"), "so101/leader\n")
        self.assertEqual(
            self.written("python-test-project-files.tsv"), "so101/leader\ttests/test_params.py\n"
        )
        self.assertEqual(self.written("sync-dirs.txt"), "so101/leader\n")

    def test_a_python_suite_without_a_project_fails_the_discovery(self):
        (self.checkout / "tests").mkdir()
        (self.checkout / "tests/test_orphan.py").write_text("")
        self.assertEqual(self.discover(None), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
