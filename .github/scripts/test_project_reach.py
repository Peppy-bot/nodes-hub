#!/usr/bin/env python3
"""What a project is, what a change reaches, and how the merge-set bot asks."""

import json
from pathlib import Path
import subprocess
import sys
import unittest

import project_reach
from project_reach import Reach, projects_of, reach_of


PROJECTS = ["openarm/ai_brain", "openarm/arm", "zed_camera"]


class OwningProject(unittest.TestCase):
    def test_a_file_belongs_to_the_project_holding_it(self):
        self.assertEqual(
            project_reach.owning_project("openarm/arm/src/main.rs", {"openarm/arm"}),
            "openarm/arm",
        )

    def test_a_project_owns_itself(self):
        self.assertEqual(
            project_reach.owning_project("zed_camera", {"zed_camera"}), "zed_camera"
        )

    def test_the_longest_ancestor_wins(self):
        projects = {"openarm", "openarm/arm"}
        self.assertEqual(
            project_reach.owning_project("openarm/arm/Cargo.toml", projects), "openarm/arm"
        )

    def test_a_path_no_project_holds_belongs_to_none(self):
        self.assertIsNone(
            project_reach.owning_project(".github/workflows/tests.yml", {"openarm/arm"})
        )

    def test_a_project_at_the_root_holds_every_path(self):
        self.assertEqual(project_reach.owning_project("scripts/run.sh", {"."}), ".")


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
                self.assertTrue(project_reach.is_metadata(path))

    def test_the_test_harness_is_not_metadata(self):
        for path in (
            ".github/workflows/tests.yml",
            ".github/workflows/actions.lock",
            ".github/scripts/discover-tests.py",
            ".github/scripts/README.md",
            ".github/actions/setup/action.yml",
        ):
            with self.subTest(path=path):
                self.assertFalse(project_reach.is_metadata(path))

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
                self.assertTrue(project_reach.is_metadata(path))

    def test_a_source_file_under_github_or_outside_settings_is_not_metadata(self):
        for path in (
            ".github/tools/report.py",
            ".github/tools/report.test.ts",
            ".github/hooks/run.cjs",
            ".github/Example.PY",
            "docs/example.mjs",
        ):
            with self.subTest(path=path):
                self.assertFalse(project_reach.is_metadata(path))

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
                self.assertTrue(project_reach.is_metadata(path))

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
                self.assertFalse(project_reach.is_metadata(path))


class ProjectsOf(unittest.TestCase):
    def test_a_cargo_workspace_and_a_node_are_projects(self):
        self.assertEqual(
            projects_of(
                [
                    "README.md",
                    "zed_camera/Cargo.toml",
                    "zed_camera/peppy.json5",
                    "zed_camera/src/lib.rs",
                    "openarm/ai_brain/peppy.json5",
                    "openarm/ai_brain/pyproject.toml",
                ]
            ),
            ["openarm/ai_brain", "zed_camera"],
        )

    def test_a_manifest_in_an_excluded_directory_makes_no_project(self):
        self.assertEqual(
            projects_of(
                [
                    ".claude/hooks/Cargo.toml",
                    ".github/tools/Cargo.toml",
                    "docs/.opencodereview/peppy.json5",
                    "zed_camera/.peppy/libs/peppygen/Cargo.toml",
                    "zed_camera/target/debug/Cargo.toml",
                ]
            ),
            [],
        )

    def test_the_projects_are_in_byte_order(self):
        self.assertEqual(
            projects_of(["a_c/Cargo.toml", "a/b/Cargo.toml", "B/Cargo.toml"]),
            ["B", "a/b", "a_c"],
        )


class ReachOf(unittest.TestCase):
    def test_a_change_reaches_the_projects_that_hold_its_paths(self):
        self.assertEqual(
            reach_of(["openarm/arm/src/main.rs", "zed_camera/README.md"], PROJECTS),
            Reach(frozenset({"openarm/arm", "zed_camera"})),
        )

    def test_metadata_reaches_no_project(self):
        self.assertEqual(
            reach_of(["README.md", ".github/CODEOWNERS"], PROJECTS), Reach(frozenset())
        )

    def test_a_path_that_no_project_holds_reaches_every_project(self):
        for path in (".github/scripts/project_reach.py", "Makefile", "old_node/peppy.json5"):
            with self.subTest(path=path):
                self.assertEqual(
                    reach_of(["README.md", "zed_camera/src/lib.rs", path], PROJECTS),
                    Reach(frozenset(PROJECTS), unowned=path),
                )

    def test_a_change_of_a_project_reaches_the_projects_inside_it_alone(self):
        projects = ["openarm", "openarm/arm"]
        self.assertEqual(
            reach_of(["openarm/launch.rs"], projects), Reach(frozenset(projects))
        )
        self.assertEqual(
            reach_of(["openarm/arm/src/main.rs"], projects), Reach(frozenset({"openarm/arm"}))
        )


class Program(unittest.TestCase):
    def test_it_answers_the_projects_of_each_change(self):
        """The merge-set bot runs the file alone, with no path to the files
        beside it (`-I`)."""
        request = {
            "files": ["Makefile", "zed_camera/Cargo.toml", "openarm/arm/peppy.json5"],
            "changes": [
                ["zed_camera/src/lib.rs"],
                ["README.md"],
                ["Makefile"],
                [],
            ],
        }
        answer = subprocess.run(
            [sys.executable, "-I", str(Path(project_reach.__file__).resolve())],
            input=json.dumps(request),
            capture_output=True,
            text=True,
            check=True,
            env={},
        )
        self.assertEqual(
            json.loads(answer.stdout),
            [["zed_camera"], [], ["openarm/arm", "zed_camera"], []],
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
