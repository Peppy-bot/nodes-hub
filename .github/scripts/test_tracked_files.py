#!/usr/bin/env python3
"""Which files the directories of settings hold."""

import unittest

from tracked_files import in_settings_directory


class InSettingsDirectory(unittest.TestCase):
    def test_a_file_in_a_directory_of_settings_at_any_depth(self):
        for path in (
            ".claude/hooks/check.py",
            ".vscode/settings.json",
            ".opencodereview/rule.json",
            "docs/.claude/commands/review.md",
            "tools/.vscode/tasks/build.mjs",
        ):
            with self.subTest(path=path):
                self.assertTrue(in_settings_directory(path))

    def test_a_file_that_no_directory_of_settings_holds(self):
        for path in (
            ".claude",
            "claude/check.py",
            "tools/.claude.py",
            "zed_camera/src/vscode.ts",
            ".github/scripts/discover-tests.py",
        ):
            with self.subTest(path=path):
                self.assertFalse(in_settings_directory(path))


if __name__ == "__main__":
    unittest.main()
