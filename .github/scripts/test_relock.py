#!/usr/bin/env python3
"""Which peppy daemon scripts/relock.sh relocks with, and what it reports."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

RELOCK = Path(__file__).resolve().parents[2] / "scripts" / "relock.sh"

RELEASE = "v0.42.2"
DEV_BUILD = "dev-623544933302"

# `peppy info` reports a failure on stdout, after what it knows of the CLI.
# The sync writes the build that generated the interfaces into the lockfile,
# so a lockfile is current when that build made it.
PEPPY = """#!/bin/sh
case "$1 $2" in
  "info ")
    printf 'Peppy client info\\n----------\\nVersion: %s\\nContainer setup: OK\\n' "$CLI_VERSION"
    if [ "$DAEMON" = stopped ]; then
      echo '[ERROR] Error: Failed to read daemon state. Is the peppy daemon running?'
      exit 1
    fi
    printf '\\nDaemon Info\\n-----------\\n%s\\nCore node name: test\\n' "$DAEMON"
    printf '\\nContainer Info\\n--------------\\nApptainer version: 1.5.5\\n'
    ;;
  "node sync") echo "$DAEMON" > "$3/Cargo.lock" ;;
  *) echo "unexpected: peppy $*" >&2; exit 64 ;;
esac
"""
RESOLVER = "#!/bin/sh\nexit 0\n"


class Relock(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)

        self.tools = root / "tools"
        self.tools.mkdir()
        for name, script in {"peppy": PEPPY, "cargo": RESOLVER, "uv": RESOLVER}.items():
            tool = self.tools / name
            tool.write_text(script)
            tool.chmod(0o755)

        self.hub = root / "hub"
        node = self.hub / "arm"
        node.mkdir(parents=True)
        (node / "peppy.json5").write_text("{}\n")
        (node / "Cargo.toml").write_text("[package]\n")
        (node / "Cargo.lock").write_text(f"Version: {DEV_BUILD}\n")
        project = self.hub / "tools"
        project.mkdir()
        (project / "pyproject.toml").write_text("[project]\n")
        (project / "uv.lock").write_text("version = 1\n")
        (self.hub / "scripts").mkdir()
        shutil.copy(RELOCK, self.hub / "scripts")
        self.git("init", "--quiet")
        self.git("add", ".")
        self.git("commit", "--quiet", "--message", "The hub")

    def environment(self, **variables):
        return {
            "PATH": f"{self.tools}{os.pathsep}{os.environ['PATH']}",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
            **{
                f"GIT_{role}_{field}": "test@example.com"
                for role in ("AUTHOR", "COMMITTER")
                for field in ("NAME", "EMAIL")
            },
            **variables,
        }

    def git(self, *arguments):
        return subprocess.run(
            ["git", *arguments],
            cwd=self.hub, env=self.environment(), check=True, capture_output=True, text=True,
        ).stdout

    def relock(self, *, daemon, cli=DEV_BUILD):
        """Run the script with a CLI of the version `cli` and a daemon that
        gives the line `daemon` as its version, or is `stopped`."""
        return subprocess.run(
            [self.hub / "scripts" / "relock.sh"],
            env=self.environment(CLI_VERSION=cli, DAEMON=daemon), capture_output=True, text=True,
        )

    def assert_refused(self, run, *reasons):
        self.assertEqual(run.returncode, 1, run.stderr)
        for reason in reasons:
            self.assertIn(reason, run.stderr)
        self.assertNotIn("syncing", run.stdout)
        self.assertEqual(self.git("status", "--porcelain"), "")

    def test_a_release_daemon_is_refused_whatever_the_cli_is(self):
        for release in (RELEASE, "v10.20.30"):
            for cli in (release, DEV_BUILD):
                with self.subTest(release=release, cli=cli):
                    run = self.relock(daemon=f"Version: {release}", cli=cli)
                    self.assert_refused(run, release, "needs a dev build of peppy")

    def test_a_daemon_of_another_build_relocks_whatever_the_cli_is(self):
        for build in ("dev", DEV_BUILD, "v0.31.2-rc1", "v0.42", "v0.42.2.1", "0.42.2"):
            for cli in (RELEASE, build):
                with self.subTest(build=build, cli=cli):
                    run = self.relock(daemon=f"Version: {build}", cli=cli)
                    self.assertEqual(run.returncode, 0, run.stderr)
                    self.assertIn(f"relocking against {build}\n", run.stdout)
                    self.assertIn("syncing arm\n", run.stdout)

    def test_no_daemon_is_an_error_that_asks_for_one(self):
        run = self.relock(daemon="stopped")
        self.assert_refused(
            run, "Failed to read daemon state", "needs a running daemon of a dev build of peppy"
        )

    def test_a_daemon_that_gives_no_version_is_refused(self):
        self.assert_refused(self.relock(daemon="Host name: robot"), "names no version of the daemon")

    def test_current_lockfiles_leave_nothing_to_commit(self):
        run = self.relock(daemon=f"Version: {DEV_BUILD}")
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("already current: nothing to commit\n", run.stdout)
        self.assertEqual(self.git("status", "--porcelain"), "")

    def test_a_stale_lockfile_is_named_to_commit(self):
        run = self.relock(daemon="Version: dev-0123456789ab")
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("refreshed, commit these:\n M arm/Cargo.lock\n", run.stdout)


if __name__ == "__main__":
    unittest.main()
