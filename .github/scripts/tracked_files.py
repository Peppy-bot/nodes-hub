"""The files of the checkout that git tracks."""

import os
import subprocess


def tracked_files(root, *patterns):
    """The path of each tracked file that one of *patterns* matches, relative
    to the checkout at *root*, sorted."""
    # A job container and checkout can have different owners. Trust only the
    # checkout for this read-only inventory. NUL separators keep a file name
    # with a space or a shell metacharacter whole.
    inventory = subprocess.check_output(
        [
            "git", "-c", f"safe.directory={root}", "-C", str(root),
            "ls-files", "-z", "--", *patterns,
        ]
    )
    return sorted(os.fsdecode(path) for path in inventory.split(b"\0") if path)
