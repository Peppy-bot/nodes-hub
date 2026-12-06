#!/usr/bin/env python3
"""Compile every tracked Python file outside the directories of settings,
without importing runtime dependencies."""

import sys
import traceback
from pathlib import Path

from tracked_files import in_settings_directory, tracked_files


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    files = [
        filename for filename in tracked_files(root, "*.py")
        if not in_settings_directory(filename)
    ]
    failures = 0
    for filename in files:
        try:
            # Bytes preserve encoding declarations. Compilation catches syntax
            # errors even in launchers that tests never import, without running
            # the code or writing __pycache__ into the checkout.
            compile((root / filename).read_bytes(), filename, "exec", dont_inherit=True)
        except SyntaxError as error:
            failures += 1
            print("".join(traceback.format_exception_only(error)), file=sys.stderr, end="")

    print(f"Checked {len(files)} Python files; {failures} syntax errors.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
