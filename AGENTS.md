# Project instructions

Rules that span all Peppy repositories (pull request sets, pull request titles, Plane work items, and action lockfiles) live in `peppy-superproject/AGENTS.md`. This file covers the rules a session also needs when starting directly in a checkout of this repository.

## OpenCodeReview findings

- Every pull request in this repository gets an OpenCodeReview review. Findings are stored privately at `https://review.peppy.bot`, never on GitHub. Every session can read them using the `gh` login, with no extra token, browser, or manual step.
- Read findings using `scripts/ocr.py` from `peppy-superproject`. This command works in any checkout because `gh` fetches the script from GitHub:

  ```bash
  gh api -H 'Accept: application/vnd.github.raw' repos/Peppy-bot/peppy-superproject/contents/scripts/ocr.py | python3 - view
  ```

  `view` prints the open findings for the current branch's pull request. `wait` waits until a review finishes for the current head and prints the findings; a review takes up to 30 minutes, so run `wait` in the background. Pass `--help` for options and exit codes.
- After opening or pushing to a pull request, read the findings and fix them on the branch until no valid blocking finding (`critical`, `high`, or `medium`) remains open, with no limit on the number of fix pushes:
  - After each review round, fix every valid blocking finding (`critical`, `high`, and `medium`) and push all fixes together in one push. You may include valid `low` fixes in that push, but never push only to fix `low` findings.
  - If you believe a finding is invalid, report its identifier and your reasoning to the user; do not try to close it.
  - Stop once no valid blocking finding remains open. If any finding stays open (such as `low` findings or findings you consider invalid), report each open finding's identifier, severity, and state to the user.
- When the user asks about a pull request's review or its findings, run the script first. Never claim you cannot read findings before the script fails, and never ask the user for a token or finding text. If the script fails, report its error message to the user.
- A set review can read private code: never copy finding text into a comment, pull request body, or commit message.
