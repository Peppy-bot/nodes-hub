# Project instructions

The rules that span the repositories of Peppy (sets of pull requests, pull request titles, Plane work items, action lockfiles) are in the `AGENTS.md` of `peppy-superproject`. This file gives the rules that a session also needs when it starts in a checkout of this repository.

## OpenCodeReview findings

- Each pull request of this repository gets an OpenCodeReview review. The findings are on the review service `https://review.peppy.bot`, never on GitHub. Each session can read them with the login of `gh`: no token, no browser and no step of the user.
- Read them with the script `scripts/ocr.py` of `peppy-superproject`. The command works in each checkout, because `gh` gives the script from GitHub:

  ```bash
  gh api -H 'Accept: application/vnd.github.raw' repos/Peppy-bot/peppy-superproject/contents/scripts/ocr.py | python3 - view
  ```

  `view` shows the open findings of the pull request of the current branch. `wait` waits until a review reads the head of that pull request, then shows them: a review takes up to 30 minutes, so run `wait` in the background. `--help` tells the options and the exit statuses.
- After you open a pull request or push to it, read the findings, fix each valid finding on the branch, and push. When you think that a finding is not valid, give its identifier and your reason to the user: do not try to close it.
- When the user asks about the review of a pull request or its findings, run the script first. Never tell the user that you cannot read the findings, and never ask the user for a token or for the text of a finding. When the script fails, give its message to the user.
- A review of a set can read private code: never copy the text of a finding into a comment, a pull request body or a commit message.
