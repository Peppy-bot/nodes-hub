"""The rules that every container recipe of the repository follows.

A recipe (`apptainer.def`) installs its Ubuntu packages in `%post`, a shell
script that starts with `set -e`. A shell with `set -e` does not stop for a
command that fails before the last `&&` of a list. So after
`apt-get update && apt-get install ...` with an update that fails, the install
does not run and the script continues: the build stops later, in a command
that needs a package, with an error that does not name the cause. A pipe and
`||` hide the status of an apt command in the same way. An apt command on a
line of its own stops the build where it fails.
"""

import re
import unittest
from pathlib import Path

from tracked_files import tracked_files

ROOT = Path(__file__).resolve().parents[2]

# An apt-get or apt command, alone or behind a word that runs it (`sudo`,
# `env`, a variable), with or without its directory. `apt-get` is a command
# wherever it is a word. `apt` is also a word of paths and of package names,
# so it counts with one of its subcommands after it.
APT_COMMAND = re.compile(
    r"(?:^|[\s;&|(])(?:(?:/usr)?/bin/)?"
    r"(?:apt-get(?:\s|$)"
    r"|apt\s+(?:-\S+\s+)*(?:update|install|upgrade|full-upgrade|dist-upgrade"
    r"|remove|purge|autoremove|clean)\b)"
)
# A redirection of an output to another one, as `2>&1`, `>&2` and `&>`: its
# `&` is no operator.
REDIRECTION = re.compile(r"[0-9]*[<>]&[0-9-]*|&>>?")
# An operator that puts a second command on the line, or that hides the exit
# status of a command: `&&`, `||`, `|`, `;` and `&`.
OPERATOR = re.compile(r"[;&|]")


def commands_of(recipe_text):
    """The commands of a recipe: each line with the lines that continue it,
    without the comment lines."""
    joined = recipe_text.replace("\\\n", " ")
    return [
        " ".join(line.split())
        for line in joined.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def apt_commands_not_alone(recipe_text):
    """The lines of a recipe that hold an apt command and an operator."""
    return [
        command for command in commands_of(recipe_text)
        if APT_COMMAND.search(command)
        and OPERATOR.search(REDIRECTION.sub("", command))
    ]


class RecipeRuleTests(unittest.TestCase):
    def test_the_repository_has_recipes(self):
        # An inventory that finds no recipe would pass the rule below with
        # nothing checked.
        self.assertIn("xr_commander/apptainer.def", tracked_files(ROOT, "*.def"))

    def test_each_apt_command_of_a_recipe_is_on_a_line_of_its_own(self):
        offenders = {
            recipe: commands
            for recipe in tracked_files(ROOT, "*.def")
            if (commands := apt_commands_not_alone((ROOT / recipe).read_text()))
        }
        self.assertEqual(
            offenders, {},
            "write each apt command on a line of its own: the shell does not "
            "stop for an apt command that fails before `&&`, `||` or `|`",
        )

    def test_the_rule_finds_an_apt_command_with_an_operator(self):
        for recipe_text in (
            "    apt-get update && apt-get install -y git\n",
            "    apt-get install -y --no-install-recommends \\\n"
            "        git libgl1 \\\n"
            "        && rm -rf /var/lib/apt/lists/*\n",
            "    apt-get clean && rm -rf /var/lib/apt/lists/*\n",
            "    export DEBIAN_FRONTEND=noninteractive && apt-get update\n",
            "    cd /opt/node && apt-get update\n",
            "    apt update && apt install -y git\n",
            "    apt-get install -y git | tee /tmp/install.log\n",
            "    apt-get install -y git || true\n",
            "    apt-get update; apt-get install -y git\n",
            "    DEBIAN_FRONTEND=noninteractive apt-get install -y git && echo done\n",
            "    apt-get install -y git &\n",
            "    sudo apt-get update && sudo apt-get install -y git\n",
            "    env DEBIAN_FRONTEND=noninteractive apt-get update && echo done\n",
            "    eatmydata apt-get install -y git || true\n",
            "    /usr/bin/apt-get update && /usr/bin/apt-get install -y git\n",
            "    apt-get update > /dev/null 2>&1 && apt-get install -y git\n",
        ):
            with self.subTest(recipe_text=recipe_text):
                self.assertEqual(len(apt_commands_not_alone(recipe_text)), 1)

    def test_the_rule_accepts_an_apt_command_on_a_line_of_its_own(self):
        for recipe_text in (
            "    apt-get update\n    apt-get install -y git\n    rm -rf /var/lib/apt/lists/*\n",
            "    apt-get install -y --no-install-recommends \\\n        git libgl1\n",
            "    DEBIAN_FRONTEND=noninteractive apt-get install -y git\n",
            "    apt-get purge -qqy --auto-remove gcc libc6-dev\n",
            # A comment is no command.
            "    # apt-get update && apt-get install would skip the install\n",
            # A path or a package name that holds the word is no apt command.
            "    rm -rf /var/lib/apt/lists/* && echo done\n",
            "    cp /etc/apt/sources.list /tmp/sources.list || true\n",
            "    dpkg -s apt || true\n",
            # A redirection is no operator.
            "    apt-get update > /dev/null 2>&1\n",
            "    apt-get install -y git >&2\n",
            "    apt-get install -y git &> /tmp/install.log\n",
            "    sudo apt-get update\n",
        ):
            with self.subTest(recipe_text=recipe_text):
                self.assertEqual(apt_commands_not_alone(recipe_text), [])


if __name__ == "__main__":
    unittest.main()
