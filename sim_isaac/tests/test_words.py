"""How the engine and its stage builders write names in a sentence."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))

from words import listed  # noqa: E402  pylint: disable=C0413


@pytest.mark.parametrize(
    ("items", "sentence"),
    [
        (["a"], "a"),
        (["a", "b"], "a and b"),
        (["a", "b", "c"], "a, b and c"),
        (("a", "b", "c", "d"), "a, b, c and d"),
    ],
)
def test_names_are_listed_as_a_sentence_lists_them(items, sentence):
    assert listed(items) == sentence
