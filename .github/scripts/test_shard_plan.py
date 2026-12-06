#!/usr/bin/env python3
"""How `shard_plan.assign_shards` splits the test units into shards."""

import unittest

import shard_plan

UNITS = ["a", "b", "c", "d", "e", "f"]
MINUTES = {"a": 8.0, "b": 6.0, "c": 4.0, "d": 3.0, "e": 2.0, "f": 1.0}


class AssignShards(unittest.TestCase):
    def test_the_same_units_give_the_same_shards_in_any_order(self):
        first = shard_plan.assign_shards(UNITS, 3, MINUTES)
        second = shard_plan.assign_shards(list(reversed(UNITS)), 3, MINUTES)
        self.assertEqual(first, second)

    def test_each_unit_is_in_exactly_one_shard_in_range(self):
        shards = shard_plan.assign_shards(UNITS, 3, MINUTES)
        self.assertEqual(sorted(shards), UNITS)
        self.assertTrue(all(1 <= shard <= 3 for shard in shards.values()))

    def test_the_longest_unit_goes_first_to_the_least_loaded_shard(self):
        # a=8 to 1 (8), b=6 to 2 (6), c=4 to 3 (4), d=3 to 3 (7),
        # e=2 to 2 (8), f=1 to 3 (8).
        self.assertEqual(
            shard_plan.assign_shards(UNITS, 3, MINUTES),
            {"a": 1, "b": 2, "c": 3, "d": 3, "e": 2, "f": 3},
        )

    def test_equal_loads_go_to_the_lowest_shard_and_equal_minutes_by_name(self):
        self.assertEqual(
            shard_plan.assign_shards(["y", "x"], 2, {"x": 1.0, "y": 1.0}),
            {"x": 1, "y": 2},
        )

    def test_a_new_unit_moves_no_recorded_unit(self):
        before = shard_plan.assign_shards(UNITS, 3, MINUTES)
        after = shard_plan.assign_shards([*UNITS, "aa_new"], 3, MINUTES)
        self.assertEqual({unit: after[unit] for unit in UNITS}, before)

    def test_unrecorded_units_take_the_unrecorded_minutes_by_name(self):
        self.assertEqual(
            shard_plan.assign_shards(["n2", "n1", "a"], 2, {"a": shard_plan.UNRECORDED_MINUTES}),
            {"a": 1, "n1": 2, "n2": 1},
        )

    def test_no_unit_gives_no_shard(self):
        self.assertEqual(shard_plan.assign_shards([], 4, {}), {})

    def test_more_shards_than_units_leaves_the_last_shards_empty(self):
        self.assertEqual(
            shard_plan.assign_shards(["a", "b"], 4, {"a": 8.0, "b": 6.0}),
            {"a": 1, "b": 2},
        )

    def test_a_recorded_unit_the_checkout_does_not_hold_is_refused(self):
        with self.assertRaises(shard_plan.StaleRecordError) as raised:
            shard_plan.assign_shards(["a"], 2, {"a": 1.0, "gone": 2.0})
        self.assertIn("gone", str(raised.exception))

    def test_the_recorded_minutes_are_positive(self):
        self.assertTrue(all(minutes > 0 for minutes in shard_plan.RECORDED_MINUTES.values()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
