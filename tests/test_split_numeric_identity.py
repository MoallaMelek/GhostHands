import unittest
from ghosthands.data import assert_disjoint


class NumericIdentityTests(unittest.TestCase):
    def test_equivalent_numeric_layouts_cannot_cross_splits(self):
        train = [{"observations": [[1, 0] + [0] * 12]}]
        val = [{"observations": [[1.0, -0.0] + [0.0] * 12]}]
        with self.assertRaisesRegex(ValueError, "overlap"):
            assert_disjoint(train, val)

    def test_distinct_layouts_are_permitted(self):
        assert_disjoint([{"observations": [[1] * 14]}], [{"observations": [[0] * 14]}])

    def test_float32_equivalent_layouts_cannot_cross_splits(self):
        train = [{"observations": [[0.5] * 14]}]
        val = [{"observations": [[0.5000000001] * 14]}]
        with self.assertRaisesRegex(ValueError, "overlap"):
            assert_disjoint(train, val)
