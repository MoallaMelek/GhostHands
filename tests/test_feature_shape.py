import unittest
import numpy as np
from ghosthands.simulation import Tabletop, features


class FeatureInputTests(unittest.TestCase):
    def test_reject_invalid_states(self):
        for value in (0, np.zeros(13), np.zeros(15), np.full(14, np.nan)):
            for relative in (True, False):
                with self.subTest(relative=relative, value=value):
                    with self.assertRaises(ValueError):
                        features(value, relative)

    def test_valid_single_and_batched_states(self):
        state = Tabletop(7).state
        for relative in (True, False):
            single = features(state, relative)
            batch = features(np.stack([state, state]), relative)
            np.testing.assert_array_equal(batch, np.stack([single, single]))
            self.assertEqual(single.shape, (14,))
