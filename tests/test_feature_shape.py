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

    def test_finite_inputs_cannot_overflow_relative_features(self):
        from ghosthands.data import validate_episode
        limit = np.finfo(np.float32).max
        for first, second in ((0, 4), (4, 8), (3, 7), (7, 11)):
            state = np.zeros(14, dtype=np.float32)
            state[first], state[second] = -limit, limit
            with self.subTest(first=first, second=second):
                self.assertTrue(np.isfinite(features(state, relative=False)).all())
                with self.assertRaisesRegex(ValueError, "Relative features"):
                    features(state)
                episode = {"schema": 1, "source": "pointer", "split": "train",
                           "observations": [state.tolist()] * 8, "actions": [[0] * 5] * 8}
                with self.assertRaisesRegex(ValueError, "Relative features"):
                    validate_episode(episode)
