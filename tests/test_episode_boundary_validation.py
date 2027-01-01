import unittest
from ghosthands.data import validate_episode


def valid_episode():
    return {"schema": 1, "source": "pointer", "split": "train",
            "observations": [[0] * 14 for _ in range(8)],
            "actions": [[0] * 5 for _ in range(8)]}


class EpisodeBoundaryTests(unittest.TestCase):
    def test_malformed_metadata_is_reported_as_value_error(self):
        for field, value in (("schema", True), ("source", []), ("split", {})):
            data = valid_episode()
            data[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_episode(data)

    def test_extremely_large_json_integer_is_a_validation_error(self):
        data = valid_episode()
        data["observations"][0][0] = 10 ** 500
        with self.assertRaises(ValueError):
            validate_episode(data)

    def test_valid_episode_still_passes(self):
        validate_episode(valid_episode())

    def test_metrics_cannot_claim_success_with_non_booleans(self):
        for metrics in (None, [], {}, {"success": "false"}, {"success": 1}):
            data = valid_episode()
            data["metrics"] = metrics
            with self.subTest(metrics=metrics), self.assertRaisesRegex(ValueError, "boolean success"):
                validate_episode(data)
        for success in (True, False):
            data = valid_episode()
            data["metrics"] = {"success": success}
            validate_episode(data)

    def test_optional_landmark_frames_are_aligned_and_finite(self):
        data = valid_episode()
        data["landmarks"] = [None] * 7 + [[[0, 0, 0]] * 21]
        validate_episode(data)
        for bad in (None, [None] * 7, [None] * 7 + [[[0, 0]] * 21],
                    [None] * 7 + [[[float("nan"), 0, 0]] * 21]):
            data["landmarks"] = bad
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "Landmarks"):
                validate_episode(data)
