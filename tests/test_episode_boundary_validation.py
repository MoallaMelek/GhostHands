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
