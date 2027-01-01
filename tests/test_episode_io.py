import json
import tempfile
import unittest
from pathlib import Path
from ghosthands.data import generate_episode, save_episode, load_episodes


class EpisodeIOTests(unittest.TestCase):
    def test_nonfinite_metadata_is_not_persisted(self):
        ep = generate_episode(1, "train")
        ep["metrics"]["path_length"] = float("nan")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                save_episode(ep, Path(tmp))
            self.assertEqual(list(Path(tmp).rglob("*.json")), [])

    def test_corrupt_file_names_the_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "train" / "broken.json"
            path.parent.mkdir()
            path.write_text("{", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "broken.json"):
                load_episodes(root, "train")

    def test_round_trip(self):
        ep = generate_episode(4, "train")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_episode(ep, root)
            self.assertEqual(load_episodes(root, "train"), [ep])

    def test_nonstandard_json_constants_are_rejected_on_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "train" / "nonstandard.json"
            path.parent.mkdir()
            for constant in (float("nan"), float("inf"), float("-inf")):
                ep = generate_episode(1, "train")
                ep["metrics"]["path_length"] = constant
                path.write_text(json.dumps(ep), encoding="utf-8")
                with self.subTest(constant=constant), self.assertRaisesRegex(ValueError, "nonstandard.json.*Nonstandard JSON constant"):
                    load_episodes(root, "train")

    def test_single_episode_reader_reports_split_mismatch(self):
        from ghosthands.data import read_episode
        with tempfile.TemporaryDirectory() as tmp:
            path = save_episode(generate_episode(4, "train"), Path(tmp))
            self.assertEqual(read_episode(path, "train")["seed"], 4)
            with self.assertRaisesRegex(ValueError, "Split mismatch"):
                read_episode(path, "val")

    def test_overflowing_json_number_is_rejected_even_in_metadata(self):
        from ghosthands.data import read_episode
        with tempfile.TemporaryDirectory() as tmp:
            path = save_episode(generate_episode(4, "train"), Path(tmp))
            episode = json.loads(path.read_text())
            episode["metrics"]["path_length"] = "overflow_here"
            path.write_text(json.dumps(episode).replace('"overflow_here"', "1e999"), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "finite float range"):
                read_episode(path, "train")
