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
