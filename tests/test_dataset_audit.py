import json
import tempfile
import unittest
from pathlib import Path
from ghosthands.audit import audit_dataset
from ghosthands.data import generate_episode, save_episode


class DatasetAuditTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def save(self, seed, split, source="synthetic_teacher"):
        episode = generate_episode(seed, split)
        episode["source"] = source
        return save_episode(episode, self.root)

    def test_reports_all_errors_and_keeps_valid_files(self):
        valid = self.save(0, "train")
        original = valid.read_bytes()
        (valid.parent / "bad.json").write_text("{", encoding="utf-8")
        (valid.parent / "wrong.json").write_text(json.dumps(generate_episode(1, "val")), encoding="utf-8")
        report = audit_dataset(self.root)
        self.assertFalse(report["ok"])
        self.assertEqual(report["splits"]["train"]["valid"], 1)
        self.assertEqual(report["splits"]["train"]["invalid"], 2)
        self.assertEqual(len(report["errors"]), 2)
        self.assertEqual(valid.read_bytes(), original)

    def test_empty_dataset_has_zero_counts(self):
        report = audit_dataset(self.root)
        self.assertTrue(report["ok"])
        self.assertEqual(set(report["splits"]), {"train", "val", "test"})
        self.assertTrue(all(s["files"] == 0 for s in report["splits"].values()))

    def test_detects_overlap_between_all_three_splits(self):
        self.save(7, "train")
        self.save(7, "test")
        self.save(8, "val")
        report = audit_dataset(self.root)
        self.assertFalse(report["ok"])
        self.assertEqual(len(report["layout_overlaps"]), 1)
        self.assertEqual(set(report["layout_overlaps"][0]), {"train", "test"})

    def test_duplicate_payload_detected_despite_json_formatting(self):
        path = self.save(0, "train")
        copy = path.parent / "duplicate.json"
        copy.write_text(json.dumps(json.loads(path.read_text()), indent=2), encoding="utf-8")
        report = audit_dataset(self.root)
        self.assertFalse(report["ok"])
        self.assertEqual(len(report["duplicate_episodes"]), 1)
        self.assertEqual(len(report["duplicate_episodes"][0]), 2)
