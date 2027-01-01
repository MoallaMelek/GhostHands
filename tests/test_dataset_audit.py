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

    def test_human_minimum_excludes_synthetic_failures_and_unknown(self):
        self.save(0, "train", "pointer")
        self.save(1, "train")
        self.save(10000, "val", "webcam")
        ep = generate_episode(3, "train")
        ep["source"] = "webcam"
        ep["metrics"]["success"] = False
        save_episode(ep, self.root)
        ep = generate_episode(4, "train")
        ep["source"] = "pointer"
        del ep["metrics"]
        save_episode(ep, self.root)
        report = audit_dataset(self.root)
        self.assertFalse(report["human_training_minimum_met"])
        self.assertEqual(report["splits"]["train"]["sources"]["pointer"]["unknown"], 1)
        self.assertEqual(report["splits"]["train"]["sources"]["webcam"]["failures"], 1)
        self.save(2, "train", "pointer")
        self.assertTrue(audit_dataset(self.root)["human_training_minimum_met"])

    def test_frame_coverage_counts_only_valid_episodes(self):
        paths = [self.save(0, "train"), self.save(1, "train")]
        lengths = [len(json.loads(p.read_text())["actions"]) for p in paths]
        (paths[0].parent / "bad.json").write_text("{}", encoding="utf-8")
        report = audit_dataset(self.root)
        self.assertEqual(report["splits"]["train"]["frames"], {"total": sum(lengths), "min": min(lengths), "max": max(lengths)})
        self.assertEqual(report["splits"]["val"]["frames"], {"total": 0, "min": None, "max": None})

    def test_cli_reports_json_and_nonzero_exit_on_integrity_error(self):
        import subprocess, sys
        self.save(0, "train")
        command = [sys.executable, "-m", "ghosthands.cli", "audit", "--data", str(self.root)]
        clean = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(clean.returncode, 0, clean.stderr)
        self.assertTrue(json.loads(clean.stdout)["ok"])
        (self.root / "train" / "bad.json").write_text("{", encoding="utf-8")
        broken = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(broken.returncode, 1, broken.stderr)
        self.assertFalse(json.loads(broken.stdout)["ok"])
