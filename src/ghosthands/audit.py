"""Read-only dataset preflight; no model loading, retraining or data mutation."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from .data import initial_layout_key, read_episode

SPLITS = ("train", "val", "test")


def audit_dataset(root: Path) -> dict:
    """Report all invalid files instead of aborting at the first one."""
    report = {"splits": {}, "errors": [], "layout_overlaps": [], "duplicate_episodes": []}
    layouts: dict[tuple, dict[str, list[str]]] = {}
    fingerprints: dict[str, list[str]] = {}
    for split in SPLITS:
        paths = sorted((root / split).glob("*.json"))
        lengths = []
        counts = {"files": len(paths), "valid": 0, "invalid": 0,
                  "sources": {source: {"episodes": 0, "successes": 0, "failures": 0, "unknown": 0}
                              for source in ("synthetic_teacher", "pointer", "webcam")}}
        report["splits"][split] = counts
        for path in paths:
            try:
                episode = read_episode(path, split)
            except ValueError as exc:
                counts["invalid"] += 1
                report["errors"].append({"path": str(path.relative_to(root)), "error": str(exc)})
                continue
            counts["valid"] += 1
            lengths.append(len(episode["actions"]))
            source = counts["sources"][episode["source"]]
            source["episodes"] += 1
            success = episode.get("metrics", {}).get("success")
            source["successes" if success is True else "failures" if success is False else "unknown"] += 1
            digest = hashlib.sha256(json.dumps(episode, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
            fingerprints.setdefault(digest, []).append(str(path.relative_to(root)))
            layouts.setdefault(initial_layout_key(episode), {}).setdefault(split, []).append(str(path.relative_to(root)))
        counts["frames"] = {"total": sum(lengths), "min": min(lengths) if lengths else None,
                            "max": max(lengths) if lengths else None}
    report["layout_overlaps"] = [group for group in layouts.values() if len(group) > 1]
    report["duplicate_episodes"] = [group for group in fingerprints.values() if len(group) > 1]
    report["ok"] = not any(report[key] for key in ("errors", "layout_overlaps", "duplicate_episodes"))
    def human_wins(split):
        return sum(report["splits"][split]["sources"][s]["successes"] for s in ("pointer", "webcam"))
    report["human_training_minimum_met"] = human_wins("train") >= 2 and human_wins("val") >= 1
    return report
