"""Read-only dataset preflight; no model loading, retraining or data mutation."""
from __future__ import annotations
from pathlib import Path
from .data import initial_layout_key, read_episode

SPLITS = ("train", "val", "test")


def audit_dataset(root: Path) -> dict:
    """Report all invalid files instead of aborting at the first one."""
    report = {"splits": {}, "errors": [], "layout_overlaps": []}
    layouts: dict[tuple, dict[str, list[str]]] = {}
    for split in SPLITS:
        paths = sorted((root / split).glob("*.json"))
        counts = {"files": len(paths), "valid": 0, "invalid": 0}
        report["splits"][split] = counts
        for path in paths:
            try:
                episode = read_episode(path, split)
            except ValueError as exc:
                counts["invalid"] += 1
                report["errors"].append({"path": str(path.relative_to(root)), "error": str(exc)})
                continue
            counts["valid"] += 1
            layouts.setdefault(initial_layout_key(episode), {}).setdefault(split, []).append(str(path.relative_to(root)))
    report["layout_overlaps"] = [group for group in layouts.values() if len(group) > 1]
    report["ok"] = not report["errors"] and not report["layout_overlaps"]
    return report
