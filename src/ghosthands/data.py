"""Episode storage and explicitly synthetic expert. Never used at policy inference."""
from __future__ import annotations
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
import numpy as np
from .simulation import Tabletop, MOVE, TURN, FLOOR, HORIZON, wrap, features

SCHEMA = 1


def teacher(env: Tabletop) -> np.ndarray:
    """Privileged scripted data generator, isolated from learned inference."""
    s = env.state
    grip = -1.0
    if env.ever_grasped and not s[13] and np.linalg.norm(s[4:7] - s[8:11]) < 0.055:
        goal, yaw = s[:3].copy(), s[3]
    elif s[13]:
        goal, yaw, grip = s[8:11].copy(), s[11], 1.0
        if np.linalg.norm(s[4:6] - s[8:10]) > 0.025:
            goal[2] = 0.27
            if s[6] < 0.23:
                goal[:2] = s[:2]
        elif abs(wrap(s[3] - yaw)) > 0.10:
            goal[2] = max(s[2], 0.20)
        if np.linalg.norm(s[4:7] - s[8:11]) < 0.02 and abs(wrap(s[7] - yaw)) < 0.10:
            grip = -1.0
    else:
        goal, yaw = s[4:7].copy(), s[7]
        if np.linalg.norm(s[:2] - s[4:6]) > 0.025 or abs(wrap(s[3] - yaw)) > 0.12:
            goal[2] = max(0.22, s[2])
        if np.linalg.norm(s[:3] - s[4:7]) < 0.025 and abs(wrap(s[3] - yaw)) < 0.12:
            grip = 1.0
    return np.array([*np.clip((goal - s[:3]) / MOVE, -1, 1),
                     np.clip(wrap(yaw - s[3]) / TURN, -1, 1), grip], dtype=np.float32)


def generate_episode(seed: int, split: str) -> dict:
    env = Tabletop(seed)
    rng = np.random.default_rng(seed + 910000)
    observations, actions = [], []
    for _ in range(HORIZON):
        # Small actuation noise creates corrective examples without using test states.
        a = teacher(env)
        a[:4] = np.clip(a[:4] + rng.normal(0, 0.025, 4), -1, 1)
        observations.append(env.state.tolist())
        actions.append(a.tolist())
        env.step(a)
        if env.success:
            break
    return {"schema": SCHEMA, "source": "synthetic_teacher", "split": split,
            "seed": seed, "dt": 0.05, "observations": observations, "actions": actions,
            "final_state": env.state.tolist(), "metrics": env.metrics()}


def validate_episode(ep: dict) -> None:
    if not isinstance(ep, dict):
        raise ValueError("Episode must be an object")
    if type(ep.get("schema")) is not int or ep["schema"] != SCHEMA or ep.get("source") not in ("synthetic_teacher", "webcam", "pointer"):
        raise ValueError("Unsupported episode schema or provenance")
    if ep.get("split") not in ("train", "val", "test"):
        raise ValueError("Episode requires an explicit split")
    # Human training filters on metrics.success; never let a truthy string or number masquerade as a win.
    if "metrics" in ep:
        metrics = ep["metrics"]
        if not isinstance(metrics, dict) or type(metrics.get("success")) is not bool:
            raise ValueError("Episode metrics must contain a boolean success value")
    try:
        obs = np.asarray(ep["observations"], dtype=np.float64)
        acts = np.asarray(ep["actions"], dtype=np.float64)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Episode requires numeric observations and actions") from exc
    if obs.ndim != 2 or obs.shape[1] != 14 or acts.shape != (len(obs), 5) or not 8 <= len(obs) <= 3000:
        raise ValueError("Expected 8–3000 paired 14D observations and 5D actions")
    if not np.isfinite(obs).all() or not np.isfinite(acts).all() or np.abs(acts).max() > 1.001:
        raise ValueError("Nonfinite data or actions outside [-1, 1]")
    # All simulation and policy inputs are float32; finite float64 values can still overflow.
    if np.abs(obs).max() > np.finfo(np.float32).max:
        raise ValueError("Observations must be representable as finite float32 values")
    features(obs)  # Validate derived policy features before an episode reaches training.
    if "landmarks" in ep:
        landmarks = ep["landmarks"]
        if not isinstance(landmarks, list) or len(landmarks) != len(obs):
            raise ValueError("Landmarks must align with episode frames")
        for frame in landmarks:
            if frame is None:
                continue
            try:
                points = np.asarray(frame, dtype=np.float64)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError("Landmarks must contain numeric xyz points") from exc
            if points.shape != (21, 3) or not np.isfinite(points).all():
                raise ValueError("Landmarks must contain 21 finite xyz points per frame")


def save_episode(ep: dict, root: Path) -> Path:
    validate_episode(ep)
    payload = json.dumps(ep, sort_keys=True, allow_nan=False)
    identity = hashlib.sha256(payload.encode()).hexdigest()[:16]
    path = root / ep["split"] / f"{ep['source']}-{identity}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=".episode-", suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return path


def _reject_json_constant(value: str) -> None:
    # Python accepts NaN and Infinity by default even though they are not valid JSON.
    raise ValueError(f"Nonstandard JSON constant: {value}")


def _finite_json_float(value: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("JSON number exceeds the finite float range")
    return result


def read_episode(path: Path, split: str) -> dict:
    """Read one episode with its expected split and a path-specific diagnostic."""
    try:
        ep = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant, parse_float=_finite_json_float)
        validate_episode(ep)
    except (ValueError, OSError) as exc:
        raise ValueError(f"Invalid episode {path}: {exc}") from exc
    if ep["split"] != split:
        raise ValueError(f"Split mismatch: {path}")
    return ep


def load_episodes(root: Path, split: str, source: str = "all") -> list[dict]:
    if split not in {"train", "val", "test"}:
        raise ValueError("Unknown episode split")
    if source not in {"all", "human", "synthetic_teacher", "webcam", "pointer"}:
        raise ValueError("Unknown episode source")
    episodes = []
    for path in sorted((root / split).glob("*.json")):
        ep = read_episode(path, split)
        if source == "all" or (source == "human" and ep["source"] in {"webcam", "pointer"}) or source == ep["source"]:
            episodes.append(ep)
    return episodes


def initial_layout_key(ep: dict) -> tuple[float, ...]:
    """Compare the actual float32 policy inputs rather than JSON rounding differences."""
    return tuple(float(v) for v in np.asarray(ep["observations"][0], dtype=np.float32))


def assert_disjoint(train: list[dict], val: list[dict]) -> None:
    if {initial_layout_key(e) for e in train} & {initial_layout_key(e) for e in val}:
        raise ValueError("Train/validation initial layouts overlap")
