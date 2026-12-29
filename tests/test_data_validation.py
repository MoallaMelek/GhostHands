import copy
import pytest
from ghosthands.data import generate_episode, validate_episode


@pytest.mark.parametrize("payload", [None, [], {}, {"schema": 1, "source": "pointer", "split": "train"}])
def test_malformed_episode_is_a_validation_error(payload):
    with pytest.raises(ValueError):
        validate_episode(payload)


@pytest.mark.parametrize("value", [[[0], [0, 1]], [["bad"] * 14] * 8, None])
def test_nonnumeric_or_ragged_observations(value):
    ep = generate_episode(0, "train")
    ep["observations"] = value
    with pytest.raises(ValueError):
        validate_episode(ep)


@pytest.mark.parametrize("split,source", [("../outside", "all"), ("train", "typo"), ("", "human")])
def test_loader_rejects_invalid_selectors(tmp_path, split, source):
    from ghosthands.data import load_episodes
    with pytest.raises(ValueError):
        load_episodes(tmp_path, split, source)


def test_failed_save_preserves_existing_episode(tmp_path, monkeypatch):
    from pathlib import Path
    from ghosthands.data import save_episode, load_episodes
    ep = generate_episode(0, "train")
    path = save_episode(ep, tmp_path)
    original = path.read_bytes()
    def fail(*args):
        raise OSError("simulated rename failure")
    monkeypatch.setattr(Path, "replace", fail)
    with pytest.raises(OSError):
        save_episode(ep, tmp_path)
    assert path.read_bytes() == original
    assert load_episodes(tmp_path, "train") == [ep]
    assert not list(path.parent.glob("*.tmp"))


@pytest.mark.parametrize("value", [1e100, -1e100])
def test_rejects_observations_that_overflow_policy_dtype(value):
    ep = generate_episode(0, "train")
    ep["observations"][0][0] = value
    with pytest.raises(ValueError, match="float32"):
        validate_episode(ep)
