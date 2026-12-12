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
