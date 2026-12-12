import pytest
from ghosthands.evaluation import evaluate, wilson


@pytest.mark.parametrize("k,n", [(0, 0), (-1, 5), (6, 5), (1.5, 5), (True, 5)])
def test_invalid_wilson_samples(k, n):
    with pytest.raises(ValueError):
        wilson(k, n)


def test_empty_replay_dataset_has_actionable_error(tmp_path):
    with pytest.raises(ValueError, match="training episode"):
        evaluate(tmp_path, tmp_path, tmp_path / "out", 1)
    assert not (tmp_path / "out").exists()
