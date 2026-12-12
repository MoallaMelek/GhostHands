import pytest
from ghosthands.training import train


@pytest.mark.parametrize("epochs,seed", [(0, 42), (-1, 42), (True, 42), (1, -1), (1, 2**32)])
def test_invalid_training_arguments_do_not_create_outputs(tmp_path, epochs, seed):
    output = tmp_path / "output"
    with pytest.raises(ValueError):
        train(tmp_path / "missing", output, "relative", epochs, seed)
    assert not output.exists()
