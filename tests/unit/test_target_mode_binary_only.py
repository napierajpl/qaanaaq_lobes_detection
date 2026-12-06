import pytest

from src.training.training_config import require_binary_target_mode


def test_binary_target_mode_is_accepted():
    require_binary_target_mode({"target_mode": "binary"})


@pytest.mark.parametrize("config", [{"target_mode": "proximity"}, {}])
def test_other_or_missing_target_mode_fails_fast(config):
    with pytest.raises(ValueError, match="proximity regression mode was removed"):
        require_binary_target_mode(config)
