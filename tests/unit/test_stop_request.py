from pathlib import Path

from src.training.stop_request import consume_stop_request


def test_missing_stop_file_does_not_halt(tmp_path: Path):
    assert consume_stop_request(tmp_path) is False


def test_stop_file_halts_and_is_removed(tmp_path: Path):
    stop_path = tmp_path / "STOP"
    stop_path.write_text("stop\n", encoding="utf-8")
    assert consume_stop_request(tmp_path) is True
    assert not stop_path.exists()


def test_none_models_dir_does_not_halt():
    assert consume_stop_request(None) is False
