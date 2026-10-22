from pathlib import Path

import pytest

from src.training.checkpoint_backup import (
    backup_named_best_checkpoint,
    experiment_checkpoint_name,
)


class TestExperimentCheckpointName:
    def test_sanitizes_special_chars(self):
        assert experiment_checkpoint_name("exp_26 simplified") == "best_model_exp_26_simplified.pt"

    def test_preserves_hyphens(self):
        assert experiment_checkpoint_name("exp-26") == "best_model_exp-26.pt"


class TestBackupNamedBestCheckpoint:
    def test_copies_to_named_file(self, tmp_path):
        models_dir = tmp_path / "models"
        models_dir.mkdir()
        source = models_dir / "best_model.pt"
        source.write_bytes(b"checkpoint-bytes")
        dest = backup_named_best_checkpoint(source, models_dir, "exp_26")
        assert dest == models_dir / "best_model_exp_26.pt"
        assert dest.read_bytes() == b"checkpoint-bytes"

    def test_missing_source_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            backup_named_best_checkpoint(tmp_path / "missing.pt", tmp_path, "exp_26")
