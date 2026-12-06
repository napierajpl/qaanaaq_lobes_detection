from unittest.mock import patch

import torch
from torch import nn

from src.training import training_loop
from src.training.layer_registry import LayerRegistry
from src.training.training_loop import _EpochTracker, _save_best_model_and_viz


class _StubConfig:
    def __init__(self, best_model_path):
        self.best_model_path = best_model_path
        self.models_dir = None
        self.run_name = None
        self.early_stopping_score = "composite"
        self.layer_registry = LayerRegistry([])
        self.config_snapshot = None


def _metrics(val_loss: float) -> dict:
    return {"val_loss": val_loss, "val_mae": val_loss, "val_iou": 1.0 - val_loss}


def _save_best(tracker, cfg, epoch, selection_score):
    model = nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    with patch.object(training_loop, "_log_best_tile_figures") as log_figures:
        _save_best_model_and_viz(
            tracker, model, optimizer, None, _metrics(selection_score), epoch,
            cfg, trial=None, selection_score=selection_score,
        )
    return log_figures


def test_every_new_best_is_written_even_within_the_throttle_window(tmp_path):
    cfg = _StubConfig(tmp_path / "best.pt")
    tracker = _EpochTracker()

    _save_best(tracker, cfg, epoch=1, selection_score=0.5)
    _save_best(tracker, cfg, epoch=2, selection_score=0.3)

    saved = torch.load(cfg.best_model_path, map_location="cpu", weights_only=False)
    assert saved["epoch"] == 2


def test_figure_logging_is_throttled_but_not_the_checkpoint(tmp_path):
    cfg = _StubConfig(tmp_path / "best.pt")
    tracker = _EpochTracker()

    first = _save_best(tracker, cfg, epoch=1, selection_score=0.5)
    second = _save_best(tracker, cfg, epoch=2, selection_score=0.3)

    assert first.called
    assert not second.called


def test_worse_score_does_not_overwrite_the_checkpoint(tmp_path):
    cfg = _StubConfig(tmp_path / "best.pt")
    tracker = _EpochTracker()

    _save_best(tracker, cfg, epoch=1, selection_score=0.3)
    _save_best(tracker, cfg, epoch=2, selection_score=0.4)

    saved = torch.load(cfg.best_model_path, map_location="cpu", weights_only=False)
    assert saved["epoch"] == 1
