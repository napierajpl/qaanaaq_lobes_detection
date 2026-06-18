import pytest

from src.training.training_loop import _compute_selection_score, _update_early_stopping
from src.training.training_loop import _EpochTracker


def test_compute_selection_score_val_loss_mode():
    m = {"val_loss": 0.5, "val_iou": 0.3}
    assert _compute_selection_score(m, "val_loss", 1.0, 1.0) == pytest.approx(0.5)


def test_compute_selection_score_composite():
    m = {"val_loss": 0.5, "val_iou": 0.3}
    s = _compute_selection_score(m, "composite", 1.0, 1.0)
    assert s == pytest.approx(0.5 - 0.3)


def test_early_stopping_resets_on_composite_improvement():
    t = _EpochTracker()
    t.best_early_stop_score = 0.25
    t.early_stopping_counter = 5
    stopped = _update_early_stopping(
        t, 0.20, patience=10, min_delta=0.0, epoch=3, score_label="val_selection_score",
    )
    assert not stopped
    assert t.early_stopping_counter == 0
    assert t.best_early_stop_score == pytest.approx(0.20)
