import inspect
from types import SimpleNamespace
from unittest.mock import MagicMock

import mlflow
import pytest
from matplotlib.figure import Figure

from src.training import channel_figures, dataloader, post_training, prediction_tiles, training_loop
from src.training.layer_registry import LayerRegistry
from src.training.training_loop import _EpochTracker, TrainingLoopResult

THRESHOLD = 0.7


def _consumers():
    return [
        dataloader.TileDataset.__init__,
        dataloader.create_dataloaders,
        prediction_tiles._create_tile_prediction_figure,
        prediction_tiles.show_tile_prediction,
        prediction_tiles.show_best_predicted_tile,
        prediction_tiles.show_highest_iou_tile,
        prediction_tiles.create_prediction_tile_figures,
        channel_figures.create_representative_tiles_channel_figures,
    ]


@pytest.mark.parametrize("function", _consumers(), ids=lambda f: f.__qualname__)
def test_binary_threshold_has_no_default(function):
    parameter = inspect.signature(function).parameters["binary_threshold"]
    assert parameter.default is inspect.Parameter.empty


class _CallSpy:
    def __init__(self, real, returns):
        self._signature = inspect.signature(real)
        self._returns = returns
        self.calls = []

    def __call__(self, *args, **kwargs):
        self.calls.append(self._signature.bind(*args, **kwargs).arguments)
        return self._returns


def _spy_on(monkeypatch, module, name, returns):
    spy = _CallSpy(getattr(module, name), returns)
    monkeypatch.setattr(module, name, spy)
    return spy


def _tile_loop_config():
    return SimpleNamespace(
        targets_dir="targets", layer_registry=LayerRegistry([]), tile_size=256,
        binary_threshold=THRESHOLD, iou_threshold=0.5, loss_plot_path=None,
        representative_tiles=[{"tile_id": "t1"}], viz_interval_seconds=0.0,
    )


def test_run_training_loop_builds_config_with_binary_threshold(monkeypatch):
    built = []
    real_config_class = training_loop.TrainingLoopConfig

    def spy_config(**kwargs):
        config = real_config_class(**kwargs)
        built.append(config)
        return config

    monkeypatch.setattr(training_loop, "TrainingLoopConfig", spy_config)
    config = {"training": {"num_epochs": 0}, "model": {}}

    training_loop.run_training_loop(
        config, MagicMock(), MagicMock(), MagicMock(), None, "cpu", [], [], MagicMock(), MagicMock(),
        MagicMock(), "targets", LayerRegistry([]), 256, THRESHOLD, 0.5, None, 0.0, None, "best.pt",
        None, None, "run", 1.0, None,
    )

    assert built[0].binary_threshold == THRESHOLD


def test_best_tile_figures_receive_binary_threshold(monkeypatch):
    best = _spy_on(monkeypatch, training_loop, "show_best_predicted_tile", Figure())
    iou = _spy_on(monkeypatch, training_loop, "show_highest_iou_tile", Figure())
    tracker = _EpochTracker()
    tracker.best_tile_info_so_far = {"tile_id": "t1"}
    tracker.best_iou_tile_info_so_far = {"tile_id": "t2"}

    training_loop._log_best_tile_figures(
        tracker, MagicMock(), _tile_loop_config(), MagicMock(), MagicMock(),
    )

    assert best.calls[0]["binary_threshold"] == THRESHOLD
    assert iou.calls[0]["binary_threshold"] == THRESHOLD


def test_representative_figures_receive_binary_threshold_during_training(monkeypatch):
    predictions = _spy_on(monkeypatch, training_loop, "create_prediction_tile_figures", {"t1": Figure()})
    channels = _spy_on(monkeypatch, training_loop, "create_representative_tiles_channel_figures", {"t1": Figure()})
    monkeypatch.setattr(mlflow, "log_figure", lambda *args, **kwargs: None)

    training_loop._maybe_log_representative_tiles(
        _EpochTracker(), MagicMock(), _tile_loop_config(), epoch=1,
    )

    assert predictions.calls[0]["binary_threshold"] == THRESHOLD
    assert channels.calls[0]["binary_threshold"] == THRESHOLD


def _loop_result():
    return TrainingLoopResult(
        best_val_loss=0.1, best_val_mae=0.1, best_val_iou=0.5, metrics_history={},
        best_tile_info_so_far={"tile_id": "t1"}, best_iou_tile_info_so_far={"tile_id": "t2"},
        best_tile_loss_so_far=0.1, best_iou_so_far=0.5, best_iou_tile_loss_so_far=0.1,
        last_epoch=1, stop_reason="done",
    )


def test_post_training_figures_receive_binary_threshold(monkeypatch):
    monkeypatch.setattr(post_training, "create_training_plots", lambda *args, **kwargs: {})
    monkeypatch.setattr(mlflow, "log_figure", lambda *args, **kwargs: None)
    best = _spy_on(monkeypatch, post_training, "show_best_predicted_tile", Figure())
    iou = _spy_on(monkeypatch, post_training, "show_highest_iou_tile", Figure())
    predictions = _spy_on(monkeypatch, post_training, "create_prediction_tile_figures", {"t1": Figure()})
    channels = _spy_on(monkeypatch, post_training, "create_representative_tiles_channel_figures", {"t1": Figure()})

    post_training.run_post_training_visualization(
        config={"visualization": {"prediction_tiles_fallback_n": 1}}, model=MagicMock(), result=_loop_result(),
        targets_dir="targets", layer_registry=LayerRegistry([]), device="cpu", tile_size=256,
        iou_threshold=0.5, binary_threshold=THRESHOLD, all_tiles=[{"tile_id": "t1"}], path_key="dev",
        loss_plot_path=None, loss_plot_options={}, elapsed_seconds=1.0,
    )

    for spy in (best, iou, predictions, channels):
        assert spy.calls[0]["binary_threshold"] == THRESHOLD
