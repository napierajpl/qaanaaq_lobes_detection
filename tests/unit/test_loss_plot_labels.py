from pathlib import Path

from src.training.loss_plots import _build_loss_plot_info_lines
from src.training.mlflow_run_context import build_loss_plot_options
from src.training.training_loop import (
    _EpochTracker,
    _update_early_stopping,
    no_learning_stop_reason,
    overfit_gap_stop_reason,
)
from src.utils.mlflow_plot_utils import build_config_extra_lines, rgb_channel_label


def test_full_rgb_keeps_the_layer_name():
    assert rgb_channel_label(None, bands=3) == "rgb"
    assert rgb_channel_label([0, 1, 2], bands=3) == "rgb"


def test_single_green_band_is_not_labelled_rgb():
    assert rgb_channel_label([1], bands=1) == "green"


def test_plot_options_list_green_instead_of_rgb():
    config = {
        "model": {"architecture": "unet", "dropout": 0.2, "decoder_dropout": 0.0},
        "training": {"batch_size": 4, "num_epochs": 100, "learning_rate": 5e-5, "loss_function": "bce"},
        "data": {"tile_size": 512, "train_split": 0.7, "augmentation": False, "background_ratio": 0.0},
        "target_mode": "binary",
        "layers": {
            "rgb": {"enabled": True, "bands": 1, "band_indices": [1]},
            "segmentation": {"enabled": False},
        },
    }
    lines = build_loss_plot_options(config, 10, 4, 20, 0.0)["config_extra_lines"]
    assert "  + green" in lines
    assert "  + rgb" not in lines


def test_mlflow_params_list_green_when_only_band_1_is_stored(tmp_path: Path):
    (tmp_path / "layers.rgb.enabled").write_text("True", encoding="utf-8")
    (tmp_path / "layers.rgb.bands").write_text("1", encoding="utf-8")
    (tmp_path / "layers.rgb.band_indices").write_text("[1]", encoding="utf-8")
    (tmp_path / "layers.segmentation.enabled").write_text("false", encoding="utf-8")
    lines = build_config_extra_lines(tmp_path)
    assert "  + green" in lines
    assert "  + rgb" not in lines


def test_stop_cause_is_added_to_the_left_hand_text():
    lines = _build_loss_plot_info_lines(
        20, [0], 0.0, None, None, None, None, None,
        stop_reason="overfit gap 45% > 40% at epoch 25",
    )
    assert lines[0] == "stop: overfit gap 45% > 40% at epoch 25"


def test_no_learning_stop_fires_when_iou_stays_near_zero():
    reason = no_learning_stop_reason(0.04, epoch=30, stop_epoch=30, min_iou=0.05)
    assert reason == "no learning: best val IoU 0.040 < 0.050 at epoch 30"
    assert no_learning_stop_reason(0.05, epoch=30, stop_epoch=30, min_iou=0.05) is None
    assert no_learning_stop_reason(0.01, epoch=29, stop_epoch=30, min_iou=0.05) is None
    assert no_learning_stop_reason(0.01, epoch=40, stop_epoch=None, min_iou=0.05) is None


def test_overfit_gap_reason_names_the_threshold():
    reason = overfit_gap_stop_reason(0.20, 0.29, 0.40, epoch=25)
    assert reason == "overfit gap 45% > 40% at epoch 25"
    assert overfit_gap_stop_reason(0.20, 0.22, 0.40, epoch=25) is None


def test_patience_stop_records_the_cause():
    tracker = _EpochTracker()
    tracker.best_early_stop_score = 0.1
    tracker.early_stopping_counter = 1
    stopped = _update_early_stopping(
        tracker, 0.2, patience=2, min_delta=0.0, epoch=9, score_label="val_selection_score",
    )
    assert stopped
    assert tracker.stop_reason == "patience 2 on val_selection_score at epoch 9"


def test_unfreeze_mark_is_absent_until_that_epoch():
    import matplotlib.pyplot as plt

    from src.training.loss_plots import plot_loss

    early = plot_loss(
        [1, 2, 3, 4, 5], [0.5] * 5, [0.4] * 5,
        freeze_encoder=True, unfreeze_after_epoch=10,
    )
    ax = early.axes[0]
    assert not any(text.get_text() == "unfreeze" for text in ax.texts)
    assert ax.get_xlim()[1] == 5
    plt.close(early)

    reached = plot_loss(
        list(range(1, 11)), [0.5] * 10, [0.4] * 10,
        freeze_encoder=True, unfreeze_after_epoch=10,
    )
    ax = reached.axes[0]
    assert any(text.get_text() == "unfreeze" for text in ax.texts)
    assert ax.get_xlim()[1] == 10
    plt.close(reached)
