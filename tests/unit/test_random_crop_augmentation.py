import torch

from src.training.dataloader import _apply_random_crop, _apply_train_augmentation


def _sample(size=16):
    features = torch.arange(2 * size * size, dtype=torch.float32).reshape(2, size, size)
    target = features[:1].clone()
    return features, target


def test_crop_has_requested_size_and_keeps_features_aligned_with_target():
    features, target = _sample()
    for _ in range(10):
        f, t = _apply_random_crop(features, target, crop_px=12)
        assert f.shape == (2, 12, 12)
        assert t.shape == (1, 12, 12)
        assert torch.equal(f[:1], t)


def test_crop_is_a_contiguous_window_of_the_source():
    features, target = _sample()
    f, _ = _apply_random_crop(features, target, crop_px=12)
    top_left = f[0, 0, 0].item()
    row, col = divmod(int(top_left), 16)
    assert torch.equal(f, features[:, row:row + 12, col:col + 12])


def test_crop_offsets_vary_between_calls():
    features, target = _sample()
    corners = {_apply_random_crop(features, target, crop_px=12)[0][0, 0, 0].item() for _ in range(30)}
    assert len(corners) > 1


def test_crop_equal_to_tile_size_is_identity():
    features, target = _sample()
    f, t = _apply_random_crop(features, target, crop_px=16)
    assert torch.equal(f, features) and torch.equal(t, target)


def test_train_augmentation_applies_crop_from_config():
    features, target = _sample()
    cfg = {"geometric": False, "color": False, "random_crop_px": 12}
    f, t = _apply_train_augmentation(features, target, cfg)
    assert f.shape == (2, 12, 12) and t.shape == (1, 12, 12)
