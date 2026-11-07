import torch

from src.training.dataloader import _apply_geometric_augmentation, _apply_train_augmentation


def _sample():
    features = torch.arange(2 * 4 * 4, dtype=torch.float32).reshape(2, 4, 4)
    target = torch.arange(4 * 4, dtype=torch.float32).reshape(1, 4, 4)
    return features, target


def _rotations(x):
    return [torch.rot90(x, k, dims=[1, 2]) for k in range(4)]


def _flips(x):
    out = []
    for h in (False, True):
        for v in (False, True):
            y = x
            if h:
                y = torch.flip(y, dims=[2])
            if v:
                y = torch.flip(y, dims=[1])
            out.append(y)
    return out


def _is_one_of(x, candidates):
    return any(torch.equal(x, c) for c in candidates)


def test_rot90_only_never_flips():
    features, target = _sample()
    for _ in range(20):
        f, t = _apply_geometric_augmentation(features, target, rot90=True, flips=False)
        assert _is_one_of(f, _rotations(features))
        assert _is_one_of(t, _rotations(target))


def test_flips_only_never_rotates():
    features, target = _sample()
    for _ in range(20):
        f, t = _apply_geometric_augmentation(features, target, rot90=False, flips=True)
        assert _is_one_of(f, _flips(features))
        assert _is_one_of(t, _flips(target))


def test_features_and_target_get_the_same_transform():
    features, target = _sample()
    for _ in range(20):
        f, t = _apply_geometric_augmentation(features, target)
        assert torch.equal(f[0], t[0])


def test_train_augmentation_reads_rot90_and_flips_switches():
    features, target = _sample()
    cfg = {"geometric": True, "geometric_rot90": False, "geometric_flips": True, "color": False}
    for _ in range(20):
        f, _t = _apply_train_augmentation(features, target, cfg)
        assert _is_one_of(f, _flips(features))
