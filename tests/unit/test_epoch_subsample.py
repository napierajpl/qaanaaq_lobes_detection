from src.training.training_loop import _build_epoch_train_loader


def _tiles(count: int) -> list[dict]:
    return [{"tile_id": f"tile_{i:04d}"} for i in range(count)]


def _recording_loader():
    seen: list[list[str]] = []

    def create_dataloaders_fn(epoch_tiles, val_tiles):
        seen.append([t["tile_id"] for t in epoch_tiles])
        return None, None

    return seen, create_dataloaders_fn


def test_same_seed_and_epoch_draw_the_same_tiles():
    seen, fn = _recording_loader()
    _build_epoch_train_loader(_tiles(50), [], 0.5, epoch=3, seed=42, create_dataloaders_fn=fn)
    _build_epoch_train_loader(_tiles(50), [], 0.5, epoch=3, seed=42, create_dataloaders_fn=fn)
    assert seen[0] == seen[1]


def test_different_training_seed_draws_different_tiles():
    seen, fn = _recording_loader()
    _build_epoch_train_loader(_tiles(50), [], 0.5, epoch=3, seed=1, create_dataloaders_fn=fn)
    _build_epoch_train_loader(_tiles(50), [], 0.5, epoch=3, seed=2, create_dataloaders_fn=fn)
    assert seen[0] != seen[1]


def test_subsample_size_matches_ratio():
    seen, fn = _recording_loader()
    _build_epoch_train_loader(_tiles(40), [], 0.25, epoch=1, seed=42, create_dataloaders_fn=fn)
    assert len(seen[0]) == 10
    assert len(set(seen[0])) == 10
