import yaml

from src.utils.experiment_config import deep_merge, load_experiment_config


def test_deep_merge_overrides_nested_keys_and_keeps_siblings():
    base = {"data": {"tile_size": 512, "augmentation": True}, "model": {"dropout": 0.2}}
    merged = deep_merge(base, {"data": {"augmentation": False}})
    assert merged == {"data": {"tile_size": 512, "augmentation": False}, "model": {"dropout": 0.2}}
    assert base["data"]["augmentation"] is True


def test_load_experiment_config_merges_over_base_and_drops_run_keys(tmp_path):
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "training_config.yaml").write_text(
        yaml.safe_dump({"data": {"tile_size": 512}, "training": {"learning_rate": 1e-4}}),
        encoding="utf-8",
    )
    experiment = tmp_path / "exp.yaml"
    experiment.write_text(
        yaml.safe_dump({"experiment_name": "x", "mode": "dev", "training": {"learning_rate": 2.5e-5}}),
        encoding="utf-8",
    )
    merged = load_experiment_config(tmp_path, experiment)
    assert merged["training"]["learning_rate"] == 2.5e-5
    assert merged["data"]["tile_size"] == 512
    assert "experiment_name" not in merged and "mode" not in merged


def test_experiment_yaml_can_select_another_tile_list_without_touching_other_paths(tmp_path):
    configs = tmp_path / "configs"
    configs.mkdir()
    base_paths = {
        "production_512": {
            "filtered_tiles": "data/processed/tiles/train_512/filtered_tiles.json",
            "targets_dir": "data/processed/tiles/train_512/targets",
            "models_dir": "data/models/production",
            "layer_dirs": {"rgb": "data/processed/tiles/train_512/rgb"},
        }
    }
    (configs / "training_config.yaml").write_text(
        yaml.safe_dump({"paths": base_paths}), encoding="utf-8"
    )
    experiment = tmp_path / "exp.yaml"
    experiment.write_text(
        yaml.safe_dump({"paths": {"production_512": {
            "filtered_tiles": "data/processed/tiles/train_512/filtered_tiles_v2.json"}}}),
        encoding="utf-8",
    )
    merged = load_experiment_config(tmp_path, experiment)
    prod = merged["paths"]["production_512"]
    assert prod["filtered_tiles"].endswith("filtered_tiles_v2.json")
    assert prod["targets_dir"] == base_paths["production_512"]["targets_dir"]
    assert prod["layer_dirs"] == base_paths["production_512"]["layer_dirs"]
