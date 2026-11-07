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
