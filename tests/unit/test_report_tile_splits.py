import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "report_tile_splits", ROOT / "scripts" / "report_tile_splits.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_split_file_name_defaults_to_strategy_and_settings():
    script = _load_script()
    report = {"strategy": "spatial_blocks", "block_tiles": 6, "random_seed": 42}
    assert script.split_file_name(report, None) == "spatial_blocks_b6_s42.json"
    assert script.split_file_name({"strategy": "random"}, None) == "random.json"


def test_split_file_name_uses_explicit_name_when_given():
    script = _load_script()
    report = {"strategy": "spatial_blocks", "block_tiles": 6, "random_seed": 42}
    assert script.split_file_name(report, "spatial_blocks_b6_s42_v2tiles") == "spatial_blocks_b6_s42_v2tiles.json"
