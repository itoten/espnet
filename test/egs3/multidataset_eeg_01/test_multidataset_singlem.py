"""The pooled SingLEM recipe and the dataset packages it lists."""

import importlib
from pathlib import Path

import pytest

from espnet3.utils.config_utils import load_config_with_defaults

RECIPE = Path(__file__).parents[3] / "egs3/multidataset_eeg_01/singlem"
BIDS_RECIPES = (
    "getzmann2024",
    "wang2022",
    "eegmmidb",
    "boas",
    "wei2024",
    "pavlov2022",
    "iwama2023",
    "hinss2023",
)
SIXTY_HZ = ("eegmmidb", "wei2024")


def test_pools_the_same_packages_for_both_splits():
    config = load_config_with_defaults(
        str(RECIPE / "conf/training.yaml"), resolve=False
    )
    listed = {
        split: [entry["data_src"] for entry in config["dataset"][split]]
        for split in ("train", "valid")
    }
    expected = [f"egs3.{name}.singlem.dataset" for name in ("openbmi", *BIDS_RECIPES)]
    assert listed["train"] == listed["valid"] == expected
    for split in ("train", "valid"):
        for entry in config["dataset"][split]:
            assert entry["data_src_args"]["split"] == split


@pytest.mark.parametrize("name", BIDS_RECIPES)
def test_dataset_package(name, monkeypatch):
    pytest.importorskip("omniio")
    module = importlib.import_module(f"egs3.{name}.singlem.dataset")
    cfg = module.DatasetBuilder.cfg
    assert cfg["corpus"] == name
    assert module.Dataset.cfg is cfg
    assert module.DatasetBuilder.recipe_root.parts[-2:] == (name, "singlem")
    assert cfg["line_freq_hz"] == (60.0 if name in SIXTY_HZ else 50.0)
    monkeypatch.delenv(cfg["source_env_var"], raising=False)
    source = cfg.get("openneuro_id") or cfg["source_url"]
    with pytest.raises(FileNotFoundError, match=source):
        module.DatasetBuilder().prepare_source()
