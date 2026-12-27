"""Resting-state EEG before and after cognitive activity as SingLEM token sequences."""

from pathlib import Path

from espnet3.systems.singlem.src.bids import BidsSingLEMBuilder, BidsSingLEMDataset
from espnet3.utils.config_utils import load_config_with_defaults

__all__ = ["Dataset", "DatasetBuilder"]

_CONFIG = Path(__file__).with_name("config.yaml")
_CFG = load_config_with_defaults(str(_CONFIG), resolve=False)["builder"]
_RECIPE_ROOT = Path(__file__).resolve().parents[1]


class DatasetBuilder(BidsSingLEMBuilder):
    """Builder of the Resting-state EEG before and after cognitive activity sequences."""

    cfg = _CFG
    recipe_root = _RECIPE_ROOT


class Dataset(BidsSingLEMDataset):
    """Sequences of the Resting-state EEG before and after cognitive activity."""

    cfg = _CFG
    recipe_root = _RECIPE_ROOT
