"""Tests for LayerWeightLogger."""

import math

import torch
from torch import nn

from espnet2.asr.frontend.espnet_ssl import Featureizer
from espnet3.components.callbacks.layer_weights import LayerWeightLogger


class _Module(nn.Module):
    """Stands in for a LightningModule: records what is logged."""

    def __init__(self, featurizer=True):
        super().__init__()
        self.model = nn.Module()
        if featurizer:
            self.model.featurizer = Featureizer(4)
        self.logged = {}

    def log_dict(self, metrics, **kwargs):
        self.logged.update(metrics)


class _Trainer:
    is_global_zero = True
    current_epoch = 2


def test_equal_weights_have_entropy_one():
    module = _Module()
    LayerWeightLogger().on_train_epoch_end(_Trainer(), module)
    for i in range(4):
        assert float(module.logged[f"layer_weights/featurizer/{i}"]) == 0.25
    assert float(module.logged["layer_weights/featurizer/entropy"]) == 1.0
    assert float(module.logged["layer_weights/featurizer/max"]) == 0.25


def test_weights_are_the_softmax_of_the_logits():
    module = _Module()
    with torch.no_grad():
        module.model.featurizer.weights.copy_(torch.tensor([0.0, 1.0, 2.0, 3.0]))
    LayerWeightLogger().on_train_epoch_end(_Trainer(), module)
    expected = torch.softmax(torch.tensor([0.0, 1.0, 2.0, 3.0]), -1)
    for i in range(4):
        assert math.isclose(
            float(module.logged[f"layer_weights/featurizer/{i}"]),
            float(expected[i]),
            rel_tol=1e-6,
        )
    entropy = float(-(expected * expected.log()).sum()) / math.log(4)
    assert math.isclose(
        float(module.logged["layer_weights/featurizer/entropy"]), entropy, rel_tol=1e-6
    )


def test_no_featurizer_logs_nothing():
    module = _Module(featurizer=False)
    LayerWeightLogger().on_train_epoch_end(_Trainer(), module)
    assert module.logged == {}
