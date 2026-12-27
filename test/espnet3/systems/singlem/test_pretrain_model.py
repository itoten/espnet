"""Tests for the SingLEM pretraining model: tokens, mask and loss."""

import pytest
import torch

from espnet3.systems.singlem.src.model import Config
from espnet3.systems.singlem.src.pretrain_model import (
    SingLEMPretrainModel,
    build_singlem_config,
)

# A small network keeps the tests fast; the token geometry is the paper's.
_SMALL = {"n_layers": 1, "emb_n_layers": 1}
_WINDOW = 15 * 96 + 128  # 16 tokens


def _model(**kwargs):
    return SingLEMPretrainModel(singlem_config=_SMALL, **kwargs)


def test_config_overrides_leave_the_class_defaults():
    config = build_singlem_config({"n_layers": 2})
    assert config.n_layers == 2
    assert Config.n_layers == 12


def test_unknown_config_field_is_rejected():
    with pytest.raises(ValueError, match="Unknown"):
        build_singlem_config({"no_such_field": 1})


def test_tokenize_cuts_overlapping_tokens():
    model = _model()
    eeg = torch.arange(_WINDOW, dtype=torch.float32).repeat(2, 1)
    tokens = model.tokenize(eeg)
    assert tokens.shape == (2, 16, 128)
    # Token i starts at i * 96 and adjacent tokens share 32 samples.
    assert tokens[0, 1, 0].item() == 96
    assert torch.equal(tokens[0, 0, 96:], tokens[0, 1, :32])


def test_tokenize_accepts_one_channel_last():
    model = _model()
    assert model.tokenize(torch.zeros(3, _WINDOW, 1)).shape == (3, 16, 128)


def test_tokenize_rejects_too_many_tokens():
    model = _model()
    with pytest.raises(ValueError, match="max_seq_len"):
        model.tokenize(torch.zeros(1, _WINDOW + 96))


def test_band_mask_keeps_13_to_50_hz():
    model = _model()
    t = torch.arange(128) / 128.0
    inside = torch.sin(2 * torch.pi * 20 * t)
    outside = torch.sin(2 * torch.pi * 5 * t) + torch.sin(2 * torch.pi * 60 * t)
    assert torch.allclose(model.extract_band(inside), inside, atol=1e-5)
    assert model.extract_band(outside).abs().max() < 1e-5


def test_forward_returns_loss_stats_and_weight():
    torch.manual_seed(0)
    model = _model()
    eeg = 0.2 * torch.randn(4, _WINDOW)
    loss, stats, weight = model(eeg, torch.full((4,), _WINDOW))
    assert loss.dim() == 0 and torch.isfinite(loss)
    assert set(stats) == {"loss", "masked", "unmasked", "band"}
    assert weight.item() == 4
    expected = stats["masked"] + stats["unmasked"] + stats["band"]
    assert torch.allclose(stats["loss"], expected)
    loss.backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


def test_loss_weights_scale_each_term():
    model = _model(masked_weight=2.0, unmasked_weight=0.0, band_weight=0.5)
    tokens = torch.randn(2, 16, 128)
    recons = torch.zeros_like(tokens)
    mask_idx = torch.tensor([[0, 1], [2, 3]])
    losses = model.compute_losses(tokens, recons, mask_idx)
    expected = 2.0 * losses["masked"] + 0.5 * losses["band"]
    assert torch.allclose(losses["loss"], expected)


def test_masked_and_unmasked_terms_split_the_tokens():
    model = _model()
    tokens = torch.zeros(1, 4, 128)
    recons = torch.zeros(1, 4, 128)
    recons[0, 0] = 0.5  # only token 0 is wrong, and it is masked
    losses = model.compute_losses(tokens, recons, torch.tensor([[0]]))
    # Huber with delta 1 on an error of 0.5: 0.5 * 0.5**2.
    assert losses["masked"].item() == pytest.approx(0.125)
    assert losses["unmasked"].item() == 0.0


def test_mixed_window_lengths_are_rejected():
    model = _model()
    with pytest.raises(ValueError, match="one length"):
        model(torch.zeros(2, _WINDOW), torch.tensor([_WINDOW, _WINDOW - 1]))


def test_huber_reduction_sum_is_token_len_times_the_mean():
    tokens, recons = torch.randn(2, 4, 128), torch.zeros(2, 4, 128)
    mask_idx = torch.tensor([[0, 1], [2, 3]])
    mean = _model().compute_losses(tokens, recons, mask_idx)
    total = _model(huber_reduction="sum").compute_losses(tokens, recons, mask_idx)
    for name in ("masked", "unmasked"):
        assert total[name].item() == pytest.approx(128 * mean[name].item(), rel=1e-4)
    assert total["band"].item() == pytest.approx(mean["band"].item())
    with pytest.raises(ValueError, match="huber_reduction"):
        _model(huber_reduction="max")
