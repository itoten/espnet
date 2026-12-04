"""Tests for GradNormLogger."""

import lightning.pytorch as pl
import torch
from torch import nn

from espnet3.components.callbacks.grad_norm import GradNormLogger


class _Recorder:
    """Stands in for a LightningModule: records what is logged."""

    def __init__(self):
        self.logged = {}

    def log(self, name, value, **kwargs):
        self.logged[name] = value


class _Trainer:
    def __init__(self, clip):
        self.gradient_clip_val = clip


def _model_with_grads():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 3), nn.ReLU(), nn.Linear(3, 2))
    model(torch.randn(5, 4)).pow(2).sum().backward()
    return model


def test_grad_norm_matches_clip_grad_norm():
    model = _model_with_grads()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    recorder = _Recorder()

    GradNormLogger().on_before_optimizer_step(_Trainer(1.0), recorder, optimizer)

    expected = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"))
    assert torch.allclose(recorder.logged["train/grad_norm"], expected)


def test_grad_clipped_flags_a_norm_above_the_limit():
    model = _model_with_grads()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf")))

    below, above = _Recorder(), _Recorder()
    GradNormLogger().on_before_optimizer_step(_Trainer(norm * 2), below, optimizer)
    GradNormLogger().on_before_optimizer_step(_Trainer(norm / 2), above, optimizer)

    assert float(below.logged["train/grad_clipped"]) == 0.0
    assert float(above.logged["train/grad_clipped"]) == 1.0


def test_no_clip_logs_only_the_norm():
    model = _model_with_grads()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    recorder = _Recorder()

    GradNormLogger().on_before_optimizer_step(_Trainer(None), recorder, optimizer)

    assert set(recorder.logged) == {"train/grad_norm"}


def test_parameters_without_gradients_are_skipped():
    model = _model_with_grads()
    frozen = nn.Parameter(torch.ones(3))
    optimizer = torch.optim.SGD([*model.parameters(), frozen], lr=0.1)
    recorder = _Recorder()

    GradNormLogger().on_before_optimizer_step(_Trainer(1.0), recorder, optimizer)

    expected = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"))
    assert torch.allclose(recorder.logged["train/grad_norm"], expected)


class _Tiny(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(4, 1)
        self.norms = []

    def training_step(self, batch, batch_idx):
        return self.layer(batch).pow(2).mean()

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.1)

    def on_before_optimizer_step(self, optimizer):
        # Called after the callbacks' hook: the norm is already logged, and
        # the gradients are not clipped yet.
        self.norms.append(
            (
                float(self.trainer.callback_metrics["train/grad_norm"]),
                float(torch.nn.utils.clip_grad_norm_(self.parameters(), float("inf"))),
            )
        )


def test_logs_in_a_trainer_before_clipping(tmp_path):
    model = _Tiny()
    data = torch.utils.data.DataLoader(torch.randn(8, 4) * 100, batch_size=4)
    trainer = pl.Trainer(
        max_steps=2,
        gradient_clip_val=0.01,
        callbacks=[GradNormLogger()],
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=tmp_path,
        accelerator="cpu",
    )
    trainer.fit(model, data)

    assert len(model.norms) == 2
    for logged, actual in model.norms:
        assert abs(logged - actual) < 1e-4 * max(1.0, actual)
        assert actual > 0.01  # the norm before clipping
    assert float(trainer.callback_metrics["train/grad_clipped"]) == 1.0
