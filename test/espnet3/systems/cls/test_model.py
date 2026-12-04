"""Tests for the cls classifier."""

import numpy as np
import pytest
import torch
from torch import nn

from espnet3.systems.cls.src.model import (
    ClassificationHead,
    ClsModel,
    MultiLayerFeatureHead,
    PointwiseConvHead,
    WaveformNormalize,
)

# ===============================================================
# Test Case Summary
# ===============================================================
#
# WaveformNormalize
# | Test Name                                   | Description                  |
# |---------------------------------------------|------------------------------|
# | test_normalize_matches_the_collected_statistics | The mean and deviation   |
# |                          | come from what collect_stats wrote.             |
# | test_normalize_standardises_the_waveform    | Output has zero mean and     |
# |                                             | unit deviation.              |
# | test_normalize_does_not_allocate_a_length_square | A waveform is too long  |
# |                          | for GlobalMVN's padding mask.                   |
#
# ClassificationHead
# | Test Name                                   | Description                  |
# |---------------------------------------------|------------------------------|
# | test_head_maps_pooled_vector_to_logits      | Output width is the class    |
# |                                             | count.                       |
# | test_head_stacks_the_requested_blocks       | num_layers controls the      |
# |                                             | hidden block count.          |
# | test_head_rejects_zero_layers               | A head needs one block.      |
#
# ClsModel
# | Test Name                                   | Description                  |
# |---------------------------------------------|------------------------------|
# | test_forward_returns_the_espnet3_triple     | (loss, stats, weight), with  |
# |                          | a differentiable loss and detached stats.       |
# | test_pools_only_the_frames_the_frontend_reports | A shorter waveform  |
# |                          | pools over fewer frames, not over padding.      |
# | test_frontend_starts_in_train_mode          | from_pretrained returns eval |
# |                          | mode, and Lightning does not correct it.         |
# | test_compute_logits_maps_waveforms_to_classes | Inference entry point. |
# | test_class_weights_reach_the_loss           | Weighting a class changes    |
# |                                             | the loss.                    |
# | test_class_weights_can_come_from_a_file     | A path is read by the model, |
# |                          | since prepare_labels writes it after config load.|
# | test_rejects_mismatched_class_weights       | A wrong weight count is an   |
# |                                             | error.                       |
# | test_label_smoothing_matches_espnet2        | Same loss as ESPnet2's        |
# |                          | nn.CrossEntropyLoss(label_smoothing=lsm_weight).|
# | test_rejects_bad_label_smoothing            | Outside [0, 1) is an error.  |
# | test_rejects_multi_label_batches            | The model is single-label.   |
# | test_rejects_a_label_outside_the_classes    | <unk> or a negative index    |
# |                          | fails with a clear error before the forward.    |
# | test_collect_feats_exposes_the_waveform     | collect_stats measures the   |
# |                                             | waveform it returns.         |

FRAME_SIZE = 16
SAMPLES_PER_FRAME = 320


class FakeFrontend(nn.Module):
    """Stands in for a frontend: one frame per 320 samples."""

    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(1, FRAME_SIZE)
        self.seen = {}

    def output_size(self):
        return FRAME_SIZE

    def forward(self, speech, speech_lengths):
        frame_lengths = torch.div(
            speech_lengths, SAMPLES_PER_FRAME, rounding_mode="floor"
        )
        frames = speech[:, : int(frame_lengths.max()) * SAMPLES_PER_FRAME]
        frames = frames.reshape(speech.size(0), -1, SAMPLES_PER_FRAME).mean(-1)
        self.seen["frame_lengths"] = frame_lengths
        return self.projection(frames.unsqueeze(-1)), frame_lengths


def _batch(batch_size=3, samples=16000):
    return {
        "speech": torch.randn(batch_size, samples),
        "speech_lengths": torch.full((batch_size,), samples, dtype=torch.long),
        "label": torch.arange(batch_size).unsqueeze(-1) % 7,
        "label_lengths": torch.ones(batch_size, dtype=torch.long),
    }


def _model(**kwargs):
    kwargs.setdefault("num_classes", 7)
    kwargs.setdefault("head_size", 8)
    return ClsModel(FakeFrontend(), **kwargs)


def _stats_file(tmp_path, values):
    """Write the statistics collect_stats produces for one waveform set."""
    path = tmp_path / "feats_stats.npz"
    array = np.asarray(values, dtype=np.float64)
    np.savez(
        path,
        count=np.array(array.size),
        sum=np.array(array.sum()),
        sum_square=np.array((array**2).sum()),
    )
    return path


def test_normalize_matches_the_collected_statistics(tmp_path):
    values = np.array([1.0, 2.0, 3.0, 4.0])
    normalize = WaveformNormalize(_stats_file(tmp_path, values), eps=0.0)

    assert float(normalize.mean) == pytest.approx(values.mean())
    assert float(normalize.std) == pytest.approx(values.std())


def test_normalize_standardises_the_waveform(tmp_path):
    values = np.array([1.0, 2.0, 3.0, 4.0])
    normalize = WaveformNormalize(_stats_file(tmp_path, values), eps=0.0)

    speech = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    output, lengths = normalize(speech, torch.tensor([4]))

    assert float(output.mean()) == pytest.approx(0.0, abs=1e-6)
    assert float(output.std(unbiased=False)) == pytest.approx(1.0, abs=1e-5)
    assert lengths.tolist() == [4]


def test_normalize_does_not_allocate_a_length_square(tmp_path):
    """A waveform is too long for a padding mask.

    GlobalMVN masks padding with a (T, T) matrix, which 144000 samples cannot
    afford: it would ask for 20 GB.
    """
    normalize = WaveformNormalize(_stats_file(tmp_path, np.random.randn(1000)))

    output, _ = normalize(torch.randn(2, 144000), torch.tensor([144000, 70000]))

    assert output.shape == (2, 144000)


def test_head_maps_pooled_vector_to_logits():
    head = ClassificationHead(32, 8, 7)
    assert head(torch.randn(2, 32)).shape == (2, 7)


def test_head_stacks_the_requested_blocks():
    assert len(ClassificationHead(32, 8, 7, num_layers=3).blocks) == 3


def test_head_rejects_zero_layers():
    with pytest.raises(ValueError, match="at least 1"):
        ClassificationHead(32, 8, 7, num_layers=0)


def test_forward_returns_the_espnet3_triple():
    model = _model()
    loss, stats, weight = model(**_batch())

    assert loss.ndim == 0 and loss.requires_grad
    assert set(stats) == {"loss", "acc"}
    assert not any(value.requires_grad for value in stats.values())
    assert float(weight) == 3.0


def test_pools_only_the_frames_the_frontend_reports():
    """A short utterance batched with a long one gets the same logits alone."""
    model = _model().eval()
    speech = torch.randn(2, 16000)
    lengths = torch.tensor([16000, 8000])

    with torch.no_grad():
        batched = model.compute_logits(speech, lengths)[1]
        alone = model.compute_logits(speech[1:, :8000], lengths[1:])[0]

    assert torch.allclose(batched, alone, atol=1e-6)


def test_frontend_starts_in_train_mode():
    """The frontend must not start in eval mode.

    Lightning never switches modes at fit start, and from_pretrained hands back
    an encoder in eval mode, so its dropout would stay off for the whole run.
    """
    frontend = FakeFrontend()
    frontend.eval()

    model = ClsModel(frontend, num_classes=7, head_size=8)

    assert model.training
    assert model.frontend.training


def test_compute_logits_maps_waveforms_to_classes():
    model = _model()
    batch = _batch(batch_size=2)

    logits = model.compute_logits(batch["speech"], batch["speech_lengths"])

    assert logits.shape == (2, 7)


def test_class_weights_reach_the_loss():
    """Two classes are needed: weighting one class alone cancels in the mean."""
    batch = _batch(batch_size=2)
    batch["label"] = torch.tensor([[0], [1]])

    torch.manual_seed(0)
    flat, _, _ = _model(class_weights=[1.0] * 7)(**batch)
    torch.manual_seed(0)
    leaning, _, _ = _model(class_weights=[5.0] + [1.0] * 6)(**batch)

    assert not torch.isclose(flat, leaning)


def test_class_weights_can_come_from_a_file(tmp_path):
    """The model reads the path itself.

    prepare_labels writes the file after the config is loaded.
    """
    weights_file = tmp_path / "class_weights"
    weights_file.write_text("1.5\n0.5\n2.0\n")

    model = _model(num_classes=3, class_weights=weights_file)

    assert model.class_weights.tolist() == [1.5, 0.5, 2.0]


def test_rejects_mismatched_class_weights():
    with pytest.raises(ValueError, match="holds 3 values"):
        _model(class_weights=[1.0, 1.0, 1.0])


def test_label_smoothing_matches_espnet2():
    """The loss is ESPnet2's classification loss with ``lsm_weight``."""
    batch = _batch(batch_size=3)
    batch["label"] = torch.tensor([[0], [3], [6]])
    torch.manual_seed(0)
    model = _model(label_smoothing=0.1)
    model.eval()
    loss, _, _ = model(**batch)
    logits = model.compute_logits(batch["speech"], batch["speech_lengths"])
    expected = torch.nn.CrossEntropyLoss(
        weight=model.class_weights, label_smoothing=0.1
    )(logits, batch["label"][:, 0])
    assert torch.isclose(loss, expected)
    plain = torch.nn.functional.cross_entropy(logits, batch["label"][:, 0])
    assert not torch.isclose(loss, plain)


@pytest.mark.parametrize("value", [-0.1, 1.0])
def test_rejects_bad_label_smoothing(value):
    with pytest.raises(ValueError, match="label_smoothing"):
        _model(label_smoothing=value)


def test_rejects_multi_label_batches():
    model = _model()
    batch = _batch(batch_size=2)
    batch["label_lengths"] = torch.tensor([1, 2])

    with pytest.raises(ValueError, match="single-label"):
        model(**batch)


def test_collect_feats_exposes_the_waveform():
    model = _model()
    batch = _batch()

    feats = model.collect_feats(**batch)

    assert torch.equal(feats["feats"], batch["speech"])
    assert torch.equal(feats["feats_lengths"], batch["speech_lengths"])


@pytest.mark.parametrize("bad", [7, -1])
def test_rejects_a_label_outside_the_classes(bad):
    """<unk> (index num_classes) must fail clearly, not as a CUDA assert."""
    batch = _batch()
    batch["label"][1, 0] = bad

    with pytest.raises(ValueError, match="7 classes"):
        _model()(**batch)


def test_pointwise_conv_head_maps_frames_to_logits():
    head = PointwiseConvHead(4, 7, hidden_size=8)
    logits = head(torch.randn(2, 10, 4), torch.tensor([10, 6]))
    assert logits.shape == (2, 7)


def test_pointwise_conv_head_averages_only_the_valid_frames():
    head = PointwiseConvHead(4, 7, hidden_size=8).eval()
    frames = torch.randn(2, 10, 4)
    lengths = torch.tensor([10, 6])
    with torch.no_grad():
        batched = head(frames, lengths)[1]
        alone = head(frames[1:, :6], lengths[1:])[0]
    assert torch.allclose(batched, alone, atol=1e-6)


def test_pointwise_conv_head_type_in_the_model():
    model = _model(head_type="pointwise_conv").eval()
    assert model.pooling is None
    assert isinstance(model.head, PointwiseConvHead)
    batch = _batch()
    with torch.no_grad():
        logits = model.compute_logits(batch["speech"], batch["speech_lengths"])
    assert logits.shape == (3, 7)
    loss, stats, weight = model(**batch)
    assert torch.isfinite(loss)


def test_pointwise_conv_head_pools_only_the_frames_the_frontend_reports():
    model = _model(head_type="pointwise_conv").eval()
    speech = torch.randn(2, 16000)
    lengths = torch.tensor([16000, 8000])
    with torch.no_grad():
        batched = model.compute_logits(speech, lengths)[1]
        alone = model.compute_logits(speech[1:, :8000], lengths[1:])[0]
    assert torch.allclose(batched, alone, atol=1e-6)


def test_rejects_an_unknown_head_type():
    with pytest.raises(ValueError):
        _model(head_type="lstm")


# Soft labels (label_prob) and init_param
# | Test Name                                   | Description                  |
# |---------------------------------------------|------------------------------|
# | test_one_hot_label_prob_gives_the_label_loss | One-hot targets reproduce   |
# |                          | the weighted, smoothed index loss exactly.      |
# | test_soft_label_prob_changes_the_loss       | A soft target is used.       |
# | test_soft_cross_entropy_matches_the_formula | Weighted soft CE by hand.    |
# | test_rejects_bad_label_prob                 | Wrong shape or not a         |
# |                          | distribution is an error.                       |
# | test_init_param_loads_the_weights           | Weights come from the file,  |
# |                          | the class weights stay this run's.              |
# | test_init_param_reads_lightning_prefix      | "model." keys are stripped.  |
# | test_init_param_rejects_a_missing_file      | Clear error.                 |


@pytest.mark.parametrize("smoothing", [0.0, 0.1])
def test_one_hot_label_prob_gives_the_label_loss(smoothing):
    batch = _batch(batch_size=4)
    batch["label"] = torch.tensor([[0], [3], [6], [3]])
    torch.manual_seed(0)
    model = _model(class_weights=[0.5, 1, 1, 2.0, 1, 1, 3.0], label_smoothing=smoothing)
    model.eval()
    expected, _, _ = model(**batch)
    one_hot = torch.nn.functional.one_hot(batch["label"][:, 0], 7).float()
    loss, stats, _ = model(**batch, label_prob=one_hot, label_prob_lengths=torch.full((4,), 7))
    assert torch.isclose(loss, expected, atol=1e-6)
    assert stats["acc"] >= 0


def test_soft_label_prob_changes_the_loss():
    batch = _batch(batch_size=2)
    batch["label"] = torch.tensor([[0], [1]])
    torch.manual_seed(0)
    model = _model()
    model.eval()
    hard, _, _ = model(**batch)
    soft = torch.full((2, 7), 1.0 / 7)
    loss, _, _ = model(**batch, label_prob=soft)
    assert not torch.isclose(loss, hard)


def test_soft_cross_entropy_matches_the_formula():
    model = _model(class_weights=[2.0, 1, 1, 1, 1, 1, 1])
    logits = torch.randn(3, 7)
    target = torch.softmax(torch.randn(3, 7), dim=-1)
    weights = model.class_weights
    log_prob = torch.log_softmax(logits, dim=-1)
    expected = -(target * weights * log_prob).sum() / (target * weights).sum()
    assert torch.isclose(model.soft_cross_entropy(logits, target), expected)


@pytest.mark.parametrize(
    "label_prob, match",
    [
        (torch.ones(2, 6) / 6, "must be"),
        (torch.ones(2, 7), "distribution"),
        (torch.tensor([[1.5, -0.5, 0, 0, 0, 0, 0]] * 2), "distribution"),
    ],
)
def test_rejects_bad_label_prob(label_prob, match):
    batch = _batch(batch_size=2)
    with pytest.raises(ValueError, match=match):
        _model()(**batch, label_prob=label_prob)


def test_init_param_loads_the_weights(tmp_path):
    torch.manual_seed(1)
    source = _model(class_weights=[9.0] * 7)
    path = tmp_path / "model.pth"
    torch.save(source.state_dict(), path)
    torch.manual_seed(2)
    model = _model(class_weights=[1.0] * 7, init_param=str(path))
    for name, value in source.state_dict().items():
        if name == "class_weights":
            assert model.class_weights.tolist() == [1.0] * 7
        else:
            assert torch.equal(model.state_dict()[name], value), name


def test_init_param_reads_lightning_prefix(tmp_path):
    torch.manual_seed(1)
    source = _model()
    path = tmp_path / "model.pth"
    torch.save({f"model.{k}": v for k, v in source.state_dict().items()}, path)
    model = _model(init_param=str(path))
    head = "head.classifier.weight" if "head.classifier.weight" in source.state_dict() else next(
        k for k in source.state_dict() if k.startswith("head")
    )
    assert torch.equal(model.state_dict()[head], source.state_dict()[head])


def test_init_param_rejects_a_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="init_param"):
        _model(init_param=str(tmp_path / "missing.pth"))


LAYERS = 3


class FakeStackedFrontend(FakeFrontend):
    """Stands in for a frontend with stack_layers: LAYERS states per frame."""

    def output_layers(self):
        return LAYERS

    def forward(self, speech, speech_lengths):
        frames, frame_lengths = super().forward(speech, speech_lengths)
        states = [frames * (i + 1) for i in range(LAYERS)]
        return torch.stack(states, dim=2), frame_lengths


def test_mfa_head_maps_stacked_states_to_logits():
    head = MultiLayerFeatureHead(4, 3, 7, adapter_size=8)
    logits = head(torch.randn(2, 10, 3, 4), torch.tensor([10, 6]))
    assert logits.shape == (2, 7)
    # Each layer has its own adapter; the pooling sees 3 * 8 channels.
    assert len(head.adapters) == 3
    assert head.adapters[0][0].weight is not head.adapters[1][0].weight
    assert head.pooling.output_size() == 2 * 3 * 8


def test_mfa_head_ignores_the_padding_frames():
    head = MultiLayerFeatureHead(4, 3, 7, adapter_size=8).eval()
    frames = torch.randn(1, 10, 3, 4)
    padded = frames.clone()
    padded[:, 6:] = 100.0
    lengths = torch.tensor([6])
    assert torch.allclose(head(frames, lengths), head(padded, lengths), atol=1e-5)


def test_mfa_head_reads_every_layer():
    head = MultiLayerFeatureHead(4, 3, 7, adapter_size=8).eval()
    frames = torch.randn(2, 10, 3, 4)
    lengths = torch.tensor([10, 6])
    base = head(frames, lengths)
    for layer in range(3):
        changed = frames.clone()
        changed[:, :, layer] += 1.0
        assert not torch.allclose(head(changed, lengths), base)


def test_mfa_head_rejects_a_wrong_layer_count():
    head = MultiLayerFeatureHead(4, 3, 7)
    with pytest.raises(ValueError, match="shape"):
        head(torch.randn(2, 10, 2, 4), torch.tensor([10, 6]))


def test_mfa_head_type_in_the_model_trains():
    model = ClsModel(FakeStackedFrontend(), num_classes=7, head_type="mfa",
                     mfa_adapter_size=8)
    assert isinstance(model.head, MultiLayerFeatureHead)
    loss, stats, _ = model(**_batch())
    loss.backward()
    assert model.head.adapters[2][0].weight.grad is not None
    assert model.frontend.projection.weight.grad is not None


def test_mfa_head_type_needs_stacked_layers():
    with pytest.raises(ValueError, match="stack_layers"):
        ClsModel(FakeFrontend(), num_classes=7, head_type="mfa")
