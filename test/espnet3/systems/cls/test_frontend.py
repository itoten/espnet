"""Tests for the cls system's frontends."""

import numpy as np
import pytest
import torch
from torch import nn
from transformers import (
    SeamlessM4TFeatureExtractor,
    HubertConfig,
    HubertModel,
    WavLMConfig,
    WavLMModel,
    WhisperFeatureExtractor,
)

from espnet2.legacy.nets.pytorch_backend.transformer.subsampling import (
    Conv2dSubsampling8,
)
from espnet3.systems.cls.src.frontend import (
    LogMelEncoderFrontend,
    LogMelTransformerFrontend,
    OwsmFrontend,
    W2vBertFrontend,
    Wav2Vec2Frontend,
    WhisperFrontend,
)

# ===============================================================
# Test Case Summary
# ===============================================================
#
# Wav2Vec2Frontend
# | Test Name                                   | Description                  |
# |---------------------------------------------|------------------------------|
# | test_wav2vec2_frame_lengths_come_from_the_encoder | The encoder, not a     |
# |                          | formula, says how many frames a waveform became. |
# | test_wav2vec2_masks_the_padding             | The encoder is told the true |
# |                                             | waveform lengths.            |
# | test_wav2vec2_freezes_the_feature_encoder   | Only the convolutional front |
# |                                             | is frozen by default.        |
# | test_wav2vec2_freeze_can_be_turned_off      | Everything stays trainable.  |
# | test_wav2vec2_normalizes_before_encoding    | The waveform reaches the     |
# |                          | encoder already normalized.                     |
# | test_wav2vec2_trains_on_a_batch_shorter_than_a_time_mask | A real    |
# |                          | WavLM with SpecAugment trains on a 0.1 s batch. |
# | test_wav2vec2_does_not_pad_in_eval          | Short input is left as is    |
# |                                             | outside training.            |
#
# W2vBertFrontend
# | test_w2v_bert_feeds_stacked_filterbanks     | 160-dim stacked filterbanks, |
# |                          | 49 frames per second, per-utterance lengths.    |
#
# WhisperFrontend
# | test_whisper_pads_to_thirty_seconds         | The encoder always sees 3000 |
# |                                             | mel frames.                  |
# | test_whisper_lengths_cover_the_real_waveform | 50 frames per second, capped|
# |                                             | at 1500 (30 s).              |
# | test_whisper_freezes_only_the_convolutions  | conv1/conv2 and the fixed    |
# |                          | positional embeddings frozen, layers trainable. |
#
# OwsmFrontend
# | test_owsm_runs_feature_normalize_encoder    | The S2T model's own feature  |
# |                          | extraction and normalization feed its encoder.  |
# | test_owsm_freezes_only_the_subsampling_convolutions | embed.conv frozen; |
# |                          | its projection and the blocks trainable.        |
# | test_owsm_padding_keeps_the_real_frame_count | Padded to a fixed length, |
# |                          | the frames of the real waveform are still found.|

HIDDEN = 16
CONV_KERNEL, CONV_STRIDE = 400, 320


class _Config:
    hidden_size = HIDDEN
    d_model = HIDDEN


class _FeatureEncoder(nn.Module):
    """The convolutional front of a wav2vec 2.0-family model."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Linear(1, 1)

    def _freeze_parameters(self):
        for parameter in self.parameters():
            parameter.requires_grad = False


class FakeWav2Vec2(nn.Module):
    """Stands in for a Hugging Face wav2vec 2.0-family model."""

    def __init__(self):
        super().__init__()
        self.config = _Config()
        self.feature_extractor = _FeatureEncoder()
        self.projection = nn.Linear(1, HIDDEN)
        self.seen = {}

    def _get_feat_extract_output_lengths(self, input_lengths):
        return (
            torch.div(input_lengths - CONV_KERNEL, CONV_STRIDE, rounding_mode="floor")
            + 1
        )

    def forward(self, speech, attention_mask=None):
        self.seen["speech"] = speech
        self.seen["attention_mask"] = attention_mask
        frames = int(
            self._get_feat_extract_output_lengths(torch.tensor(speech.size(1)))
        )
        hidden = self.projection(speech[:, :frames].unsqueeze(-1))
        return type("Output", (), {"last_hidden_state": hidden})()


class FakeW2vBert(nn.Module):
    """Stands in for Wav2Vec2BertModel: one output frame per input frame."""

    def __init__(self):
        super().__init__()
        self.config = _Config()
        self.projection = nn.Linear(160, HIDDEN)
        self.seen = {}

    def forward(self, input_features, attention_mask=None):
        self.seen["input_features"] = input_features
        hidden = self.projection(input_features)
        return type("Output", (), {"last_hidden_state": hidden})()


class FakeWhisperEncoder(nn.Module):
    """Stands in for WhisperEncoder, which only accepts 3000 mel frames."""

    def __init__(self):
        super().__init__()
        self.config = _Config()
        self.conv1 = nn.Conv1d(80, HIDDEN, 3, padding=1)
        self.conv2 = nn.Conv1d(HIDDEN, HIDDEN, 3, stride=2, padding=1)
        self.embed_positions = nn.Embedding(1500, HIDDEN)
        self.layers = nn.Linear(HIDDEN, HIDDEN)

    def forward(self, input_features):
        if input_features.shape[-1] != 3000:
            raise ValueError("Whisper expects 3000 mel frames")
        hidden = self.conv2(self.conv1(input_features)).transpose(1, 2)
        return type("Output", (), {"last_hidden_state": self.layers(hidden)})()


class FakeWhisper(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = FakeWhisperEncoder()
        self.decoder = nn.Linear(1, 1)

    def get_encoder(self):
        return self.encoder


class FakeS2T(nn.Module):
    """Stands in for ESPnetS2TModel: feature extraction, normalization, encoder."""

    class Feature(nn.Module):
        def forward(self, speech, lengths):
            frames = speech.size(1) // 160
            feats = speech[:, : frames * 160].reshape(speech.size(0), frames, 160)
            return feats[..., :4], torch.div(lengths, 160, rounding_mode="floor")

    class Normalize(nn.Module):
        def forward(self, feats, lengths):
            return feats * 2, lengths

    class Encoder(nn.Module):
        class Subsampling(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Linear(4, HIDDEN)
                self.out = nn.Linear(HIDDEN, HIDDEN)

            def forward(self, feats):
                return self.out(self.conv(feats))

        def __init__(self):
            super().__init__()
            self.embed = self.Subsampling()
            self.blocks = nn.Linear(HIDDEN, HIDDEN)
            self.seen = {}

        def output_size(self):
            return HIDDEN

        def forward(self, feats, lengths):
            self.seen["feats"] = feats
            return self.blocks(self.embed(feats)), lengths, None

    def __init__(self):
        super().__init__()
        self.frontend = self.Feature()
        self.normalize = self.Normalize()
        self.encoder = self.Encoder()
        self.decoder = nn.Linear(1, 1)


def _speech(lengths, total=16000):
    speech = torch.randn(len(lengths), total) * 0.1
    return speech, torch.tensor(lengths)


def test_wav2vec2_frame_lengths_come_from_the_encoder():
    frontend = Wav2Vec2Frontend(FakeWav2Vec2())
    speech, lengths = _speech([16000, 8000])

    frames, frame_lengths = frontend(speech, lengths)

    assert frame_lengths.tolist() == [49, 24]
    assert frames.shape == (2, 49, HIDDEN)
    assert frontend.output_size() == HIDDEN


def test_wav2vec2_masks_the_padding():
    encoder = FakeWav2Vec2()
    speech, lengths = _speech([16000, 8000])

    Wav2Vec2Frontend(encoder)(speech, lengths)

    assert encoder.seen["attention_mask"].sum(dim=1).tolist() == [16000, 8000]


def test_wav2vec2_freezes_the_feature_encoder():
    encoder = FakeWav2Vec2()
    Wav2Vec2Frontend(encoder)
    assert not any(p.requires_grad for p in encoder.feature_extractor.parameters())
    assert all(p.requires_grad for p in encoder.projection.parameters())


def test_wav2vec2_freeze_can_be_turned_off():
    encoder = FakeWav2Vec2()
    Wav2Vec2Frontend(encoder, freeze_subsampling=False)
    assert all(p.requires_grad for p in encoder.parameters())


def test_wav2vec2_normalizes_before_encoding():
    class Doubler(nn.Module):
        def forward(self, speech, lengths):
            return speech * 2, lengths

    encoder = FakeWav2Vec2()
    speech, lengths = _speech([16000])

    Wav2Vec2Frontend(encoder, normalize=Doubler())(speech, lengths)

    assert torch.allclose(encoder.seen["speech"], speech * 2)


def _tiny_wavlm():
    config = WavLMConfig(
        hidden_size=HIDDEN,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        conv_dim=(8,) * 7,
        num_conv_pos_embeddings=8,
        mask_time_prob=0.5,
        mask_time_length=10,
    )
    return WavLMModel(config)


def test_wav2vec2_trains_on_a_batch_shorter_than_a_time_mask():
    # 1,600 samples become 4 frames, fewer than the 10 a time mask needs.
    frontend = Wav2Vec2Frontend(_tiny_wavlm()).train()
    speech, lengths = _speech([1600, 800], total=1600)

    frames, frame_lengths = frontend(speech, lengths)
    frames.sum().backward()

    assert frame_lengths.tolist() == [4, 2]
    assert frames.size(1) >= 10


def test_wav2vec2_does_not_pad_in_eval():
    frontend = Wav2Vec2Frontend(_tiny_wavlm()).eval()
    speech, lengths = _speech([1600], total=1600)

    frames, _ = frontend(speech, lengths)

    assert frames.size(1) == 4


def _tiny_hubert(layers=2, layerdrop=0.0):
    config = HubertConfig(
        layerdrop=layerdrop,
        hidden_size=HIDDEN,
        num_hidden_layers=layers,
        num_attention_heads=2,
        intermediate_size=32,
        conv_dim=(8,) * 7,
        num_conv_pos_embeddings=8,
        do_stable_layer_norm=True,
        feat_extract_norm="layer",
        mask_time_prob=0.5,
        mask_time_length=2,
    )
    return HubertModel(config)


def test_wav2vec2_weighted_sum_over_all_hidden_states():
    frontend = Wav2Vec2Frontend(_tiny_hubert(layers=2), multilayer_feature=True).eval()
    speech, lengths = _speech([3200, 1600], total=3200)

    frames, frame_lengths = frontend(speech, lengths)

    # The convolutional front and two layers: three equally weighted states.
    assert frontend.featurizer.weights.shape == (3,)
    out = frontend.encoder(
        speech, attention_mask=torch.ones_like(speech, dtype=torch.long), output_hidden_states=True
    )
    assert len(out.hidden_states) == 3
    assert frames.shape == out.last_hidden_state.shape
    assert frame_lengths.tolist() == [9, 4]


def test_wav2vec2_weighted_sum_learns_the_layer_weights():
    frontend = Wav2Vec2Frontend(_tiny_hubert(), multilayer_feature=True).train()
    speech, lengths = _speech([3200], total=3200)

    frames, _ = frontend(speech, lengths)
    frames.sum().backward()

    assert frontend.featurizer.weights.grad is not None
    assert any(p.grad is not None for p in frontend.encoder.encoder.parameters())


def test_wav2vec2_weighted_sum_needs_layerdrop_off_in_training():
    # transformers records hidden states from the layers that ran: with every
    # layer dropped the weighted sum gets one state, not three. The recipe
    # turns LayerDrop off for the weighted sum (hubert_large_nold_wsum.yaml).
    frontend = Wav2Vec2Frontend(
        _tiny_hubert(layers=2, layerdrop=1.0), multilayer_feature=True
    ).train()
    speech, lengths = _speech([3200], total=3200)
    with pytest.raises(RuntimeError):
        frontend(speech, lengths)


def test_wav2vec2_frozen_encoder_stays_in_eval_without_gradients():
    frontend = Wav2Vec2Frontend(
        _tiny_hubert(), multilayer_feature=True, freeze_encoder=True
    ).train()
    speech, lengths = _speech([3200], total=3200)

    assert frontend.training and not frontend.encoder.training
    frames, _ = frontend(speech, lengths)
    frames.sum().backward()

    assert frontend.featurizer.weights.grad is not None
    assert all(p.grad is None for p in frontend.encoder.parameters())
    assert not any(p.requires_grad for p in frontend.encoder.parameters())
    # Evaluation mode: no time masking, so the output is deterministic.
    again, _ = frontend(speech, lengths)
    assert torch.allclose(frames, again)


def test_wav2vec2_last_state_after_norm_uses_the_normalised_output():
    frontend = Wav2Vec2Frontend(
        _tiny_hubert(layers=2), multilayer_feature=True, last_state_after_norm=True
    ).eval()
    # Put all the weight on the last state.
    with torch.no_grad():
        frontend.featurizer.weights.copy_(torch.tensor([-1e4, -1e4, 0.0]))
    speech, lengths = _speech([3200], total=3200)

    frames, _ = frontend(speech, lengths)

    out = frontend.encoder(
        speech, attention_mask=torch.ones_like(speech, dtype=torch.long), output_hidden_states=True
    )
    assert torch.allclose(frames, out.last_hidden_state, atol=1e-5)
    assert not torch.allclose(frames, out.hidden_states[-1], atol=1e-3)


def test_wav2vec2_last_state_after_norm_trains_the_final_norm():
    frontend = Wav2Vec2Frontend(
        _tiny_hubert(), multilayer_feature=True, last_state_after_norm=True
    ).train()
    speech, lengths = _speech([3200], total=3200)

    frames, _ = frontend(speech, lengths)
    frames.sum().backward()

    assert frontend.encoder.encoder.layer_norm.weight.grad is not None


def test_wav2vec2_last_state_after_norm_needs_the_weighted_sum():
    with pytest.raises(ValueError):
        Wav2Vec2Frontend(_tiny_hubert(), last_state_after_norm=True)


def test_wav2vec2_default_is_the_last_hidden_state():
    encoder = _tiny_hubert().eval()
    frontend = Wav2Vec2Frontend(encoder).eval()
    speech, lengths = _speech([3200], total=3200)

    frames, _ = frontend(speech, lengths)

    assert frontend.featurizer is None
    assert torch.allclose(frames, encoder(speech, attention_mask=torch.ones_like(speech, dtype=torch.long)).last_hidden_state)


def test_w2v_bert_feeds_stacked_filterbanks():
    encoder = FakeW2vBert()
    frontend = W2vBertFrontend(encoder, SeamlessM4TFeatureExtractor())
    speech, lengths = _speech([16000, 8000])

    frames, frame_lengths = frontend(speech, lengths)

    assert encoder.seen["input_features"].shape == (2, 49, 160)
    assert frame_lengths.tolist() == [49, 24]
    assert frames.shape == (2, 49, HIDDEN)


def test_whisper_pads_to_thirty_seconds():
    frontend = WhisperFrontend(FakeWhisper(), WhisperFeatureExtractor())
    speech, lengths = _speech([16000, 8000])

    frames, _ = frontend(speech, lengths)

    assert frames.shape == (2, 1500, HIDDEN)


@pytest.mark.execution_timeout(30)
def test_whisper_lengths_cover_the_real_waveform():
    frontend = WhisperFrontend(FakeWhisper(), WhisperFeatureExtractor())
    speech, lengths = _speech([16000, 8000, 600000], total=600000)

    _, frame_lengths = frontend(speech, lengths)

    # 100 mel frames per second, halved by the stride-2 convolution; input
    # beyond 30 seconds is truncated by the extractor.
    assert frame_lengths.tolist() == [50, 25, 1500]


def test_whisper_freezes_only_the_convolutions():
    frontend = WhisperFrontend(FakeWhisper(), WhisperFeatureExtractor())
    encoder = frontend.encoder
    assert not any(p.requires_grad for p in encoder.conv1.parameters())
    assert not any(p.requires_grad for p in encoder.conv2.parameters())
    assert not encoder.embed_positions.weight.requires_grad
    assert all(p.requires_grad for p in encoder.layers.parameters())
    assert not hasattr(frontend, "decoder")


def test_owsm_runs_feature_normalize_encoder():
    s2t = FakeS2T()
    frontend = OwsmFrontend(s2t)
    speech, lengths = _speech([16000, 8000])

    frames, frame_lengths = frontend(speech, lengths)

    expected_feats = speech.reshape(2, 100, 160)[..., :4] * 2
    assert torch.allclose(s2t.encoder.seen["feats"], expected_feats)
    assert frame_lengths.tolist() == [100, 50]
    assert frames.shape == (2, 100, HIDDEN)
    assert frontend.output_size() == HIDDEN


def test_owsm_freezes_only_the_subsampling_convolutions():
    frontend = OwsmFrontend(FakeS2T())
    embed = frontend.encoder.embed
    assert not any(p.requires_grad for p in embed.conv.parameters())
    assert all(p.requires_grad for p in embed.out.parameters())
    assert all(p.requires_grad for p in frontend.encoder.blocks.parameters())
    assert not hasattr(frontend, "decoder")


class FakeS2TWithSubsampling(FakeS2T):
    """FakeS2T whose encoder subsamples with ESPnet's real Conv2dSubsampling8."""

    class Feature(nn.Module):
        def forward(self, speech, lengths):
            frames = speech.size(1) // 160
            feats = speech[:, : frames * 160].reshape(speech.size(0), frames, 160)
            return feats[..., :32], torch.div(lengths, 160, rounding_mode="floor")

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = Conv2dSubsampling8(32, HIDDEN, 0.0)
            self.seen = {}

        def output_size(self):
            return HIDDEN

        def forward(self, feats, lengths):
            self.seen["lengths"] = lengths
            mask = (torch.arange(feats.size(1))[None, :] < lengths[:, None])[:, None]
            frames, mask = self.embed(feats, mask)
            return frames, mask.squeeze(1).sum(dim=-1), None


def test_owsm_padding_keeps_the_real_frame_count():
    s2t = FakeS2TWithSubsampling()
    speech, lengths = _speech([16000, 8000])

    _, plain_lengths = OwsmFrontend(s2t)(speech, lengths)
    frames, padded_lengths = OwsmFrontend(s2t, pad_seconds=2)(speech, lengths)

    assert s2t.encoder.seen["lengths"].tolist() == [200, 200]
    assert torch.equal(padded_lengths, plain_lengths)
    assert frames.size(1) > int(plain_lengths.max())


def _two_padded_batches(frontend, short):
    """Encode `short` next to a 1 s and next to a 1.5 s waveform.

    The short waveform is zero-padded to the batch length in both batches, so
    its frames may differ only through how the frontend treats the padding.
    Returns [(frames, lengths) of batch A, (frames, lengths) of batch B].
    """
    out = []
    for total in (16000, 24000):
        batch = torch.zeros(2, total)
        batch[0] = torch.randn(total)
        batch[1, : short.numel()] = short
        lengths = torch.tensor([total, short.numel()])
        out.append(frontend(batch, lengths))
    return out


def _tiny_encoder(encoder_cls, **kwargs):
    from functools import partial

    return partial(
        encoder_cls,
        output_size=16,
        attention_heads=2,
        input_layer=None,
        **kwargs,
    )


@pytest.mark.parametrize("kind", ["conformer", "ebranchformer"])
def test_logmel_encoder_frontend_lengths_and_padding(kind):
    from espnet2.asr.encoder.conformer_encoder import ConformerEncoder
    from espnet2.asr.encoder.e_branchformer_encoder import EBranchformerEncoder

    if kind == "conformer":
        # The settings of conf/frontend/conformer.yaml: ESPnet2's default
        # rel_pos_type "legacy" makes frames depend on the padding.
        encoder = _tiny_encoder(
            ConformerEncoder,
            linear_units=32,
            num_blocks=2,
            rel_pos_type="latest",
            macaron_style=True,
            use_sdpa=True,
        )
    else:
        encoder = _tiny_encoder(
            EBranchformerEncoder,
            cgmlp_linear_units=32,
            linear_units=32,
            num_blocks=2,
            use_ffn=True,
            macaron_ffn=True,
            use_sdpa=True,
        )
    frontend = LogMelEncoderFrontend(encoder=encoder, d_model=16).eval()
    assert frontend.output_size() == 16

    short = torch.randn(8000)
    frames, frame_lengths = _two_padded_batches(frontend, short)[0]
    # one frame every 20 ms: 101 centred 10 ms frames, then stride 2
    assert frame_lengths.tolist() == [51, 26]
    assert frames.shape[0] == 2 and frames.shape[2] == 16
    assert frames.size(1) >= int(frame_lengths.max())

    # the amount of padding must not change a shorter utterance's frames
    (frames_a, _), (frames_b, _) = _two_padded_batches(frontend, short)[:2]
    torch.testing.assert_close(frames_a[1, :26], frames_b[1, :26], atol=1e-4, rtol=1e-4)


def test_logmel_encoder_frontend_rejects_a_wrong_output_width():
    from espnet2.asr.encoder.conformer_encoder import ConformerEncoder

    encoder = _tiny_encoder(
        ConformerEncoder, linear_units=32, num_blocks=1, rel_pos_type="latest"
    )
    with pytest.raises(ValueError, match="output_size"):
        LogMelEncoderFrontend(encoder=encoder, d_model=32)


def test_logmel_transformer_frontend_runs_and_pads_consistently():
    frontend = LogMelTransformerFrontend(
        d_model=16, num_layers=2, num_heads=2, ffn_dim=32
    ).eval()
    short = torch.randn(8000)
    (frames_a, lengths_a), (frames_b, _) = _two_padded_batches(frontend, short)
    assert lengths_a.tolist() == [51, 26]
    torch.testing.assert_close(frames_a[1, :26], frames_b[1, :26], atol=1e-4, rtol=1e-4)


def test_logmel_encoder_frontend_drops_the_mask_only_without_padding():
    from espnet2.asr.encoder.conformer_encoder import ConformerEncoder

    encoder = _tiny_encoder(
        ConformerEncoder,
        linear_units=32,
        num_blocks=2,
        rel_pos_type="latest",
        pos_enc_layer_type="abs_pos",
        selfattention_layer_type="selfattn",
        use_flash_attn=False,
        use_sdpa=True,
    )
    frontend = LogMelEncoderFrontend(encoder=encoder, d_model=16).eval()
    attention = frontend._sdpa_attention
    assert len(attention) == 2

    speech = torch.randn(2, 16000)
    full = frontend(speech, torch.tensor([16000, 16000]))[0]
    assert all(module.skip_mask for module in attention)
    frontend(speech, torch.tensor([16000, 8000]))
    assert not any(module.skip_mask for module in attention)

    # Without padding, dropping the all-true mask changes nothing.
    frontend._sdpa_attention = []
    for module in attention:
        module.skip_mask = False
    masked = frontend(speech, torch.tensor([16000, 16000]))[0]
    torch.testing.assert_close(full, masked, atol=1e-5, rtol=1e-5)


def _logmel_stats_file(tmp_path, frontend, speech, lengths):
    """Write a GlobalMVN statistics file of the frontend's own log-mel features."""
    import numpy as np

    feats, feat_lengths = frontend.logmel(speech, lengths)
    frames = torch.cat([f[: int(n)] for f, n in zip(feats, feat_lengths)])
    path = tmp_path / "logmel_stats.npz"
    np.savez(
        path,
        count=frames.size(0),
        sum=frames.sum(0).numpy(),
        sum_square=(frames**2).sum(0).numpy(),
    )
    return path


def test_logmel_frontend_normalize_replaces_the_per_utterance_standardisation(
    tmp_path,
):
    from espnet2.layers.global_mvn import GlobalMVN

    torch.manual_seed(0)
    speech = torch.randn(2, 16000)
    lengths = torch.tensor([16000, 12000])
    plain = LogMelTransformerFrontend(d_model=16, num_layers=1, num_heads=2, ffn_dim=32)
    stats = _logmel_stats_file(tmp_path, plain, speech, lengths)
    normalize = GlobalMVN(stats)
    frontend = LogMelTransformerFrontend(
        d_model=16, num_layers=1, num_heads=2, ffn_dim=32, normalize=normalize
    ).eval()

    feats, feat_lengths = frontend._input_features(speech, lengths)
    raw, _ = frontend.logmel(speech, lengths)
    expected, _ = GlobalMVN(stats)(raw.clone(), feat_lengths)
    torch.testing.assert_close(feats, expected)
    # without `normalize` the per-utterance standardisation stays as it was
    plain.eval()
    feats_plain, _ = plain._input_features(speech, lengths)
    torch.testing.assert_close(feats_plain, plain._standardise(raw, feat_lengths))


def test_logmel_frontend_specaug_leaves_unmasked_frames_alone_with_globalmvn(
    tmp_path,
):
    """Global statistics keep the unmasked frames as at inference."""
    from espnet2.asr.specaug.specaug import SpecAug
    from espnet2.layers.global_mvn import GlobalMVN

    torch.manual_seed(0)
    speech = torch.randn(2, 16000)
    lengths = torch.tensor([16000, 16000])
    specaug = SpecAug(
        apply_time_warp=False,
        apply_freq_mask=False,
        apply_time_mask=True,
        time_mask_width_range=(20, 30),
        num_time_mask=2,
    )
    probe = LogMelTransformerFrontend(d_model=16, num_layers=1, num_heads=2, ffn_dim=32)
    stats = _logmel_stats_file(tmp_path, probe, speech, lengths)
    frontend = LogMelTransformerFrontend(
        d_model=16,
        num_layers=1,
        num_heads=2,
        ffn_dim=32,
        specaug=specaug,
        normalize=GlobalMVN(stats),
    )
    frontend.train()
    masked, _ = frontend._input_features(speech, lengths)
    frontend.eval()
    clean, _ = frontend._input_features(speech, lengths)
    raw, _ = frontend.logmel(speech, lengths)
    # frames SpecAugment zeroed: the log-mel is 0 there, everywhere else the
    # training input equals the inference input
    zeroed = (masked == GlobalMVN(stats)(torch.zeros_like(raw), lengths * 0 + raw.size(1))[0])
    unmasked = ~zeroed.all(dim=-1)
    assert unmasked.any() and (~unmasked).any()
    torch.testing.assert_close(masked[unmasked], clean[unmasked])


def test_cls_model_collect_feats_gives_the_logmel_of_a_logmel_frontend():
    from espnet3.systems.cls.src.model import ClsModel

    frontend = LogMelTransformerFrontend(d_model=16, num_layers=1, num_heads=2, ffn_dim=32)
    model = ClsModel(frontend=frontend, num_classes=3, head_size=8).eval()
    speech = torch.randn(2, 16000)
    lengths = torch.tensor([16000, 8000])
    feats = model.collect_feats(speech, lengths)
    assert set(feats) == {"feats", "feats_lengths", "logmel", "logmel_lengths"}
    assert feats["logmel"].shape[-1] == 80
    assert feats["logmel_lengths"].tolist() == [101, 51]


def _tiny_whisper(layers=2):
    from transformers import WhisperConfig, WhisperModel

    torch.manual_seed(0)
    config = WhisperConfig(
        d_model=16,
        encoder_layers=layers,
        decoder_layers=1,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=32,
        decoder_ffn_dim=32,
        num_mel_bins=80,
    )
    return WhisperModel(config)


def test_whisper_frozen_encoder_stays_in_eval_without_gradients():
    frontend = WhisperFrontend(
        _tiny_whisper(), WhisperFeatureExtractor(), freeze_encoder=True
    )
    frontend.train()
    assert not frontend.encoder.training
    assert not any(p.requires_grad for p in frontend.encoder.parameters())

    frames, _ = frontend(*_speech([16000, 8000]))

    assert not frames.requires_grad


def test_whisper_freeze_and_lora_are_exclusive():
    with pytest.raises(ValueError):
        WhisperFrontend(
            _tiny_whisper(),
            WhisperFeatureExtractor(),
            freeze_encoder=True,
            lora={"rank": 2, "alpha": 1, "layers": [1]},
        )


def test_whisper_lora_trains_only_the_adapters_of_the_chosen_layers():
    pytest.importorskip("loralib")
    frontend = WhisperFrontend(
        _tiny_whisper(),
        WhisperFeatureExtractor(),
        lora={"rank": 2, "alpha": 1, "layers": [1], "modules": ["fc1", "fc2"]},
    )
    trainable = sorted(
        n for n, p in frontend.encoder.named_parameters() if p.requires_grad
    )
    assert trainable == [
        "layers.1.fc1.lora_A",
        "layers.1.fc1.lora_B",
        "layers.1.fc2.lora_A",
        "layers.1.fc2.lora_B",
    ]
    assert frontend.encoder.training == frontend.training


def test_whisper_lora_starts_as_the_pre_trained_encoder():
    pytest.importorskip("loralib")
    speech, lengths = _speech([16000, 8000])
    plain = WhisperFrontend(_tiny_whisper(), WhisperFeatureExtractor()).eval()
    lora = WhisperFrontend(
        _tiny_whisper(),
        WhisperFeatureExtractor(),
        lora={"rank": 2, "alpha": 1, "layers": [0, 1]},
    ).eval()

    with torch.no_grad():
        expected, _ = plain(speech, lengths)
        got, _ = lora(speech, lengths)

    assert torch.allclose(got, expected, atol=1e-5)


def test_whisper_lora_is_never_merged_into_the_weights():
    pytest.importorskip("loralib")
    frontend = WhisperFrontend(
        _tiny_whisper(),
        WhisperFeatureExtractor(),
        lora={"rank": 2, "alpha": 1, "layers": [1]},
    )
    fc1 = frontend.encoder.layers[1].fc1
    with torch.no_grad():
        fc1.lora_B.fill_(0.5)
    weight = fc1.weight.detach().clone()
    speech, lengths = _speech([16000, 8000])

    frontend.train()
    with torch.no_grad():
        train_out, _ = frontend(speech, lengths)
    frontend.eval()
    with torch.no_grad():
        eval_out, _ = frontend(speech, lengths)

    with torch.no_grad():
        fc1.lora_B.zero_()
        plain_out, _ = frontend(speech, lengths)

    assert torch.equal(fc1.weight, weight)
    assert torch.allclose(train_out, eval_out, atol=1e-5)
    # The adapters do change the output, in both modes.
    assert not torch.allclose(eval_out, plain_out, atol=1e-5)


def test_whisper_lora_adapters_get_gradients():
    pytest.importorskip("loralib")
    frontend = WhisperFrontend(
        _tiny_whisper(),
        WhisperFeatureExtractor(),
        lora={"rank": 2, "alpha": 1, "layers": [1]},
    ).train()
    frames, _ = frontend(*_speech([16000, 8000]))
    frames.sum().backward()

    fc1 = frontend.encoder.layers[1].fc1
    # lora_B starts at zero, so only it gets a gradient on the first step.
    assert fc1.lora_B.grad is not None and fc1.lora_B.grad.abs().sum() > 0


def _whisper_specaug():
    from espnet2.asr.specaug.specaug import SpecAug

    return SpecAug(
        apply_time_warp=False,
        apply_freq_mask=True,
        freq_mask_width_range=[40, 41],
        num_freq_mask=1,
        apply_time_mask=False,
    )


@pytest.mark.parametrize("freeze", [False, True])
def test_whisper_specaug_changes_the_input_in_training_only(freeze):
    frontend = WhisperFrontend(
        _tiny_whisper(),
        WhisperFeatureExtractor(),
        freeze_encoder=freeze,
        specaug=_whisper_specaug(),
    )
    seen = []
    frontend.encoder.register_forward_pre_hook(
        lambda module, args: seen.append(args[0].clone())
    )
    speech, lengths = _speech([16000, 8000])

    frontend.eval()
    frontend(speech, lengths)
    frontend.train()
    frontend(speech, lengths)

    clean, augmented = seen
    assert clean.shape == augmented.shape == (2, 80, 3000)
    # One frequency mask of 40 bins over each utterance's real frames (100
    # and 50); the padding after them is left alone.
    for i, frames in enumerate([100, 50]):
        zeroed = (augmented[i, :, :frames] == 0).all(dim=-1)
        assert int(zeroed.sum()) == 40
        assert torch.equal(augmented[i, :, frames:], clean[i, :, frames:])


def test_whisper_specaug_with_time_warp_keeps_the_30_second_window():
    from espnet2.asr.specaug.specaug import SpecAug

    specaug = SpecAug(
        apply_time_warp=True,
        time_warp_window=5,
        apply_freq_mask=False,
        apply_time_mask=True,
        time_mask_width_ratio_range=[0.0, 0.12],
        num_time_mask=5,
    )
    frontend = WhisperFrontend(
        _tiny_whisper(), WhisperFeatureExtractor(), specaug=specaug
    ).train()
    frames, lengths = frontend(*_speech([32000, 8000], total=32000))
    assert frames.shape[:2] == (2, 1500)
    assert lengths.tolist() == [100, 25]


def test_whisper_specaug_off_leaves_the_input_alone():
    frontend = WhisperFrontend(_tiny_whisper(), WhisperFeatureExtractor()).train()
    seen = []
    frontend.encoder.register_forward_pre_hook(
        lambda module, args: seen.append(args[0].clone())
    )
    speech, lengths = _speech([16000, 8000])
    frontend(speech, lengths)
    frontend.eval()
    frontend(speech, lengths)
    assert torch.equal(seen[0], seen[1])


_E2V_MODEL_CONF = {
    "embed_dim": 32,
    "depth": 2,
    "num_heads": 2,
    "mlp_ratio": 2.0,
    "encoder_dropout": 0.0,
    "attention_dropout": 0.0,
    "activation_dropout": 0.0,
    "post_mlp_drop": 0.0,
    "norm_eps": 1e-05,
    "norm_affine": True,
    "layer_norm_first": False,
    "end_of_block_targets": False,
    "dropout_input": 0.0,
    "start_drop_path_rate": 0.0,
    "end_drop_path_rate": 0.0,
    "layerdrop": 0.0,
    "modalities": {
        "audio": {
            "add_masks": False,
            "alibi_max_pos": None,
            "alibi_scale": 1.0,
            "conv_pos_depth": 1,
            "conv_pos_groups": 2,
            "conv_pos_pre_ln": False,
            "conv_pos_width": 5,
            "decoder": None,
            "ema_local_encoder": False,
            "encoder_zero_mask": True,
            "end_drop_path_rate": 0.0,
            "extractor_mode": "layer_norm",
            "feature_encoder_spec": "[(16, 10, 5)] + [(16, 3, 2)] * 4 + [(16,2,2)] + [(16,2,2)]",
            "init_extra_token_zero": True,
            "inverse_mask": False,
            "keep_masked_pct": 0.0,
            "learned_alibi": False,
            "learned_alibi_scale": True,
            "learned_alibi_scale_per_head": True,
            "learned_alibi_scale_per_layer": False,
            "local_grad_mult": 1.0,
            "mask_channel_length": 64,
            "mask_channel_prob": 0.0,
            "mask_dropout": 0.0,
            "mask_length": 5,
            "mask_noise_std": 0.01,
            "mask_prob": 0.55,
            "mask_prob_adjust": 0.1,
            "mask_prob_min": None,
            "model_depth": 2,
            "num_alibi_heads": 2,
            "num_extra_tokens": 2,
            "prenet_depth": 1,
            "prenet_dropout": 0.0,
            "prenet_layerdrop": 0.0,
            "remove_masks": False,
            "start_drop_path_rate": 0.0,
            "type": "AUDIO",
            "use_alibi_encoder": True,
        }
    },
}


@pytest.fixture
def tiny_emotion2vec(monkeypatch):
    """Make Emotion2vecFrontend build a tiny FunASR emotion2vec model."""
    funasr = pytest.importorskip("funasr")
    from funasr.models.emotion2vec.model import Emotion2vec

    class FakeAutoModel:
        def __init__(self, **kwargs):
            torch.manual_seed(0)
            self.model = Emotion2vec(model_conf=_E2V_MODEL_CONF)

    monkeypatch.setattr(funasr, "AutoModel", FakeAutoModel)
    from espnet3.systems.cls.src.frontend import Emotion2vecFrontend

    return Emotion2vecFrontend


def _e2v_masked_frames(frontend, speech, lengths):
    """Return, per call, which frames reached the positional conv as zeros."""
    audio = frontend.encoder.modality_encoders["AUDIO"]
    zero_rows = []
    audio.relative_positional_encoder.register_forward_pre_hook(
        lambda module, args: zero_rows.append((args[0] == 0).all(dim=-1))
    )
    frontend(speech, lengths)
    return zero_rows[-1]


def test_emotion2vec_time_mask_in_training_only(tiny_emotion2vec):
    frontend = tiny_emotion2vec(mask_time_prob=0.3, mask_time_length=4)
    assert frontend.mask_time_prob == 0.3
    assert frontend.mask_time_length == 4
    speech, lengths = _speech([32000, 16000], total=32000)

    np.random.seed(0)
    frontend.train()
    masked = _e2v_masked_frames(frontend, speech, lengths)
    frontend.eval()
    clean = _e2v_masked_frames(frontend, speech, lengths)

    assert masked.any(dim=-1).all()
    assert not clean.any()
    # Masks stay within each utterance's real frames.
    frames, frame_lengths = frontend(speech, lengths)
    assert not masked[1, frame_lengths[1] :].any()


def test_emotion2vec_without_time_mask_does_not_mask_in_training(tiny_emotion2vec):
    frontend = tiny_emotion2vec().train()
    speech, lengths = _speech([32000, 16000], total=32000)
    assert not _e2v_masked_frames(frontend, speech, lengths).any()


def test_emotion2vec_time_mask_refuses_a_frozen_encoder(tiny_emotion2vec):
    with pytest.raises(ValueError, match="frozen|evaluation mode"):
        tiny_emotion2vec(freeze_encoder=True, mask_time_prob=0.075)


def test_emotion2vec_time_mask_rejects_a_bad_probability(tiny_emotion2vec):
    with pytest.raises(ValueError, match="mask_time_prob"):
        tiny_emotion2vec(mask_time_prob=1.5)


def _features(frontend, speech, lengths):
    extractor = frontend.feature_extractor
    from espnet3.systems.cls.src.frontend import _split_batch

    return extractor(
        _split_batch(speech, lengths), sampling_rate=16000, return_tensors="pt"
    )["input_features"]


def test_whisper_hidden_states_are_each_layer_then_the_normalised_output():
    # What the weighted sum reads (Transformers 5): the input to the first
    # layer, the outputs of the other layers, and last the encoder's output
    # after its final layer normalisation (a non-trivial affine in that
    # normalisation tells it from the last layer's raw output).
    frontend = WhisperFrontend(
        _tiny_whisper(layers=3), WhisperFeatureExtractor(), multilayer_feature=True
    ).eval()
    encoder = frontend.encoder
    with torch.no_grad():
        encoder.layer_norm.weight.fill_(2.0)
        encoder.layer_norm.bias.fill_(0.5)
    seen = {}
    hooks = [
        layer.register_forward_hook(
            lambda m, args, kwargs, out, i=i: seen.update({("in", i): args[0], ("out", i): out[0] if isinstance(out, tuple) else out}),
            with_kwargs=True,
        )
        for i, layer in enumerate(encoder.layers)
    ]
    speech, lengths = _speech([16000, 8000])
    out = encoder(_features(frontend, speech, lengths), output_hidden_states=True)
    for h in hooks:
        h.remove()

    states = out.hidden_states
    assert len(states) == 4
    assert torch.allclose(states[0], seen[("in", 0)])
    assert torch.allclose(states[1], seen[("out", 0)])
    assert torch.allclose(states[2], seen[("out", 1)])
    assert not torch.allclose(seen[("out", 2)], out.last_hidden_state, atol=1e-3)
    assert torch.allclose(states[3], out.last_hidden_state)


@pytest.mark.parametrize("pick", [0, 3])
def test_whisper_multilayer_feature_weights_every_layer(pick):
    frontend = WhisperFrontend(
        _tiny_whisper(layers=3), WhisperFeatureExtractor(), multilayer_feature=True
    ).eval()
    assert frontend.featurizer.weights.numel() == 4
    speech, lengths = _speech([16000, 8000])
    out = frontend.encoder(_features(frontend, speech, lengths), output_hidden_states=True)
    with torch.no_grad():
        frontend.featurizer.weights.fill_(-1e4)
        frontend.featurizer.weights[pick] = 0.0

    frames, _ = frontend(speech, lengths)

    expected = out.last_hidden_state if pick == 3 else out.hidden_states[0]
    assert torch.allclose(frames, expected, atol=1e-5)


def test_whisper_multilayer_feature_learns_with_a_frozen_encoder():
    frontend = WhisperFrontend(
        _tiny_whisper(), WhisperFeatureExtractor(), freeze_encoder=True,
        multilayer_feature=True,
    )
    frontend.train()

    frames, _ = frontend(*_speech([16000, 8000]))
    frames.sum().backward()

    assert frontend.featurizer.weights.grad is not None
    assert all(p.grad is None for p in frontend.encoder.parameters())


def test_whisper_default_reads_only_the_last_layer():
    frontend = WhisperFrontend(_tiny_whisper(), WhisperFeatureExtractor()).eval()
    speech, lengths = _speech([16000, 8000])

    frames, _ = frontend(speech, lengths)

    assert frontend.featurizer is None
    assert torch.allclose(
        frames, frontend.encoder(_features(frontend, speech, lengths)).last_hidden_state
    )


def test_whisper_stack_layers_gives_every_state_in_order():
    frontend = WhisperFrontend(
        _tiny_whisper(layers=3), WhisperFeatureExtractor(), stack_layers=True
    ).eval()
    speech, lengths = _speech([16000, 8000])
    out = frontend.encoder(_features(frontend, speech, lengths), output_hidden_states=True)

    frames, frame_lengths = frontend(speech, lengths)

    assert frontend.featurizer is None
    assert frontend.output_layers() == 4
    assert frames.shape == (2, 1500, 4, 16)
    assert torch.allclose(frames[:, :, 0], out.hidden_states[0], atol=1e-5)
    assert torch.allclose(frames[:, :, 2], out.hidden_states[2], atol=1e-5)
    assert torch.allclose(frames[:, :, 3], out.last_hidden_state, atol=1e-5)
    assert frame_lengths.tolist() == [50, 25]


def test_whisper_stack_layers_and_weighted_sum_are_exclusive():
    with pytest.raises(ValueError, match="not both"):
        WhisperFrontend(
            _tiny_whisper(), WhisperFeatureExtractor(),
            multilayer_feature=True, stack_layers=True,
        )


def test_whisper_output_layers_is_one_without_stacking():
    frontend = WhisperFrontend(
        _tiny_whisper(), WhisperFeatureExtractor(), multilayer_feature=True
    )
    assert frontend.output_layers() == 1


def test_wav2vec2_stack_layers_gives_every_state_with_the_normalised_last():
    frontend = Wav2Vec2Frontend(
        _tiny_hubert(layers=2), stack_layers=True, last_state_after_norm=True
    ).eval()
    speech, lengths = _speech([3200, 1600], total=3200)
    mask = (torch.arange(3200)[None, :] < lengths[:, None]).long()
    out = frontend.encoder(speech, attention_mask=mask, output_hidden_states=True)

    frames, frame_lengths = frontend(speech, lengths)

    assert frontend.output_layers() == 3
    assert frames.shape == (2, 9, 3, HIDDEN)
    assert torch.allclose(frames[:, :, 0], out.hidden_states[0], atol=1e-5)
    assert torch.allclose(frames[:, :, 2], out.last_hidden_state, atol=1e-5)
    assert frame_lengths.tolist() == [9, 4]


def test_wav2vec2_stack_layers_and_weighted_sum_are_exclusive():
    with pytest.raises(ValueError, match="not both"):
        Wav2Vec2Frontend(_tiny_hubert(), multilayer_feature=True, stack_layers=True)


def test_whisper_normalize_layers_normalises_each_state_before_the_sum():
    frontend = WhisperFrontend(
        _tiny_whisper(layers=3), WhisperFeatureExtractor(),
        multilayer_feature=True, normalize_layers=True,
    ).eval()
    speech, lengths = _speech([16000, 8000])
    out = frontend.encoder(_features(frontend, speech, lengths), output_hidden_states=True)
    states = list(out.hidden_states)
    states[-1] = out.last_hidden_state
    expected = torch.stack(
        [torch.nn.functional.layer_norm(h, h.shape[-1:]) for h in states]
    ).mean(0)

    frames, _ = frontend(speech, lengths)

    assert torch.allclose(frames, expected, atol=1e-5)


def test_whisper_normalize_layers_needs_the_weighted_sum():
    with pytest.raises(ValueError, match="multilayer_feature"):
        WhisperFrontend(_tiny_whisper(), WhisperFeatureExtractor(), normalize_layers=True)


def _tiny_emotion2vec_with_layerdrop(monkeypatch, value):
    """Make Emotion2vecFrontend build the tiny model with LayerDrop ``value``."""
    import copy

    funasr = pytest.importorskip("funasr")
    from funasr.models.emotion2vec.model import Emotion2vec

    conf = copy.deepcopy(_E2V_MODEL_CONF)
    conf["layerdrop"] = value
    conf["modalities"]["audio"]["prenet_layerdrop"] = value

    class FakeAutoModel:
        def __init__(self, **kwargs):
            torch.manual_seed(0)
            self.model = Emotion2vec(model_conf=conf)

    monkeypatch.setattr(funasr, "AutoModel", FakeAutoModel)
    from espnet3.systems.cls.src.frontend import Emotion2vecFrontend

    return Emotion2vecFrontend


def test_emotion2vec_released_layerdrop_is_refused_by_default(monkeypatch):
    frontend_cls = _tiny_emotion2vec_with_layerdrop(monkeypatch, 0.05)
    with pytest.raises(ValueError, match="layerdrop"):
        frontend_cls()


def test_emotion2vec_layerdrop_off_turns_off_blocks_and_context_encoder(monkeypatch):
    frontend_cls = _tiny_emotion2vec_with_layerdrop(monkeypatch, 0.05)
    frontend = frontend_cls(layerdrop=0.0)
    audio = frontend.encoder.modality_encoders["AUDIO"]
    assert frontend.encoder.cfg.get("layerdrop") == 0.0
    assert audio.context_encoder.layerdrop == 0.0
    assert audio.modality_cfg.prenet_layerdrop == 0.0
    frames, _ = frontend.train()(torch.randn(2, 4000), torch.tensor([4000, 3000]))
    assert frames.dim() == 3


def test_emotion2vec_layerdrop_other_than_zero_is_refused(monkeypatch):
    frontend_cls = _tiny_emotion2vec_with_layerdrop(monkeypatch, 0.05)
    with pytest.raises(ValueError, match="turned off"):
        frontend_cls(layerdrop=0.1)
