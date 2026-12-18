"""Speech encoders that turn waveforms into frame features for the classifier.

Every frontend takes a batch of waveforms with their lengths and returns frame
features with their lengths, the interface of ESPnet2's ``AbsFrontend``. Each
one feeds its encoder the input that encoder was pre-trained on, so only the
encoder differs between models built on different frontends.
``LogMelTransformerFrontend`` is the exception: a plain transformer on log-mel
features, built with random weights to be trained from scratch.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import math

import torch
import torch.nn.functional as F
from torch import nn

from espnet2.asr.frontend.abs_frontend import AbsFrontend
from espnet2.asr.frontend.default import DefaultFrontend

__all__ = [
    "Emotion2vecFrontend",
    "LogMelTransformerFrontend",
    "LogMelEncoderFrontend",
    "OwsmFrontend",
    "W2vBertFrontend",
    "Wav2Vec2Frontend",
    "WhisperFrontend",
    "load_s2t_model",
]


def _split_batch(speech: torch.Tensor, speech_lengths: torch.Tensor) -> list:
    """Cut the padding off each waveform and move it to the CPU as numpy."""
    return [
        wave[:length].detach().float().cpu().numpy()
        for wave, length in zip(speech, speech_lengths.tolist())
    ]


def _min_samples_for_frames(config, frames: int) -> int:
    """Return the fewest samples the convolutional front turns into ``frames``."""
    samples = frames
    for kernel, stride in zip(
        reversed(config.conv_kernel), reversed(config.conv_stride)
    ):
        samples = (samples - 1) * stride + kernel
    return samples


class Wav2Vec2Frontend(AbsFrontend):
    """Hugging Face wav2vec 2.0-family encoder on the raw waveform.

    Covers WavLM, HuBERT, wav2vec 2.0 and XLS-R, which share the same front:
    a strided convolutional feature encoder over the waveform followed by
    transformer layers.

    Args:
        encoder: Hugging Face model, normally from
            ``transformers.AutoModel.from_pretrained``.
        normalize: Optional module standardising the waveform before the
            encoder, normally ``WaveformNormalize``.
        freeze_subsampling: Whether to freeze the convolutional feature
            encoder.
        compile_layers: Whether to compile each transformer layer with
            ``torch.compile`` (``dynamic=True``, since the batch length
            varies). This fuses the many small operations in a layer and
            makes training faster; the first steps are slower while the
            layers compile. Compiling layer by layer, not the whole encoder,
            keeps LayerDrop, which skips layers at random in Python.
        compile_encoder: Whether to compile the whole encoder instead
            (``dynamic=True``); ``torch.compile`` breaks the graph where
            LayerDrop branches. Not combined with ``compile_layers``.
        compile_mode: ``mode`` given to ``torch.compile`` (``None`` for its
            default; ``"max-autotune-no-cudagraphs"`` also tunes the matrix
            products, at a much longer compile time).
        compile_feature_encoder: Whether to compile the convolutional feature
            encoder with ``torch.compile`` (``dynamic=True``). It runs on the
            raw waveform, so its normalisations and activations move a lot of
            memory; compiling fuses them, which mostly pays off together
            with ``compile_layers``.
        multilayer_feature: Whether to give the classifier a learned weighted
            sum of all the hidden states (the output of the convolutional
            front and of every transformer layer) instead of the last one.
            The weighted sum is ESPnet's ``Featureizer``
            (``espnet2.asr.frontend.espnet_ssl``, the S3PRL featurizer that
            ``S3prlFrontend`` uses with ``multilayer_feature``): softmax
            weights over the layers, initialised equal.
        freeze_encoder: Whether to freeze the whole encoder and run it in
            evaluation mode without gradients, as in SUPERB: only the
            weighted sum (with ``multilayer_feature``), the pooling and the
            head learn. Evaluation mode also turns off the encoder's own
            time masking, dropout and LayerDrop.
        last_state_after_norm: With ``multilayer_feature``, whether the last
            state of the weighted sum is the encoder's output after its
            final layer normalisation (``last_hidden_state``) instead of the
            last layer's output before it. Transformers 4.x returned the
            normalised output as the last hidden state; from 5.x the hidden
            states come from the layers alone, which leaves the final layer
            normalisation unused. Only for the encoders that normalise after
            their last layer (``do_stable_layer_norm``, such as HuBERT Large
            and WavLM Large). It applies to ``stack_layers`` alike.
        stack_layers: Whether to give the classifier every hidden state,
            stacked as ``(B, T, L, D)`` (the same states, in the same order,
            that ``multilayer_feature`` weights), instead of one sequence of
            frames. For heads that read each layer apart, such as
            ``MultiLayerFeatureHead`` (``head_type: mfa``). Not combined with
            ``multilayer_feature``.
        max_train_crop: In training, cut every waveform of a batch to the
            shortest one when that removes at most this fraction of the
            padded length (``0`` never cuts). A batch without padding needs
            no attention mask, and only then does SDPA attention take its
            fastest (flash) kernel. It suits length-sorted batches, whose
            waveforms differ little in length; a small value such as
            ``0.05`` drops almost no audio. Evaluation is never cut.

    Examples:
        .. code-block:: yaml

            frontend:
              _target_: espnet3.systems.cls.src.frontend.Wav2Vec2Frontend
              encoder:
                _target_: transformers.AutoModel.from_pretrained
                pretrained_model_name_or_path: microsoft/wavlm-large
    """

    def __init__(
        self,
        encoder: nn.Module,
        normalize: Optional[nn.Module] = None,
        freeze_subsampling: bool = True,
        compile_layers: bool = False,
        compile_encoder: bool = False,
        compile_mode: Optional[str] = None,
        compile_feature_encoder: bool = False,
        max_train_crop: float = 0.0,
        multilayer_feature: bool = False,
        freeze_encoder: bool = False,
        last_state_after_norm: bool = False,
        stack_layers: bool = False,
    ) -> None:
        """Keep the encoder, optionally freeze its front and compile it."""
        super().__init__()
        self.encoder = encoder
        self.normalize = normalize
        self.max_train_crop = float(max_train_crop)
        self.freeze_encoder = bool(freeze_encoder)
        self.last_state_after_norm = bool(last_state_after_norm)
        if multilayer_feature and stack_layers:
            raise ValueError("Set multilayer_feature or stack_layers, not both.")
        self.stack_layers = bool(stack_layers)
        # hidden_states: the convolutional front, then each layer.
        self.num_states = (
            int(encoder.config.num_hidden_layers) + 1
            if multilayer_feature or stack_layers
            else 1
        )
        if self.last_state_after_norm and not (multilayer_feature or stack_layers):
            raise ValueError(
                "last_state_after_norm needs multilayer_feature or stack_layers."
            )
        if self.last_state_after_norm and not getattr(
            encoder.config, "do_stable_layer_norm", False
        ):
            raise ValueError(
                "last_state_after_norm is only for encoders that normalise after "
                "their last layer (do_stable_layer_norm)."
            )
        if self.freeze_encoder:
            encoder.requires_grad_(False)
            encoder.eval()
        self.featurizer = None
        if multilayer_feature:
            from espnet2.asr.frontend.espnet_ssl import Featureizer

            self.featurizer = Featureizer(self.num_states)
        if freeze_subsampling:
            # HubertModel has no freeze_feature_encoder(); this is what that
            # method calls in the models that have it.
            encoder.feature_extractor._freeze_parameters()
        if compile_layers and compile_encoder:
            raise ValueError("Set compile_layers or compile_encoder, not both.")
        # nn.Module.compile() compiles in place, so the parameter names and
        # the checkpoints stay the same as without compiling.
        if compile_layers:
            for layer in encoder.encoder.layers:
                layer.compile(dynamic=True, mode=compile_mode)
        if compile_encoder:
            encoder.compile(dynamic=True, mode=compile_mode)
        if compile_feature_encoder and not compile_encoder:
            encoder.feature_extractor.compile(dynamic=True, mode=compile_mode)

    def output_size(self) -> int:
        """Return the width of one output frame."""
        return int(self.encoder.config.hidden_size)

    def output_layers(self) -> int:
        """Return the number of stacked states per frame (1 when not stacked)."""
        return self.num_states if self.stack_layers else 1

    def train(self, mode: bool = True) -> "Wav2Vec2Frontend":
        """Set the training mode, keeping a frozen encoder in evaluation mode."""
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self

    def forward(
        self, speech: torch.Tensor, speech_lengths: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode a batch of waveforms.

        Args:
            speech: Waveforms of shape ``(B, samples)``.
            speech_lengths: Valid sample count per waveform, shape ``(B,)``.

        Returns:
            tuple: Frames of shape ``(B, T, D)`` and the valid frame count per
            waveform.
        """
        if self.training and self.max_train_crop > 0:
            shortest = int(speech_lengths.min())
            if shortest >= (1 - self.max_train_crop) * speech.size(1):
                speech = speech[:, :shortest]
                speech_lengths = torch.full_like(speech_lengths, shortest)

        if self.normalize is not None:
            speech, speech_lengths = self.normalize(speech, speech_lengths)

        config = self.encoder.config
        if (
            self.encoder.training
            and getattr(config, "apply_spec_augment", False)
            and getattr(config, "mask_time_prob", 0) > 0
        ):
            # SpecAugment raises if the padded batch is shorter than one time
            # mask; the extra zeros are outside the attention mask.
            min_samples = _min_samples_for_frames(config, config.mask_time_length)
            if speech.size(1) < min_samples:
                speech = F.pad(speech, (0, min_samples - speech.size(1)))

        mask = (
            torch.arange(speech.size(1), device=speech.device)[None, :]
            < speech_lengths[:, None]
        ).long()
        with torch.set_grad_enabled(
            torch.is_grad_enabled() and not self.freeze_encoder
        ):
            if self.featurizer is not None or self.stack_layers:
                out = self.encoder(
                    speech, attention_mask=mask, output_hidden_states=True
                )
            else:
                out = self.encoder(speech, attention_mask=mask)
        if self.featurizer is not None or self.stack_layers:
            states = list(out.hidden_states)
            if self.last_state_after_norm:
                states[-1] = out.last_hidden_state
            # Featureizer would silently drop extra states.
            if len(states) != self.num_states:
                raise RuntimeError(
                    f"expected {self.num_states} hidden states, got {len(states)}"
                )
            if self.stack_layers:
                frames = torch.stack(states, dim=2)
            else:
                frames = self.featurizer(states)
        else:
            frames = out.last_hidden_state
        # The encoder owns its convolutional strides, so it is the only thing
        # that can say how many frames a waveform becomes.
        frame_lengths = self.encoder._get_feat_extract_output_lengths(speech_lengths)
        return frames, frame_lengths.to(torch.long)


class W2vBertFrontend(AbsFrontend):
    """Hugging Face w2v-BERT 2.0 encoder on log-mel filterbank features.

    w2v-BERT 2.0 has no convolutional feature encoder. Its feature extractor
    computes 80-dimensional Kaldi-style filterbanks, normalises them per
    utterance and stacks every two frames into 160 dimensions, which is the
    input the encoder was pre-trained on.

    Args:
        encoder: ``transformers.Wav2Vec2BertModel``.
        feature_extractor: ``transformers.SeamlessM4TFeatureExtractor`` of the
            same checkpoint.
        sampling_rate: Sampling rate of the waveforms.

    Examples:
        .. code-block:: yaml

            frontend:
              _target_: espnet3.systems.cls.src.frontend.W2vBertFrontend
              encoder:
                _target_: transformers.AutoModel.from_pretrained
                pretrained_model_name_or_path: facebook/w2v-bert-2.0
              feature_extractor:
                _target_: transformers.AutoFeatureExtractor.from_pretrained
                pretrained_model_name_or_path: facebook/w2v-bert-2.0
    """

    def __init__(
        self,
        encoder: nn.Module,
        feature_extractor,
        sampling_rate: int = 16000,
    ) -> None:
        """Keep the encoder and its feature extractor."""
        super().__init__()
        self.encoder = encoder
        self.feature_extractor = feature_extractor
        self.sampling_rate = sampling_rate

    def output_size(self) -> int:
        """Return the width of one output frame."""
        return int(self.encoder.config.hidden_size)

    def forward(
        self, speech: torch.Tensor, speech_lengths: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode a batch of waveforms.

        Args:
            speech: Waveforms of shape ``(B, samples)``.
            speech_lengths: Valid sample count per waveform, shape ``(B,)``.

        Returns:
            tuple: Frames of shape ``(B, T, D)`` and the valid frame count per
            waveform.
        """
        features = self.feature_extractor(
            _split_batch(speech, speech_lengths),
            sampling_rate=self.sampling_rate,
            return_attention_mask=True,
            return_tensors="pt",
        )
        input_features = features["input_features"].to(speech.device)
        attention_mask = features["attention_mask"].to(speech.device)
        frames = self.encoder(
            input_features, attention_mask=attention_mask
        ).last_hidden_state
        return frames, attention_mask.sum(dim=-1).to(torch.long)


class WhisperFrontend(AbsFrontend):
    """Encoder of a Hugging Face Whisper model on log-mel features.

    Whisper's encoder only accepts 30 seconds of input, so every waveform is
    zero-padded (or truncated) to 30 seconds by Whisper's own feature
    extractor, as in its pre-training. The returned lengths cover the frames
    of the real waveform only, so the padding never reaches the pooling.

    Args:
        whisper: ``transformers.WhisperModel``. Only its encoder is kept.
        feature_extractor: ``transformers.WhisperFeatureExtractor`` of the
            same checkpoint.
        sampling_rate: Sampling rate of the waveforms.
        freeze_subsampling: Whether to freeze the two convolutions in front of
            the transformer layers.
        freeze_encoder: Whether to freeze the whole encoder and run it in
            evaluation mode without gradients: only the head learns.
        lora: Optional LoRA settings, ``{rank, alpha, layers, modules}``: the
            encoder is frozen and LoRA adapters (ESPnet's
            ``create_lora_adapter``, loralib) are added to the linear layers
            ``modules`` (such as ``[fc1, fc2]``) of the transformer layers
            ``layers`` (0-based indices); only the adapters and the head learn.
            The adapters are never merged into the frozen weights (loralib's
            ``merge_weights`` off), so a checkpoint always holds the
            pre-trained weights and the adapters apart, in training and in
            evaluation mode alike.
        multilayer_feature: Whether to give the classifier a learned weighted
            sum of all hidden states (ESPnet's ``Featureizer``, as in
            ``Wav2Vec2Frontend``) instead of the last layer's output: the
            input to the first transformer layer, then the output of each
            layer, the last one after the encoder's final layer normalisation
            (the encoder's ``last_hidden_state``). Vox-Profile reads Whisper
            this way. The weights learn even when the encoder is frozen.
        normalize_layers: With ``multilayer_feature``, whether to normalise
            each hidden state over its channels (layer normalisation without
            learned parameters) before the weighted sum, as S3PRL's
            ``Featurizer`` does with ``normalize`` (ESPnet's ``Featureizer``
            is a simplified copy of it without that option). Whisper's
            intermediate states are not normalised and differ in size by
            orders of magnitude, so without it the largest states dominate
            the sum.
        stack_layers: Whether to give the classifier every hidden state,
            stacked as ``(B, T, L, D)`` (the same states, in the same order,
            that ``multilayer_feature`` weights), instead of one sequence of
            frames. For heads that read each layer apart, such as
            ``MultiLayerFeatureHead`` (``head_type: mfa``). Not combined with
            ``multilayer_feature``.
        specaug: Optional SpecAugment module (``espnet2.asr.specaug.specaug.
            SpecAug``), applied in training only to the log-mel features
            before the encoder, as ESPnet2's ``OpenAIWhisperEncoder`` applies
            it: over the frames up to the longest real length of the batch
            (time warping within each utterance's own frames), then written
            back into the 30-second window, the padding after each utterance
            left as the extractor made it. It also applies with a frozen
            encoder: it changes the encoder's input, not the encoder.

    Examples:
        .. code-block:: yaml

            frontend:
              _target_: espnet3.systems.cls.src.frontend.WhisperFrontend
              whisper:
                _target_: transformers.WhisperModel.from_pretrained
                pretrained_model_name_or_path: openai/whisper-medium
              feature_extractor:
                _target_: transformers.WhisperFeatureExtractor.from_pretrained
                pretrained_model_name_or_path: openai/whisper-medium
    """

    def __init__(
        self,
        whisper: nn.Module,
        feature_extractor,
        sampling_rate: int = 16000,
        freeze_subsampling: bool = True,
        freeze_encoder: bool = False,
        lora: Optional[dict] = None,
        compile_layers: bool = False,
        specaug: Optional[nn.Module] = None,
        multilayer_feature: bool = False,
        stack_layers: bool = False,
        normalize_layers: bool = False,
    ) -> None:
        """Keep the encoder and drop the decoder."""
        super().__init__()
        self.encoder = whisper.get_encoder()
        self.feature_extractor = feature_extractor
        self.sampling_rate = sampling_rate
        self.specaug = specaug
        if freeze_encoder and lora is not None:
            raise ValueError("Set freeze_encoder or lora, not both.")
        self.freeze_encoder = bool(freeze_encoder)
        if multilayer_feature and stack_layers:
            raise ValueError("Set multilayer_feature or stack_layers, not both.")
        if normalize_layers and not multilayer_feature:
            raise ValueError("normalize_layers needs multilayer_feature.")
        self.normalize_layers = bool(normalize_layers)
        self.stack_layers = bool(stack_layers)
        # hidden_states: the input to the first layer, then each layer.
        self.num_states = (
            int(self.encoder.config.encoder_layers) + 1
            if multilayer_feature or stack_layers
            else 1
        )
        self.featurizer = None
        if multilayer_feature:
            from espnet2.asr.frontend.espnet_ssl import Featureizer

            self.featurizer = Featureizer(self.num_states)
        # Whisper's positional embeddings are fixed sinusoids. Transformers
        # freezes them at construction, but from_pretrained hands them back
        # trainable, so they are frozen again here.
        self.encoder.embed_positions.requires_grad_(False)
        if freeze_subsampling:
            for conv in (self.encoder.conv1, self.encoder.conv2):
                conv.requires_grad_(False)
        if self.freeze_encoder:
            self.encoder.requires_grad_(False)
            self.encoder.eval()
        if lora is not None:
            self._add_lora(**lora)
        # After LoRA, so that the compiled layers hold the adapters.
        if compile_layers:
            for layer in self.encoder.layers:
                layer.compile(dynamic=True)

    def _add_lora(
        self,
        rank: int,
        alpha: float,
        layers: Sequence[int],
        modules: Sequence[str] = ("fc1", "fc2"),
        dropout: float = 0.0,
    ) -> None:
        """Freeze the encoder and add LoRA adapters to the chosen linears."""
        from espnet2.layers.create_adapter_fn import create_lora_adapter

        self.encoder.requires_grad_(False)
        targets = [f"layers.{i}.{m}" for i in layers for m in modules]
        create_lora_adapter(
            self.encoder,
            rank=rank,
            alpha=alpha,
            dropout_rate=dropout,
            target_modules=targets,
        )
        import loralib

        for module in self.encoder.modules():
            if isinstance(module, loralib.LoRALayer):
                module.merge_weights = False
                # create_lora_adapter's eval() has already "merged" the
                # adapters (a no-op, lora_B starts at zero) and marked them
                # merged, which makes loralib skip them in forward. Unmark
                # them: the adapters always run beside the frozen weights.
                module.merged = False
        # create_lora_adapter leaves the encoder in evaluation mode.
        self.encoder.train(self.training)

    def train(self, mode: bool = True) -> "WhisperFrontend":
        """Set the training mode, keeping a frozen encoder in evaluation mode."""
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self

    def output_size(self) -> int:
        """Return the width of one output frame."""
        return int(self.encoder.config.d_model)

    def output_layers(self) -> int:
        """Return the number of stacked states per frame (1 when not stacked)."""
        return self.num_states if self.stack_layers else 1

    def _augment(self, features: torch.Tensor, mel_frames: torch.Tensor) -> torch.Tensor:
        """Apply SpecAugment to the real frames, keeping the 30-second window.

        ESPnet's SpecAug (its time warping) returns the batch cut to the
        longest real length when the lengths differ, and ESPnet2's Whisper
        encoder then encodes that shorter input. Transformers' Whisper takes
        exactly 30 seconds, so the augmented frames are written back into the
        window: each utterance's real frames are augmented, and the padding
        frames after them keep the extractor's values.
        """
        lengths = torch.clamp(mel_frames, min=1, max=features.size(-1))
        longest = int(lengths.max())
        # SpecAug takes (B, T, F); the extractor gives (B, F, T).
        real = features[:, :, :longest].transpose(1, 2)
        # SpecAug's masks fill in place when no gradient is needed.
        augmented, _ = self.specaug(real.clone(), lengths)
        keep = (
            torch.arange(longest, device=features.device)[None, :, None]
            < lengths[:, None, None]
        )
        real = torch.where(keep, augmented, real)
        return torch.cat([real.transpose(1, 2), features[:, :, longest:]], dim=-1)

    def forward(
        self, speech: torch.Tensor, speech_lengths: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode a batch of waveforms.

        Args:
            speech: Waveforms of shape ``(B, samples)``.
            speech_lengths: Valid sample count per waveform, shape ``(B,)``.

        Returns:
            tuple: Frames of shape ``(B, 1500, D)`` and the number of frames
            that cover the real waveform.
        """
        extractor = self.feature_extractor
        features = extractor(
            _split_batch(speech, speech_lengths),
            sampling_rate=self.sampling_rate,
            return_tensors="pt",
            device=str(speech.device),
        )
        input_features = features["input_features"].to(speech.device)
        # The extractor makes one mel frame per hop and the second convolution
        # halves the frame count, rounding up.
        samples = torch.clamp(speech_lengths, max=extractor.n_samples)
        mel_frames = torch.div(samples, extractor.hop_length, rounding_mode="floor")
        if self.specaug is not None and self.training:
            input_features = self._augment(input_features, mel_frames)
        with torch.set_grad_enabled(
            torch.is_grad_enabled() and not self.freeze_encoder
        ):
            if self.featurizer is not None or self.stack_layers:
                out = self.encoder(input_features, output_hidden_states=True)
            else:
                out = self.encoder(input_features)
        if self.featurizer is not None or self.stack_layers:
            states = list(out.hidden_states)
            # The last state is the encoder's output after its final layer
            # normalisation (Transformers 5 records it so); set it explicitly
            # so that this holds whatever the version records there.
            states[-1] = out.last_hidden_state
            # Featureizer would silently drop extra states.
            if len(states) != self.num_states:
                raise RuntimeError(
                    f"expected {self.num_states} hidden states, got {len(states)}"
                )
            if self.stack_layers:
                frames = torch.stack(states, dim=2)
            else:
                if self.normalize_layers:
                    # S3PRL's Featurizer with `normalize`, of which ESPnet's
                    # Featureizer is a simplified copy without that option.
                    states = [F.layer_norm(h, h.shape[-1:]) for h in states]
                frames = self.featurizer(states)
        else:
            frames = out.last_hidden_state

        frame_lengths = torch.div(mel_frames + 1, 2, rounding_mode="floor")
        return frames, torch.clamp(frame_lengths, min=1).to(torch.long)


class _AlibiBias:
    """FunASR's ALiBi bias for one length, with a batch dimension of one."""

    def __init__(self, dims: int, distance: str) -> None:
        self.dims = dims
        self.distance = distance
        self.key = None
        self.bias = None

    def __call__(self, batch_size, time_steps, heads, dtype, device, **kwargs):
        """Return the ``(1, heads, T, T)`` bias (``batch_size`` is ignored)."""
        from funasr.models.emotion2vec.base import get_alibi

        # The bias depends only on |i - j|, so the one for the longest length
        # seen holds every shorter one in its top-left corner.
        key = (heads, dtype, str(device))
        if key != self.key or self.bias.size(-1) < time_steps:
            size = time_steps
            if key == self.key:
                size = max(size, self.bias.size(-1))
            self.bias = (
                get_alibi(size, heads, dims=self.dims, distance=self.distance)
                .to(dtype=dtype, device=device)
                .view(1, heads, size, size)
            )
            self.key = key
        return self.bias[:, :, :time_steps, :time_steps]


def _sdpa_alt_attention(self, x, padding_mask=None, alibi_bias=None):
    """FunASR's ``AltAttention.forward`` with ``scaled_dot_product_attention``.

    The same computation as the original (scaled ``q k^T``, plus the ALiBi
    bias on its first heads, minus infinity at the padding, softmax, times
    ``v``), with the bias and the padding given as one additive mask.
    """
    B, N, C = x.shape
    qkv = (
        self.qkv(x)
        .reshape(B, N, 3, self.num_heads, C // self.num_heads)
        .permute(2, 0, 3, 1, 4)
    )
    q, k, v = qkv[0], qkv[1], qkv[2]
    mask = None
    if alibi_bias is not None:
        mask = torch.zeros(
            (B, self.num_heads, N, N), dtype=q.dtype, device=q.device
        )
        mask[:, : alibi_bias.size(1)] = mask[:, : alibi_bias.size(1)] + alibi_bias.to(
            q.dtype
        )
    if padding_mask is not None and padding_mask.any():
        pad = torch.zeros((B, 1, 1, N), dtype=q.dtype, device=q.device).masked_fill(
            padding_mask.bool()[:, None, None, :], float("-inf")
        )
        mask = pad if mask is None else mask + pad
    x = F.scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask=mask,
        dropout_p=self.attn_drop.p if self.training else 0.0,
        scale=self.scale,
    )
    x = x.transpose(1, 2).reshape(B, N, C)
    x = self.proj(x)
    x = self.proj_drop(x)
    return x


class Emotion2vecFrontend(AbsFrontend):
    """emotion2vec / emotion2vec+ encoder (data2vec 2.0 style) on the waveform.

    ESPnet has no implementation of emotion2vec, so the released model is
    loaded through FunASR (``pip install funasr``) and its encoder is run here
    the way FunASR's ``extract_features`` runs it (no masking unless
    ``mask_time_prob`` is set, the extra tokens removed), except that the
    output of every block is kept for the weighted sum. The released classification head (``proj``) and the
    pre-training decoder are not used and are frozen.

    The blocks are post-LN (``layer_norm_first: false``): each block's output
    is already normalised, and the model has no final normalisation.

    Args:
        model_tag: Model name on the hub given by ``hub``.
        hub: ``hf`` (Hugging Face) or ``ms`` (ModelScope).
        normalize: Optional module standardising the waveform before the
            encoder, such as ESPnet's ``UtteranceMVN``. emotion2vec was
            pre-trained on waveforms standardised per utterance.
        multilayer_feature: Whether to give the classifier a learned weighted
            sum (ESPnet's ``Featureizer``) of the input to the blocks and the
            output of every block, instead of the last block's output.
        freeze_encoder: Whether to freeze the whole encoder and run it in
            evaluation mode without gradients: only the weighted sum and the
            head learn.
        sdpa: Whether to compute each block's attention (the 8 blocks and the
            4 of the feature extractor's context encoder) with PyTorch's
            ``scaled_dot_product_attention`` instead of FunASR's explicit
            ``softmax(q k^T + bias) v``. The ALiBi bias and the padding go in
            as an additive mask, so the result is the same up to rounding,
            and the attention probabilities of every layer are no longer kept
            for the backward pass, which is what limits the batch. In bf16
            training the mask is added in bf16 where FunASR adds it in float32
            (a rounding difference of the order of bf16's own).
        compile_blocks: Whether to compile each of those blocks and the
            convolutional feature encoder with ``torch.compile`` (``dynamic=True``).
        mask_time_prob: Probability for each frame to start a time mask, in
            training only, through the model's own masking, the path fairseq's
            fine-tuning of data2vec 2.0 takes: the masked frames of the
            feature extractor's output are zeroed before its positional
            convolution and context encoder, nothing is removed. The mask
            comes from FunASR's ``compute_mask_indices`` and goes in as
            ``precomputed_mask``, because FunASR's own call of it passes
            arguments (``add_masks``, ``seed``) its copy does not take.
            0 turns it off. Like ``mask_time_prob`` of
            HuBERT and WavLM in Transformers, from which the name comes.
            Not allowed with ``freeze_encoder``, where the encoder runs in
            evaluation mode.
        mask_time_length: Length of each time mask, in frames (20 ms).
        layerdrop: ``None`` keeps the released model's LayerDrop, which must
            be 0 (emotion2vec+): the blocks are run here one by one, without
            LayerDrop. ``0.0`` turns LayerDrop off, in the blocks and in the
            feature extractor's context encoder (``prenet_layerdrop``), like
            ``layerdrop: 0.0`` of the HuBERT and WavLM frontends; the
            self-supervised emotion2vec base was released with 0.05 in both.

    Examples:
        .. code-block:: yaml

            frontend:
              _target_: espnet3.systems.cls.src.frontend.Emotion2vecFrontend
              model_tag: emotion2vec/emotion2vec_plus_large
    """

    def __init__(
        self,
        model_tag: str = "emotion2vec/emotion2vec_plus_large",
        hub: str = "hf",
        normalize: Optional[nn.Module] = None,
        multilayer_feature: bool = True,
        freeze_encoder: bool = False,
        sdpa: bool = False,
        compile_blocks: bool = False,
        mask_time_prob: float = 0.0,
        mask_time_length: int = 10,
        layerdrop: Optional[float] = None,
    ) -> None:
        """Load the released model through FunASR and keep its encoder."""
        super().__init__()
        if mask_time_prob < 0 or mask_time_prob >= 1:
            raise ValueError(f"mask_time_prob must be in [0, 1), got {mask_time_prob}")
        if mask_time_prob > 0 and freeze_encoder:
            raise ValueError(
                "mask_time_prob needs a trained encoder: a frozen encoder runs "
                "in evaluation mode, where nothing is masked."
            )
        if mask_time_prob > 0 and mask_time_length < 1:
            raise ValueError(f"mask_time_length must be >= 1, got {mask_time_length}")
        try:
            from funasr import AutoModel
        except ImportError as e:
            raise ImportError(
                "Emotion2vecFrontend needs FunASR: `pip install funasr`."
            ) from e
        # FunASR's AutoModel resets every random seed to 0 and the number of
        # torch threads to 4 while it builds the model. Keep the run's seed
        # (set before the model is built) and threads as they were.
        import random

        import numpy as np

        states = (random.getstate(), np.random.get_state(), torch.get_num_threads())
        with torch.random.fork_rng(devices=[]):
            model = AutoModel(
                model=model_tag, hub=hub, device="cpu", disable_update=True
            ).model
        random.setstate(states[0])
        np.random.set_state(states[1])
        torch.set_num_threads(states[2])
        if layerdrop is not None:
            if layerdrop != 0:
                raise ValueError(f"layerdrop can only be turned off (0.0), got {layerdrop}")
            model.cfg["layerdrop"] = 0.0
            context = model.modality_encoders["AUDIO"].context_encoder
            if context is not None:
                context.layerdrop = 0.0
            model.modality_encoders["AUDIO"].modality_cfg.prenet_layerdrop = 0.0
        if model.cfg.get("layerdrop", 0) != 0:
            raise ValueError(
                "Emotion2vecFrontend expects layerdrop 0: give layerdrop: 0.0 to turn it off."
            )
        self.encoder = model
        self.normalize = normalize
        self.freeze_encoder = bool(freeze_encoder)
        # Not used here: the released head and the pre-training decoder.
        if model.proj is not None:
            model.proj.requires_grad_(False)
        audio = model.modality_encoders["AUDIO"]
        if getattr(audio, "decoder", None) is not None:
            audio.decoder.requires_grad_(False)
        if audio.get_alibi_bias is not None:
            # FunASR caches the ALiBi bias at the largest batch size times the
            # longest length seen so far, so a batch of thousands of short
            # utterances followed by one of 30-second utterances asks for
            # hundreds of GiB. The bias depends on the length only: build it
            # once per length with a batch dimension of one, which broadcasts
            # over the batch wherever FunASR (or ``_sdpa_alt_attention``)
            # adds it.
            # FunASR's audio encoder calls it with the defaults of
            # ``get_alibi_bias`` (one dimension, Manhattan distance).
            audio.get_alibi_bias = _AlibiBias(dims=1, distance="manhattan")
        self.mask_time_prob = float(mask_time_prob)
        if self.mask_time_prob > 0:
            cfg = audio.modality_cfg
            # The settings the masking here assumes, which the released model
            # has: masked frames zeroed, no inverse masks, no extra or dropped
            # masks, no channel masks.
            expected = {
                "encoder_zero_mask": True,
                "inverse_mask": False,
                "add_masks": False,
                "mask_dropout": 0.0,
                "keep_masked_pct": 0.0,
                "mask_channel_prob": 0.0,
                "mask_prob_min": None,
            }
            for key, value in expected.items():
                if getattr(cfg, key) != value:
                    raise ValueError(
                        f"Emotion2vecFrontend masking expects {key}={value}, "
                        f"the model has {getattr(cfg, key)}."
                    )
        self.mask_time_length = int(mask_time_length)
        if self.freeze_encoder:
            model.requires_grad_(False)
            model.eval()
        self.featurizer = None
        if multilayer_feature:
            from espnet2.asr.frontend.espnet_ssl import Featureizer

            # The input to the blocks, then each block's output.
            self.featurizer = Featureizer(len(model.blocks) + 1)
        # The 8 blocks and the 4 blocks of the feature extractor's context
        # encoder (the "prenet") are the same kind of block.
        blocks = list(model.blocks) + list(audio.context_encoder.blocks)
        if sdpa:
            import types

            for block in blocks:
                if getattr(block.attn, "cosine_attention", False):
                    raise ValueError("sdpa does not cover cosine attention.")
                block.attn.forward = types.MethodType(_sdpa_alt_attention, block.attn)
        if compile_blocks:
            for block in blocks:
                block.compile(dynamic=True)
            # The convolutional feature encoder on the waveform as well.
            model.modality_encoders["AUDIO"].local_encoder.compile(dynamic=True)

    def output_size(self) -> int:
        """Return the width of one output frame."""
        return int(self.encoder.cfg.get("embed_dim"))

    def _masked_features(self, extractor, speech, padding_mask) -> dict:
        """Run the feature extractor with time masks, as its forward does."""
        from funasr.models.emotion2vec.fairseq_modules import compute_mask_indices

        local = extractor.local_features(speech)
        frame_padding = extractor.convert_padding_mask(local, padding_mask)
        # The arguments of FunASR's own call, without the ones its copy of
        # the function lacks (add_masks off, no seeds).
        mask = compute_mask_indices(
            tuple(local.shape[:2]),
            frame_padding,
            self.mask_time_prob,
            self.mask_time_length,
            min_masks=1,
            require_same_masks=True,
            mask_dropout=0.0,
        )
        mask = torch.from_numpy(mask).to(local.device)
        return extractor.contextualized_features(
            local,
            padding_mask,
            True,
            False,
            clone_batch=1,
            mask_seeds=None,
            precomputed_mask=mask,
        )

    def train(self, mode: bool = True) -> "Emotion2vecFrontend":
        """Set the training mode, keeping a frozen encoder in evaluation mode."""
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self

    def forward(
        self, speech: torch.Tensor, speech_lengths: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode a batch of waveforms.

        Args:
            speech: Waveforms of shape ``(B, samples)``.
            speech_lengths: Valid sample count per waveform, shape ``(B,)``.

        Returns:
            tuple: Frames of shape ``(B, T, D)`` and the valid frame count per
            waveform.
        """
        if self.normalize is not None:
            speech, speech_lengths = self.normalize(speech, speech_lengths)
        # fairseq's convention: True marks padding.
        padding_mask = (
            torch.arange(speech.size(1), device=speech.device)[None, :]
            >= speech_lengths[:, None]
        )
        model = self.encoder
        extractor = model.modality_encoders["AUDIO"]
        extra = extractor.modality_cfg.num_extra_tokens
        with torch.set_grad_enabled(
            torch.is_grad_enabled() and not self.freeze_encoder
        ):
            if self.training and self.mask_time_prob > 0:
                out = self._masked_features(extractor, speech, padding_mask)
            else:
                out = extractor(
                    speech,
                    padding_mask,
                    False,
                    remove_masked=False,
                    clone_batch=1,
                    mask_seeds=None,
                    precomputed_mask=None,
                )
            x = out["x"]
            frame_padding = out["padding_mask"]
            alibi_bias = out.get("alibi_bias", None)
            alibi_scale = out.get("alibi_scale", None)
            if model.dropout_input is not None:
                x = model.dropout_input(x)
            states = [x]
            for i, block in enumerate(model.blocks):
                bias = alibi_bias
                if bias is not None and alibi_scale is not None:
                    scale = (
                        alibi_scale[i]
                        if alibi_scale.size(0) > 1
                        else alibi_scale.squeeze(0)
                    )
                    bias = bias * scale.type_as(bias)
                x, _ = block(x, padding_mask=frame_padding, alibi_bias=bias)
                states.append(x)
            if model.norm is not None:
                states[-1] = model.norm(states[-1])
        states = [state[:, extra:] for state in states]
        if self.featurizer is not None:
            if len(states) != self.featurizer.weights.numel():
                raise RuntimeError(
                    f"expected {self.featurizer.weights.numel()} states, "
                    f"got {len(states)}"
                )
            frames = self.featurizer(states)
        else:
            frames = states[-1]
        if frame_padding is None:
            frame_lengths = torch.full(
                (frames.size(0),), frames.size(1), device=frames.device
            )
        else:
            frame_lengths = (~frame_padding[:, extra:]).sum(dim=-1)
        return frames, frame_lengths.to(torch.long)


def load_s2t_model(model_tag: str) -> nn.Module:
    """Download an ESPnet speech-to-text model (such as OWSM) and build it.

    Args:
        model_tag: Model name on the Hugging Face Hub, such as
            ``espnet/owsm_v4_medium_1B``.

    Returns:
        nn.Module: The ``ESPnetS2TModel`` with its pre-trained weights.
    """
    from espnet_model_zoo.downloader import ModelDownloader

    from espnet2.tasks.s2t import S2TTask

    files = ModelDownloader().download_and_unpack(model_tag)
    model, _ = S2TTask.build_model_from_file(
        files["s2t_train_config"], files["s2t_model_file"], device="cpu"
    )
    return model


class OwsmFrontend(AbsFrontend):
    """Encoder of an ESPnet speech-to-text model, such as OWSM, on log-mel.

    Keeps the model's own feature extraction, its global feature normalisation
    and its encoder, which is exactly how the encoder saw speech in
    pre-training. The decoder, the CTC layer and SpecAugment are dropped.

    Args:
        s2t_model: ``ESPnetS2TModel``, normally from :func:`load_s2t_model`.
        freeze_subsampling: Whether to freeze the convolutions of the
            subsampling in front of the encoder blocks. Its output projection
            stays trainable, like the projection after a wav2vec 2.0 feature
            encoder.
        layer_drop_rate: Probability of skipping each encoder block during
            training. ``None`` keeps the value the model was trained with.
        pad_seconds: When set, zero-pad (or truncate) every waveform to this
            many seconds and encode it at full length, as OWSM's own inference
            does with 30 seconds. The returned lengths still cover only the
            frames of the real waveform. ``None`` encodes each waveform at its
            own length, which is several times cheaper.
        sampling_rate: Sampling rate of the waveforms, used with
            ``pad_seconds``.

    Examples:
        .. code-block:: yaml

            frontend:
              _target_: espnet3.systems.cls.src.frontend.OwsmFrontend
              s2t_model:
                _target_: espnet3.systems.cls.src.frontend.load_s2t_model
                model_tag: espnet/owsm_v4_medium_1B
    """

    def __init__(
        self,
        s2t_model: nn.Module,
        freeze_subsampling: bool = True,
        layer_drop_rate: Optional[float] = None,
        pad_seconds: Optional[float] = None,
        sampling_rate: int = 16000,
    ) -> None:
        """Keep the feature extraction, the normalisation and the encoder."""
        super().__init__()
        self.feature = s2t_model.frontend
        self.normalize = s2t_model.normalize
        self.encoder = s2t_model.encoder
        if freeze_subsampling:
            self.encoder.embed.conv.requires_grad_(False)
        if layer_drop_rate is not None:
            # The encoder reads this attribute on every forward pass.
            self.encoder.layer_drop_rate = layer_drop_rate

        self.pad_samples = None
        if pad_seconds is not None:
            if type(self.encoder.embed).__name__ != "Conv2dSubsampling8":
                raise ValueError(
                    "pad_seconds counts the real frames for Conv2dSubsampling8 "
                    f"only, but the encoder uses {type(self.encoder.embed).__name__}"
                )
            self.pad_samples = int(pad_seconds * sampling_rate)

    def output_size(self) -> int:
        """Return the width of one output frame."""
        return int(self.encoder.output_size())

    def forward(
        self, speech: torch.Tensor, speech_lengths: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode a batch of waveforms.

        Args:
            speech: Waveforms of shape ``(B, samples)``.
            speech_lengths: Valid sample count per waveform, shape ``(B,)``.

        Returns:
            tuple: Frames of shape ``(B, T, D)`` and the valid frame count per
            waveform.
        """
        real_lengths = speech_lengths
        if self.pad_samples is not None:
            real_lengths = torch.clamp(speech_lengths, max=self.pad_samples)
            speech = speech[:, : self.pad_samples]
            speech = F.pad(speech, (0, self.pad_samples - speech.size(1)))
            speech_lengths = torch.full_like(speech_lengths, self.pad_samples)

        feats, feats_lengths = self.feature(speech, speech_lengths)
        if self.normalize is not None:
            feats, feats_lengths = self.normalize(feats, feats_lengths)
        frames, frame_lengths, _ = self.encoder(feats, feats_lengths)

        if self.pad_samples is not None:
            _, real_feats_lengths = self.feature(speech, real_lengths)
            frame_lengths = real_feats_lengths
            # Conv2dSubsampling8: three time-axis convolutions, kernel 3,
            # stride 2, counted per utterance as ESPnet does.
            for _ in range(3):
                frame_lengths = (
                    torch.div(frame_lengths - 3, 2, rounding_mode="floor") + 1
                )
        return frames, frame_lengths.to(torch.long)


def _sinusoidal_positions(
    length: int, dim: int, device: torch.device
) -> torch.Tensor:
    """Return the fixed sinusoidal position table of the original Transformer."""
    position = torch.arange(length, device=device, dtype=torch.float)[:, None]
    scale = torch.exp(
        torch.arange(0, dim, 2, device=device, dtype=torch.float)
        * (-math.log(10000.0) / dim)
    )
    table = torch.zeros(length, dim, device=device)
    table[:, 0::2] = torch.sin(position * scale)
    table[:, 1::2] = torch.cos(position * scale)
    return table


class LogMelTransformerFrontend(AbsFrontend):
    """Plain transformer encoder on log-mel features, trained from scratch.

    The waveform becomes log-mel filterbank features (ESPnet2's
    ``DefaultFrontend``), optionally masked by SpecAugment in training, then
    normalised: by ``normalize`` when given (as ESPnet2's ASR model does, e.g.
    ``GlobalMVN`` with statistics of the training set), otherwise standardised
    per utterance and per mel bin over its own frames. Strided 1-D
    convolutions bring the frames to the encoder width (with strides
    ``(1, 2)`` and a 10 ms hop: one frame every 20 ms, as in HuBERT), fixed
    sinusoidal positions are added, and pre-LayerNorm transformer layers
    follow, closed by a final LayerNorm. The layers are PyTorch's
    ``nn.TransformerEncoderLayer``, whose attention runs on
    ``scaled_dot_product_attention``.

    With the defaults (24 layers, width 1024, 16 heads, FFN 4096) the encoder
    has the depth and width of HuBERT Large and about 306M parameters, so that
    a model trained from scratch can be compared with a pre-trained one of the
    same size.

    Args:
        fs: Sampling rate of the waveforms.
        n_fft: FFT size of the log-mel features.
        win_length: Window length in samples.
        hop_length: Hop length in samples.
        n_mels: Number of mel bins.
        d_model: Width of the encoder.
        num_layers: Number of transformer layers.
        num_heads: Number of attention heads.
        ffn_dim: Width of the feed-forward block of each layer.
        dropout: Dropout of the input, the attention and the feed-forward
            blocks.
        conv_strides: Stride of each convolution (kernel 3) in front of the
            layers; their product is the frame subsampling.
        specaug: Optional SpecAugment module (``espnet2.asr.specaug.specaug.
            SpecAug``), applied to the log-mel features in training only.
        normalize: Optional ESPnet2 normalisation layer (``AbsNormalize``,
            e.g. ``espnet2.layers.global_mvn.GlobalMVN`` on the
            ``logmel_stats.npz`` that ``collect_stats`` writes), applied after
            SpecAugment as in ESPnet2's ASR model. Without it each utterance is
            standardised over its own frames; SpecAugment's zeroed frames then
            enter those statistics and shift the unmasked frames too, so give
            a normalisation with fixed statistics when SpecAugment is on.
        compile_layers: Whether to compile each layer with ``torch.compile``
            (``dynamic=True``), as in :class:`Wav2Vec2Frontend`.
        compile_mode: ``mode`` given to ``torch.compile``.
        max_train_crop: In training, cut every waveform of a batch to the
            shortest one when that removes at most this fraction of the padded
            length (``0`` never cuts). A batch without padding needs no
            attention mask and runs on the fastest attention kernel; see
            :class:`Wav2Vec2Frontend`.

    Examples:
        .. code-block:: yaml

            frontend:
              _target_: espnet3.systems.cls.src.frontend.LogMelTransformerFrontend
              num_layers: 24
              d_model: 1024
              specaug:
                _target_: espnet2.asr.specaug.specaug.SpecAug
                apply_time_warp: false
                time_mask_width_ratio_range: [0.0, 0.05]
    """

    def __init__(
        self,
        fs: int = 16000,
        n_fft: int = 512,
        win_length: int = 400,
        hop_length: int = 160,
        n_mels: int = 80,
        d_model: int = 1024,
        num_layers: int = 24,
        num_heads: int = 16,
        ffn_dim: int = 4096,
        dropout: float = 0.1,
        conv_strides: Sequence[int] = (1, 2),
        specaug: Optional[nn.Module] = None,
        normalize: Optional[nn.Module] = None,
        compile_layers: bool = False,
        compile_mode: Optional[str] = None,
        max_train_crop: float = 0.0,
    ) -> None:
        """Build the feature extraction and the encoder with random weights."""
        super().__init__()
        self.feature = DefaultFrontend(
            fs=fs,
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            n_mels=n_mels,
        )
        self.specaug = specaug
        self.normalize = normalize
        self.d_model = int(d_model)
        self.conv_strides = tuple(int(stride) for stride in conv_strides)
        self.max_train_crop = float(max_train_crop)

        convs = []
        channels = int(n_mels)
        for stride in self.conv_strides:
            convs += [
                nn.Conv1d(channels, self.d_model, 3, stride=stride, padding=1),
                nn.GELU(),
            ]
            channels = self.d_model
        self.subsample = nn.Sequential(*convs)
        self.dropout = nn.Dropout(dropout)
        # One layer at a time: nn.TransformerEncoder deep-copies a single
        # layer, which would start every layer from the same weights.
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(
                self.d_model,
                num_heads,
                ffn_dim,
                dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(num_layers)
        )
        self.final_norm = nn.LayerNorm(self.d_model)
        if compile_layers:
            for layer in self.layers:
                layer.compile(dynamic=True, mode=compile_mode)

    def output_size(self) -> int:
        """Return the width of one output frame."""
        return self.d_model

    def logmel(
        self, speech: torch.Tensor, speech_lengths: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return the log-mel features before SpecAugment and normalisation.

        ``ClsModel.collect_feats`` hands them to ``collect_stats``, which
        writes their statistics (``logmel_stats.npz``) for ``GlobalMVN``.
        """
        with torch.autocast(device_type=speech.device.type, enabled=False):
            return self.feature(speech.float(), speech_lengths)

    def _input_features(
        self, speech: torch.Tensor, speech_lengths: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Crop, log-mel, SpecAugment (training only) and normalise a batch."""
        if self.training and self.max_train_crop > 0:
            shortest = int(speech_lengths.min())
            if shortest >= (1 - self.max_train_crop) * speech.size(1):
                speech = speech[:, :shortest]
                speech_lengths = torch.full_like(speech_lengths, shortest)

        # The STFT, the log and the normalisation run in fp32 even under bf16
        # autocast.
        with torch.autocast(device_type=speech.device.type, enabled=False):
            feats, feat_lengths = self.feature(speech.float(), speech_lengths)
            if self.specaug is not None and self.training:
                feats, feat_lengths = self.specaug(feats, feat_lengths)
            if self.normalize is not None:
                feats, feat_lengths = self.normalize(feats, feat_lengths)
            else:
                feats = self._standardise(feats, feat_lengths)
        return feats, feat_lengths

    @staticmethod
    def _standardise(feats: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Standardise each utterance per mel bin over its own frames."""
        valid = (
            torch.arange(feats.size(1), device=feats.device)[None, :]
            < lengths[:, None]
        ).unsqueeze(-1).to(feats.dtype)
        count = valid.sum(dim=1, keepdim=True).clamp(min=1)
        mean = (feats * valid).sum(dim=1, keepdim=True) / count
        variance = (((feats - mean) * valid) ** 2).sum(dim=1, keepdim=True) / count
        return (feats - mean) / torch.sqrt(variance + 1.0e-5) * valid

    def forward(
        self, speech: torch.Tensor, speech_lengths: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode a batch of waveforms.

        Args:
            speech: Waveforms of shape ``(B, samples)``.
            speech_lengths: Valid sample count per waveform, shape ``(B,)``.

        Returns:
            tuple: Frames of shape ``(B, T, D)`` and the valid frame count per
            waveform.
        """
        feats, feat_lengths = self._input_features(speech, speech_lengths)

        frames = self.subsample(feats.transpose(1, 2)).transpose(1, 2)
        frame_lengths = feat_lengths
        for stride in self.conv_strides:
            frame_lengths = torch.div(frame_lengths - 1, stride, rounding_mode="floor") + 1
        positions = _sinusoidal_positions(frames.size(1), self.d_model, frames.device)
        frames = self.dropout(frames + positions.to(frames.dtype))

        padding = (
            torch.arange(frames.size(1), device=frames.device)[None, :]
            >= frame_lengths[:, None]
        )
        # Without padding, no mask: SDPA then takes its fastest kernel.
        mask = padding if bool(padding.any()) else None
        for layer in self.layers:
            frames = layer(frames, src_key_padding_mask=mask)
        return self.final_norm(frames), frame_lengths.to(torch.long)


class LogMelEncoderFrontend(LogMelTransformerFrontend):
    """An ESPnet2 encoder (e.g. Conformer, E-Branchformer) on log-mel features.

    The same input stage as :class:`LogMelTransformerFrontend` (log-mel
    features, optional SpecAugment in training, normalisation (``normalize``,
    or per-utterance standardisation without it) and strided 1-D convolutions to the encoder width), followed by an ESPnet2
    ``AbsEncoder`` instead of the plain transformer layers. The encoder's own
    input layer is not used (``input_layer: null``): it adds its positional
    encoding to the frames of the convolutions, so all the models trained from
    scratch share the input stage and differ only in their encoder blocks.

    Config alone cannot do this: ESPnet2 encoders take features and lengths,
    not waveforms, and return a 3-tuple, while ``ClsModel`` expects a frontend
    that maps waveforms to frames.

    Args:
        encoder: A partially instantiated ESPnet2 encoder (``_partial_: true``);
            it is called with ``input_size=d_model``. Give it
            ``output_size: d_model`` and ``input_layer: null``.
        compile_layers: Whether to compile each encoder block with
            ``torch.compile`` (``dynamic=True``).
        Other arguments: as in :class:`LogMelTransformerFrontend`.

    Examples:
        .. code-block:: yaml

            frontend:
              _target_: espnet3.systems.cls.src.frontend.LogMelEncoderFrontend
              d_model: 1024
              encoder:
                _target_: espnet2.asr.encoder.conformer_encoder.ConformerEncoder
                _partial_: true
                output_size: 1024
                attention_heads: 16
                linear_units: 4096
                num_blocks: 12
                input_layer: null
                use_sdpa: true
    """

    def __init__(
        self,
        encoder,
        fs: int = 16000,
        n_fft: int = 512,
        win_length: int = 400,
        hop_length: int = 160,
        n_mels: int = 80,
        d_model: int = 1024,
        conv_strides: Sequence[int] = (1, 2),
        specaug: Optional[nn.Module] = None,
        normalize: Optional[nn.Module] = None,
        compile_layers: bool = False,
        compile_mode: Optional[str] = None,
        max_train_crop: float = 0.0,
    ) -> None:
        """Build the input stage and the encoder with random weights."""
        super().__init__(
            fs=fs,
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            n_mels=n_mels,
            d_model=d_model,
            num_layers=0,
            conv_strides=conv_strides,
            specaug=specaug,
            normalize=normalize,
            compile_layers=False,
            max_train_crop=max_train_crop,
        )
        # Parts of the plain transformer that this frontend does not use.
        del self.layers, self.final_norm, self.dropout
        self.encoder = encoder(input_size=self.d_model)
        if self.encoder.output_size() != self.d_model:
            raise ValueError(
                f"encoder output_size {self.encoder.output_size()} "
                f"must equal d_model {self.d_model}"
            )
        # Plain (absolute-position) attention on SDPA can run on the flash
        # kernel when a batch has no padding, but ESPnet2 encoders always pass
        # a padding mask. Their attention layers skip it when told the batch
        # has none (set per batch in `forward`). Relative-position attention
        # adds a position term to the scores and cannot use flash anyway.
        self._sdpa_attention = [
            module
            for module in self.encoder.modules()
            if type(module).__name__ == "MultiHeadedAttention"
            and getattr(module, "use_sdpa", False)
        ]
        if compile_layers:
            for block in self.encoder.encoders:
                block.compile(dynamic=True, mode=compile_mode)

    def forward(
        self, speech: torch.Tensor, speech_lengths: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode a batch of waveforms into ``(B, T, d_model)`` frames."""
        feats, feat_lengths = self._input_features(speech, speech_lengths)

        frames = self.subsample(feats.transpose(1, 2)).transpose(1, 2)
        frame_lengths = feat_lengths
        for stride in self.conv_strides:
            frame_lengths = (
                torch.div(frame_lengths - 1, stride, rounding_mode="floor") + 1
            )
        if self._sdpa_attention:
            no_padding = bool((frame_lengths == frames.size(1)).all())
            for module in self._sdpa_attention:
                module.skip_mask = no_padding
        frames, frame_lengths, _ = self.encoder(frames, frame_lengths)
        return frames, frame_lengths.to(torch.long)
