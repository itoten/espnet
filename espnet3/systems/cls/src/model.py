"""Utterance classifier built on a pre-trained speech encoder."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from espnet3.systems.cls.src.pooling import AttentiveStatisticsPooling

__all__ = [
    "ClassificationHead",
    "PointwiseConvHead",
    "MultiLayerFeatureHead",
    "WaveformNormalize",
    "ClsModel",
]

logger = logging.getLogger(__name__)


class WaveformNormalize(nn.Module):
    """Standardise a waveform with statistics taken over the training set.

    ``espnet2.layers.global_mvn.GlobalMVN`` cannot be used here: it masks
    padding through ``make_pad_mask``, which builds a square matrix over the
    sequence. That is affordable for a few hundred frames and not for the
    hundred thousand samples of a waveform.

    Args:
        stats_file: ``feats_stats.npz`` written by ``collect_stats``, holding
            ``count``, ``sum`` and ``sum_square`` over the raw waveform.
        eps: Floor on the deviation.

    Examples:
        >>> normalize = WaveformNormalize("exp/stats/train/feats_stats.npz")
        >>> lengths = torch.tensor([16000, 8000])
        >>> speech, lengths = normalize(torch.randn(2, 16000), lengths)
    """

    def __init__(self, stats_file: Union[str, Path], eps: float = 1.0e-6) -> None:
        """Read the statistics and keep the mean and deviation as buffers."""
        stats = np.load(str(stats_file))
        count = float(stats["count"])
        mean = float(stats["sum"]) / count
        variance = float(stats["sum_square"]) / count - mean * mean

        super().__init__()
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float))
        self.register_buffer(
            "std", torch.tensor(max(variance, 0.0) ** 0.5 + eps, dtype=torch.float)
        )

    def forward(
        self, speech: torch.Tensor, speech_lengths: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Standardise the waveform.

        Padding is left as it is: the encoder is told the true lengths through
        its attention mask, so the padded tail never reaches the pooling.

        Args:
            speech: Waveforms of shape ``(B, samples)``.
            speech_lengths: Valid sample count per waveform, shape ``(B,)``.

        Returns:
            tuple: The standardised waveforms and their unchanged lengths.
        """
        return (speech - self.mean) / self.std, speech_lengths


class ClassificationHead(nn.Module):
    """Fully connected head mapping a pooled vector to class logits.

    Args:
        input_size: Width of the pooled vector.
        hidden_size: Width of each hidden block.
        num_classes: Number of classes.
        num_layers: Hidden block count.
        dropout: Dropout probability, applied to the input and to every block.

    Examples:
        >>> head = ClassificationHead(2048, 1024, 8)
        >>> head(torch.randn(2, 2048)).shape
        torch.Size([2, 8])
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_classes: int,
        num_layers: int = 1,
        dropout: float = 0.5,
    ) -> None:
        """Build the dropout, the hidden blocks and the output projection."""
        super().__init__()
        if num_layers < 1:
            raise ValueError(f"num_layers must be at least 1, got {num_layers}")

        self.input_dropout = nn.Dropout(dropout)
        blocks = [
            nn.Sequential(
                nn.Linear(input_size, hidden_size),
                nn.LayerNorm(hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
        ]
        for _ in range(num_layers - 1):
            blocks.append(
                nn.Sequential(
                    nn.Linear(hidden_size, hidden_size),
                    nn.LayerNorm(hidden_size),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                )
            )
        self.blocks = nn.ModuleList(blocks)
        self.output = nn.Linear(hidden_size, num_classes)

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        """Map a pooled vector to logits.

        Args:
            pooled: Pooled representations of shape ``(B, input_size)``.

        Returns:
            torch.Tensor: Logits of shape ``(B, num_classes)``.
        """
        hidden = self.input_dropout(pooled)
        for block in self.blocks:
            hidden = block(hidden)
        return self.output(hidden)


class PointwiseConvHead(nn.Module):
    """Pointwise convolutions, a mean over the valid frames and two linear layers.

    The downstream model of Vox-Profile (Feng et al., 2025) and SAILER (its
    emotion system), which follows Pepino et al. (2021): three 1-D
    convolutions of kernel 1 (256 filters; ReLU and dropout after the first
    two), the mean over each sequence's valid frames, then
    ``Linear(256, 256) -> ReLU -> Linear(256, num_classes)`` without dropout.
    The layer sizes and order are those of Vox-Profile's released emotion
    models (``src/model/emotion/wavlm_emotion.py`` and ``whisper_emotion.py``
    of https://github.com/tiantiaf0627/vox-profile-release).

    ESPnet has no such head: ``espnet2.cls.decoder.LinearDecoder`` pools and
    applies one linear layer. The mean over the valid frames is ESPnet's
    ``espnet2.spk.pooling.mean_pooling.MeanPooling``.

    Args:
        input_size: Width of one input frame.
        num_classes: Number of classes.
        hidden_size: Filters of each convolution and width of the hidden
            linear layer.
        dropout: Dropout probability after the first two convolutions.

    Examples:
        >>> head = PointwiseConvHead(1024, 7)
        >>> head(torch.randn(2, 50, 1024), torch.tensor([50, 30])).shape
        torch.Size([2, 7])
    """

    def __init__(
        self,
        input_size: int,
        num_classes: int,
        hidden_size: int = 256,
        dropout: float = 0.1,
    ) -> None:
        """Build the convolutions, the pooling and the classifier."""
        from espnet2.spk.pooling.mean_pooling import MeanPooling

        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(input_size, hidden_size, 1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_size, hidden_size, 1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_size, hidden_size, 1),
        )
        self.pooling = MeanPooling(hidden_size)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, frames: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Map frames to logits.

        Args:
            frames: Frame representations of shape ``(B, T, input_size)``.
            lengths: Valid frame count per sequence, shape ``(B,)``.

        Returns:
            torch.Tensor: Logits of shape ``(B, num_classes)``.
        """
        hidden = self.conv(frames.transpose(1, 2))
        return self.classifier(self.pooling(hidden, lengths))


class MultiLayerFeatureHead(nn.Module):
    """Per-layer adapters, concatenation and channel-attentive pooling (MFA).

    Multi-layer feature aggregation as Li et al. (2025, w2v-BERT 2.0 for
    speaker verification, arXiv:2510.04213) build it: each hidden state of
    the encoder goes through its own small adapter,
    ``Linear(D, A) -> LayerNorm -> ReLU -> Linear(A, A)``,
    the adapted states are concatenated along the channels (``L * A``), and
    ESPnet's channel-attentive statistics pooling
    (``espnet2.spk.pooling.chn_attn_stat_pooling.ChnAttnStatPooling``, from
    ECAPA-TDNN) reduces them to one vector per utterance (weighted mean and
    deviation, ``2 * L * A``), which a linear layer maps to the classes.

    ESPnet has the pooling but not the per-layer adapters nor their
    concatenation (its ``Featureizer`` sums the layers with scalar weights,
    ``espnet2.spk`` projectors read one sequence), so only those are written
    here.

    Args:
        input_size: Width of one hidden state (``D``).
        num_layers: Number of hidden states per frame (``L``).
        num_classes: Number of classes.
        adapter_size: Width of each adapter's output (``A``).

    Examples:
        >>> head = MultiLayerFeatureHead(1024, 25, 7)
        >>> head(torch.randn(2, 50, 25, 1024), torch.tensor([50, 30])).shape
        torch.Size([2, 7])
    """

    def __init__(
        self,
        input_size: int,
        num_layers: int,
        num_classes: int,
        adapter_size: int = 128,
    ) -> None:
        """Build the adapters, the pooling and the classifier."""
        from espnet2.spk.pooling.chn_attn_stat_pooling import ChnAttnStatPooling

        super().__init__()
        self.num_layers = int(num_layers)
        self.adapters = nn.ModuleList(
            nn.Sequential(
                nn.Linear(input_size, adapter_size),
                nn.LayerNorm(adapter_size),
                nn.ReLU(),
                nn.Linear(adapter_size, adapter_size),
            )
            for _ in range(self.num_layers)
        )
        self.pooling = ChnAttnStatPooling(self.num_layers * adapter_size)
        self.classifier = nn.Linear(self.pooling.output_size(), num_classes)

    def forward(self, frames: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Map stacked hidden states to logits.

        Args:
            frames: Hidden states of shape ``(B, T, L, D)``.
            lengths: Valid frame count per sequence, shape ``(B,)``.

        Returns:
            torch.Tensor: Logits of shape ``(B, num_classes)``.
        """
        if frames.dim() != 4 or frames.size(2) != self.num_layers:
            raise ValueError(
                f"expected frames of shape (B, T, {self.num_layers}, D), "
                f"got {tuple(frames.shape)}"
            )
        adapted = torch.cat(
            [adapter(frames[:, :, i]) for i, adapter in enumerate(self.adapters)],
            dim=-1,
        )
        # ChnAttnStatPooling takes (B, channels, T).
        pooled = self.pooling(adapted.transpose(1, 2), lengths)
        return self.classifier(pooled)


class ClsModel(nn.Module):
    """Single-label utterance classifier over a pre-trained speech encoder.

    A frontend turns the waveform into frames, attentive statistics pooling
    reduces the frames to one vector per utterance, and a fully connected head
    produces class logits. With a fine-tuned WavLM Large frontend this is the
    baseline of the Interspeech 2025 Speech Emotion Recognition in
    Naturalistic Conditions challenge. Only the frontend changes between
    encoders; see ``espnet3.systems.cls.src.frontend``.

    Args:
        frontend: Module mapping ``(speech, speech_lengths)`` to
            ``(frames, frame_lengths)`` with an ``output_size()`` method, such
            as :class:`~espnet3.systems.cls.src.frontend.Wav2Vec2Frontend`.
        num_classes: Number of classes.
        head_size: Width of each hidden block in the head.
        head_layers: Hidden block count in the head.
        dropout: Dropout probability inside the head.
        class_weights: Per-class loss weights in ``token_list`` order, or a
            path to a file holding one weight per line. Usually the inverse
            class frequencies that ``prepare_labels`` writes.
        label_smoothing: Label smoothing of the cross-entropy, as
            ``lsm_weight`` of ESPnet2's classification model. 0 turns it off.
        head_type: ``"asp"`` for attentive statistics pooling followed by
            :class:`ClassificationHead` (``head_size``, ``head_layers``), or
            ``"pointwise_conv"`` for :class:`PointwiseConvHead`, Vox-Profile's
            downstream model (``head_size`` filters), or ``"mfa"`` for
            :class:`MultiLayerFeatureHead` over every hidden state (the
            frontend's ``stack_layers``; ``mfa_adapter_size`` per layer,
            ``head_size``, ``head_layers`` and ``dropout`` unused).
        mfa_adapter_size: Width of each layer's adapter with ``head_type``
            ``"mfa"``.
        init_param: Weights to start from, as ESPnet2's ``--init_param``
            (``<file>[:<src_key>[:<dst_key>[:<exclude_keys>]]]``, read by
            :func:`espnet2.torch_utils.load_pretrained_model.load_pretrained_model`),
            e.g. a ``*.ave_5best.pth`` of an earlier run. A state dict whose
            keys all carry the Lightning module's ``model.`` prefix is read
            with ``src_key`` ``model`` when none is given. The class weights
            are not taken from it (they belong to the new training data).

    The training batch may carry ``label_prob``, a ``(B, num_classes)``
    distribution over the classes per utterance (soft labels, e.g. a teacher's
    probabilities). The loss is then the cross-entropy against it, as
    ESPnet2's classification model computes it against its (mixup) one-hot
    targets, weighted by ``class_weights`` and normalised by the summed weight
    of each target, so a one-hot ``label_prob`` gives exactly the loss of the
    matching ``label``.

    Examples:
        Selected from a recipe's ``conf/training.yaml``:

        .. code-block:: yaml

            model:
              _target_: espnet3.systems.cls.src.model.ClsModel
              frontend:
                _target_: espnet3.systems.cls.src.frontend.Wav2Vec2Frontend
                encoder:
                  _target_: transformers.AutoModel.from_pretrained
                  pretrained_model_name_or_path: microsoft/wavlm-large
              num_classes: 7
              head_size: 1024
    """

    def __init__(
        self,
        frontend: nn.Module,
        num_classes: int,
        head_size: int = 1024,
        head_layers: int = 1,
        dropout: float = 0.5,
        class_weights: Optional[Union[str, Path, Sequence[float]]] = None,
        label_smoothing: float = 0.0,
        head_type: str = "asp",
        init_param: Optional[str] = None,
        mfa_adapter_size: int = 128,
    ) -> None:
        """Assemble the frontend, the pooling layer and the head."""
        super().__init__()
        self.frontend = frontend
        self.num_classes = int(num_classes)
        if not 0.0 <= label_smoothing < 1.0:
            raise ValueError(f"label_smoothing must be in [0, 1), got {label_smoothing}")
        # As `lsm_weight` of ESPnet2's classification model
        # (`nn.CrossEntropyLoss(label_smoothing=lsm_weight)`).
        self.label_smoothing = float(label_smoothing)

        self.head_type = str(head_type)
        if self.head_type == "asp":
            self.pooling = AttentiveStatisticsPooling(int(frontend.output_size()))
            self.head = ClassificationHead(
                self.pooling.output_size,
                head_size,
                self.num_classes,
                num_layers=head_layers,
                dropout=dropout,
            )
        elif self.head_type == "pointwise_conv":
            # The pooling is inside the head, after its convolutions.
            self.pooling = None
            self.head = PointwiseConvHead(
                int(frontend.output_size()),
                self.num_classes,
                hidden_size=head_size,
                dropout=dropout,
            )
        elif self.head_type == "mfa":
            layers = int(getattr(frontend, "output_layers", lambda: 1)())
            if layers < 2:
                raise ValueError(
                    "head_type 'mfa' needs a frontend with stack_layers."
                )
            self.pooling = None
            self.head = MultiLayerFeatureHead(
                int(frontend.output_size()),
                layers,
                self.num_classes,
                adapter_size=mfa_adapter_size,
            )
        else:
            raise ValueError(
                "head_type must be 'asp', 'pointwise_conv' or 'mfa', "
                f"got {head_type!r}"
            )

        # `from_pretrained` hands back a model in eval mode, and Lightning does
        # not switch modes when training starts. Left alone, the encoder would
        # train with its dropout disabled.
        self.train()

        if class_weights is None:
            self.register_buffer("class_weights", None)
        else:
            # A path is read here rather than in the config, because the file
            # comes from prepare_labels, a stage that runs after the config is
            # loaded.
            if isinstance(class_weights, (str, Path)):
                class_weights = Path(class_weights).read_text().split()
            weights = torch.tensor(
                [float(value) for value in class_weights], dtype=torch.float
            )
            if weights.numel() != self.num_classes:
                raise ValueError(
                    f"class_weights holds {weights.numel()} values but the model "
                    f"has {self.num_classes} classes"
                )
            self.register_buffer("class_weights", weights)

        if init_param:
            self._load_init_param(str(init_param))

    def _load_init_param(self, init_param: str) -> None:
        """Load starting weights through ESPnet2's ``load_pretrained_model``."""
        from espnet2.torch_utils.load_pretrained_model import load_pretrained_model
        from espnet2.torch_utils.safe_torch_load import safe_torch_load

        parts = init_param.split(":")
        path = parts[0]
        if not Path(path).is_file():
            raise FileNotFoundError(f"init_param: no such file: {path}")
        if len(parts) == 1:
            state = safe_torch_load(path, map_location="cpu")
            state = state.get("state_dict", state)
            src_key = (
                "model" if state and all(k.startswith("model.") for k in state) else ""
            )
            del state
            # Keep this run's class weights: they come from its own data.
            init_param = f"{path}:{src_key}::class_weights"
        load_pretrained_model(init_param, self, ignore_init_mismatch=False)
        logger.info("Initialised ClsModel from %s", init_param)

    def compute_logits(
        self, speech: torch.Tensor, speech_lengths: torch.Tensor
    ) -> torch.Tensor:
        """Map waveforms to class logits.

        Args:
            speech: Waveforms of shape ``(B, samples)``.
            speech_lengths: Valid sample count per waveform, shape ``(B,)``.

        Returns:
            torch.Tensor: Logits of shape ``(B, num_classes)``.
        """
        # ESPnet2's CommonPreprocessor returns the speech it reverberates or
        # adds noise to as float64 of shape (samples, 1): back to (B, samples)
        # in the model's dtype.
        if speech.dim() == 3 and speech.size(-1) == 1:
            speech = speech.squeeze(-1)
        if speech.dtype == torch.float64:
            speech = speech.float()
        frames, frame_lengths = self.frontend(speech, speech_lengths)
        if self.pooling is None:
            return self.head(frames, frame_lengths)
        return self.head(self.pooling(frames, frame_lengths))

    def forward(
        self,
        speech: torch.Tensor,
        speech_lengths: torch.Tensor,
        label: torch.Tensor,
        label_lengths: torch.Tensor,
        **kwargs: Any,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], torch.Tensor]:
        """Classify a batch and return its loss.

        Args:
            speech: Waveforms of shape ``(B, samples)``.
            speech_lengths: Valid sample count per waveform, shape ``(B,)``.
            label: Class indices of shape ``(B, 1)``.
            label_lengths: Label count per utterance, shape ``(B,)``. Every
                entry must be 1, since the model is single-label.
            **kwargs: Extra batch entries. ``label_prob`` (``(B, num_classes)``,
                with ``label_prob_lengths``) replaces ``label`` as the target
                of the loss and the accuracy (soft labels); the rest is unused.

        Returns:
            tuple: ``(loss, stats, weight)`` as ESPnet3's trainer expects.

        Raises:
            ValueError: If an utterance carries anything other than one label,
                or a label is not one of the model's classes.
        """
        if label.dim() != 2:
            raise ValueError(f"label must be (B, 1), got shape {tuple(label.shape)}")
        if not torch.all(label_lengths == 1):
            raise ValueError(
                "ClsModel is single-label, but the batch carries "
                f"{label_lengths.tolist()} labels per utterance"
            )

        target = label[:, 0].long()
        # A label outside the classes (such as the `<unk>` entry that ends the
        # token list, given to a label the training data never had) would
        # otherwise fail inside cross_entropy as an opaque CUDA assert.
        if bool(((target < 0) | (target >= self.num_classes)).any()):
            raise ValueError(
                f"label holds class indices {sorted(set(target.tolist()))}, but the "
                f"model has {self.num_classes} classes (0..{self.num_classes - 1}). "
                "A label missing from the token list maps to <unk>, which is not a "
                "class; check num_classes against the token list."
            )

        logits = self.compute_logits(speech, speech_lengths)
        label_prob = kwargs.get("label_prob")
        if label_prob is None:
            loss = F.cross_entropy(
                logits,
                target,
                weight=self.class_weights,
                label_smoothing=self.label_smoothing,
            )
        else:
            label_prob = self._check_label_prob(label_prob, logits)
            loss = self.soft_cross_entropy(logits, label_prob)
            target = label_prob.argmax(dim=-1)
        accuracy = (logits.argmax(dim=-1) == target).float().mean()
        stats = {"loss": loss.detach(), "acc": accuracy.detach()}
        weight = torch.tensor(speech.size(0), dtype=loss.dtype, device=loss.device)
        return loss, stats, weight

    def _check_label_prob(
        self, label_prob: torch.Tensor, logits: torch.Tensor
    ) -> torch.Tensor:
        """Return ``label_prob`` as ``(B, num_classes)`` floats, or raise."""
        if label_prob.dim() == 3 and label_prob.size(-1) == 1:
            label_prob = label_prob.squeeze(-1)
        if label_prob.shape != logits.shape:
            raise ValueError(
                f"label_prob must be (B, {self.num_classes}), got shape "
                f"{tuple(label_prob.shape)}"
            )
        label_prob = label_prob.to(dtype=torch.float32, device=logits.device)
        if bool((label_prob < 0).any()) or not torch.allclose(
            label_prob.sum(dim=-1),
            torch.ones(label_prob.size(0), device=label_prob.device),
            atol=1.0e-3,
        ):
            raise ValueError(
                "label_prob must hold one probability distribution per utterance "
                "(non-negative, summing to 1)"
            )
        return label_prob

    def soft_cross_entropy(
        self, logits: torch.Tensor, label_prob: torch.Tensor
    ) -> torch.Tensor:
        """Cross-entropy against class distributions, weighted as with labels.

        With weights ``w`` (``class_weights``, or ones) and the targets ``q``
        smoothed as ``F.cross_entropy`` smooths (``(1 - e) q + e / C``), the
        loss is ``sum_i sum_c w_c q_ic (-log p_ic) / sum_i sum_c w_c y_ic``,
        ``y`` the unsmoothed targets. For one-hot targets this equals
        ``F.cross_entropy(logits, index, weight=w, label_smoothing=e)``.

        Args:
            logits: ``(B, C)`` logits.
            label_prob: ``(B, C)`` target distributions.

        Returns:
            torch.Tensor: The scalar loss.

        Examples:
            >>> model.soft_cross_entropy(torch.zeros(1, 7), torch.eye(7)[:1])
            tensor(1.9459)
        """
        log_prob = F.log_softmax(logits.float(), dim=-1)
        num_classes = logits.size(-1)
        smoothed = (
            1.0 - self.label_smoothing
        ) * label_prob + self.label_smoothing / num_classes
        weights = (
            self.class_weights.to(log_prob)
            if self.class_weights is not None
            else torch.ones(num_classes, device=log_prob.device)
        )
        numerator = -(smoothed * weights * log_prob).sum()
        denominator = (label_prob * weights).sum()
        return numerator / denominator

    def collect_feats(
        self,
        speech: torch.Tensor,
        speech_lengths: torch.Tensor,
        **kwargs: Any,
    ) -> Dict[str, torch.Tensor]:
        """Expose the waveform so ``collect_stats`` can measure it.

        The stage reads these to write the waveform statistics that
        :class:`WaveformNormalize` applies, and the per-utterance lengths the
        dataloader batches by. A frontend with a ``logmel`` method (the
        log-mel frontends) also gives its log-mel features as ``logmel``,
        whose statistics (``logmel_stats.npz``) feed ESPnet2's ``GlobalMVN``,
        as ``feats_stats.npz`` does in an ESPnet2 ASR recipe.

        Args:
            speech: Waveforms of shape ``(B, samples)``.
            speech_lengths: Valid sample count per waveform, shape ``(B,)``.
            **kwargs: Unused extra batch entries.

        Returns:
            Dict[str, torch.Tensor]: The waveforms and their lengths, plus
            the log-mel features and their lengths for a log-mel frontend.
        """
        feats = {"feats": speech, "feats_lengths": speech_lengths}
        logmel = getattr(self.frontend, "logmel", None)
        if callable(logmel):
            feats["logmel"], feats["logmel_lengths"] = logmel(speech, speech_lengths)
        return feats
