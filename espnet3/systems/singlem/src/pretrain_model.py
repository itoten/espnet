"""SingLEM masked-autoencoder pretraining as an ESPnet3 model.

The network is the official SingLEM pretraining model
(:class:`espnet3.systems.singlem.src.model.EDModel`, used unchanged). This
module adds what the official code does not publish: cutting a single-channel
window into overlapping tokens and the pretraining loss of Sukhbaatar et al.,
"SingLEM: Single-Channel Large EEG Model" (IEEE JBHI 2026, arXiv 2509.17920v3,
Sec. III-D):

``L = w_masked * L_masked + w_unmasked * L_unmasked + w_band * L_band``

where ``L_masked`` and ``L_unmasked`` are Huber losses between the input and
the reconstructed tokens, averaged over the masked and the unmasked tokens,
and ``L_band`` is the squared error between the 13-50 Hz components of the
input and the reconstructed tokens, averaged over all tokens.

The paper does not give the loss weights, the Huber threshold or how the
13-50 Hz filter is built. The defaults here are choices, not the authors'
values: equal weights, ``torch``'s default Huber threshold (1.0), and a
zero-phase FFT mask over each 1-second token (at 128 Hz the bins are 1 Hz
apart, so 13-50 Hz is kept exactly).
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from espnet3.systems.singlem.src.model import Config, EDModel

__all__ = ["SingLEMPretrainModel", "build_singlem_config"]


def build_singlem_config(overrides: Optional[Mapping[str, Any]] = None) -> Config:
    """Return an official SingLEM ``Config`` with some fields replaced.

    Args:
        overrides: Field name to value, e.g. ``{"mask_prob": 0.5}``. Every
            name must be a field of the official ``Config``.

    Returns:
        Config: A new instance; the class defaults are left unchanged.

    Raises:
        ValueError: If a name is not a field of ``Config``.
    """
    config = Config()
    for name, value in (overrides or {}).items():
        if not hasattr(Config, name):
            raise ValueError(f"Unknown SingLEM config field: {name!r}")
        setattr(config, name, value)
    return config


class SingLEMPretrainModel(nn.Module):
    """Pretrain SingLEM by reconstructing masked single-channel EEG tokens.

    Each batch item is one window of one EEG channel, already filtered,
    resampled to 128 Hz and scaled as the paper describes (microvolts times
    ``1e-2``). The window is cut into tokens of ``token_len`` samples every
    ``token_hop`` samples, so a window of ``(L - 1) * token_hop + token_len``
    samples gives ``L`` tokens.

    Args:
        singlem_config: Overrides of the official SingLEM ``Config``. The
            official defaults are the paper's architecture (Sec. IV-E).
        token_hop: Samples between token starts; the paper uses 96 (tokens of
            128 samples overlapping by 32).
        masked_weight: Weight of the Huber loss over the masked tokens.
        unmasked_weight: Weight of the Huber loss over the unmasked tokens.
        band_weight: Weight of the 13-50 Hz loss.
        huber_delta: Threshold of the Huber loss.
        huber_reduction: How the Huber loss of one token is reduced over its
            samples: ``"mean"`` or ``"sum"``. The paper does not say; with
            ``"mean"`` next to a summed band error, the band term dominates.
        band_hz: Lower and upper edge of the band compared by ``L_band``, in
            Hz, both kept.
        band_reduction: How the squared error of one token is reduced:
            ``"sum"`` (the squared norm of the paper's equation) or
            ``"mean"``.
        sample_rate: Sampling rate of the windows, in Hz.

    Raises:
        ValueError: If an argument is out of range.

    Examples:
        Selected from a recipe's ``conf/training.yaml``:

        .. code-block:: yaml

            model:
              _target_: espnet3.systems.singlem.src.pretrain_model.SingLEMPretrainModel
              token_hop: 96
              masked_weight: 1.0
              unmasked_weight: 1.0
              band_weight: 1.0
    """

    def __init__(
        self,
        singlem_config: Optional[Mapping[str, Any]] = None,
        token_hop: int = 96,
        masked_weight: float = 1.0,
        unmasked_weight: float = 1.0,
        band_weight: float = 1.0,
        huber_delta: float = 1.0,
        huber_reduction: str = "mean",
        band_hz: Tuple[float, float] = (13.0, 50.0),
        band_reduction: str = "sum",
        sample_rate: int = 128,
    ) -> None:
        """Build the official pretraining network and the band mask."""
        super().__init__()
        self.config = build_singlem_config(singlem_config)
        self.token_len = int(self.config.token_len)
        self.token_hop = int(token_hop)
        if not 0 < self.token_hop <= self.token_len:
            raise ValueError(
                f"token_hop must be in (0, {self.token_len}], got {token_hop}"
            )
        if band_reduction not in ("sum", "mean"):
            raise ValueError(
                f"band_reduction must be 'sum' or 'mean', got {band_reduction!r}"
            )
        if huber_reduction not in ("sum", "mean"):
            raise ValueError(
                f"huber_reduction must be 'sum' or 'mean', got {huber_reduction!r}"
            )
        low, high = (float(edge) for edge in band_hz)
        if not 0.0 <= low < high <= sample_rate / 2:
            raise ValueError(f"band_hz must lie in [0, {sample_rate / 2}]: {band_hz}")

        self.weights = {
            "masked": float(masked_weight),
            "unmasked": float(unmasked_weight),
            "band": float(band_weight),
        }
        self.huber_delta = float(huber_delta)
        self.huber_reduction = huber_reduction
        self.band_reduction = band_reduction

        self.network = EDModel(self.config)

        freqs = torch.fft.rfftfreq(self.token_len, d=1.0 / float(sample_rate))
        self.register_buffer(
            "band_mask", ((freqs >= low) & (freqs <= high)).float(), persistent=False
        )

    @property
    def encoder(self) -> nn.Module:
        """The SingLEM encoder, the part kept for downstream use."""
        return self.network.encoder

    def tokenize(self, eeg: torch.Tensor) -> torch.Tensor:
        """Cut single-channel windows into overlapping tokens.

        Args:
            eeg: Windows of shape ``(B, T)`` or ``(B, T, 1)``.

        Returns:
            torch.Tensor: Tokens of shape ``(B, L, token_len)``.

        Raises:
            ValueError: If the window holds no whole token, more tokens than
                the model's ``max_seq_len``, or more than one channel.
        """
        if eeg.dim() == 3:
            if eeg.size(-1) != 1:
                raise ValueError(
                    f"SingLEM takes one channel per item, got {eeg.size(-1)}"
                )
            eeg = eeg[..., 0]
        if eeg.dim() != 2:
            raise ValueError(f"eeg must be (B, T), got shape {tuple(eeg.shape)}")
        if eeg.size(1) < self.token_len:
            raise ValueError(
                f"A window of {eeg.size(1)} samples holds no {self.token_len}-"
                "sample token"
            )
        # The official encoder reshapes with ``view``, so the tokens must be
        # contiguous; ``unfold`` returns an overlapping view.
        tokens = eeg.unfold(1, self.token_len, self.token_hop).contiguous()
        if tokens.size(1) > self.config.max_seq_len:
            raise ValueError(
                f"{tokens.size(1)} tokens exceed max_seq_len={self.config.max_seq_len}"
            )
        return tokens

    def extract_band(self, tokens: torch.Tensor) -> torch.Tensor:
        """Return the band component of each token by a zero-phase FFT mask."""
        spectrum = torch.fft.rfft(tokens, dim=-1)
        return torch.fft.irfft(spectrum * self.band_mask, n=self.token_len, dim=-1)

    def compute_losses(
        self,
        tokens: torch.Tensor,
        recons: torch.Tensor,
        mask_idx: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Compute the three loss terms of the paper and their sum.

        Args:
            tokens: Input tokens, ``(B, L, token_len)``.
            recons: Reconstructed tokens, same shape.
            mask_idx: Indices of the masked tokens, ``(B, M)``.

        Returns:
            Dict[str, torch.Tensor]: ``loss`` and the terms ``masked``,
            ``unmasked`` and ``band``.
        """
        batch, length, _ = tokens.shape
        masked = torch.zeros(batch, length, dtype=torch.bool, device=tokens.device)
        masked.scatter_(1, mask_idx, True)

        per_token = F.huber_loss(
            recons, tokens, reduction="none", delta=self.huber_delta
        )
        if self.huber_reduction == "sum":
            per_token = per_token.sum(dim=-1)
        else:
            per_token = per_token.mean(dim=-1)
        zero = per_token.new_zeros(())
        loss_masked = per_token[masked].mean() if masked.any() else zero
        loss_unmasked = per_token[~masked].mean() if (~masked).any() else zero

        band_error = (self.extract_band(tokens) - self.extract_band(recons)) ** 2
        if self.band_reduction == "sum":
            band_error = band_error.sum(dim=-1)
        else:
            band_error = band_error.mean(dim=-1)
        loss_band = band_error.mean()

        loss = (
            self.weights["masked"] * loss_masked
            + self.weights["unmasked"] * loss_unmasked
            + self.weights["band"] * loss_band
        )
        return {
            "loss": loss,
            "masked": loss_masked,
            "unmasked": loss_unmasked,
            "band": loss_band,
        }

    def forward(
        self,
        eeg: torch.Tensor,
        eeg_lengths: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], torch.Tensor]:
        """Mask, reconstruct and score a batch of single-channel windows.

        Args:
            eeg: Windows of shape ``(B, T)`` or ``(B, T, 1)``.
            eeg_lengths: Valid samples per window. Every window of a batch
                must have the same length; checked when given.
            **kwargs: Unused extra batch entries.

        Returns:
            tuple: ``(loss, stats, weight)`` as ESPnet3's trainer expects.

        Raises:
            ValueError: If the windows of a batch differ in length.
        """
        if eeg_lengths is not None and not torch.all(eeg_lengths == eeg.size(1)):
            raise ValueError(
                "SingLEM pretraining takes windows of one length per batch, got "
                f"lengths {eeg_lengths.unique().tolist()}"
            )
        tokens = self.tokenize(eeg.float())
        recons, mask_idx, _ = self.network(tokens)
        losses = self.compute_losses(tokens, recons, mask_idx)
        stats = {name: value.detach() for name, value in losses.items()}
        weight = torch.tensor(
            tokens.size(0), dtype=losses["loss"].dtype, device=tokens.device
        )
        return losses["loss"], stats, weight
