"""Preprocessing of EEG recordings into SingLEM token sequences.

The steps are those of Sukhbaatar et al., arXiv 2509.17920v3, Sec. III-A:
zero-phase FIR band-pass, power-line notch, resampling to 128 Hz, removal of
high-amplitude samples (which split a channel into clean segments) and
scaling. Sequences of consecutive tokens are then drawn at random within a clean
segment (Sec. III-E): segments are stored in pieces, and the dataset draws a
start in a piece each time it is read.

The paper gives the band (0.5-50 Hz) but not the FIR design, the notch's
frequency and width, or the shortest sequence; those are settings here. The
FIR filter is ``mne.filter.filter_data`` with MNE's default design.
"""

from __future__ import annotations

from math import gcd
from typing import Any, Iterator, Mapping

import numpy as np

__all__ = [
    "DEFAULT_SETTINGS",
    "cut_clean_pieces",
    "draw_sequence",
    "preprocess_signal",
    "scale_piece",
    "sequence_samples",
]

DEFAULT_SETTINGS: dict[str, Any] = {
    "bandpass_hz": (0.5, 50.0),
    "notch_quality": 30.0,
    "sample_rate": 128,
    # Samples above this many microvolts are removed.
    "reject_uv": 100.0,
    # Applied to microvolts; the paper's 1e4 on volts.
    "scale": 0.01,
    "token_len": 128,
    "token_hop": 96,
    # The model's `max_seq_len`, and the shortest sequence in which half of
    # the tokens can be masked and half kept.
    "max_tokens": 16,
    "min_tokens": 2,
}


def sequence_samples(n_tokens: int, settings: Mapping[str, Any]) -> int:
    """Return the samples spanned by ``n_tokens`` consecutive tokens.

    Examples:
        >>> sequence_samples(16, DEFAULT_SETTINGS)
        1568
    """
    return (int(n_tokens) - 1) * int(settings["token_hop"]) + int(settings["token_len"])


def preprocess_signal(
    signal: np.ndarray,
    rate: float,
    line_freq_hz: float,
    settings: Mapping[str, Any] = DEFAULT_SETTINGS,
) -> np.ndarray:
    """Band-pass, notch and resample a recording.

    Args:
        signal: Recording of shape ``(channels, time)`` in microvolts.
        rate: Its sampling rate, in Hz; a whole number.
        line_freq_hz: Mains frequency where it was recorded, in Hz.
        settings: Values as in :data:`DEFAULT_SETTINGS`.

    Returns:
        np.ndarray: ``(channels, time')`` at ``settings["sample_rate"]``, in
        microvolts, float64. Scaling is left to the caller, because samples
        are rejected in microvolts first.

    Raises:
        ValueError: If the rate is not a whole number or a sample is not
            finite (one such sample would spread through the filters).
    """
    from mne.filter import filter_data
    from scipy.signal import filtfilt, iirnotch, resample_poly

    if float(rate) != round(float(rate)):
        raise ValueError(f"Sampling rate must be a whole number, got {rate}")
    rate = int(round(float(rate)))
    signal = np.asarray(signal, dtype=np.float64)
    if not np.isfinite(signal).all():
        raise ValueError("The recording holds samples that are not finite")

    low, high = (float(edge) for edge in settings["bandpass_hz"])
    signal = filter_data(
        signal,
        rate,
        low,
        high,
        method="fir",
        phase="zero",
        fir_design="firwin",
        verbose="ERROR",
    )
    if line_freq_hz < rate / 2:
        b, a = iirnotch(float(line_freq_hz), float(settings["notch_quality"]), fs=rate)
        signal = filtfilt(b, a, signal, axis=-1)
    target = int(settings["sample_rate"])
    if target != rate:
        common = gcd(target, rate)
        signal = resample_poly(signal, target // common, rate // common, axis=-1)
    return signal


def cut_clean_pieces(
    channel: np.ndarray, settings: Mapping[str, Any] = DEFAULT_SETTINGS
) -> Iterator[tuple[int, int, np.ndarray]]:
    """Yield the pieces of one channel that sequences are drawn from.

    A sample above ``reject_uv`` is removed and splits the channel into clean
    segments. The paper (Sec. III-E) samples sequences at random within a
    segment. To let one stored item serve one random draw, the possible
    sequence starts of a segment are divided into consecutive ranges, one per
    ``max_tokens`` tokens of the segment, and each range is stored with the
    samples a sequence starting anywhere in it needs. Every position of the
    segment can thus be drawn, and long segments are drawn from in proportion
    to their length. :func:`draw_sequence` makes the draw.

    A segment shorter than ``max_tokens`` tokens is one piece, whose
    sequences hold as many tokens as fit; below ``min_tokens`` it is dropped.

    Args:
        channel: One channel, ``(time,)``, in microvolts.
        settings: Values as in :data:`DEFAULT_SETTINGS`.

    Yields:
        tuple: ``(start, n_tokens, samples)``: the first sample of the piece
        in ``channel``, the tokens of a sequence drawn from it, and the piece.

    Examples:
        >>> cfg = {"token_len": 4, "token_hop": 3, "max_tokens": 3,
        ...        "min_tokens": 2, "reject_uv": 100.0}
        >>> x = np.zeros(30); x[20] = 500.0
        >>> [(s, n, len(v)) for s, n, v in cut_clean_pieces(x, cfg)]
        [(0, 3, 14), (5, 3, 15), (21, 2, 9)]
    """
    token_len, hop = int(settings["token_len"]), int(settings["token_hop"])
    max_tokens, min_tokens = int(settings["max_tokens"]), int(settings["min_tokens"])
    clean = np.abs(channel) <= float(settings["reject_uv"])
    edges = np.diff(np.concatenate(([0], clean.astype(np.int8), [0])))
    for seg_start, seg_end in zip(
        np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    ):
        length = int(seg_end - seg_start)
        total = (length - token_len) // hop + 1 if length >= token_len else 0
        if total < min_tokens:
            continue
        n_tokens = min(max_tokens, total)
        span = sequence_samples(n_tokens, settings)
        n_starts = length - span + 1
        n_pieces = max(1, round(total / max_tokens))
        bounds = [n_starts * k // n_pieces for k in range(n_pieces + 1)]
        for first, last in zip(bounds[:-1], bounds[1:]):
            start = int(seg_start) + first
            yield start, n_tokens, channel[start : start + last - first - 1 + span]


# First two 16-bit samples that spell "wvpk" and "OggS". libsndfile takes a WAV
# item whose data starts so for another format and refuses to read it.
_MARKERS = tuple(np.frombuffer(m, dtype="<i2").astype(int) for m in (b"wvpk", b"OggS"))


def scale_piece(
    piece: np.ndarray, settings: Mapping[str, Any] = DEFAULT_SETTINGS
) -> np.ndarray:
    """Scale a piece and make it safe to store as a 16-bit PCM WAV item.

    Among millions of pieces some start, by chance, with two samples whose
    bytes are the marker of another format. The first sample of such a piece
    is lowered by 8 steps of the 16-bit scale (0.02 microvolts).

    Args:
        piece: ``(time,)``, in microvolts, within ``reject_uv``.
        settings: Values as in :data:`DEFAULT_SETTINGS`.

    Returns:
        np.ndarray: The scaled piece, float32, a copy.
    """
    scaled = piece.astype(np.float32) * np.float32(settings["scale"])
    for marker in _MARKERS:
        if np.abs(scaled[:2] * 32768.0 - marker).max() < 2.0:
            scaled[0] -= np.float32(8.0 / 32768.0)
    return scaled


def draw_sequence(
    piece: np.ndarray,
    n_tokens: int,
    random: bool,
    settings: Mapping[str, Any] = DEFAULT_SETTINGS,
) -> np.ndarray:
    """Return a sequence of ``n_tokens`` tokens from a stored piece.

    Args:
        piece: One item of :func:`cut_clean_pieces`, ``(time,)``.
        n_tokens: Tokens of the sequence.
        random: Draw the start uniformly, from torch's generator, which each
            dataloader worker seeds differently; else take the first one.
        settings: Values as in :data:`DEFAULT_SETTINGS`.

    Examples:
        >>> draw_sequence(np.zeros(2000), 16, random=True).shape
        (1568,)
    """
    import torch

    span = sequence_samples(n_tokens, settings)
    n_starts = len(piece) - span + 1
    start = int(torch.randint(n_starts, ())) if random else 0
    return piece[start : start + span]
