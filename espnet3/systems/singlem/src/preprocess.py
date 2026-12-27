"""Preprocessing of EEG recordings into SingLEM token sequences.

The steps are those of Sukhbaatar et al., arXiv 2509.17920v3, Sec. III-A:
zero-phase FIR band-pass, power-line notch, resampling to 128 Hz, removal of
high-amplitude samples (which split a channel into clean segments) and
scaling. Each clean segment is then cut into sequences of consecutive tokens.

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
    "cut_clean_sequences",
    "preprocess_signal",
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


def cut_clean_sequences(
    channel: np.ndarray, settings: Mapping[str, Any] = DEFAULT_SETTINGS
) -> Iterator[tuple[int, int, np.ndarray]]:
    """Yield token sequences from the clean segments of one channel.

    A sample above ``reject_uv`` is removed and splits the channel; no
    sequence crosses it. The tokens of each clean segment are taken from its
    start in groups of ``max_tokens``; the rest forms one shorter sequence if
    it holds at least ``min_tokens``. Consecutive sequences overlap by
    ``token_len - token_hop`` samples, as consecutive tokens do.

    Args:
        channel: One channel, ``(time,)``, in microvolts.
        settings: Values as in :data:`DEFAULT_SETTINGS`.

    Yields:
        tuple: ``(start, n_tokens, samples)``, ``start`` being the first
        sample of the sequence in ``channel``.

    Examples:
        >>> cfg = {"token_len": 4, "token_hop": 3, "max_tokens": 3,
        ...        "min_tokens": 2, "reject_uv": 100.0}
        >>> x = np.zeros(30); x[20] = 500.0
        >>> [(s, n) for s, n, _ in cut_clean_sequences(x, cfg)]
        [(0, 3), (9, 3), (21, 2)]
    """
    token_len, hop = int(settings["token_len"]), int(settings["token_hop"])
    max_tokens, min_tokens = int(settings["max_tokens"]), int(settings["min_tokens"])
    clean = np.abs(channel) <= float(settings["reject_uv"])
    edges = np.diff(np.concatenate(([0], clean.astype(np.int8), [0])))
    for seg_start, seg_end in zip(
        np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    ):
        length = seg_end - seg_start
        if length < token_len:
            continue
        total = (length - token_len) // hop + 1
        for first in range(0, total, max_tokens):
            n_tokens = int(min(max_tokens, total - first))
            if n_tokens < min_tokens:
                break
            start = int(seg_start + first * hop)
            span = sequence_samples(n_tokens, settings)
            yield start, n_tokens, channel[start : start + span]
