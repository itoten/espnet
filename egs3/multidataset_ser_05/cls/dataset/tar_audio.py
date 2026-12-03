"""Read one utterance stored inside a tar (e.g. an Emilia-YODAS WebDataset tar).

An utterance is addressed by ``<tar path>#<offset>+<size>``: the byte range of
the member's data in the tar, as ``local/index_emilia_yodas.py`` records it.
Reading it is one seek and one read, so the corpus stays packed and no
per-utterance file is created.
"""

from __future__ import annotations

import io
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

__all__ = ["format_tar_spec", "is_tar_spec", "parse_tar_spec", "read_tar_audio"]

SEPARATOR = "#"


def format_tar_spec(tar_path: str | Path, offset: int, size: int) -> str:
    """Return the address of a tar member's bytes.

    Args:
        tar_path: Path of the tar.
        offset: Offset of the member's data in the tar, in bytes.
        size: Size of the member's data, in bytes.

    Returns:
        ``<tar_path>#<offset>+<size>``.

    Examples:
        >>> format_tar_spec("/x/EN-B000000.tar", 1536, 2048)
        '/x/EN-B000000.tar#1536+2048'
    """
    return f"{tar_path}{SEPARATOR}{int(offset)}+{int(size)}"


def is_tar_spec(path: str) -> bool:
    """Return whether ``path`` addresses a tar member (``...tar#<offset>+<size>``).

    Examples:
        >>> is_tar_spec("/x/a.tar#0+10"), is_tar_spec("/x/a.wav")
        (True, False)
    """
    head, sep, tail = str(path).rpartition(SEPARATOR)
    return bool(sep) and head.endswith(".tar") and "+" in tail


def parse_tar_spec(spec: str) -> tuple[str, int, int]:
    """Split ``<tar path>#<offset>+<size>`` into its parts.

    Raises:
        ValueError: If ``spec`` is not such an address.

    Examples:
        >>> parse_tar_spec("/x/a.tar#1536+2048")
        ('/x/a.tar', 1536, 2048)
    """
    if not is_tar_spec(spec):
        raise ValueError(f"Not a tar member address <tar>#<offset>+<size>: {spec!r}")
    head, _, tail = str(spec).rpartition(SEPARATOR)
    offset, size = tail.split("+")
    return head, int(offset), int(size)


def read_tar_audio(spec: str, sample_rate: int = 16000) -> np.ndarray:
    """Decode one audio member of a tar as a mono float32 waveform.

    The bytes are decoded by libsndfile (MP3, FLAC, WAV, ...), averaged to
    mono and resampled with ``librosa.resample`` (soxr), the resampler ESPnet2's
    preprocessor uses for its noise and RIR files.

    Args:
        spec: ``<tar path>#<offset>+<size>``.
        sample_rate: Output sampling rate.

    Returns:
        np.ndarray: ``(samples,)`` float32 waveform at ``sample_rate``.

    Raises:
        ValueError: If ``spec`` is malformed or the tar is shorter than it says.
    """
    tar_path, offset, size = parse_tar_spec(spec)
    with open(tar_path, "rb") as fh:
        fh.seek(offset)
        data = fh.read(size)
    if len(data) != size:
        raise ValueError(f"{spec}: read {len(data)} of {size} bytes")
    array, source_rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    array = array.mean(axis=1)
    if source_rate != sample_rate:
        array = librosa.resample(array, orig_sr=source_rate, target_sr=sample_rate)
    return np.ascontiguousarray(array, dtype=np.float32)
