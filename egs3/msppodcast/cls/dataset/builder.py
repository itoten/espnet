"""MSP-Podcast dataset builder (8 classes, Train and Development).

Reads ``labels_consensus.csv`` from the release's ``Labels.zip`` and the
recordings from its ``Audios.tar.gz``, both in place, keeps the eight emotion
classes including ``contempt`` (see ``dataset/config.yaml``), and drops
``O``/``X``. Only the ``Train``/``Development`` partitions feed training and
validation; the ``Test1``/``Test2`` manifests are built too so the model can
be scored on them. A recipe that needs only some partitions passes ``splits``
to ``is_built`` and ``build``. Audio is written as 16 kHz mono into
``$MSPPODCAST_OUTPUT/wav``.
"""

from __future__ import annotations

import csv
import io
import logging
import os
import shutil
import subprocess
import tarfile
import wave
import zipfile
from importlib import resources
from pathlib import Path
from typing import Iterator, Sequence

from espnet3.components.data.dataset_builder import DatasetBuilder
from espnet3.utils.config_utils import load_config_with_defaults

logger = logging.getLogger(__name__)


def _load_builder_config() -> dict:
    config_resource = resources.files(__package__).joinpath("config.yaml")
    with resources.as_file(config_resource) as config_path:
        return load_config_with_defaults(str(config_path), resolve=False)["builder"]


_CFG = _load_builder_config()
_EMOTION_CODES = {str(k): str(v) for k, v in _CFG["emotion_codes"].items()}
_DROP_CODES = {str(c) for c in _CFG["drop_codes"]}
_SPLIT_MAP = {str(k): str(v) for k, v in _CFG["split_map"].items()}
SPLITS: list[str] = [str(split) for split in _CFG["manifest_paths"]]


def iter_source_candidates(
    recipe_root: Path, source_dir: str | Path | None = None
) -> Iterator[Path]:
    """Yield the directories that may hold the release, in order."""
    if source_dir:
        yield Path(source_dir).expanduser()
    env_value = os.environ.get(str(_CFG["source_env_var"]))
    if env_value:
        yield Path(env_value).expanduser()
    yield recipe_root / _CFG["dataset_path"]


def missing_source_entries(root: Path) -> list[str]:
    """Return the release files that are absent under ``root``."""
    names = (str(_CFG["audio_archive"]), str(_CFG["labels_archive"]))
    return [str(root / name) for name in names if not (root / name).is_file()]


def resolve_source_root(
    recipe_root: Path, source_dir: str | Path | None = None
) -> Path:
    """Return the first candidate holding both the audio and the label archive.

    Raises:
        FileNotFoundError: If no candidate is complete.
    """
    checked = []
    for candidate in iter_source_candidates(recipe_root, source_dir):
        missing = missing_source_entries(candidate)
        if not missing:
            return candidate
        checked.append(f"{candidate} (missing: {', '.join(missing)})")
    raise FileNotFoundError(
        "MSP-Podcast release not found. Checked:\n  "
        + "\n  ".join(checked)
        + "\n\nThe corpus is released under a licence agreement and cannot be "
        f"downloaded by this recipe. Request it from\n  {_CFG['request_url']}\n"
        f"and set ${_CFG['source_env_var']} to the directory holding the "
        f"release files {_CFG['audio_archive']} and {_CFG['labels_archive']}."
    )


def resolve_data_root(recipe_root: Path) -> Path:
    """Return the directory holding the manifests, token list and WAV files.

    Returns:
        Path: ``$MSPPODCAST_OUTPUT`` when set, else ``<recipe_dir>/data``.
    """
    env_value = os.environ.get(str(_CFG["output_env_var"]))
    if env_value:
        return Path(env_value).expanduser()
    return recipe_root / str(_CFG["data_path"])


def check_splits(splits: Sequence[str] | None) -> list[str]:
    """Return the splits to build: ``splits``, or all of them when empty.

    Raises:
        ValueError: If ``splits`` names a split this recipe does not write.
    """
    if not splits:
        return list(SPLITS)
    names = [str(split) for split in splits]
    unknown = [name for name in names if name not in SPLITS]
    if unknown:
        raise ValueError(f"Unknown split(s) {unknown}; known: {SPLITS}")
    return names


def read_entries(
    source_root: Path, splits: Sequence[str] | None = None
) -> list[dict[str, str]]:
    """Read the consensus table into one row per usable recording.

    Args:
        source_root: Directory holding the release files.
        splits: The recipe's splits to keep (keys of ``split_map``); all of
            them when empty.

    Returns:
        list[dict[str, str]]: Keys ``utt_id``, ``member`` (the recording's
        name in the audio archive), ``label`` and ``split``.

    Raises:
        ValueError: If a row carries an emotion code that is neither kept nor
            listed for dropping, or ``splits`` names an unknown split.
    """
    wanted = {_SPLIT_MAP[split]: split for split in check_splits(splits)}
    prefix = str(_CFG["audio_member_prefix"])

    entries = []
    dropped: dict[str, int] = {}
    n_other_split = 0
    with zipfile.ZipFile(source_root / str(_CFG["labels_archive"])) as archive:
        with archive.open(str(_CFG["labels_member"])) as raw:
            table = io.TextIOWrapper(raw, encoding="utf-8", newline="")
            for row in csv.DictReader(table):
                split = wanted.get(row["Split_Set"].strip())
                if split is None:
                    n_other_split += 1
                    continue
                code = row["EmoClass"].strip()
                if code in _DROP_CODES:
                    dropped[code] = dropped.get(code, 0) + 1
                    continue
                if code not in _EMOTION_CODES:
                    raise ValueError(
                        f"Unknown emotion code {code!r} for {row['FileName']}. "
                        f"Known: {sorted(_EMOTION_CODES)}; "
                        f"dropped: {sorted(_DROP_CODES)}"
                    )
                name = row["FileName"].strip()
                entries.append(
                    {
                        "utt_id": f"msppodcast-{Path(name).stem}",
                        "member": prefix + name,
                        "label": _EMOTION_CODES[code],
                        "split": split,
                    }
                )

    if dropped:
        logger.info(
            "Dropped %d recording(s) by emotion code (%s); see dataset/config.yaml",
            sum(dropped.values()),
            ", ".join(f"{k}={v}" for k, v in sorted(dropped.items())),
        )
    if n_other_split:
        logger.info("Skipped %d row(s) outside the configured splits", n_other_split)
    logger.info("Read %d recording(s)", len(entries))
    return entries


def is_target_format(data: bytes, sampling_rate: int) -> bool:
    """Tell whether WAV bytes are already mono 16-bit PCM at ``sampling_rate``."""
    try:
        with wave.open(io.BytesIO(data)) as wav:
            return (
                wav.getnchannels() == 1
                and wav.getsampwidth() == 2
                and wav.getframerate() == sampling_rate
            )
    except (wave.Error, EOFError):
        return False


def write_wav(data: bytes, wav: Path, sampling_rate: int, ffmpeg: str | None) -> None:
    """Write one recording as 16-bit mono PCM at ``sampling_rate``.

    The bytes are copied when they are already in that format, and resampled
    with ffmpeg otherwise. The file appears only once it is complete.

    Raises:
        FileNotFoundError: If the recording needs resampling and there is no
            ffmpeg.
        subprocess.CalledProcessError: If ffmpeg fails.
    """
    part = wav.with_suffix(wav.suffix + ".part")
    if is_target_format(data, sampling_rate):
        part.write_bytes(data)
    else:
        if ffmpeg is None:
            raise FileNotFoundError(
                f"ffmpeg is required to resample {wav.name} to {sampling_rate} Hz"
            )
        subprocess.run(
            [
                ffmpeg,
                "-i",
                "pipe:0",
                "-ac",
                "1",
                "-ar",
                str(sampling_rate),
                "-c:a",
                "pcm_s16le",
                "-f",
                "wav",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                str(part),
            ],
            input=data,
            check=True,
        )
    part.replace(wav)


def extract_recordings(
    archive_path: Path,
    targets: dict[str, Path],
    sampling_rate: int,
    ffmpeg: str | None,
) -> set[str]:
    """Write the wanted recordings of the audio archive, reading it once.

    The gzipped tar is read from start to end as a stream, since it cannot be
    read at an offset; members that are not wanted are skipped.

    Args:
        archive_path: The release's audio archive.
        targets: Output WAV path of each wanted member name.
        sampling_rate: Sampling rate to write.
        ffmpeg: Path of ffmpeg, or None if it is not installed.

    Returns:
        set[str]: The wanted member names that the archive does not hold or
        that cannot be decoded.
    """
    remaining = dict(targets)
    unreadable: set[str] = set()
    with tarfile.open(archive_path, mode="r|gz") as archive:
        for member in archive:
            wav = remaining.pop(member.name, None)
            if wav is None or not member.isfile():
                continue
            handle = archive.extractfile(member)
            try:
                write_wav(handle.read(), wav, sampling_rate, ffmpeg)
            except subprocess.CalledProcessError:
                logger.warning("%s cannot be decoded; left out", member.name)
                unreadable.add(member.name)
            done = len(targets) - len(remaining)
            if done % 10000 == 0:
                logger.info("Wrote %d/%d recording(s)", done, len(targets))
            if not remaining:
                break
    return set(remaining) | unreadable


class MSPPodcastBuilder(DatasetBuilder):
    """Prepare MSP-Podcast (8 classes) for this recipe."""

    def is_source_prepared(
        self,
        recipe_dir: str | Path,
        source_dir: str | Path | None = None,
        **_kwargs,
    ) -> bool:
        """Check whether the release files are reachable."""
        try:
            resolve_source_root(Path(recipe_dir).resolve(), source_dir)
        except FileNotFoundError:
            return False
        return True

    def prepare_source(
        self,
        recipe_dir: str | Path,
        source_dir: str | Path | None = None,
        **_kwargs,
    ) -> None:
        """Check that the hand-placed release is there; never download."""
        resolve_source_root(Path(recipe_dir).resolve(), source_dir)
        logger.info("MSP-Podcast found; nothing to download")

    def is_built(
        self,
        recipe_dir: str | Path,
        splits: Sequence[str] | None = None,
        **_kwargs,
    ) -> bool:
        """Check whether the manifests of ``splits`` (all by default) exist."""
        data_root = resolve_data_root(Path(recipe_dir).resolve())
        return all(
            (data_root / str(_CFG["manifest_paths"][split])).is_file()
            for split in check_splits(splits)
        )

    def build(
        self,
        recipe_dir: str | Path,
        source_dir: str | Path | None = None,
        splits: Sequence[str] | None = None,
        **_kwargs,
    ) -> None:
        """Write the recordings and the manifests of ``splits``.

        Args:
            recipe_dir: This recipe's directory.
            source_dir: Directory holding the release files; found from
                ``$MSPPODCAST`` when not given.
            splits: The splits to build (keys of ``manifest_paths``); all of
                them when empty. Recordings already written are reused.

        Raises:
            FileNotFoundError: If the release cannot be found, more than
                ``max_missing_audio`` recordings named in the table are not
                in the audio archive or cannot be decoded, or a recording
                needs resampling and there is no ffmpeg.
        """
        recipe_root = Path(recipe_dir).resolve()
        source_root = resolve_source_root(recipe_root, source_dir)
        data_root = resolve_data_root(recipe_root)
        wav_dir = data_root / str(_CFG["wav_subdir"])
        wav_dir.mkdir(parents=True, exist_ok=True)
        sampling_rate = int(_CFG["sampling_rate"])
        splits = check_splits(splits)

        entries = read_entries(source_root, splits)
        wav_of = {e["utt_id"]: wav_dir / f"{e['utt_id']}.wav" for e in entries}
        targets = {
            e["member"]: wav_of[e["utt_id"]]
            for e in entries
            if not wav_of[e["utt_id"]].is_file()
        }
        logger.info(
            "%d recording(s) to write, %d already written",
            len(targets),
            len(entries) - len(targets),
        )
        absent: set[str] = set()
        if targets:
            absent = extract_recordings(
                source_root / str(_CFG["audio_archive"]),
                targets,
                sampling_rate,
                shutil.which("ffmpeg"),
            )
        allowed = int(_CFG["max_missing_audio"])
        if len(absent) > allowed:
            raise FileNotFoundError(
                f"{len(absent)} recording(s) named in the table are not in "
                f"{_CFG['audio_archive']} or cannot be decoded, starting with "
                f"{sorted(absent)[0]}. "
                f"`max_missing_audio` allows {allowed}, so this copy looks "
                "incomplete rather than merely inconsistent."
            )
        if absent:
            logger.warning(
                "Skipped %d recording(s) the release does not ship readably: %s",
                len(absent),
                ", ".join(sorted(absent)),
            )

        rows: dict[str, list[tuple[str, str, str]]] = {split: [] for split in splits}
        for entry in entries:
            if entry["member"] in absent:
                continue
            wav = wav_of[entry["utt_id"]]
            rows[entry["split"]].append(
                (entry["utt_id"], str(wav.resolve()), entry["label"])
            )

        for split in splits:
            manifest = data_root / str(_CFG["manifest_paths"][split])
            manifest.parent.mkdir(parents=True, exist_ok=True)
            part = manifest.with_suffix(manifest.suffix + ".part")
            with part.open("w", encoding="utf-8") as fh:
                for utt_id, wav, label in sorted(rows[split]):
                    fh.write(f"{utt_id}\t{wav}\t{label}\n")
            part.replace(manifest)
            logger.info("%s: wrote %d entries to %s", split, len(rows[split]), manifest)
