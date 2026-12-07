"""Talromur 3 dataset builder (Icelandic, six styles, speaker-held-out split)."""

from __future__ import annotations

import csv
import hashlib
import io
import logging
import os
import shutil
import subprocess
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from importlib import resources
from pathlib import Path, PurePosixPath
from typing import Iterator

from espnet3.components.data.dataset_builder import DatasetBuilder
from espnet3.utils.archive_utils import iter_archive_members, list_archive_members
from espnet3.utils.config_utils import load_config_with_defaults
from espnet3.utils.download_utils import download_url

logger = logging.getLogger(__name__)


def _load_builder_config() -> dict:
    config_resource = resources.files(__package__).joinpath("config.yaml")
    with resources.as_file(config_resource) as config_path:
        return load_config_with_defaults(str(config_path), resolve=False)["builder"]


_CFG = _load_builder_config()
_EMOTION_MAP = {str(k): str(v) for k, v in _CFG["emotion_map"].items()}
_DROP_STYLES = {str(s) for s in _CFG["drop_styles"]}


def iter_source_candidates(
    recipe_root: Path, source_dir: str | Path | None = None
) -> Iterator[Path]:
    """Yield the directories that may hold the corpus archive, in order.

    Args:
        recipe_root: Resolved recipe directory.
        source_dir: Explicit location, tried first when given.

    Yields:
        Path: Candidate directories for ``archive_name``.
    """
    if source_dir:
        yield Path(source_dir).expanduser()
    env_value = os.environ.get(str(_CFG["source_env_var"]))
    if env_value:
        yield Path(env_value).expanduser()
    yield recipe_root / _CFG["dataset_path"]


def resolve_source_archive(
    recipe_root: Path, source_dir: str | Path | None = None
) -> Path:
    """Return the first candidate directory's copy of the corpus archive.

    Args:
        recipe_root: Resolved recipe directory.
        source_dir: Explicit location, tried first when given.

    Returns:
        Path: The archive as published (``archive_name``).

    Raises:
        FileNotFoundError: If no candidate holds the archive.
    """
    archive_name = str(_CFG["archive_name"])
    checked = []
    for candidate in iter_source_candidates(recipe_root, source_dir):
        archive = candidate / archive_name
        if archive.is_file():
            return archive
        checked.append(str(archive))
    raise FileNotFoundError(
        "Talromur 3 archive not found. Checked:\n  "
        + "\n  ".join(checked)
        + f"\nSet ${_CFG['source_env_var']} to the directory holding "
        f"{archive_name}, or let `prepare_source` download it."
    )


def resolve_data_root(recipe_root: Path) -> Path:
    """Return the directory the converted audio and manifests are written into.

    Args:
        recipe_root: Resolved recipe directory.

    Returns:
        Path: ``$TALROMUR3_OUTPUT`` when set, else ``<recipe_dir>/data``.
    """
    env_value = os.environ.get(str(_CFG["output_env_var"]))
    if env_value:
        return Path(env_value).expanduser()
    return recipe_root / _CFG["data_path"]


def _verify_md5(archive: Path) -> None:
    """Check the archive against the checksum the CLARIN-IS item lists.

    Args:
        archive: Archive to read.

    Raises:
        ValueError: If the digest does not match.
    """
    expected = str(_CFG["archive_md5"])
    digest = hashlib.md5()
    with archive.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    actual = digest.hexdigest()
    if actual != expected:
        raise ValueError(
            f"{archive.name} has md5 {actual}, but the CLARIN-IS item lists "
            f"{expected}. Delete it and let this stage fetch it again."
        )
    logger.info("Checksum verified: %s", actual)


def _download_source(destination: Path) -> None:
    """Fetch and verify the recordings archive, keeping it as published.

    Args:
        destination: Directory to store the archive in.

    Raises:
        urllib.error.URLError: If the download fails.
        ValueError: If the checksum does not match.
    """
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / str(_CFG["archive_name"])
    part = archive.with_suffix(archive.suffix + ".part")
    download_url(str(_CFG["archive_url"]), part, logger=logger)
    _verify_md5(part)
    part.rename(archive)


def read_entries(archive: Path) -> list[dict[str, str]]:
    """Read every speaker's ``index.tsv`` into one row per emotional recording.

    Args:
        archive: Corpus archive, whose members sit under ``recordings/``.

    Returns:
        list[dict[str, str]]: Keys ``utt_id``, ``source`` (member name),
        ``speaker`` and ``label``.

    Raises:
        ValueError: If a style is neither mapped nor dropped, or a file name
            is repeated.
        FileNotFoundError: If the archive holds fewer than ``expected_files``
            recordings, an indexed recording is absent or nothing is found.
    """
    recordings = str(_CFG["recordings_subdir"])
    members = set(list_archive_members(archive))
    n_flac = sum(
        1 for m in members if m.startswith(recordings + "/") and m.endswith(".flac")
    )
    if n_flac < int(_CFG["expected_files"]):
        raise FileNotFoundError(
            f"{archive} holds {n_flac} flac file(s) under `{recordings}/`; "
            f"expected {_CFG['expected_files']}. Download it again."
        )
    indexes = sorted(
        (
            m
            for m in members
            if len(PurePosixPath(m).parts) == 3
            and PurePosixPath(m).parts[0] == recordings
            and PurePosixPath(m).name == "index.tsv"
        ),
        key=PurePosixPath,
    )
    entries = []
    seen: set[str] = set()
    dropped: dict[str, int] = {}
    for index, data in iter_archive_members(archive, indexes):
        speaker_dir = PurePosixPath(index).parent
        text = io.StringIO(data.decode("utf-8"), newline="")
        for row in csv.reader(text, delimiter="\t"):
            name, speaker, style = row[0], row[1], row[2]
            if style in _DROP_STYLES:
                dropped[style] = dropped.get(style, 0) + 1
                continue
            if style not in _EMOTION_MAP:
                raise ValueError(
                    f"Unknown style {style!r} in {index}. "
                    f"Known: {sorted(_EMOTION_MAP)}; "
                    f"dropped: {sorted(_DROP_STYLES)}"
                )
            member = (speaker_dir / style / name).as_posix()
            if member not in members:
                raise FileNotFoundError(f"Indexed recording is absent: {member}")
            if name in seen:
                raise ValueError(f"Duplicate recording name: {name}")
            seen.add(name)
            entries.append(
                {
                    "utt_id": f"talromur3-{Path(name).stem}",
                    "source": member,
                    "speaker": speaker,
                    "label": _EMOTION_MAP[style],
                }
            )
    if dropped:
        logger.info(
            "Dropped %d recording(s) that carry no emotion (%s)",
            sum(dropped.values()),
            ", ".join(f"{k}={v}" for k, v in sorted(dropped.items())),
        )
    if not entries:
        raise FileNotFoundError(f"No Talromur 3 recordings in {archive}")
    logger.info(
        "Read %d utterance(s) from %d speaker(s)",
        len(entries),
        len({e["speaker"] for e in entries}),
    )
    return entries


def assign_splits(entries: list[dict[str, str]]) -> dict[str, str]:
    """Hold out whole speakers: ``test_speakers``, ``valid_speakers``, rest train.

    Args:
        entries: Rows from :func:`read_entries`.

    Returns:
        dict[str, str]: Utterance id to split name.

    Raises:
        ValueError: If a listed speaker is absent or listed twice.
    """
    split_of = {str(s): "test" for s in _CFG["test_speakers"]}
    for speaker in _CFG["valid_speakers"]:
        if str(speaker) in split_of:
            raise ValueError(f"Speaker {speaker} is listed for two splits")
        split_of[str(speaker)] = "valid"
    present = {e["speaker"] for e in entries}
    absent = sorted(set(split_of) - present)
    if absent:
        raise ValueError(f"Listed speakers not in the corpus: {absent}")
    return {e["utt_id"]: split_of.get(e["speaker"], "train") for e in entries}


def _convert(ffmpeg: str, data: bytes, wav: Path, sampling_rate: str) -> None:
    """Convert one recording (file content) to mono WAV at ``sampling_rate``."""
    part = wav.with_suffix(wav.suffix + ".part")
    subprocess.run(
        [
            ffmpeg,
            "-i",
            "pipe:0",
            "-ac",
            "1",
            "-ar",
            sampling_rate,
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


class Talromur3Builder(DatasetBuilder):
    """Prepare Talromur 3 for the classification recipe.

    `build()` resamples every emotional recording to 16 kHz mono and writes one
    manifest per split, drawn as a speaker-held-out split (see
    :func:`assign_splits`).
    """

    def is_source_prepared(
        self,
        recipe_dir: str | Path,
        source_dir: str | Path | None = None,
        **_kwargs,
    ) -> bool:
        """Check whether the corpus archive is reachable."""
        try:
            resolve_source_archive(Path(recipe_dir).resolve(), source_dir)
        except FileNotFoundError:
            return False
        return True

    def prepare_source(
        self,
        recipe_dir: str | Path,
        source_dir: str | Path | None = None,
        **_kwargs,
    ) -> None:
        """Download the corpus archive unless it is already available.

        The archive is kept as published; `build()` reads the recordings from
        it without extracting them.

        Args:
            recipe_dir: Recipe directory, used to resolve relative locations.
            source_dir: Explicit corpus location, tried before the environment
                variable and the recipe-local download directory.

        Raises:
            FileNotFoundError: If the archive is still missing afterwards.
            ValueError: If the archive fails its checksum.
        """
        recipe_root = Path(recipe_dir).resolve()
        if self.is_source_prepared(recipe_dir, source_dir):
            logger.info("Talromur 3 already present; skipping download")
            return

        destination = next(iter_source_candidates(recipe_root, source_dir))
        _download_source(destination)
        resolve_source_archive(recipe_root, source_dir)

    def is_built(self, recipe_dir: str | Path, **_kwargs) -> bool:
        """Check whether every split manifest already exists."""
        data_root = resolve_data_root(Path(recipe_dir).resolve())
        return all(
            (data_root / relpath).is_file()
            for relpath in _CFG["manifest_paths"].values()
        )

    def build(
        self,
        recipe_dir: str | Path,
        source_dir: str | Path | None = None,
        **_kwargs,
    ) -> None:
        """Resample the recordings and write one TSV manifest per split.

        Args:
            recipe_dir: Recipe directory, used to resolve relative locations.
            source_dir: Explicit corpus location.

        Raises:
            FileNotFoundError: If the corpus or ``ffmpeg`` cannot be found.
            subprocess.CalledProcessError: If a resample fails.
        """
        recipe_root = Path(recipe_dir).resolve()
        archive = resolve_source_archive(recipe_root, source_dir)
        data_root = resolve_data_root(recipe_root)

        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise FileNotFoundError(
                "ffmpeg is required to resample the recordings to 16 kHz"
            )

        wav_dir = data_root / str(_CFG["wav_subdir"])
        wav_dir.mkdir(parents=True, exist_ok=True)
        sampling_rate = str(_CFG["sampling_rate"])

        _verify_md5(archive)
        entries = read_entries(archive)
        assignment = assign_splits(entries)

        by_member = {entry["source"]: entry for entry in entries}
        pending = [
            name
            for name, entry in by_member.items()
            if not (wav_dir / f"{entry['utt_id']}.wav").is_file()
        ]
        logger.info("Converting %d recording(s) from %s", len(pending), archive.name)
        # The archive is read once, in order; ffmpeg runs in `build_workers`
        # threads, with a bounded number of recordings held in memory.
        workers = int(_CFG["build_workers"])
        with ThreadPoolExecutor(max_workers=workers) as pool:
            running: set = set()
            for name, data in iter_archive_members(archive, pending):
                if len(running) >= 2 * workers:
                    done, running = wait(running, return_when=FIRST_COMPLETED)
                    for future in done:
                        future.result()
                wav = wav_dir / f"{by_member[name]['utt_id']}.wav"
                running.add(pool.submit(_convert, ffmpeg, data, wav, sampling_rate))
            for future in running:
                future.result()

        rows: dict[str, list[tuple[str, str, str]]] = {
            split: [] for split in _CFG["manifest_paths"]
        }
        for entry in entries:
            wav = wav_dir / f"{entry['utt_id']}.wav"
            rows[assignment[entry["utt_id"]]].append(
                (entry["utt_id"], str(wav.resolve()), entry["label"])
            )

        for split, relpath in _CFG["manifest_paths"].items():
            manifest = data_root / str(relpath)
            manifest.parent.mkdir(parents=True, exist_ok=True)
            part = manifest.with_suffix(manifest.suffix + ".part")
            with part.open("w", encoding="utf-8") as fh:
                for utt_id, wav, label in sorted(rows[split]):
                    fh.write(f"{utt_id}\t{wav}\t{label}\n")
            part.replace(manifest)
            logger.info("%s: wrote %d entries to %s", split, len(rows[split]), manifest)
