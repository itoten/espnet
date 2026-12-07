"""EmoV-DB dataset builder."""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
from importlib import resources
from pathlib import Path, PurePosixPath
from random import Random
from typing import Iterator

from espnet3.components.data.dataset_builder import DatasetBuilder
from espnet3.utils.archive_utils import iter_archive_members, list_archive_members
from espnet3.utils.config_utils import load_config_with_defaults
from espnet3.utils.download_utils import download_url

logger = logging.getLogger(__name__)

# `bea_Amused.tar.gz` -> speaker bea, emotion Amused. The corpus is
# distributed as one archive per (speaker, emotion) pair, and the file names
# inside carry neither, so the archive name is the only source of either.
ARCHIVE_RE = re.compile(r"^(?P<speaker>[a-zA-Z]+)_(?P<emotion>[a-zA-Z]+)\.tar\.gz$")


def _load_builder_config() -> dict:
    config_resource = resources.files(__package__).joinpath("config.yaml")
    with resources.as_file(config_resource) as config_path:
        return load_config_with_defaults(str(config_path), resolve=False)["builder"]


_CFG = _load_builder_config()
_EMOTION_MAP = {str(k): str(v) for k, v in _CFG["emotion_map"].items()}


def iter_source_candidates(
    recipe_root: Path, source_dir: str | Path | None = None
) -> Iterator[Path]:
    """Yield the directories that may hold the EmoV-DB archives, in order.

    Args:
        recipe_root: Resolved recipe directory.
        source_dir: Explicit location, tried first when given.

    Yields:
        Path: Candidate directories for ``archive_names``.
    """
    if source_dir:
        yield Path(source_dir).expanduser()
    env_value = os.environ.get(str(_CFG["source_env_var"]))
    if env_value:
        yield Path(env_value).expanduser()
    yield recipe_root / _CFG["dataset_path"]


def iter_speaker_emotion_archives(root: Path) -> Iterator[tuple[str, str, Path]]:
    """Yield every ``<speaker>_<emotion>.tar.gz`` archive of the config.

    Args:
        root: Directory holding the archives.

    Yields:
        tuple[str, str, Path]: Speaker, manifest label, and archive, in archive
        name order, for every archive of ``archive_names`` whose emotion is in
        ``emotion_map``.

    Raises:
        ValueError: If a configured archive name is not
            ``<speaker>_<emotion>.tar.gz``.
    """
    for archive_name in sorted(str(name) for name in _CFG["archive_names"]):
        match = ARCHIVE_RE.match(archive_name)
        if match is None:
            raise ValueError(f"Unexpected archive name in config.yaml: {archive_name}")
        emotion = match["emotion"].lower()
        if emotion not in _EMOTION_MAP:
            continue
        yield match["speaker"].lower(), _EMOTION_MAP[emotion], root / archive_name


def resolve_source_root(
    recipe_root: Path, source_dir: str | Path | None = None
) -> Path:
    """Return the first candidate holding every archive of ``archive_names``.

    Args:
        recipe_root: Resolved recipe directory.
        source_dir: Explicit location, tried first when given.

    Returns:
        Path: Directory holding the archives as published.

    Raises:
        FileNotFoundError: If no candidate holds them all.
    """
    checked = []
    for candidate in iter_source_candidates(recipe_root, source_dir):
        missing = [
            str(name)
            for name in _CFG["archive_names"]
            if not (candidate / str(name)).is_file()
        ]
        if not missing:
            return candidate
        checked.append(f"{candidate} (missing: {', '.join(missing[:3])})")
    raise FileNotFoundError(
        "EmoV-DB archives not found. Checked:\n  "
        + "\n  ".join(checked)
        + f"\nSet ${_CFG['source_env_var']} to the directory holding the "
        "`<speaker>_<Emotion>.tar.gz` archives, or let `prepare_source` "
        "download them from OpenSLR."
    )


def resolve_data_root(recipe_root: Path) -> Path:
    """Return the directory the converted audio and manifests are written into.

    Args:
        recipe_root: Resolved recipe directory.

    Returns:
        Path: ``$EMOVDB_OUTPUT`` when set, else ``<recipe_dir>/data``.
    """
    env_value = os.environ.get(str(_CFG["output_env_var"]))
    if env_value:
        return Path(env_value).expanduser()
    return recipe_root / _CFG["data_path"]


def _download_source(destination: Path) -> None:
    """Fetch every missing EmoV-DB archive, keeping it as published.

    Args:
        destination: Directory to store the archives in.

    Raises:
        urllib.error.URLError: If a download fails.
    """
    destination.mkdir(parents=True, exist_ok=True)
    base_url = str(_CFG["base_url"]).rstrip("/")

    for archive_name in _CFG["archive_names"]:
        archive_path = destination / str(archive_name)
        if archive_path.is_file():
            continue
        part = archive_path.with_suffix(archive_path.suffix + ".part")
        download_url(f"{base_url}/{archive_name}", part, logger=logger)
        part.rename(archive_path)


def _wav_members(archive: Path) -> list[str]:
    """Return the wav files at the top level of one archive, sorted by name.

    These are the files the archive put directly into its own directory when
    it was extracted; ``./`` prefixes are ignored.
    """
    members = [
        name
        for name in list_archive_members(archive)
        if len(PurePosixPath(name).parts) == 1 and name.endswith(".wav")
    ]
    return sorted(members, key=lambda name: PurePosixPath(name).name)


def read_entries(source_root: Path) -> list[dict[str, str]]:
    """Collect the recordings, taking speaker and label from the archive name.

    File names carry no speaker or emotion (see :data:`ARCHIVE_RE`), so the
    archive is the only source of either.

    Args:
        source_root: Directory holding the ``<speaker>_<emotion>.tar.gz``
            archives.

    Returns:
        list[dict[str, str]]: Keys ``utt_id``, ``archive``, ``source`` (member
        name), ``speaker`` and ``label``.

    Raises:
        FileNotFoundError: If no recording is found.
    """
    entries = []
    for speaker, label, archive in iter_speaker_emotion_archives(source_root):
        for name in _wav_members(archive):
            entries.append(
                {
                    "utt_id": f"emovdb-{speaker}-{label}-{PurePosixPath(name).stem}",
                    "archive": str(archive),
                    "source": name,
                    "speaker": speaker,
                    "label": label,
                }
            )
    if not entries:
        raise FileNotFoundError(f"No EmoV-DB audio in the archives in {source_root}")
    logger.info(
        "Read %d utterance(s) from %d speaker(s)",
        len(entries),
        len({e["speaker"] for e in entries}),
    )
    return entries


def assign_splits(entries: list[dict[str, str]]) -> dict[str, str]:
    """Split the utterances at random within each label.

    Each label's utterances are shuffled with ``split_seed`` and cut by
    ``train_ratio``/``valid_ratio``/``test_ratio``. Speakers are not held out, so the
    splits share speakers.

    Args:
        entries: Rows from :func:`read_entries`.

    Returns:
        dict[str, str]: Utterance id to split name.

    Raises:
        ValueError: If the three ratios do not sum to 1.
    """
    train_ratio = float(_CFG["train_ratio"])
    valid_ratio = float(_CFG["valid_ratio"])
    test_ratio = float(_CFG["test_ratio"])
    if abs(train_ratio + valid_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError(
            "`train_ratio`/`valid_ratio`/`test_ratio` must sum to 1, got "
            f"{train_ratio} + {valid_ratio} + {test_ratio}"
        )

    rng = Random(int(_CFG["split_seed"]))
    by_label: dict[str, list[str]] = {}
    for entry in sorted(entries, key=lambda e: e["utt_id"]):
        by_label.setdefault(entry["label"], []).append(entry["utt_id"])

    assignment: dict[str, str] = {}
    for _, utt_ids in sorted(by_label.items()):
        shuffled = list(utt_ids)
        rng.shuffle(shuffled)
        n_valid = round(len(shuffled) * valid_ratio)
        n_test = round(len(shuffled) * test_ratio)
        for utt_id in shuffled[:n_test]:
            assignment[utt_id] = "test"
        for utt_id in shuffled[n_test : n_test + n_valid]:
            assignment[utt_id] = "valid"
        for utt_id in shuffled[n_test + n_valid :]:
            assignment[utt_id] = "train"
    return assignment


class EmoVDBBuilder(DatasetBuilder):
    """Prepare EmoV-DB for the classification recipe.

    `build()` resamples every recording to 16 kHz mono and writes one
    manifest per split, drawn as a label-stratified random split (see
    :func:`assign_splits`).
    """

    def is_source_prepared(
        self,
        recipe_dir: str | Path,
        source_dir: str | Path | None = None,
        **_kwargs,
    ) -> bool:
        """Check whether every EmoV-DB archive is reachable."""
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
        """Download every archive unless the corpus is already there.

        The archives are kept as published; `build()` reads the recordings
        from them without extracting them.

        Args:
            recipe_dir: Recipe directory, used to resolve relative locations.
            source_dir: Explicit corpus location, tried before the environment
                variable and the recipe-local download directory.

        Raises:
            FileNotFoundError: If an archive is still missing afterwards.
        """
        recipe_root = Path(recipe_dir).resolve()
        if self.is_source_prepared(recipe_dir, source_dir):
            logger.info("EmoV-DB already present; skipping download")
            return

        destination = next(iter_source_candidates(recipe_root, source_dir))
        _download_source(destination)
        resolve_source_root(recipe_root, source_dir)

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
        source_root = resolve_source_root(recipe_root, source_dir)
        data_root = resolve_data_root(recipe_root)

        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise FileNotFoundError(
                "ffmpeg is required to resample the recordings to 16 kHz"
            )

        wav_dir = data_root / str(_CFG["wav_subdir"])
        wav_dir.mkdir(parents=True, exist_ok=True)
        sampling_rate = str(_CFG["sampling_rate"])

        entries = read_entries(source_root)
        assignment = assign_splits(entries)

        by_archive: dict[str, dict[str, dict[str, str]]] = {}
        for entry in entries:
            by_archive.setdefault(entry["archive"], {})[entry["source"]] = entry
        for archive, by_member in by_archive.items():
            pending = [
                name
                for name, entry in by_member.items()
                if not (wav_dir / f"{entry['utt_id']}.wav").is_file()
            ]
            if not pending:
                continue
            logger.info(
                "Converting %d recording(s) from %s", len(pending), Path(archive).name
            )
            for name, data in iter_archive_members(Path(archive), pending):
                wav = wav_dir / f"{by_member[name]['utt_id']}.wav"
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
