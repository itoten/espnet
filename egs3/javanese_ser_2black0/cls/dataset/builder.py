"""Javanese SER (2black0) builder (GitHub zips, speaker-held-out split)."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
import subprocess
from importlib import resources
from pathlib import Path
from random import Random
from typing import Iterator

from espnet3.components.data.dataset_builder import DatasetBuilder
from espnet3.utils.archive_utils import iter_archive_members, list_archive_members
from espnet3.utils.config_utils import load_config_with_defaults
from espnet3.utils.download_utils import download_url

logger = logging.getLogger(__name__)

# `01-02-03_04.wav`: actor 01, sentence 02, emotion code 03, repetition 04.
FILENAME_RE = re.compile(
    r"^(?P<speaker>\d{2})-(?P<sentence>\d{2})-(?P<emotion>\d{2})[-_]"
    r"(?P<repetition>\d{2})\.wav$"
)


def _load_builder_config() -> dict:
    config_resource = resources.files(__package__).joinpath("config.yaml")
    with resources.as_file(config_resource) as config_path:
        return load_config_with_defaults(str(config_path), resolve=False)["builder"]


_CFG = _load_builder_config()
_EMOTION_MAP = {str(k): str(v) for k, v in _CFG["emotion_map"].items()}


def iter_source_candidates(
    recipe_root: Path, source_dir: str | Path | None = None
) -> Iterator[Path]:
    """Yield the directories that may hold the per-actor zips, in order.

    Args:
        recipe_root: Resolved recipe directory.
        source_dir: Explicit location, tried first when given.

    Yields:
        Path: Candidate directories for the zips named in ``archives``.
    """
    if source_dir:
        yield Path(source_dir).expanduser()
    env_value = os.environ.get(str(_CFG["source_env_var"]))
    if env_value:
        yield Path(env_value).expanduser()
    yield recipe_root / _CFG["dataset_path"]


def resolve_source_archives(
    recipe_root: Path, source_dir: str | Path | None = None
) -> list[Path]:
    """Return the per-actor zips of the first candidate that holds them all.

    Args:
        recipe_root: Resolved recipe directory.
        source_dir: Explicit location, tried first when given.

    Returns:
        list[Path]: The zips as published, in ``archives`` order.

    Raises:
        FileNotFoundError: If no candidate holds every zip.
    """
    names = [str(name) for name in _CFG["archives"]]
    checked = []
    for candidate in iter_source_candidates(recipe_root, source_dir):
        archives = [candidate / name for name in names]
        missing = [a.name for a in archives if not a.is_file()]
        if not missing:
            return archives
        checked.append(f"{candidate} (missing: {', '.join(missing)})")
    raise FileNotFoundError(
        "Javanese SER zips not found. Checked:\n  "
        + "\n  ".join(checked)
        + f"\nSet ${_CFG['source_env_var']} to the directory holding the ten "
        "per-actor zips, or let `prepare_source` download them from the GitHub "
        "repository."
    )


def resolve_data_root(recipe_root: Path) -> Path:
    """Return the directory the converted audio and manifests are written into.

    Args:
        recipe_root: Resolved recipe directory.

    Returns:
        Path: ``$JAVANESE_SER_2BLACK0_OUTPUT`` when set, else ``<recipe_dir>/data``.
    """
    env_value = os.environ.get(str(_CFG["output_env_var"]))
    if env_value:
        return Path(env_value).expanduser()
    return recipe_root / _CFG["data_path"]


def _verify_sha256(archive: Path, expected: str) -> None:
    """Check a zip against its SHA-256 digest from ``dataset/config.yaml``.

    Args:
        archive: Zip to read.
        expected: Hex digest.

    Raises:
        ValueError: If the digest does not match.
    """
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != expected:
        raise ValueError(f"SHA-256 mismatch for {archive.name}: {digest}")


def _download_source(destination: Path) -> None:
    """Fetch and verify every per-actor zip, keeping them as published.

    Zips already in ``destination`` are kept.

    Args:
        destination: Directory to store the zips in.

    Raises:
        urllib.error.URLError: If the download fails.
        ValueError: If a digest does not match.
    """
    destination.mkdir(parents=True, exist_ok=True)
    base_url = str(_CFG["base_url"])
    for archive_name, sha256 in _CFG["archives"].items():
        archive_path = destination / str(archive_name)
        if archive_path.is_file():
            continue
        part = archive_path.with_suffix(archive_path.suffix + ".part")
        download_url(f"{base_url}/{archive_name}", part, logger=logger)
        _verify_sha256(part, str(sha256))
        part.rename(archive_path)


def read_entries(archives: list[Path]) -> list[dict[str, str]]:
    """Collect the recordings of the zips, taking the label from the file name.

    Args:
        archives: The per-actor zips.

    Returns:
        list[dict[str, str]]: Keys ``utt_id``, ``archive`` (zip path),
        ``source`` (member name), ``speaker`` and ``label``.

    Raises:
        ValueError: If a file's emotion code is unknown, or two files share a
            name (the name is the utterance id).
        FileNotFoundError: If the zips hold fewer than ``expected_files``
            recordings.
    """
    members = sorted(
        (name, archive)
        for archive in archives
        for name in list_archive_members(archive)
        if name.endswith(".wav") and not name.startswith("__MACOSX/")
    )
    n_matching = sum(1 for name, _ in members if FILENAME_RE.match(Path(name).name))
    if n_matching < int(_CFG["expected_files"]):
        raise FileNotFoundError(
            f"The zips hold {n_matching} recording(s); expected "
            f"{_CFG['expected_files']}. Download them again."
        )
    entries = []
    seen: dict[str, Path] = {}
    skipped = 0
    for name, archive in members:
        wav = Path(name)
        fields = FILENAME_RE.match(wav.name)
        if fields is None:
            skipped += 1
            continue
        if fields["emotion"] not in _EMOTION_MAP:
            raise ValueError(
                f"Unknown emotion code {fields['emotion']!r} in {wav}. "
                f"Known: {sorted(_EMOTION_MAP)}"
            )
        if wav.stem in seen:
            raise ValueError(f"Duplicate recording name: {wav} and {seen[wav.stem]}")
        seen[wav.stem] = wav
        entries.append(
            {
                "utt_id": f"javanese_ser_2black0-{wav.stem}",
                "archive": str(archive),
                "source": name,
                "speaker": fields["speaker"],
                "label": _EMOTION_MAP[fields["emotion"]],
            }
        )
    if skipped:
        logger.warning("Skipped %d file(s) with an unexpected name", skipped)
    if not entries:
        raise FileNotFoundError("No Javanese SER audio in the zips")
    logger.info(
        "Read %d utterance(s) from %d speaker(s)",
        len(entries),
        len({e["speaker"] for e in entries}),
    )
    return entries


def assign_splits(entries: list[dict[str, str]]) -> dict[str, str]:
    """Hold out whole speakers: ``n_test_speakers``, ``n_valid_speakers``, rest train.

    Speakers are shuffled with ``split_seed``, so every split has speakers the
    others never see.

    Args:
        entries: Rows from :func:`read_entries`.

    Returns:
        dict[str, str]: Utterance id to split name.

    Raises:
        ValueError: If fewer speakers exist than the two held-out splits need
            plus one for training.
    """
    n_test = int(_CFG["n_test_speakers"])
    n_valid = int(_CFG["n_valid_speakers"])
    speakers = sorted({e["speaker"] for e in entries})
    if len(speakers) < n_test + n_valid + 1:
        raise ValueError(f"Only {len(speakers)} speakers for {n_test}+{n_valid}+train")
    Random(int(_CFG["split_seed"])).shuffle(speakers)
    split_of = {s: "test" for s in speakers[:n_test]}
    split_of.update({s: "valid" for s in speakers[n_test : n_test + n_valid]})
    return {
        e["utt_id"]: split_of.get(e["speaker"], "train")
        for e in sorted(entries, key=lambda e: e["utt_id"])
    }


class JavaneseSer2black0Builder(DatasetBuilder):
    """Prepare Javanese SER (2black0) for the classification recipe.

    `build()` resamples every recording to 16 kHz mono and writes
    one manifest per split, drawn as a speaker-held-out split (see
    :func:`assign_splits`).
    """

    def is_source_prepared(
        self,
        recipe_dir: str | Path,
        source_dir: str | Path | None = None,
        **_kwargs,
    ) -> bool:
        """Check whether every per-actor zip is reachable."""
        try:
            resolve_source_archives(Path(recipe_dir).resolve(), source_dir)
        except FileNotFoundError:
            return False
        return True

    def prepare_source(
        self,
        recipe_dir: str | Path,
        source_dir: str | Path | None = None,
        **_kwargs,
    ) -> None:
        """Download the per-actor zips unless they are already available.

        The zips are kept as published; `build()` reads the recordings from
        them without extracting them.

        Args:
            recipe_dir: Recipe directory, used to resolve relative locations.
            source_dir: Explicit corpus location, tried before the environment
                variable and the recipe-local download directory.

        Raises:
            FileNotFoundError: If a zip is still missing afterwards.
            ValueError: If a zip fails its digest.
        """
        recipe_root = Path(recipe_dir).resolve()
        if self.is_source_prepared(recipe_dir, source_dir):
            logger.info("Javanese SER already present; skipping download")
            return

        destination = next(iter_source_candidates(recipe_root, source_dir))
        _download_source(destination)
        resolve_source_archives(recipe_root, source_dir)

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
        archives = resolve_source_archives(recipe_root, source_dir)
        data_root = resolve_data_root(recipe_root)

        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise FileNotFoundError(
                "ffmpeg is required to resample the recordings to 16 kHz"
            )

        wav_dir = data_root / str(_CFG["wav_subdir"])
        wav_dir.mkdir(parents=True, exist_ok=True)
        sampling_rate = str(_CFG["sampling_rate"])

        for archive in archives:
            _verify_sha256(archive, str(_CFG["archives"][archive.name]))
        entries = read_entries(archives)
        assignment = assign_splits(entries)

        for archive in archives:
            by_member = {
                entry["source"]: entry
                for entry in entries
                if entry["archive"] == str(archive)
            }
            pending = [
                name
                for name, entry in by_member.items()
                if not (wav_dir / f"{entry['utt_id']}.wav").is_file()
            ]
            if not pending:
                continue
            logger.info(
                "Converting %d recording(s) from %s", len(pending), archive.name
            )
            for name, data in iter_archive_members(archive, pending):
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
