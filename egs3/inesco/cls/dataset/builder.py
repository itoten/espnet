"""INESCO dataset builder."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import struct
import subprocess
import time
import urllib.request
from importlib import resources
from pathlib import Path, PurePosixPath
from random import Random
from typing import Any, Iterator

from espnet3.components.data.dataset_builder import DatasetBuilder
from espnet3.utils.archive_utils import iter_archive_members, list_archive_members
from espnet3.utils.config_utils import load_config_with_defaults

logger = logging.getLogger(__name__)


def _load_builder_config() -> dict:
    config_resource = resources.files(__package__).joinpath("config.yaml")
    with resources.as_file(config_resource) as config_path:
        return load_config_with_defaults(str(config_path), resolve=False)["builder"]


_CFG = _load_builder_config()
_EMOTION_MAP = {str(k): str(v) for k, v in _CFG["emotion_map"].items()}
_ATTEMPTS = 4
_NAME_PATTERN = re.compile(r"(fcim|fyat|mbaz|mdpa)_([ahs])(\d{3})\.wav")


def iter_source_candidates(
    recipe_root: Path, source_dir: str | Path | None = None
) -> Iterator[Path]:
    """Yield the directories that may hold the INESCO zip, in order.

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
    """Return the first candidate directory's copy of the dataset's zip.

    Args:
        recipe_root: Resolved recipe directory.
        source_dir: Explicit location, tried first when given.

    Returns:
        Path: The zip as published (``archive_name``).

    Raises:
        FileNotFoundError: If no candidate holds the zip.
    """
    archive_name = str(_CFG["archive_name"])
    checked = []
    for candidate in iter_source_candidates(recipe_root, source_dir):
        archive = candidate / archive_name
        if archive.is_file():
            return archive
        checked.append(str(archive))
    raise FileNotFoundError(
        "INESCO zip not found. Checked:\n  "
        + "\n  ".join(checked)
        + f"\nSet ${_CFG['source_env_var']} to the directory holding "
        f"{archive_name}, or let `prepare_source` download it from Mendeley Data."
    )


def resolve_data_root(recipe_root: Path) -> Path:
    """Return the directory the converted audio and manifests are written into.

    Args:
        recipe_root: Resolved recipe directory.

    Returns:
        Path: ``$INESCO_OUTPUT`` when set, else ``<recipe_dir>/data``.
    """
    env_value = os.environ.get(str(_CFG["output_env_var"]))
    if env_value:
        return Path(env_value).expanduser()
    return recipe_root / _CFG["data_path"]


def _request(url: str) -> urllib.request.Request:
    return urllib.request.Request(url, headers={"User-Agent": str(_CFG["user_agent"])})


def _list_files() -> list[dict]:
    """List the recordings of the dataset.

    The listing is the Mendeley Data API's. Only files named like
    ``<speaker>_<emotion><sentence>.wav`` are taken, and the name is the one
    the file is stored under.

    Returns:
        list[dict]: Keys ``filename``, ``sha256``, ``size`` and ``url``.

    Raises:
        urllib.error.URLError: If the listing cannot be fetched.
        ValueError: If the number of recordings is not ``expected_files``
            (a different count would mean a changed release).
    """
    with urllib.request.urlopen(_request(str(_CFG["dataset_url"])), timeout=60) as r:
        listing = json.load(r)["files"]
    files = []
    for item in sorted(listing, key=lambda f: f["filename"]):
        if _NAME_PATTERN.fullmatch(item["filename"]) is None:
            continue
        details = item["content_details"]
        files.append(
            {
                "filename": item["filename"],
                "sha256": details["sha256_hash"],
                "size": details["size"],
                "url": details["download_url"],
            }
        )
    if len(files) != _CFG["expected_files"]:
        raise ValueError(
            f"Listed {len(files)} recordings, expected {_CFG['expected_files']}"
        )
    return files


def _download_source(destination: Path) -> None:
    """Download the dataset's zip and check each recording, keeping it as published.

    Each recording in the zip is checked against the size and SHA-256 in the
    Mendeley Data listing, and the zip must hold every listed recording exactly
    once. It is downloaded to a ``.part`` file and renamed once it passes.

    Args:
        destination: Directory to store the zip in.

    Raises:
        OSError: If the download fails on every attempt.
        ValueError: If a recording does not match its listing, or the zip does
            not hold every listed recording exactly once.
    """
    destination.mkdir(parents=True, exist_ok=True)
    listed = {entry["filename"]: entry for entry in _list_files()}
    archive = destination / str(_CFG["archive_name"])
    part = archive.with_name(archive.name + ".part")
    logger.info("Downloading %s to %s", _CFG["archive_url"], destination)
    for attempt in range(_ATTEMPTS):
        try:
            with urllib.request.urlopen(
                _request(str(_CFG["archive_url"])), timeout=120
            ) as r:
                with part.open("wb") as dst:
                    shutil.copyfileobj(r, dst, 1 << 20)
            break
        except OSError:
            if attempt == _ATTEMPTS - 1:
                raise
            logger.warning("Download failed (attempt %d); retrying", attempt + 1)
            time.sleep(5 * (attempt + 1))

    members = _list_recordings(part)
    if set(members) != set(listed):
        raise ValueError(
            f"The zip holds {len(members)} recordings, the listing {len(listed)}"
        )
    for member, data in iter_archive_members(part, members.values()):
        entry = listed[PurePosixPath(member).name]
        if len(data) != entry["size"] or (
            hashlib.sha256(data).hexdigest() != entry["sha256"]
        ):
            raise ValueError(f"{member}: size or SHA-256 does not match")
    part.replace(archive)


def _list_recordings(archive: Path) -> dict[str, str]:
    """Map each recording's file name to its member name in the zip.

    Only members named like ``<speaker>_<emotion><sentence>.wav`` are taken,
    wherever they sit in the zip; macOS metadata (``__MACOSX/``) is left out.

    Args:
        archive: The dataset's zip.

    Returns:
        dict[str, str]: File name to member name, sorted by file name.

    Raises:
        ValueError: If a file name appears twice in the zip.
    """
    found: dict[str, str] = {}
    for member in list_archive_members(archive):
        name = PurePosixPath(member).name
        if (
            "__MACOSX" in member.split("/")
            or not member.endswith(".wav")
            or _NAME_PATTERN.fullmatch(name) is None
        ):
            continue
        if name in found:
            raise ValueError(f"{name}: appears twice in {archive.name}")
        found[name] = member
    return dict(sorted(found.items()))


def read_entries(archive: Path) -> list[dict[str, Any]]:
    """Collect the recordings, taking the label from the emotion letter in the name.

    Args:
        archive: The dataset's zip.

    Returns:
        list[dict[str, Any]]: Keys ``utt_id``, ``source`` (member name),
        ``label`` and ``sentence``.

    Raises:
        FileNotFoundError: If the zip holds fewer than ``expected_files``
            recordings.
    """
    recordings = _list_recordings(archive)
    if len(recordings) < int(_CFG["expected_files"]):
        raise FileNotFoundError(
            f"{archive} holds {len(recordings)} recording(s); expected "
            f"{_CFG['expected_files']}. Download it again."
        )
    entries = []
    for name, member in recordings.items():
        match = _NAME_PATTERN.fullmatch(name)
        entries.append(
            {
                "utt_id": f"inesco-{PurePosixPath(name).stem}",
                "source": member,
                "label": _EMOTION_MAP[match.group(2)],
                "sentence": match.group(3),
            }
        )
    logger.info("Read %d utterance(s)", len(entries))
    return entries


def assign_splits(entries: list[dict[str, Any]]) -> dict[str, str]:
    """Split the sentences at random within each label.

    All speakers read each sentence in the same emotion, so the recordings of one
    sentence are kept together: each label's sentence numbers are shuffled with
    ``split_seed`` and cut by ``train_ratio``/``valid_ratio``/``test_ratio``. The
    speakers are not held out.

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
    by_label: dict[str, set[str]] = {}
    for entry in entries:
        by_label.setdefault(entry["label"], set()).add(entry["sentence"])

    split_of: dict[str, str] = {}
    for _, sentences in sorted(by_label.items()):
        shuffled = sorted(sentences)
        rng.shuffle(shuffled)
        n_valid = round(len(shuffled) * valid_ratio)
        n_test = round(len(shuffled) * test_ratio)
        for sentence in shuffled[:n_test]:
            split_of[sentence] = "test"
        for sentence in shuffled[n_test : n_test + n_valid]:
            split_of[sentence] = "valid"
        for sentence in shuffled[n_test + n_valid :]:
            split_of[sentence] = "train"
    return {entry["utt_id"]: split_of[entry["sentence"]] for entry in entries}


class InescoBuilder(DatasetBuilder):
    """Prepare INESCO for the classification recipe.

    `build()` converts every recording to 16 kHz mono with ffmpeg and writes one
    manifest per split, drawn as a random split of the sentences within each label (see
    :func:`assign_splits`).
    """

    def is_source_prepared(
        self,
        recipe_dir: str | Path,
        source_dir: str | Path | None = None,
        **_kwargs,
    ) -> bool:
        """Check whether the INESCO zip is reachable."""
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
        """Download the dataset's zip unless it is already available.

        The zip is kept as published; `build()` reads the recordings from it
        without extracting them.

        Args:
            recipe_dir: Recipe directory, used to resolve relative locations.
            source_dir: Explicit corpus location, tried before the environment
                variable and the recipe-local download directory.

        Raises:
            FileNotFoundError: If the zip is still missing afterwards.
        """
        recipe_root = Path(recipe_dir).resolve()
        if self.is_source_prepared(recipe_dir, source_dir):
            logger.info("INESCO already present; skipping download")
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
            ValueError: If a recording is neither a RIFF nor a header-less
                WAVE file.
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

        entries = read_entries(archive)
        assignment = assign_splits(entries)

        # A file that starts with ``WAVE`` instead of ``RIFF`` (``mbaz_h138.wav``
        # in the release has lost its first 8 bytes, ``RIFF`` and the size) gets
        # the 8 bytes put back in memory before it is converted.
        by_member = {entry["source"]: entry for entry in entries}
        pending = [
            name
            for name, entry in by_member.items()
            if not (wav_dir / f"{entry['utt_id']}.wav").is_file()
        ]
        logger.info("Converting %d recording(s) from %s", len(pending), archive.name)
        for name, data in iter_archive_members(archive, pending):
            if data[:4] not in (b"RIFF", b"WAVE"):
                raise ValueError(f"{name} is not a WAV file")
            if data[:4] == b"WAVE":
                data = b"RIFF" + struct.pack("<I", len(data)) + data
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
