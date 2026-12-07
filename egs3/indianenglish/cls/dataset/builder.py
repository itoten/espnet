"""Indian English dataset builder."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import urllib.request
from importlib import resources
from pathlib import Path, PurePosixPath
from random import Random
from typing import Iterator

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
_MEMBER_PATTERN = re.compile(r"([A-Za-z]+)/(\d+\.wav)")


def iter_source_candidates(
    recipe_root: Path, source_dir: str | Path | None = None
) -> Iterator[Path]:
    """Yield the directories that may hold the Indian English zip, in order.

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
    """Return the first candidate directory's copy of the corpus zip.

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
        "Indian English zip not found. Checked:\n  "
        + "\n  ".join(checked)
        + f"\nSet ${_CFG['source_env_var']} to the directory holding "
        f"{archive_name}, or let `prepare_source` download it from Mendeley Data."
    )


def resolve_data_root(recipe_root: Path) -> Path:
    """Return the directory the converted audio and manifests are written into.

    Args:
        recipe_root: Resolved recipe directory.

    Returns:
        Path: ``$INDIANENGLISH_OUTPUT`` when set, else ``<recipe_dir>/data``.
    """
    env_value = os.environ.get(str(_CFG["output_env_var"]))
    if env_value:
        return Path(env_value).expanduser()
    return recipe_root / _CFG["data_path"]


def _request(url: str) -> urllib.request.Request:
    return urllib.request.Request(url, headers={"User-Agent": str(_CFG["user_agent"])})


def _list_archive() -> dict:
    """Look up the original zip in the Mendeley Data listing.

    Returns:
        dict: Keys ``size``, ``sha256`` and ``url`` of ``archive_name``.

    Raises:
        urllib.error.URLError: If the listing cannot be fetched.
        ValueError: If the listing does not hold exactly one such file.
    """
    with urllib.request.urlopen(_request(str(_CFG["dataset_url"])), timeout=60) as r:
        listing = json.load(r)["files"]
    found = [f for f in listing if f["filename"] == _CFG["archive_name"]]
    if len(found) != 1:
        raise ValueError(f"Expected one {_CFG['archive_name']} in the listing")
    details = found[0]["content_details"]
    return {
        "size": details["size"],
        "sha256": details["sha256_hash"],
        "url": details["download_url"],
    }


def _download_source(destination: Path) -> None:
    """Download the zip and check it, keeping it as published.

    Args:
        destination: Directory to store the zip in.

    Raises:
        urllib.error.URLError: If the download fails.
        ValueError: If the zip does not match its listed size or SHA-256.
    """
    destination.mkdir(parents=True, exist_ok=True)
    info = _list_archive()
    archive = destination / str(_CFG["archive_name"])
    part = archive.with_name(archive.name + ".part")
    digest = hashlib.sha256()
    logger.info("Downloading %s to %s", _CFG["archive_name"], destination)
    with urllib.request.urlopen(_request(info["url"]), timeout=120) as response:
        with part.open("wb") as dst:
            for chunk in iter(lambda: response.read(1 << 20), b""):
                digest.update(chunk)
                dst.write(chunk)
    if part.stat().st_size != info["size"] or digest.hexdigest() != info["sha256"]:
        raise ValueError(f"{archive.name}: size or SHA-256 does not match")
    part.replace(archive)


def _list_wavs(archive: Path) -> list[str]:
    """List the ``<Emotion>/<digits>.wav`` members, sorted by folder then name.

    Raises:
        ValueError: If the zip does not hold ``listed_wavs`` recordings.
    """
    wavs = sorted(
        (
            name
            for name in list_archive_members(archive)
            if (match := _MEMBER_PATTERN.fullmatch(name)) is not None
            and match.group(1).lower() in _EMOTION_MAP
        ),
        key=lambda name: PurePosixPath(name).parts,
    )
    if len(wavs) != _CFG["listed_wavs"]:
        raise ValueError(
            f"{archive.name} holds {len(wavs)} recordings, expected "
            f"{_CFG['listed_wavs']}"
        )
    return wavs


def read_entries(archive: Path) -> list[dict[str, str]]:
    """Collect the distinct, unambiguous recordings, labeled by their folder.

    Recordings with identical content (SHA-256) are repeats. When they share a
    label, the first by folder and name is kept; when the labels differ, the
    recording is ambiguous and none of its copies is kept.

    Args:
        archive: Corpus zip holding one folder per emotion.

    Returns:
        list[dict[str, str]]: Keys ``utt_id``, ``source`` (member name) and
        ``label``.

    Raises:
        FileNotFoundError: If no recording is found.
        ValueError: If the zip does not hold ``listed_wavs`` recordings, or the
            number of recordings left is not ``expected_files``.
    """
    names = _list_wavs(archive)
    contents = dict(iter_archive_members(archive, names))
    groups: dict[str, list[tuple[str, PurePosixPath]]] = {}
    for name in names:
        wav = PurePosixPath(name)
        label = _EMOTION_MAP[wav.parent.name.lower()]
        sha256 = hashlib.sha256(contents[name]).hexdigest()
        groups.setdefault(sha256, []).append((label, wav))
    if not groups:
        raise FileNotFoundError(f"No Indian English audio in {archive}")

    entries = []
    for copies in groups.values():
        if len({label for label, _ in copies}) > 1:
            continue
        kept = copies[:1] if _CFG["exclude_duplicates"] else copies
        for label, wav in kept:
            entries.append(
                {
                    "utt_id": f"indianenglish-{label}-{wav.stem}",
                    "source": str(wav),
                    "label": label,
                }
            )
    if _CFG["exclude_duplicates"] and len(entries) != _CFG["expected_files"]:
        raise ValueError(
            f"Found {len(entries)} usable recordings, expected "
            f"{_CFG['expected_files']}"
        )
    logger.info("Read %d utterance(s)", len(entries))
    return entries


def assign_splits(entries: list[dict[str, str]]) -> dict[str, str]:
    """Split the utterances at random within each label.

    Each label's utterances are shuffled with ``split_seed`` and cut by
    ``train_ratio``/``valid_ratio``/``test_ratio``. The release does not say who
    spoke which recording, so speakers cannot be held out.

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


class IndianEnglishBuilder(DatasetBuilder):
    """Prepare Indian English for the classification recipe.

    `build()` converts every recording to 16 kHz mono with ffmpeg and writes one
    manifest per split, drawn as a label-stratified random split (see
    :func:`assign_splits`).
    """

    def is_source_prepared(
        self,
        recipe_dir: str | Path,
        source_dir: str | Path | None = None,
        **_kwargs,
    ) -> bool:
        """Check whether the Indian English archive is reachable."""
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
        """
        recipe_root = Path(recipe_dir).resolve()
        if self.is_source_prepared(recipe_dir, source_dir):
            logger.info("Indian English already present; skipping download")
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

        entries = read_entries(archive)
        assignment = assign_splits(entries)

        by_member = {entry["source"]: entry for entry in entries}
        pending = [
            name
            for name, entry in by_member.items()
            if not (wav_dir / f"{entry['utt_id']}.wav").is_file()
        ]
        logger.info("Converting %d recording(s) from %s", len(pending), archive.name)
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
