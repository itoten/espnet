"""UFTBESD dataset builder (acted Bangla speech, 7 emotions)."""

from __future__ import annotations

import csv
import hashlib
import logging
import os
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


def iter_source_candidates(
    recipe_root: Path, source_dir: str | Path | None = None
) -> Iterator[Path]:
    """Yield the directories that may hold the UFTBESD files, in order.

    Args:
        recipe_root: Resolved recipe directory.
        source_dir: Explicit location, tried first when given.

    Yields:
        Path: Candidate directories for ``labels_csv`` and ``archive_name``.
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

    The metadata CSV (``labels_csv``) must sit next to it.

    Args:
        recipe_root: Resolved recipe directory.
        source_dir: Explicit location, tried first when given.

    Returns:
        Path: The archive as published (``archive_name``).

    Raises:
        FileNotFoundError: If no candidate holds both files.
    """
    archive_name = str(_CFG["archive_name"])
    checked = []
    for candidate in iter_source_candidates(recipe_root, source_dir):
        archive = candidate / archive_name
        if archive.is_file() and (candidate / str(_CFG["labels_csv"])).is_file():
            return archive
        checked.append(str(candidate))
    raise FileNotFoundError(
        "UFTBESD files not found. Checked:\n  "
        + "\n  ".join(checked)
        + f"\nSet ${_CFG['source_env_var']} to a directory holding "
        f"`{_CFG['labels_csv']}` and `{archive_name}`, or let "
        "`prepare_source` download them from Mendeley Data."
    )


def resolve_data_root(recipe_root: Path) -> Path:
    """Return the directory the converted audio and manifests are written into.

    Args:
        recipe_root: Resolved recipe directory.

    Returns:
        Path: ``$UFTBESD_OUTPUT`` when set, else ``<recipe_dir>/data``.
    """
    env_value = os.environ.get(str(_CFG["output_env_var"]))
    if env_value:
        return Path(env_value).expanduser()
    return recipe_root / _CFG["data_path"]


def _fetch(url: str, path: Path) -> None:
    """Download ``url`` to ``path``; Mendeley rejects the default user agent."""
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request) as resp, path.open("wb") as out:
        shutil.copyfileobj(resp, out)


def _sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file, read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify(destination: Path) -> None:
    """Check the downloaded files against their published SHA-256.

    Args:
        destination: Directory holding the files.

    Raises:
        ValueError: If a checksum does not match.
    """
    for item in _CFG["files"]:
        name = str(item["name"])
        digest = _sha256(destination / name)
        if digest != str(item["sha256"]):
            raise ValueError(
                f"SHA-256 mismatch for {name}: {digest}. Delete it and let "
                "`prepare_source` fetch it again."
            )


def _download_source(destination: Path) -> None:
    """Fetch the metadata CSV and the archive, keeping them as published.

    Args:
        destination: Directory to download into.

    Raises:
        urllib.error.URLError: If a download fails.
        ValueError: If a checksum does not match.
    """
    destination.mkdir(parents=True, exist_ok=True)
    for item in _CFG["files"]:
        name = str(item["name"])
        target = destination / name
        part = target.with_suffix(target.suffix + ".part")
        _fetch(str(item["url"]), part)
        digest = _sha256(part)
        if digest != str(item["sha256"]):
            raise ValueError(f"SHA-256 mismatch for {name}: {digest}")
        part.rename(target)


def read_entries(archive: Path) -> list[dict[str, str]]:
    """Read the metadata table into one row per recording.

    Recordings are matched to the table by file name, wherever they sit in the
    archive. Files named in ``exclude_files`` are skipped.

    Args:
        archive: Corpus archive; the metadata CSV sits next to it.

    Returns:
        list[dict[str, str]]: Keys ``utt_id``, ``source`` (member name),
        ``speaker`` and ``label``.

    Raises:
        ValueError: If an emotion is not in ``emotion_map``, a file name
            appears twice, or an excluded name is not in the table.
        FileNotFoundError: If the archive holds fewer than ``expected_files``
            recordings, or a recording named in the table is absent.
    """
    members = [
        name
        for name in list_archive_members(archive)
        if name.endswith(".wav")
        and "__MACOSX" not in name.split("/")
        and not PurePosixPath(name).name.startswith("._")
    ]
    if len(members) < int(_CFG["expected_files"]):
        raise FileNotFoundError(
            f"{archive} holds {len(members)} wav file(s); expected "
            f"{_CFG['expected_files']}. Download it again."
        )
    wavs = {PurePosixPath(name).name: name for name in members}
    excluded = set(_CFG["exclude_files"])
    entries = []
    seen: set[str] = set()
    with (archive.parent / str(_CFG["labels_csv"])).open(
        "r", encoding="utf-8-sig", newline=""
    ) as fh:
        for row in csv.DictReader(fh):
            name = row["file_name"].strip()
            emotion = row["emotion_label"].strip()
            if emotion not in _EMOTION_MAP:
                raise ValueError(
                    f"Unknown emotion {emotion!r} for {name}. "
                    f"Known: {sorted(_EMOTION_MAP)}"
                )
            if name in seen:
                raise ValueError(f"Duplicate recording name: {name}")
            seen.add(name)
            if name not in wavs:
                raise FileNotFoundError(
                    f"Recording named in the table is absent: {name}"
                )
            if name in excluded:
                excluded.discard(name)
                continue
            entries.append(
                {
                    "utt_id": f"uftbesd-{Path(name).stem}",
                    "source": wavs[name],
                    "speaker": row["speaker_id"].strip(),
                    "label": _EMOTION_MAP[emotion],
                }
            )
    if excluded:
        raise ValueError(f"`exclude_files` names not in the table: {sorted(excluded)}")
    logger.info(
        "Read %d utterance(s) from %d speaker(s)",
        len(entries),
        len({e["speaker"] for e in entries}),
    )
    return entries


def assign_splits(entries: list[dict[str, str]]) -> dict[str, str]:
    """Split the utterances so that no speaker appears in two splits.

    Speakers are shuffled with ``split_seed`` and filled into test, valid and
    train in that order until each holds its
    ``test_ratio``/``valid_ratio`` share of the utterances.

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

    members: dict[str, list[str]] = {}
    for entry in entries:
        members.setdefault(entry["speaker"], []).append(entry["utt_id"])
    groups = sorted(members)
    Random(int(_CFG["split_seed"])).shuffle(groups)

    targets = [("test", test_ratio), ("valid", valid_ratio)]
    assignment: dict[str, str] = {}
    cursor = 0
    for split, ratio in targets:
        goal = ratio * len(entries)
        count = 0
        while cursor < len(groups) and count < goal:
            for utt_id in members[groups[cursor]]:
                assignment[utt_id] = split
            count += len(members[groups[cursor]])
            cursor += 1
    for group in groups[cursor:]:
        for utt_id in members[group]:
            assignment[utt_id] = "train"
    return assignment


class UftbesdBuilder(DatasetBuilder):
    """Prepare UFTBESD for the classification recipe.

    `build()` resamples every recording from 44.1 kHz to 16 kHz mono and writes
    one manifest per split, with speakers kept disjoint (see
    :func:`assign_splits`).
    """

    def is_source_prepared(
        self,
        recipe_dir: str | Path,
        source_dir: str | Path | None = None,
        **_kwargs,
    ) -> bool:
        """Check whether the metadata CSV and the archive are reachable."""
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
        """Download the corpus files unless they are already available.

        The archive is kept as published; `build()` reads the recordings from
        it without extracting them.

        Args:
            recipe_dir: Recipe directory, used to resolve relative locations.
            source_dir: Explicit corpus location, tried before the environment
                variable and the recipe-local download directory.

        Raises:
            FileNotFoundError: If a file is still missing afterwards.
            ValueError: If a file fails its checksum.
        """
        recipe_root = Path(recipe_dir).resolve()
        if self.is_source_prepared(recipe_dir, source_dir):
            logger.info("UFTBESD already present; skipping download")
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

        _verify(archive.parent)
        entries = read_entries(archive)
        assignment = assign_splits(entries)

        # One pass over the archive: every recording is hashed (byte-identical
        # audio would leak across splits), and the missing ones are converted.
        by_member = {entry["source"]: entry for entry in entries}
        owner: dict[str, str] = {}
        converted = 0
        for name, data in iter_archive_members(archive, by_member):
            utt_id = by_member[name]["utt_id"]
            digest = hashlib.md5(data).hexdigest()
            if digest in owner:
                raise ValueError(
                    f"Identical audio: {utt_id} and {owner[digest]}; "
                    "add one of them to `exclude_files`"
                )
            owner[digest] = utt_id
            wav = wav_dir / f"{utt_id}.wav"
            if wav.is_file():
                continue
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
            converted += 1
        logger.info("Converted %d recording(s) from %s", converted, archive.name)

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
