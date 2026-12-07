"""Emozionalmente dataset builder."""

from __future__ import annotations

import csv
import hashlib
import io
import logging
import os
from importlib import resources
from pathlib import Path, PurePosixPath
from typing import Iterator

from espnet3.components.data.dataset_builder import DatasetBuilder
from espnet3.utils.archive_utils import (
    iter_archive_members,
    list_archive_members,
    read_archive_member,
)
from espnet3.utils.config_utils import load_config_with_defaults
from espnet3.utils.download_utils import download_url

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
        "Emozionalmente archive not found. Checked:\n  "
        + "\n  ".join(checked)
        + f"\nSet ${_CFG['source_env_var']} to the directory holding "
        f"{archive_name}, or let `prepare_source` download it."
    )


def resolve_data_root(recipe_root: Path) -> Path:
    """Return the directory the manifests are written into.

    Args:
        recipe_root: Resolved recipe directory.

    Returns:
        Path: ``$EMOZIONALMENTE_OUTPUT`` when set, else ``<recipe_dir>/data``.
    """
    env_value = os.environ.get(str(_CFG["output_env_var"]))
    if env_value:
        return Path(env_value).expanduser()
    return recipe_root / _CFG["data_path"]


def _verify_md5(archive: Path, expected: str) -> None:
    """Check a downloaded archive against the checksum Zenodo publishes.

    Args:
        archive: Archive to read.
        expected: Hex digest from the record metadata.

    Raises:
        ValueError: If the digest does not match.
    """
    digest = hashlib.md5()
    with archive.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    actual = digest.hexdigest()
    if actual != expected:
        raise ValueError(
            f"{archive.name} has md5 {actual}, but the Zenodo record lists "
            f"{expected}. Delete it and let this stage fetch it again."
        )
    logger.info("Checksum verified: %s", actual)


def _download_source(destination: Path) -> None:
    """Fetch and verify the corpus archive, keeping it as published.

    Args:
        destination: Directory to store the archive in.

    Raises:
        urllib.error.URLError: If the download fails.
        ValueError: If the checksum does not match.
    """
    destination.mkdir(parents=True, exist_ok=True)
    archive_name = str(_CFG["archive_name"])
    url = str(_CFG["base_url"]).rstrip("/") + "/" + archive_name + "/content"

    archive_path = destination / archive_name
    part = archive_path.with_suffix(archive_path.suffix + ".part")
    logger.info("Downloading %s (about 560 MB)", archive_name)
    download_url(url, part, logger=logger)
    _verify_md5(part, str(_CFG["archive_md5"]))
    part.rename(archive_path)


def _member_name(*parts: str) -> str:
    return "/".join([str(_CFG["archive_subdir"]), *parts])


def read_split_table(archive: Path, name: str) -> list[tuple[str, str]]:
    """Read one split table of the archive into ``(file name, label)`` pairs.

    Args:
        archive: Corpus archive.
        name: Member name of the table.

    Returns:
        list[tuple[str, str]]: One pair per row.

    Raises:
        ValueError: If a row carries an emotion outside ``emotion_map``.
    """
    file_column = str(_CFG["file_column"])
    emotion_column = str(_CFG["emotion_column"])
    rows = []
    text = read_archive_member(archive, name).decode("utf-8")
    for row in csv.DictReader(io.StringIO(text, newline="")):
        emotion = row[emotion_column].strip()
        if emotion not in _EMOTION_MAP:
            raise ValueError(
                f"Unknown emotion {emotion!r} in {name}. "
                f"Known: {sorted(_EMOTION_MAP)}"
            )
        rows.append((row[file_column].strip(), _EMOTION_MAP[emotion]))
    return rows


def read_entries(archive: Path) -> list[dict[str, str]]:
    """Read every split table into one row per utterance.

    The split is taken from which table a recording appears in, so it stays
    tied to the corpus rather than to a list repeated in the recipe.

    Args:
        archive: Corpus archive, holding ``audio/`` and ``metadata/`` under
            ``archive_subdir``.

    Returns:
        list[dict[str, str]]: Keys ``utt_id``, ``source`` (member name),
        ``label`` and ``split``.

    Raises:
        ValueError: If a recording appears in more than one split.
        FileNotFoundError: If a recording named in a table is absent.
    """
    audio_subdir = str(_CFG["audio_subdir"])
    entries = []
    seen: dict[str, str] = {}
    for split, relpath in _CFG["split_tables"].items():
        table = _member_name(str(relpath))
        for file_name, label in read_split_table(archive, table):
            clash = seen.get(file_name)
            if clash is not None:
                raise ValueError(
                    f"{file_name} is listed in both the {clash} and {split} "
                    "tables, which would put one recording in two splits."
                )
            seen[file_name] = split
            entries.append(
                {
                    "utt_id": f"emozionalmente-{PurePosixPath(file_name).stem}",
                    "source": _member_name(audio_subdir, file_name),
                    "label": label,
                    "split": split,
                }
            )

    members = set(list_archive_members(archive))
    missing = [e for e in entries if e["source"] not in members]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} recording(s) named in the split tables are absent "
            f"from {archive.name}, starting with {missing[0]['source']}. "
            "The archive is probably incomplete; remove it and let "
            "`prepare_source` fetch it again."
        )
    logger.info(
        "Read %d utterance(s) from %d table(s)",
        len(entries),
        len(_CFG["split_tables"]),
    )
    return entries


class EmozionalmenteBuilder(DatasetBuilder):
    """Prepare Emozionalmente for the classification recipe.

    The corpus ships 16 kHz mono WAV, so `build()` copies each recording out of
    the archive unchanged and writes one manifest per split.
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
            logger.info("Emozionalmente already present; skipping download")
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
        """Copy the recordings out of the archive and write one TSV manifest per split.

        The recordings are already 16 kHz mono WAV, so they are written as they
        are stored in the archive, without re-encoding.

        Args:
            recipe_dir: Recipe directory, used to resolve relative locations.
            source_dir: Explicit corpus location.

        Raises:
            FileNotFoundError: If the corpus or a referenced recording is
                missing.
            ValueError: If the archive fails its checksum.
        """
        recipe_root = Path(recipe_dir).resolve()
        archive = resolve_source_archive(recipe_root, source_dir)
        data_root = resolve_data_root(recipe_root)

        wav_dir = data_root / str(_CFG["wav_subdir"])
        wav_dir.mkdir(parents=True, exist_ok=True)

        _verify_md5(archive, str(_CFG["archive_md5"]))
        entries = read_entries(archive)

        by_member = {entry["source"]: entry for entry in entries}
        pending = [
            name
            for name, entry in by_member.items()
            if not (wav_dir / f"{entry['utt_id']}.wav").is_file()
        ]
        logger.info("Copying %d recording(s) from %s", len(pending), archive.name)
        for name, data in iter_archive_members(archive, pending):
            wav = wav_dir / f"{by_member[name]['utt_id']}.wav"
            part = wav.with_suffix(wav.suffix + ".part")
            part.write_bytes(data)
            part.replace(wav)

        rows: dict[str, list[tuple[str, str, str]]] = {
            split: [] for split in _CFG["manifest_paths"]
        }
        for entry in entries:
            wav = (wav_dir / f"{entry['utt_id']}.wav").resolve()
            rows[entry["split"]].append((entry["utt_id"], str(wav), entry["label"]))

        for split, relpath in _CFG["manifest_paths"].items():
            manifest = data_root / str(relpath)
            manifest.parent.mkdir(parents=True, exist_ok=True)
            # Write to a part file and rename, so an interrupted build cannot
            # leave a truncated manifest that `is_built` would accept.
            part = manifest.with_suffix(manifest.suffix + ".part")
            with part.open("w", encoding="utf-8") as fh:
                for utt_id, wav, label in sorted(rows[split]):
                    fh.write(f"{utt_id}\t{wav}\t{label}\n")
            part.replace(manifest)
            logger.info("%s: wrote %d entries to %s", split, len(rows[split]), manifest)
