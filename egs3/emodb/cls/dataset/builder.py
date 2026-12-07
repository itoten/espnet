"""EmoDB dataset builder."""

from __future__ import annotations

import csv
import hashlib
import io
import logging
import os
from importlib import resources
from pathlib import Path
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


def _ambiguous_mode() -> str:
    """Return the configured handling of the ambiguous table.

    Raises:
        ValueError: If the mode is not one of ``none``, ``train`` or ``all``.
    """
    mode = str(_CFG["ambiguous"])
    if mode not in ("none", "train", "all"):
        raise ValueError(f"Unknown `ambiguous` {mode!r}; use 'none', 'train' or 'all'.")
    return mode


def iter_source_candidates(
    recipe_root: Path, source_dir: str | Path | None = None
) -> Iterator[Path]:
    """Yield the directories that may hold the EmoDB archive, in order.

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
        "EmoDB archive not found. Checked:\n  "
        + "\n  ".join(checked)
        + f"\nSet ${_CFG['source_env_var']} to the directory holding "
        f"{archive_name}, or let `prepare_source` download it."
    )


def resolve_data_root(recipe_root: Path) -> Path:
    """Return the directory the audio and manifests are written into.

    Args:
        recipe_root: Resolved recipe directory.

    Returns:
        Path: ``$EMODB_OUTPUT`` when set, else ``<recipe_dir>/data``.
    """
    env_value = os.environ.get(str(_CFG["output_env_var"]))
    if env_value:
        return Path(env_value).expanduser()
    return recipe_root / _CFG["data_path"]


def _verify_md5(archive: Path, expected: str) -> None:
    """Check the archive against its published MD5.

    Raises:
        ValueError: If the digest does not match.
    """
    digest = hashlib.md5()
    with archive.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(
            f"MD5 mismatch for {archive.name}: {digest.hexdigest()} != {expected}"
        )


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
    url = str(_CFG["base_url"]).rstrip("/") + "/" + archive_name

    archive_path = destination / archive_name
    part = archive_path.with_suffix(archive_path.suffix + ".part")
    download_url(url, part, logger=logger)
    _verify_md5(part, str(_CFG["archive_md5"]))
    part.rename(archive_path)


def _member_name(rel_path: str) -> str:
    return f"{_CFG['archive_subdir']}/{rel_path}"


def _read_table(archive: Path, name: str) -> list[dict[str, str]]:
    """Read one CSV table of the archive.

    Args:
        archive: Corpus archive.
        name: Table name, relative to ``archive_subdir``.

    Returns:
        list[dict[str, str]]: One dict per row.
    """
    text = read_archive_member(archive, _member_name(name)).decode("utf-8")
    return list(csv.DictReader(io.StringIO(text, newline="")))


def _read_emotion_table(archive: Path, name: str) -> dict[str, str]:
    """Map each file in one emotion table to its manifest label.

    Args:
        archive: Corpus archive.
        name: Table to read.

    Returns:
        dict[str, str]: Relative audio path to label.

    Raises:
        ValueError: If a row carries an emotion outside ``emotion_map``.
    """
    labels = {}
    for row in _read_table(archive, name):
        emotion = row["emotion"].strip()
        if emotion not in _EMOTION_MAP:
            raise ValueError(
                f"Unknown emotion {emotion!r} in {name}. "
                f"Known: {sorted(_EMOTION_MAP)}"
            )
        labels[row["file"].strip()] = _EMOTION_MAP[emotion]
    return labels


def read_tables(archive: Path) -> list[dict[str, str]]:
    """Read the corpus tables into one row per utterance.

    The official split is taken from which emotion table a file appears in, so
    it stays tied to the corpus rather than to a list repeated in the recipe.
    Ambiguous samples, when enabled, are marked so the split can drop the ones
    belonging to a test speaker.

    Args:
        archive: Corpus archive holding ``wav/`` and the tables.

    Returns:
        list[dict[str, str]]: Keys ``utt_id``, ``rel_path`` (relative to
        ``archive_subdir``), ``speaker``, ``label`` and ``official``.
    """
    speakers = {}
    for row in _read_table(archive, str(_CFG["files_table"])):
        speakers[row["file"].strip()] = row["speaker"].strip()

    tables = [
        ("train", _read_emotion_table(archive, str(_CFG["train_table"]))),
        ("test", _read_emotion_table(archive, str(_CFG["test_table"]))),
    ]
    if _ambiguous_mode() != "none":
        tables.append(
            (
                "ambiguous",
                _read_emotion_table(archive, str(_CFG["ambiguous_table"])),
            )
        )

    entries = []
    for official, labels in tables:
        for rel_path, label in labels.items():
            entries.append(
                {
                    "utt_id": f"emodb-{Path(rel_path).stem}",
                    "rel_path": rel_path,
                    "speaker": speakers[rel_path],
                    "label": label,
                    "official": official,
                }
            )
    logger.info("Read %d utterance(s) from %d table(s)", len(entries), len(tables))
    return entries


def assign_splits(entries: list[dict[str, str]]) -> dict[str, str]:
    """Hold out the configured speakers from the official training split.

    The gold standard is passed through untouched, which keeps the reported
    scores comparable with work that uses the published partition. Ambiguous
    rows follow their speaker, so no split gains a speaker it did not have;
    under ``ambiguous: train`` the ones outside the training speakers are
    dropped instead.

    Args:
        entries: Rows from :func:`read_tables`.

    Returns:
        dict[str, str]: Utterance id to split name, omitting dropped rows.

    Raises:
        ValueError: If a configured validation speaker is not a train speaker.
    """
    mode = _ambiguous_mode()
    valid_speakers = {str(s) for s in _CFG["valid_speakers"]}
    train_speakers = {e["speaker"] for e in entries if e["official"] == "train"}
    unknown = valid_speakers - train_speakers
    if unknown:
        raise ValueError(
            f"`valid_speakers` names {sorted(unknown)}, which the corpus does "
            f"not place in the training split ({sorted(train_speakers, key=int)}). "
            "Holding out a test speaker would break the published partition."
        )

    assignment = {}
    dropped = 0
    for entry in entries:
        if entry["official"] == "test":
            assignment[entry["utt_id"]] = "test"
        elif entry["official"] == "ambiguous":
            if entry["speaker"] in valid_speakers:
                split = "valid"
            elif entry["speaker"] in train_speakers:
                split = "train"
            else:
                split = "test"
            if mode == "all" or split == "train":
                assignment[entry["utt_id"]] = split
            else:
                dropped += 1
        elif entry["speaker"] in valid_speakers:
            assignment[entry["utt_id"]] = "valid"
        else:
            assignment[entry["utt_id"]] = "train"
    if dropped:
        logger.info(
            "Dropped %d ambiguous utterance(s) outside the training speakers",
            dropped,
        )
    return assignment


class EmoDBBuilder(DatasetBuilder):
    """Prepare EmoDB for the classification recipe.

    The corpus ships 16 kHz mono WAV, so `build()` copies the recordings out
    of the archive unchanged and writes one manifest per split.
    """

    def is_source_prepared(
        self,
        recipe_dir: str | Path,
        source_dir: str | Path | None = None,
        **_kwargs,
    ) -> bool:
        """Check whether the EmoDB archive is reachable."""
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
            logger.info("EmoDB already present; skipping download")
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
        """Copy the recordings out of the archive and write one manifest per split.

        The recordings are already 16 kHz mono, so their bytes are written
        unchanged to ``wav_subdir`` under the utterance id.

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
        entries = read_tables(archive)
        members = set(list_archive_members(archive))
        missing = [e for e in entries if _member_name(e["rel_path"]) not in members]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} recording(s) named in the tables are absent "
                f"from {archive}, starting with {missing[0]['rel_path']}. "
                "The archive is probably incomplete; remove it and let "
                "`prepare_source` fetch it again."
            )
        assignment = assign_splits(entries)

        by_member = {
            _member_name(entry["rel_path"]): entry
            for entry in entries
            if entry["utt_id"] in assignment
        }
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
            split = assignment.get(entry["utt_id"])
            if split is None:
                continue
            wav = (wav_dir / f"{entry['utt_id']}.wav").resolve()
            rows[split].append((entry["utt_id"], str(wav), entry["label"]))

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
