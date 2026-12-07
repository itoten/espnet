"""DailyTalk dataset builder (Google Drive zip, dialogue-level split)."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from importlib import resources
from pathlib import Path, PurePosixPath
from random import Random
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

# `data/<dialog>/<utterance>_<speaker>_d<dialog>.wav`, e.g. `data/0/10_1_d0.wav`.
FILENAME_RE = re.compile(r"^(?P<utt>\d+)_(?P<speaker>\d)_d(?P<dialog>\d+)\.wav$")


def _load_builder_config() -> dict:
    config_resource = resources.files(__package__).joinpath("config.yaml")
    with resources.as_file(config_resource) as config_path:
        return load_config_with_defaults(str(config_path), resolve=False)["builder"]


_CFG = _load_builder_config()
_EMOTION_MAP = {str(k): str(v) for k, v in _CFG["emotion_map"].items()}


def iter_source_candidates(
    recipe_root: Path, source_dir: str | Path | None = None
) -> Iterator[Path]:
    """Yield the directories that may hold the DailyTalk archive, in order.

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
        "DailyTalk archive not found. Checked:\n  "
        + "\n  ".join(checked)
        + f"\nSet ${_CFG['source_env_var']} to the directory holding "
        f"{archive_name}, or let `prepare_source` download it."
    )


def resolve_data_root(recipe_root: Path) -> Path:
    """Return the directory the converted audio and manifests are written into.

    Args:
        recipe_root: Resolved recipe directory.

    Returns:
        Path: ``$DAILYTALK_OUTPUT`` when set, else ``<recipe_dir>/data``.
    """
    env_value = os.environ.get(str(_CFG["output_env_var"]))
    if env_value:
        return Path(env_value).expanduser()
    return recipe_root / _CFG["data_path"]


def _verify_md5(archive: Path) -> None:
    """Check the archive against ``archive_md5``.

    Args:
        archive: Archive to read.

    Raises:
        ValueError: If the MD5 checksum does not match.
    """
    md5 = hashlib.md5()
    with archive.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            md5.update(chunk)
    if md5.hexdigest() != str(_CFG["archive_md5"]):
        raise ValueError(f"MD5 mismatch for {archive.name}: {md5.hexdigest()}")


def _download_source(destination: Path) -> None:
    """Fetch and verify the archive, keeping it as published.

    Args:
        destination: Directory to store the archive in.

    Raises:
        urllib.error.URLError: If the download fails.
        ValueError: If the MD5 checksum does not match.
    """
    destination.mkdir(parents=True, exist_ok=True)
    archive_name = str(_CFG["archive_name"])

    archive_path = destination / archive_name
    part = archive_path.with_suffix(archive_path.suffix + ".part")
    download_url(str(_CFG["archive_url"]), part, logger=logger)
    _verify_md5(part)
    part.rename(archive_path)


def read_entries(archive: Path) -> list[dict[str, str]]:
    """Pair every recording of the archive with its label from ``metadata.json``.

    ``metadata.json`` and ``data/`` sit at the archive's root or in its
    ``dailytalk/`` folder.

    Args:
        archive: Corpus archive.

    Returns:
        list[dict[str, str]]: Keys ``utt_id``, ``source`` (member name),
        ``speaker``, ``dialog`` and ``label``.

    Raises:
        ValueError: If an emotion is unknown, a recording disagrees with the
            metadata on dialogue or speaker, or an `duplicate_files` name is absent.
        FileNotFoundError: If ``metadata.json`` or recordings are missing, or a
            recording has no metadata entry.
    """
    names = set(list_archive_members(archive))
    prefix = next((p for p in ("", "dailytalk/") if f"{p}metadata.json" in names), None)
    if prefix is None:
        raise FileNotFoundError(f"No metadata.json in {archive}")
    members = sorted(
        (
            PurePosixPath(name)
            for name in names
            if name.startswith(f"{prefix}data/") and name.endswith(".wav")
        ),
        key=lambda path: path.parts,
    )
    if len(members) < int(_CFG["expected_files"]):
        raise FileNotFoundError(
            f"{archive} holds {len(members)} wav file(s); expected "
            f"{_CFG['expected_files']}. Download it again."
        )
    metadata = json.loads(
        read_archive_member(archive, f"{prefix}metadata.json").decode("utf-8")
    )
    entries = []
    skipped = 0
    excluded = set(_CFG["duplicate_files"]) if _CFG["exclude_duplicates"] else set()
    for wav in members:
        fields = FILENAME_RE.match(wav.name)
        if fields is None:
            skipped += 1
            continue
        dialog, utt = fields["dialog"], fields["utt"]
        try:
            meta = metadata[dialog][utt]
        except KeyError:
            raise FileNotFoundError(f"No metadata entry for {wav}") from None
        if str(meta["speaker"]) != fields["speaker"]:
            raise ValueError(f"Speaker in the file name and metadata differ: {wav}")
        if meta["emotion"] not in _EMOTION_MAP:
            raise ValueError(
                f"Unknown emotion {meta['emotion']!r} in {wav}. "
                f"Known: {sorted(_EMOTION_MAP)}"
            )
        utt_id = f"dailytalk-d{int(dialog):04d}-u{int(utt):03d}"
        if utt_id in excluded:
            excluded.discard(utt_id)
            continue
        entries.append(
            {
                "utt_id": utt_id,
                "source": str(wav),
                "speaker": fields["speaker"],
                "dialog": dialog,
                "label": _EMOTION_MAP[meta["emotion"]],
            }
        )
    if skipped:
        logger.warning("Skipped %d file(s) with an unexpected name", skipped)
    if excluded:
        raise ValueError(f"`duplicate_files` names not found: {sorted(excluded)}")
    if not entries:
        raise FileNotFoundError(f"No DailyTalk audio in {archive}")
    names = Counter(e["utt_id"] for e in entries)
    duplicated = [name for name, n in names.items() if n > 1]
    if duplicated:
        raise ValueError(f"Utterance ids are not unique, e.g. {duplicated[:3]}")
    logger.info(
        "Read %d utterance(s) from %d dialogue(s)",
        len(entries),
        len({e["dialog"] for e in entries}),
    )
    return entries


def assign_splits(entries: list[dict[str, str]]) -> dict[str, str]:
    """Assign whole dialogues to splits at random with ``split_seed``.

    Both speakers take part in every dialogue, so speakers cannot be held out;
    keeping a dialogue in one split avoids sharing its context across splits.

    Args:
        entries: Rows from :func:`read_entries`.

    Returns:
        dict[str, str]: Utterance id to split name.
    """
    dialogs = sorted({e["dialog"] for e in entries}, key=int)
    Random(int(_CFG["split_seed"])).shuffle(dialogs)
    n_test = round(len(dialogs) * float(_CFG["test_ratio"]))
    n_valid = round(len(dialogs) * float(_CFG["valid_ratio"]))
    split_of = {d: "test" for d in dialogs[:n_test]}
    split_of.update({d: "valid" for d in dialogs[n_test : n_test + n_valid]})
    return {
        e["utt_id"]: split_of.get(e["dialog"], "train")
        for e in sorted(entries, key=lambda e: e["utt_id"])
    }


class DailytalkBuilder(DatasetBuilder):
    """Prepare DailyTalk for the classification recipe.

    `build()` resamples every recording to 16 kHz mono and writes one manifest
    per split, drawn as a dialogue-level random split (see
    :func:`assign_splits`).
    """

    def is_source_prepared(
        self,
        recipe_dir: str | Path,
        source_dir: str | Path | None = None,
        **_kwargs,
    ) -> bool:
        """Check whether the DailyTalk archive is reachable."""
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
            logger.info("DailyTalk already present; skipping download")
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

        def convert(utt_id: str, data: bytes) -> None:
            wav = wav_dir / f"{utt_id}.wav"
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

        by_member = {entry["source"]: entry for entry in entries}
        pending = [
            name
            for name, entry in by_member.items()
            if not (wav_dir / f"{entry['utt_id']}.wav").is_file()
        ]
        logger.info("Converting %d recording(s) from %s", len(pending), archive.name)
        # The archive is read in one pass; at most `2 * workers` recordings are
        # held in memory while the workers convert them.
        workers = 8
        with ThreadPoolExecutor(max_workers=workers) as pool:
            running: set = set()
            for name, data in iter_archive_members(archive, pending):
                if len(running) >= 2 * workers:
                    done, running = wait(running, return_when=FIRST_COMPLETED)
                    for future in done:
                        future.result()
                running.add(pool.submit(convert, by_member[name]["utt_id"], data))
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
