"""MELD dataset builder."""

from __future__ import annotations

import csv
import hashlib
import io
import logging
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import urllib.error
from importlib import resources
from pathlib import Path
from typing import Iterator

from espnet3.components.data.dataset_builder import DatasetBuilder
from espnet3.utils.archive_utils import iter_archive_members, list_archive_members
from espnet3.utils.config_utils import load_config_with_defaults
from espnet3.utils.download_utils import download_url

logger = logging.getLogger(__name__)

NON_ALNUM_RE = re.compile(r"[^A-Za-z0-9]+")


def _load_builder_config() -> dict:
    config_resource = resources.files(__package__).joinpath("config.yaml")
    with resources.as_file(config_resource) as config_path:
        return load_config_with_defaults(str(config_path), resolve=False)["builder"]


_CFG = _load_builder_config()
_LABEL_MAP = {str(k): str(v) for k, v in _CFG["label_map"].items()}


def _normalize_speaker(name: str) -> str:
    """Normalize a speaker name so it is safe to embed in an utterance id."""
    return NON_ALNUM_RE.sub("_", name).strip("_")


def _utterance_id(row: dict, split: str) -> str:
    """Build the utterance id for one annotation row."""
    speaker = _normalize_speaker(row["Speaker"])
    return (
        f"{speaker}"
        f"-dia{row['Dialogue_ID']}"
        f"-utt{row['Utterance_ID']}"
        f"-sea{row['Season']}"
        f"-epi{row['Episode']}"
        f"-{split}"
    )


def _iter_source_candidates(
    recipe_root: Path,
    source_dir: str | Path | None = None,
) -> Iterator[Path]:
    """Yield candidate directories for the MELD archive in priority order."""
    if source_dir is not None:
        yield Path(source_dir).expanduser()

    env_path = os.environ.get(str(_CFG["source_env_var"]))
    if env_path:
        yield Path(env_path).expanduser()

    yield recipe_root / _CFG["dataset_path"]


def _resolve_source_archive(
    recipe_root: Path,
    source_dir: str | Path | None = None,
) -> Path:
    """Return the first candidate directory's copy of the MELD archive.

    Args:
        recipe_root: Recipe root directory.
        source_dir: Optional explicit source directory that wins over the
            environment variable and the in-recipe download directory.

    Returns:
        Path to ``archive_name`` as published.

    Raises:
        FileNotFoundError: If no candidate directory holds the archive.
    """
    archive_name = str(_CFG["archive_name"])
    checked: list[str] = []
    for candidate in _iter_source_candidates(recipe_root, source_dir):
        archive = candidate / archive_name
        if archive.is_file():
            return archive
        checked.append(str(archive))

    env_var = str(_CFG["source_env_var"])
    raise FileNotFoundError(
        "MELD archive not found. Checked these locations:\n"
        + "\n".join(f"  - {path}" for path in checked)
        + "\n"
        + f"Place {archive_name} under <recipe_dir>/{_CFG['dataset_path']} "
        + f"or set {env_var} to the directory holding it."
    )


def resolve_data_root(recipe_root: Path) -> Path:
    """Resolve where converted audio and manifests are written."""
    env_var = _CFG.get("output_env_var")
    if env_var:
        env_path = os.environ.get(str(env_var))
        if env_path:
            return Path(env_path).expanduser()
    return recipe_root / _CFG["data_path"]


def _resolve_download_root(
    recipe_root: Path,
    source_dir: str | Path | None = None,
) -> Path:
    """Resolve where the archive is downloaded when it is missing.

    Unlike :func:`_resolve_source_archive` this never fails: it returns the
    first candidate location regardless of whether the archive is already there.
    """
    return next(_iter_source_candidates(recipe_root, source_dir))


def _verify(archive: Path) -> None:
    """Check the archive against the published size and SHA-256.

    Raises:
        ValueError: If the size or the digest does not match.
    """
    size = archive.stat().st_size
    if size != int(_CFG["archive_bytes"]):
        raise ValueError(
            f"Size mismatch for {archive.name}: {size} bytes, expected "
            f"{_CFG['archive_bytes']}. Delete it and download it again."
        )
    digest = hashlib.sha256()
    with archive.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != str(_CFG["archive_sha256"]):
        raise ValueError(
            f"SHA-256 mismatch for {archive.name}: {digest.hexdigest()}. Delete "
            "it and download it again."
        )
    logger.info("Checksum verified: %s", digest.hexdigest())


def _download_archive(destination: Path) -> None:
    """Download the MELD archive, trying each configured URL in order.

    Raises:
        RuntimeError: If every URL fails.
    """
    archive_name = str(_CFG["archive_name"])
    # Download into a part file so an interrupted run cannot leave a truncated
    # archive that later looks complete.
    part = destination.with_suffix(destination.suffix + ".part")
    errors: list[str] = []
    for url_base in _CFG["data_urls"]:
        url = f"{str(url_base).rstrip('/')}/{archive_name}"
        logger.info("Downloading MELD (about 11 GB) from %s", url)
        try:
            download_url(url, part, logger=logger)
            _verify(part)
        except (urllib.error.URLError, OSError, ValueError) as exc:
            logger.warning("Download failed from %s: %s", url, exc)
            errors.append(f"  - {url}: {exc}")
            part.unlink(missing_ok=True)
            continue
        part.rename(destination)
        return

    raise RuntimeError(
        "Failed to download "
        + archive_name
        + " from every configured URL:\n"
        + "\n".join(errors)
    )


def _find_member(members: dict[str, str], candidates: list[str]) -> str:
    """Return the archive member stored under the first of ``candidates``.

    Args:
        members: Member name without a leading ``./`` to the name as stored.
        candidates: Relative paths to try, in order.

    Raises:
        RuntimeError: If none of the candidates is in the archive.
    """
    for candidate in candidates:
        if candidate in members:
            return members[candidate]
    raise RuntimeError(
        "Expected file missing from the MELD archive: " + ", ".join(candidates)
    )


def _locate_members(
    archive: Path,
) -> tuple[dict[str, str | None], dict[str, str]]:
    """Find each split's annotation CSV and clip archive in the MELD archive.

    The distributed archive nests one tar per split and names the splits
    differently from this recipe (``dev`` for ``valid``).

    Args:
        archive: The MELD archive.

    Returns:
        tuple[dict[str, str | None], dict[str, str]]: Split to CSV member of
        the outer archive (None when the CSV is inside the nested archive),
        and split to nested clip-archive member.
    """
    members = {name.removeprefix("./"): name for name in list_archive_members(archive)}
    raw_dir = str(_CFG["archive_subdir"])
    csvs, clip_archives = {}, {}
    for split, spec in _CFG["splits"].items():
        # train_sent_emo.csv is not in the outer archive but at the top of
        # train.tar.gz; None means "read it from the nested archive".
        for candidate in (f"{raw_dir}/{spec['csv_name']}", str(spec["csv_name"])):
            if candidate in members:
                csvs[split] = members[candidate]
                break
        else:
            csvs[split] = None
        clip_archives[split] = _find_member(
            members, [f"{raw_dir}/{spec['clip_archive']}"]
        )
    return csvs, clip_archives


def _convert_clip(ffmpeg: str, data: bytes, wav: Path, sampling_rate: str) -> None:
    """Convert one MP4 clip to mono WAV.

    MP4 clips keep their index (``moov``) after the media data, so ffmpeg
    cannot read them from a pipe; the clip is written to a temporary file that
    is removed right after the conversion.

    Raises:
        subprocess.CalledProcessError: If ``ffmpeg`` fails.
    """
    # Convert into a part file and rename, so an interrupted run cannot
    # leave a truncated WAV that the next run would accept as done.
    part = wav.with_suffix(wav.suffix + ".part")
    with tempfile.NamedTemporaryFile(suffix=".mp4", dir=wav.parent) as clip:
        clip.write(data)
        clip.flush()
        subprocess.run(
            [
                ffmpeg,
                "-i",
                clip.name,
                "-ac",
                "1",
                "-ar",
                sampling_rate,
                "-f",
                "wav",
                "-vn",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                str(part),
            ],
            check=True,
        )
    part.replace(wav)


class MELDBuilder(DatasetBuilder):
    """Prepare and build MELD assets for ESPnet3 recipes."""

    def is_source_prepared(
        self,
        recipe_dir: str | Path,
        source_dir: str | Path | None = None,
        **kwargs,
    ) -> bool:
        """Check whether the MELD archive is reachable."""
        recipe_root = Path(recipe_dir).resolve()
        try:
            _resolve_source_archive(recipe_root, source_dir=source_dir)
        except FileNotFoundError:
            return False
        return True

    def prepare_source(
        self,
        recipe_dir: str | Path,
        source_dir: str | Path | None = None,
        **kwargs,
    ) -> None:
        """Download the MELD archive unless it is already available.

        The archive is kept as published; `build()` reads the annotations and
        the clips from it without extracting it.

        Args:
            recipe_dir: Recipe root directory.
            source_dir: Optional explicit source root that wins over the
                environment variable and the in-recipe download directory.
            **kwargs: Unused extra options for API compatibility.

        Returns:
            None.

        Raises:
            RuntimeError: If the download fails from every URL.

        Notes:
            This mirrors stage 1 of the ESPnet2 ``local/data.sh`` recipe:
            1. Return early when the archive is already reachable.
            2. Download ``archive_name`` from the first URL that responds
               and verify its size and SHA-256.

        Examples:
            >>> builder = MELDBuilder()
            >>> builder.prepare_source("egs3/meld/cls")
        """
        recipe_root = Path(recipe_dir).resolve()
        if self.is_source_prepared(recipe_dir=recipe_root, source_dir=source_dir):
            return

        source_root = _resolve_download_root(recipe_root, source_dir=source_dir)
        source_root.mkdir(parents=True, exist_ok=True)

        archive = source_root / str(_CFG["archive_name"])
        _download_archive(archive)
        logger.info("MELD archive downloaded to %s", archive)

    def is_built(
        self,
        recipe_dir: str | Path,
        **kwargs,
    ) -> bool:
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
        **kwargs,
    ) -> None:
        """Convert clips to WAV and write one TSV manifest per split.

        Args:
            recipe_dir: Recipe root directory.
            source_dir: Optional explicit directory holding the MELD archive.
            **kwargs: Unused extra options for API compatibility.

        Raises:
            FileNotFoundError: If the MELD archive cannot be resolved or
                ``ffmpeg`` is unavailable.
            RuntimeError: If the archive layout is unexpected or a split
                yields no usable utterance.
            ValueError: If the archive fails its size or checksum check.
            subprocess.CalledProcessError: If audio conversion fails.

        Notes:
            Build flow:
            1. Resolve and verify the archive, and the output root.
            2. Read each split CSV from the archive and drop excluded
               utterance ids.
            3. Read each split's nested clip archive in one pass and convert
               each clip to mono WAV at ``sampling_rate``.
            4. Write one TSV manifest per split.

            The label inventory is not written here: the ``prepare_labels``
            stage derives it from the training manifest.
        """
        recipe_root = Path(recipe_dir).resolve()
        archive = _resolve_source_archive(recipe_root, source_dir=source_dir)
        data_root = resolve_data_root(recipe_root)

        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise FileNotFoundError("ffmpeg is required to convert the MP4 clips")
        sampling_rate = str(_CFG["sampling_rate"])

        _verify(archive)
        csv_members, clip_archives = _locate_members(archive)
        csv_data = dict(
            iter_archive_members(
                archive, [m for m in csv_members.values() if m is not None]
            )
        )

        excluded = {str(utt_id) for utt_id in _CFG["excluded_utterance_ids"]}
        if _CFG["exclude_duplicates"]:
            excluded |= {str(utt_id) for utt_id in _CFG["duplicate_ids"]}
        if _CFG["exclude_conflicting"]:
            excluded |= {str(utt_id) for utt_id in _CFG["conflicting_ids"]}

        def read_rows(split: str, data: bytes) -> dict[str, tuple[str, Path, str]]:
            """Clip file name to (utt_id, wav, label), in CSV order."""
            wav_dir = data_root / _CFG["wav_subdir"] / split
            wav_dir.mkdir(parents=True, exist_ok=True)

            rows: dict[str, tuple[str, Path, str]] = {}
            # Same decoding as reading the CSV file in text mode.
            with io.TextIOWrapper(
                io.BytesIO(data), encoding="utf-8", errors="replace"
            ) as fh:
                for row in csv.DictReader(fh):
                    utt_id = _utterance_id(row, split)
                    if utt_id in excluded:
                        continue

                    label = _LABEL_MAP[row["Emotion"].strip()]
                    clip = f"dia{row['Dialogue_ID']}_utt{row['Utterance_ID']}.mp4"
                    wav = (wav_dir / f"{utt_id}.wav").resolve()
                    rows[clip] = (utt_id, wav, label)
            return rows

        split_of = {member: split for split, member in clip_archives.items()}
        split_entries: dict[str, list[tuple[str, Path, str]]] = {}
        for member, data in iter_archive_members(archive, clip_archives.values()):
            split = split_of[member]
            clip_dir = str(_CFG["splits"][split]["clip_dir"])
            csv_name = str(_CFG["splits"][split]["csv_name"])
            converted = 0
            # The nested per-split archive is read from memory.
            with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
                if csv_members[split] is not None:
                    rows = read_rows(split, csv_data[csv_members[split]])
                else:
                    inner_csv = [
                        info
                        for info in tar.getmembers()
                        if info.isfile() and info.name.removeprefix("./") == csv_name
                    ]
                    if not inner_csv:
                        raise RuntimeError(
                            f"Expected file missing from the MELD archive: "
                            f"{csv_name} (outer or inside {member})"
                        )
                    rows = read_rows(split, tar.extractfile(inner_csv[-1]).read())
                # Name to member; a name stored twice keeps its last copy, as
                # extracting the archive would.
                clips = {
                    Path(info.name).name: info
                    for info in tar.getmembers()
                    if info.isfile()
                    and Path(info.name).parent.name == clip_dir
                    and Path(info.name).name in rows
                }
                present = set(clips)
                for name, info in clips.items():
                    wav = rows[name][1]
                    if wav.exists():
                        continue
                    _convert_clip(
                        ffmpeg, tar.extractfile(info).read(), wav, sampling_rate
                    )
                    converted += 1
            # Free the nested archive before the next one is read.
            del data, tar
            logger.info("%s: converted %d clip(s) from %s", split, converted, member)

            entries = [rows[clip] for clip in rows if clip in present]
            if not entries:
                raise RuntimeError(f"No usable utterance found for split: {split}")
            skipped = len(rows) - len(entries)
            if skipped:
                logger.warning(
                    "%s: skipped %d utterance(s) without audio in %s",
                    split,
                    skipped,
                    member,
                )
            split_entries[split] = entries

        for split, entries in split_entries.items():
            manifest = data_root / _CFG["manifest_paths"][split]
            manifest.parent.mkdir(parents=True, exist_ok=True)
            # Write to a part file and rename, so an interrupted build cannot
            # leave a truncated manifest that `is_built` would accept.
            part = manifest.with_suffix(manifest.suffix + ".part")
            with part.open("w", encoding="utf-8") as fh:
                for utt_id, wav, label in sorted(entries):
                    fh.write(f"{utt_id}\t{wav}\t{label}\n")
            part.replace(manifest)
            logger.info("%s: wrote %d entries to %s", split, len(entries), manifest)
