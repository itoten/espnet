"""What every OpenBMI task shares: the corpus files, the split, the outputs.

Each task package (``dataset/mi``, ...) builds on :class:`OpenBMISourceBuilder`:

1. ``prepare_source`` makes the task's `.mat` files available under
   ``$OPENBMI/ARCHIVES/``, exactly as GigaDB publishes them. Missing files
   are downloaded only when a provenance sheet in the recipe's
   ``provenance/`` allows it. Each file is fetched into the output
   directory first, checked, copied into ``ARCHIVES/``, read back, and
   recorded in ``ARCHIVES/DOWNLOADS.tsv``.
2. The task's ``build`` reads its trials straight from those `.mat` files
   and writes them with :func:`write_trials` into one omniio blob plus one
   manifest per split. Nothing is written one file per trial.
"""

from __future__ import annotations

import csv
import datetime
import hashlib
import json
import logging
import os
import re
import shutil
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from espnet3.components.data.dataset_builder import DatasetBuilder
from espnet3.components.data.omniio_dataset import dump_blob, get_blob_dir
from espnet3.utils.config_utils import load_config_with_defaults
from espnet3.utils.download_utils import download_url

logger = logging.getLogger(__name__)


def _load_source_config() -> dict:
    """Return the ``source`` section of this package's ``config.yaml``."""
    config_resource = resources.files(__package__).joinpath("config.yaml")
    with resources.as_file(config_resource) as config_path:
        return load_config_with_defaults(str(config_path), resolve=False)["source"]


_CFG = _load_source_config()

# Fixed by the corpus: 54 subjects and 2 sessions; each task's `.mat` file
# holds a "train" (offline) and a "test" (online) phase.
NUM_SUBJECTS = 54
SESSIONS = (1, 2)
PHASES = ("train", "test")

# Columns of ARCHIVES/DOWNLOADS.tsv, as the shared corpora README asks.
DOWNLOADS_COLUMNS = (
    "corpus",
    "source",
    "record",
    "name",
    "url",
    "size",
    "checksum",
    "licence",
    "result",
    "date",
)
DOWNLOADS_FILE = "DOWNLOADS.tsv"
# Provenance verdicts that let a file be downloaded (data-provenance-check).
DOWNLOADABLE_VERDICTS = ("ALLOW", "DOWNLOAD_ONLY")
_HASH_CHUNK = 16 * 1024 * 1024
_TASK_FILE = re.compile(r"_EEG_(\w+)\.mat$")


@dataclass(frozen=True)
class SourceFile:
    """One published file: its path under the record and its listed size."""

    relpath: str
    listed_size: int


def read_file_list(file_suffix: str | None = None) -> list[SourceFile]:
    """Return the files of the record a task uses, from ``dataset/files.tsv``.

    Lines starting with ``#`` are comments; each other line is
    ``<path under base_url><TAB><size listed by GigaDB>``.

    Args:
        file_suffix: Keep only the files whose name ends with it (e.g.
            ``_EEG_MI.mat``), plus the shared files such as ``readme.txt``.
            ``None`` keeps every file.
    """
    resource = resources.files(__package__).joinpath(_CFG["file_list"])
    shared = set(_CFG["shared_files"])
    files = []
    for line in resource.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        relpath, size = line.split("\t")
        if file_suffix is None or relpath in shared or relpath.endswith(file_suffix):
            files.append(SourceFile(relpath, int(size)))
    return files


def make_source_relpath(subject: int, session: int, file_suffix: str) -> str:
    """Return the path of one task file relative to ``ARCHIVES/``.

    The folder name is not zero-padded, the file name is, e.g.
    ``session1/s7/sess01_subj07_EEG_MI.mat`` for ``_EEG_MI.mat``.
    """
    return (
        f"session{session}/s{subject}/sess{session:02d}_subj{subject:02d}{file_suffix}"
    )


def make_url(relpath: str) -> str:
    """Return the download URL of a file of the record."""
    return f"{_CFG['base_url'].rstrip('/')}/{relpath}"


def resolve_source_root(source_dir: str | Path | None = None) -> Path:
    """Return the corpus directory, the one that holds ``ARCHIVES/``.

    Args:
        source_dir: Explicit location, used before the environment variable.

    Raises:
        FileNotFoundError: If neither a location nor the environment variable
            is given.
    """
    if source_dir:
        return Path(source_dir).expanduser()
    env_value = os.environ.get(_CFG["source_env_var"])
    if env_value:
        return Path(env_value).expanduser()
    raise FileNotFoundError(
        f"OpenBMI location unknown. Set ${_CFG['source_env_var']} to the "
        "corpus directory (the one holding, or to hold, `ARCHIVES/`)."
    )


def resolve_archives_root(source_dir: str | Path | None = None) -> Path:
    """Return ``<corpus>/ARCHIVES``, where the published files are kept."""
    return resolve_source_root(source_dir) / _CFG["archives_dir"]


def resolve_data_root(recipe_root: Path) -> Path:
    """Return the directory the blobs, manifests and downloads are written into.

    Args:
        recipe_root: Resolved recipe directory.

    Returns:
        Path: ``$OPENBMI_OUTPUT`` when set, else ``<recipe_dir>/data``.
    """
    env_value = os.environ.get(_CFG["output_env_var"])
    if env_value:
        return Path(env_value).expanduser()
    return recipe_root / _CFG["data_path"]


def resolve_blob_dir(data_root: Path, subset: str) -> Path:
    """Return the omniio blob directory of one task, e.g. ``.../openbmi/mi``."""
    omniio_cfg = _CFG["omniio"]
    return get_blob_dir(
        data_root / omniio_cfg["dump_dir"],
        omniio_cfg["modality_dir"],
        omniio_cfg["corpus"],
        subset,
    )


def list_missing_files(archives_root: Path, files: Sequence[SourceFile]) -> list[str]:
    """Return the paths of ``files`` that are absent under ``archives_root``."""
    return [f.relpath for f in files if not (archives_root / f.relpath).is_file()]


def read_downloads_record(archives_root: Path) -> dict[str, dict[str, str]]:
    """Return the rows of ``ARCHIVES/DOWNLOADS.tsv`` by file name.

    Returns:
        dict: ``name`` -> row; empty when the file does not exist.

    Raises:
        ValueError: If the file exists with other columns.
    """
    path = archives_root / DOWNLOADS_FILE
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        if tuple(reader.fieldnames or ()) != DOWNLOADS_COLUMNS:
            raise ValueError(
                f"{path} has columns {reader.fieldnames}, expected "
                f"{list(DOWNLOADS_COLUMNS)}."
            )
        return {row["name"]: row for row in reader}


def write_downloads_record(archives_root: Path, rows: dict[str, dict]) -> None:
    """Write ``ARCHIVES/DOWNLOADS.tsv``, one row per file, sorted by name."""
    path = archives_root / DOWNLOADS_FILE
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=DOWNLOADS_COLUMNS, delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        for name in sorted(rows):
            writer.writerow({key: rows[name][key] for key in DOWNLOADS_COLUMNS})


def is_recorded_ok(row: dict[str, str] | None) -> bool:
    """Return whether a DOWNLOADS.tsv row says the file was read back fine."""
    return row is not None and row["result"] in ("ok", "ok (present)")


def check_provenance(provenance_dir: Path, urls: list[str]) -> None:
    """Raise unless a provenance sheet allows downloading every URL.

    A sheet is a JSON file written by data-provenance-check
    (https://github.com/wavlab-speech/data-provenance-check). It covers a URL
    when the URL is in its ``file_urls`` or starts with one of its
    ``prefix:`` keys. Every sheet that covers a URL must carry the verdict
    ALLOW or DOWNLOAD_ONLY, which a person records with the tool's
    ``verdict`` command.

    Args:
        provenance_dir: Directory of the recipe's sheets.
        urls: URLs about to be downloaded.

    Raises:
        PermissionError: If a URL has no sheet, or a sheet covering it has
            another verdict (or none yet).
    """
    sheets = []
    for path in sorted(provenance_dir.glob("*.json")):
        sheet = json.loads(path.read_text(encoding="utf-8"))
        sheets.append((path, sheet))

    def is_covered_by(url: str, sheet: dict) -> bool:
        if url in sheet.get("file_urls", []):
            return True
        return any(
            key.startswith("prefix:") and url.startswith(key[len("prefix:") :])
            for key in sheet.get("keys", [])
        )

    for url in urls:
        hits = [(path, sheet) for path, sheet in sheets if is_covered_by(url, sheet)]
        if not hits:
            raise PermissionError(
                f"No provenance sheet in {provenance_dir} covers {url}. Check "
                "the dataset with data-provenance-check and record a verdict "
                "before downloading it."
            )
        for path, sheet in hits:
            verdict = sheet.get("verdict") or "no verdict yet"
            if verdict not in DOWNLOADABLE_VERDICTS:
                raise PermissionError(
                    f"{path} gives {verdict} for {url}; downloading needs "
                    f"{' or '.join(DOWNLOADABLE_VERDICTS)}, recorded by a "
                    "person with `provenance_check.py verdict`."
                )


def compute_md5(path: Path) -> str:
    """Return the MD5 checksum of a file as ``md5:<hex>``."""
    digest = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(_HASH_CHUNK), b""):
            digest.update(chunk)
    return f"md5:{digest.hexdigest()}"


def check_readable(path: Path) -> None:
    """Raise unless a file of the record can be read.

    A task file ``*_EEG_<TASK>.mat`` must list its ``EEG_<TASK>_train`` and
    ``EEG_<TASK>_test`` structs; another `.mat` file must list some
    variable, and any other file must be non-empty.

    Raises:
        ValueError: If the file cannot be read as expected.
    """
    if path.suffix == ".mat":
        from scipy.io import whosmat

        names = {name for name, _shape, _cls in whosmat(str(path))}
        match = _TASK_FILE.search(path.name)
        if match:
            missing = {f"EEG_{match[1]}_{phase}" for phase in PHASES} - names
            if missing:
                raise ValueError(f"{path} lacks {sorted(missing)}")
        elif not names:
            raise ValueError(f"{path} holds no variable")
    elif path.stat().st_size == 0:
        raise ValueError(f"{path} is empty")


def make_record_row(source: SourceFile, path: Path, checksum: str, result: str) -> dict:
    """Return one DOWNLOADS.tsv row for a file kept under ``ARCHIVES/``."""
    record_cfg = _CFG["downloads_record"]
    return {
        "corpus": record_cfg["corpus"],
        "source": record_cfg["source"],
        "record": str(record_cfg["record"]),
        "name": source.relpath,
        "url": make_url(source.relpath),
        "size": str(path.stat().st_size) if path.is_file() else "",
        "checksum": checksum,
        "licence": record_cfg["licence"],
        "result": result,
        "date": datetime.date.today().isoformat(),
    }


def warn_on_size_mismatch(source: SourceFile, path: Path) -> None:
    """Log when a file's size differs from the size GigaDB lists."""
    size = path.stat().st_size
    if size != source.listed_size:
        logger.warning(
            "%s: %d bytes, GigaDB lists %d", source.relpath, size, source.listed_size
        )


def fetch_into_archives(
    source: SourceFile, archives_root: Path, download_root: Path
) -> str:
    """Download one file into ``ARCHIVES/`` through the download directory.

    The file is fetched into ``download_root`` (the recipe's output, never
    the corpus), copied into ``ARCHIVES/`` under a temporary name, renamed,
    and read back. The downloaded copy is removed afterwards, and a partial
    copy in ``ARCHIVES/`` is removed if anything fails.

    Returns:
        str: The checksum of the file in ``ARCHIVES/``.

    Raises:
        OSError: If the download or copy fails (``urllib`` raises
            ``ContentTooShortError`` when fewer bytes than the server's
            Content-Length arrive).
        ValueError: If the copy differs from the download or is unreadable.
    """
    staged = download_root / source.relpath
    staged_part = staged.with_name(staged.name + ".part")
    target = archives_root / source.relpath
    target_part = target.with_name(target.name + ".part")
    try:
        download_url(make_url(source.relpath), staged_part, logger=logger)
        staged_part.replace(staged)
        warn_on_size_mismatch(source, staged)
        expected = compute_md5(staged)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(staged, target_part)
        target_part.replace(target)
        checksum = compute_md5(target)
        if checksum != expected:
            target.unlink()
            raise ValueError(
                f"{target}: {checksum} after the copy, {expected} downloaded"
            )
        check_readable(target)
        return checksum
    finally:
        target_part.unlink(missing_ok=True)
        staged_part.unlink(missing_ok=True)
        staged.unlink(missing_ok=True)


def assign_split(subject: int) -> str:
    """Return the split a subject belongs to: ``test``, ``valid`` or ``train``."""
    if subject in _CFG["test_subjects"]:
        return "test"
    if subject in _CFG["valid_subjects"]:
        return "valid"
    return "train"


def compute_peak(trial: np.ndarray) -> float:
    """Return the value a trial is divided by before it is stored as PCM.

    The peak absolute value, or 1.0 for an all-zero trial.
    """
    peak = float(np.max(np.abs(trial)))
    return peak if peak > 0.0 else 1.0


def write_trials(
    data_root: Path,
    subset: str,
    trials: Sequence[np.ndarray],
    rows: Sequence[Mapping],
    sample_rate: int,
    channel_names: Sequence[str],
    manifest_paths: Mapping[str, str],
    num_workers: int | None = None,
) -> None:
    """Write one task's trials into its omniio blob, table and manifests.

    Each trial, of shape ``(time, channels)``, is divided by its peak (in
    place: ``trials`` holds the divided values afterwards) and stored as a
    32-bit PCM WAV item. ``trials.parquet`` next to the blob
    keeps every column of ``rows`` plus the peak, the rate and the channel
    names; each split manifest lists ``id<TAB>subject<TAB>label``.

    Args:
        data_root: Output directory.
        subset: Blob subset, the task's name (e.g. ``mi``).
        trials: One float32 array per trial, in microvolts; overwritten.
        rows: One mapping per trial with at least ``id``, ``subject`` and
            ``label``.
        sample_rate: Sampling rate of every trial.
        channel_names: Name of each channel, in column order.
        manifest_paths: Split -> manifest path relative to ``data_root``.
        num_workers: ``Blob.append`` worker processes; defaults to the
            config's ``omniio.num_workers``.

    Raises:
        ValueError: If ``trials`` and ``rows`` differ in length.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    if len(trials) != len(rows):
        raise ValueError(f"{len(trials)} trials but {len(rows)} rows")
    omniio_cfg = _CFG["omniio"]
    blob_dir = resolve_blob_dir(data_root, subset)
    blob_dir.mkdir(parents=True, exist_ok=True)

    peaks = []
    for trial in trials:
        peak = compute_peak(trial)
        # In place, so the trials are not held twice in memory.
        trial /= np.float32(peak)
        peaks.append(peak)
    columns = {name: [row[name] for row in rows] for name in rows[0]}
    columns["peak"] = peaks
    columns["sample_rate"] = [int(sample_rate)] * len(rows)
    columns["ch_names"] = [json.dumps(list(channel_names))] * len(rows)
    part = blob_dir / "trials.parquet.part"
    pq.write_table(pa.table(columns), part)
    part.replace(blob_dir / "trials.parquet")

    dump_blob(
        blob_dir,
        "audio",
        [(trial, int(sample_rate)) for trial in trials],
        [row["id"] for row in rows],
        num_workers=int(
            omniio_cfg["num_workers"] if num_workers is None else num_workers
        ),
        target_format="wav",
        target_bit_depth=int(omniio_cfg["bit_depth"]),
    )

    for split, relpath in manifest_paths.items():
        manifest = data_root / relpath
        manifest.parent.mkdir(parents=True, exist_ok=True)
        entries = sorted(
            (row["id"], row["subject"], row["label"])
            for row in rows
            if assign_split(int(row["subject"])) == split
        )
        # Part file and rename, so an interrupted build cannot leave a
        # truncated manifest that `is_built` would accept.
        part = manifest.with_suffix(manifest.suffix + ".part")
        with part.open("w", encoding="utf-8") as fh:
            for utt_id, subject, label in entries:
                fh.write(f"{utt_id}\t{subject}\t{label}\n")
        part.replace(manifest)
        logger.info("%s: wrote %d entries to %s", split, len(entries), manifest)


class OpenBMISourceBuilder(DatasetBuilder):
    """Keep one task's OpenBMI files under ``$OPENBMI/ARCHIVES``.

    A task's builder subclasses this, sets ``file_suffix`` (e.g.
    ``_EEG_MI.mat``), and implements ``is_built`` and ``build``.

    Examples:
        >>> class MIBuilder(OpenBMISourceBuilder):
        ...     file_suffix = "_EEG_MI.mat"
        >>> MIBuilder().is_source_prepared(recipe_dir=".", source_dir="/nonexistent")
        False
    """

    file_suffix: str = ""

    def list_task_files(self) -> list[SourceFile]:
        """Return the files this task uses, plus the shared ones."""
        return read_file_list(self.file_suffix)

    def is_source_prepared(
        self, recipe_dir: str | Path, source_dir: str | Path | None = None, **_kwargs
    ) -> bool:
        """Return whether every task file is in ``ARCHIVES/`` and recorded ok."""
        try:
            archives_root = resolve_archives_root(source_dir)
            files = self.list_task_files()
            if list_missing_files(archives_root, files):
                return False
            record = read_downloads_record(archives_root)
        except (FileNotFoundError, ValueError):
            return False
        return all(is_recorded_ok(record.get(f.relpath)) for f in files)

    def prepare_source(
        self, recipe_dir: str | Path, source_dir: str | Path | None = None, **_kwargs
    ) -> None:
        """Download the missing task files and record each one in DOWNLOADS.tsv.

        Files already in ``ARCHIVES/`` without a row are checksummed, read
        back and recorded as ``ok (present)``; they are not fetched again.
        Rows of other files (other tasks) are kept.

        Args:
            recipe_dir: Recipe directory; its ``provenance/`` holds the sheets.
            source_dir: Explicit corpus location, else ``$OPENBMI``.

        Raises:
            FileNotFoundError: If the location is unknown.
            PermissionError: If a file must be downloaded and no provenance
                sheet allows it.
            RuntimeError: If any file failed; its row in DOWNLOADS.tsv holds
                the error.
        """
        recipe_root = Path(recipe_dir).resolve()
        archives_root = resolve_archives_root(source_dir)
        files = self.list_task_files()
        missing = set(list_missing_files(archives_root, files))
        if missing:
            check_provenance(
                recipe_root / _CFG["provenance_dir"],
                [make_url(relpath) for relpath in sorted(missing)],
            )
        download_root = resolve_data_root(recipe_root) / _CFG["download_dir"]
        archives_root.mkdir(parents=True, exist_ok=True)

        record = read_downloads_record(archives_root)
        failed = []
        for source in files:
            if is_recorded_ok(record.get(source.relpath)):
                continue
            target = archives_root / source.relpath
            try:
                if source.relpath in missing:
                    checksum = fetch_into_archives(source, archives_root, download_root)
                    result = "ok"
                else:
                    warn_on_size_mismatch(source, target)
                    checksum = compute_md5(target)
                    check_readable(target)
                    result = "ok (present)"
            except (OSError, ValueError) as err:
                checksum, result = "", f"{type(err).__name__}: {err}"
                failed.append(source.relpath)
                logger.error("%s: %s", source.relpath, result)
            record[source.relpath] = make_record_row(source, target, checksum, result)
            # Rewritten after every file, so an interrupted run keeps its rows.
            write_downloads_record(archives_root, record)
            logger.info("%s: %s", source.relpath, result)

        if failed:
            raise RuntimeError(
                f"{len(failed)} file(s) failed, e.g. {failed[0]}; see "
                f"{archives_root / DOWNLOADS_FILE}."
            )
