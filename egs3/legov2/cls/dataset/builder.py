"""LEGOv2 dataset builder (university archive, call-grouped split)."""

from __future__ import annotations

import csv
import hashlib
import io
import logging
import os
import shutil
import subprocess
from collections import Counter, defaultdict
from importlib import resources
from pathlib import Path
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

# Column positions in `interactions.csv` (60 columns per row).
N_COLUMNS = 60
CALL_ID, AUDIO_FILE, EMOTIONAL_STATE = 0, 54, 55
NULL = "N"  # MySQL `\N` once the escape character is removed.


def _load_builder_config() -> dict:
    config_resource = resources.files(__package__).joinpath("config.yaml")
    with resources.as_file(config_resource) as config_path:
        return load_config_with_defaults(str(config_path), resolve=False)["builder"]


_CFG = _load_builder_config()
_EMOTION_MAP = {str(k): str(v) for k, v in _CFG["emotion_map"].items()}
_DROP_STATES = {str(s) for s in _CFG["drop_states"]}


def iter_source_candidates(
    recipe_root: Path, source_dir: str | Path | None = None
) -> Iterator[Path]:
    """Yield the directories that may hold the LEGOv2 archive, in order.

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


def read_rows(archive: Path) -> list[dict[str, str]]:
    """Read the labelled exchanges of ``interactions.csv``.

    The file is Latin-1 and MySQL-escaped (backslash-escaped quotes inside
    quoted fields, a backslash-N for null).

    Args:
        archive: Corpus archive.

    Returns:
        list[dict[str, str]]: Keys ``call``, ``audio`` and ``state`` for every
        exchange that has an emotion annotation.

    Raises:
        ValueError: If a row does not have the expected number of columns.
    """
    path = str(_CFG["interactions_csv"])
    text = read_archive_member(archive, path).decode("latin-1")
    rows = []
    with io.StringIO(text, newline="") as fh:
        for row in csv.reader(fh, delimiter=";", quotechar='"', escapechar="\\"):
            if len(row) != N_COLUMNS:
                raise ValueError(
                    f"{path}: expected {N_COLUMNS} columns, got {len(row)}"
                )
            if row[EMOTIONAL_STATE] in ("", NULL) or row[AUDIO_FILE] in ("", NULL):
                continue
            rows.append(
                {
                    "call": row[CALL_ID],
                    "audio": row[AUDIO_FILE],
                    "state": row[EMOTIONAL_STATE],
                }
            )
    return rows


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
        "LEGOv2 archive not found. Checked:\n  "
        + "\n  ".join(checked)
        + f"\nSet ${_CFG['source_env_var']} to the directory holding "
        f"{archive_name}, or let `prepare_source` download it from "
        f"{_CFG['archive_url']}."
    )


def resolve_data_root(recipe_root: Path) -> Path:
    """Return the directory the converted audio and manifests are written into.

    Args:
        recipe_root: Resolved recipe directory.

    Returns:
        Path: ``$LEGOV2_OUTPUT`` when set, else ``<recipe_dir>/data``.
    """
    env_value = os.environ.get(str(_CFG["output_env_var"]))
    if env_value:
        return Path(env_value).expanduser()
    return recipe_root / _CFG["data_path"]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _verify(archive: Path) -> None:
    """Check the archive against the size and SHA-256 in ``dataset/config.yaml``.

    Args:
        archive: Archive to read.

    Raises:
        ValueError: If the size or the digest does not match.
    """
    if archive.stat().st_size != int(_CFG["archive_size"]):
        raise ValueError(
            f"Size mismatch for {archive.name}: {archive.stat().st_size} bytes, "
            f"expected {_CFG['archive_size']}"
        )
    digest = _sha256(archive)
    if digest != str(_CFG["archive_sha256"]):
        raise ValueError(f"SHA-256 mismatch for {archive.name}: {digest}")


def _download_source(destination: Path) -> None:
    """Fetch and verify the archive, keeping it as published.

    Args:
        destination: Directory to store the archive in.

    Raises:
        urllib.error.URLError: If the download fails.
        ValueError: If the SHA-256 of the archive does not match.
    """
    destination.mkdir(parents=True, exist_ok=True)
    archive_name = str(_CFG["archive_name"])
    archive_path = destination / archive_name

    part = archive_path.with_suffix(archive_path.suffix + ".part")
    download_url(str(_CFG["archive_url"]), part, logger=logger)
    _verify(part)
    part.rename(archive_path)


def read_entries(archive: Path) -> list[dict[str, str]]:
    """Collect the labelled utterances.

    Args:
        archive: Corpus archive.

    Returns:
        list[dict[str, str]]: Keys ``utt_id``, ``source`` (member name),
        ``call`` and ``label``. Utterances in a state of ``drop_states`` are
        left out.

    Raises:
        ValueError: If a state is unknown or an utterance occurs twice.
        FileNotFoundError: If fewer than ``expected_labelled`` labelled
            recordings are in the archive, a recording is missing or none is
            found.
    """
    audio_subdir = str(_CFG["audio_subdir"])
    members = set(list_archive_members(archive))
    rows = read_rows(archive)
    n_present = sum(f"{audio_subdir}/{r['audio']}" in members for r in rows)
    if min(len(rows), n_present) < int(_CFG["expected_labelled"]):
        raise FileNotFoundError(
            f"{archive} holds {n_present} of {len(rows)} labelled recording(s); "
            f"expected {_CFG['expected_labelled']}. Download it again."
        )
    entries = []
    seen = set()
    dropped: Counter = Counter()
    for row in rows:
        state = row["state"]
        if state in _DROP_STATES:
            dropped[state] += 1
            continue
        if state not in _EMOTION_MAP:
            raise ValueError(
                f"Unknown emotional state {state!r}. Known: {sorted(_EMOTION_MAP)}"
            )
        wav = f"{audio_subdir}/{row['audio']}"
        if wav not in members:
            raise FileNotFoundError(f"Labelled recording missing: {wav}")
        utt_id = "legov2-" + row["audio"].removesuffix(".wav").replace("/", "-")
        if utt_id in seen:
            raise ValueError(f"Duplicate utterance id: {utt_id}")
        seen.add(utt_id)
        entries.append(
            {
                "utt_id": utt_id,
                "source": wav,
                "call": row["call"],
                "label": _EMOTION_MAP[state],
            }
        )
    for state, count in dropped.items():
        logger.warning("Dropped %d utterance(s) in state %r", count, state)
    if not entries:
        raise FileNotFoundError(f"No LEGOv2 audio in {archive}")
    logger.info(
        "Read %d utterance(s) from %d call(s)",
        len(entries),
        len({e["call"] for e in entries}),
    )
    return entries


def assign_splits(entries: list[dict[str, str]]) -> dict[str, str]:
    """Assign whole calls to splits, balancing the label proportions.

    Calls are visited rarest-label first (ties broken by ``split_seed``); each
    goes to the split whose label counts end up closest to the
    ``train_ratio`` / ``valid_ratio`` / ``test_ratio`` targets.

    Args:
        entries: Rows from :func:`read_entries`.

    Returns:
        dict[str, str]: Utterance id to split name.
    """
    ratios = {
        "train": float(_CFG["train_ratio"]),
        "valid": float(_CFG["valid_ratio"]),
        "test": float(_CFG["test_ratio"]),
    }
    label_total = Counter(e["label"] for e in entries)
    target = {
        s: {lab: r * n for lab, n in label_total.items()} for s, r in ratios.items()
    }

    calls: dict[str, Counter] = defaultdict(Counter)
    for e in entries:
        calls[e["call"]][e["label"]] += 1
    order = sorted(calls)
    Random(int(_CFG["split_seed"])).shuffle(order)
    order.sort(key=lambda c: -sum(n / label_total[lab] for lab, n in calls[c].items()))

    current = {s: Counter() for s in ratios}
    split_of = {}
    for call in order:

        def cost(split: str) -> float:
            # Squared relative shortfall from the target, summed over labels.
            return sum(
                (
                    (current[split][lab] + n - target[split][lab]) ** 2
                    - (current[split][lab] - target[split][lab]) ** 2
                )
                / target[split][lab] ** 2
                for lab, n in calls[call].items()
            )

        best = min(ratios, key=cost)
        split_of[call] = best
        current[best].update(calls[call])
    return {e["utt_id"]: split_of[e["call"]] for e in entries}


class Legov2Builder(DatasetBuilder):
    """Prepare LEGOv2 for the classification recipe.

    `build()` resamples every recording to 16 kHz mono and writes
    one manifest per split, drawn as a call-grouped split (see
    :func:`assign_splits`).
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
            logger.info("LEGOv2 already present; skipping download")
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

        _verify(archive)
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
