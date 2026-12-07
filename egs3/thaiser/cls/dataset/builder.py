"""Thai SER dataset builder."""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from importlib import resources
from pathlib import Path
from random import Random
from typing import Any, Iterator

from espnet3.components.data.dataset_builder import DatasetBuilder
from espnet3.utils.config_utils import load_config_with_defaults
from espnet3.utils.download_utils import download_url

logger = logging.getLogger(__name__)

# `s001_con_actor001_impro1_1.flac`: recording id, microphone, actor, take.
FILENAME_RE = re.compile(r"^(?P<recording>[sz]\d{3}_[a-z]+)_actor(?P<speaker>\d{3})_")


def _load_builder_config() -> dict:
    config_resource = resources.files(__package__).joinpath("config.yaml")
    with resources.as_file(config_resource) as config_path:
        return load_config_with_defaults(str(config_path), resolve=False)["builder"]


_CFG = _load_builder_config()
_EMOTION_MAP = {str(k): str(v) for k, v in _CFG["emotion_map"].items()}


def iter_source_candidates(
    recipe_root: Path, source_dir: str | Path | None = None
) -> Iterator[Path]:
    """Yield the directories that may hold the Thai SER source tree, in order.

    Args:
        recipe_root: Resolved recipe directory.
        source_dir: Explicit location, tried first when given.

    Yields:
        Path: Candidate corpus roots, most specific first.
    """
    if source_dir:
        yield Path(source_dir).expanduser()
    env_value = os.environ.get(str(_CFG["source_env_var"]))
    if env_value:
        yield Path(env_value).expanduser()
    yield recipe_root / _CFG["dataset_path"]


def _shard_paths() -> list[str]:
    return [f"data/{name}" for name in _CFG["shards"]]


def read_label_columns(source_root: Path) -> dict[str, dict[str, Any]]:
    """Read the label columns of every row of the parquet files, without audio.

    Args:
        source_root: Directory holding the parquet files under ``data/``.

    Returns:
        dict[str, dict[str, Any]]: File name (``<recording>.flac``) to the
        row's label columns, in release order.

    Raises:
        ValueError: If a file name occurs twice.
    """
    import pyarrow.parquet as pq

    columns = ["audio_id", "assigned_emo", "majority_emo", "annotated", "agreement"]
    raw: dict[str, dict[str, Any]] = {}
    for shard in _shard_paths():
        for row in pq.read_table(source_root / shard, columns=columns).to_pylist():
            name = _flac_name(row["audio_id"])
            if name in raw:
                raise ValueError(f"Duplicate recording: {name}")
            raw[name] = row
    return raw


def _flac_name(audio_id: str) -> str:
    return audio_id if audio_id.endswith(".flac") else f"{audio_id}.flac"


def load_labels(raw: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Keep the recordings that have a usable majority.

    A recording is kept when annotators reached a majority on one of the
    labels in ``emotion_map``. ``agreement`` is not applied here (see
    ``min_agreement`` in :meth:`ThaiSERBuilder.build`).

    Args:
        raw: File name to label columns, from :func:`read_label_columns`.

    Returns:
        dict[str, dict[str, Any]]: File name to ``speaker``, ``label``,
        ``assigned`` (the emotion the actor was asked for), ``agreement`` and
        ``n_annotators``.

    Raises:
        ValueError: If a file name is unexpected or the number of kept
            recordings differs from ``expected_files``.
    """
    labels = {}
    for name, annotation in raw.items():
        emotion = annotation["majority_emo"]
        if emotion not in _EMOTION_MAP:
            continue
        fields = FILENAME_RE.match(name)
        if fields is None:
            raise ValueError(f"Unexpected recording name: {name}")
        labels[name] = {
            "speaker": fields["speaker"],
            "label": _EMOTION_MAP[emotion],
            "assigned": str(annotation["assigned_emo"]),
            "agreement": float(annotation["agreement"]),
            "n_annotators": len(annotation["annotated"]),
        }
    if len(labels) != _CFG["expected_files"]:
        raise ValueError(
            f"The release keeps {len(labels)} recordings, expected "
            f"{_CFG['expected_files']}"
        )
    return labels


def resolve_source_root(
    recipe_root: Path, source_dir: str | Path | None = None
) -> Path:
    """Return the first candidate holding every parquet file of the release.

    Args:
        recipe_root: Resolved recipe directory.
        source_dir: Explicit location, tried first when given.

    Returns:
        Path: Directory holding the files under their repository paths
        (``data/train-NNNNN-of-00029.parquet``).

    Raises:
        FileNotFoundError: If no candidate holds every file.
    """
    checked = []
    for candidate in iter_source_candidates(recipe_root, source_dir):
        missing = [n for n in _shard_paths() if not (candidate / n).is_file()]
        if not missing:
            return candidate
        checked.append(f"{candidate} ({len(missing)} missing, e.g. {missing[0]})")
    raise FileNotFoundError(
        "Thai SER parquet files not found. Checked:\n  "
        + "\n  ".join(checked)
        + f"\nSet ${_CFG['source_env_var']} to a directory holding "
        "`data/*.parquet` of the release, or let `prepare_source` download them "
        "from Hugging Face."
    )


def resolve_data_root(recipe_root: Path) -> Path:
    """Return the directory the converted audio and manifests are written into.

    Args:
        recipe_root: Resolved recipe directory.

    Returns:
        Path: ``$THAISER_OUTPUT`` when set, else ``<recipe_dir>/data``.
    """
    env_value = os.environ.get(str(_CFG["output_env_var"]))
    if env_value:
        return Path(env_value).expanduser()
    return recipe_root / _CFG["data_path"]


def _download_source(destination: Path) -> None:
    """Fetch the parquet files of the pinned revision, kept as published.

    Args:
        destination: Directory to store the files in (under ``data/``).

    Raises:
        urllib.error.URLError: If a download fails.
        ValueError: If a download has an unexpected size.
    """
    base = (
        f"https://huggingface.co/datasets/{_CFG['hf_repo']}/resolve/"
        f"{_CFG['hf_revision']}"
    )
    for name, size in _CFG["shards"].items():
        path = destination / "data" / name
        if path.is_file():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(path.suffix + ".part")
        download_url(f"{base}/data/{name}", part, logger=logger)
        if part.stat().st_size != int(size):
            raise ValueError(f"{name} is {part.stat().st_size} bytes, expected {size}")
        part.rename(path)


def iter_audio(source_root: Path, names: set[str]) -> Iterator[list[tuple[str, bytes]]]:
    """Yield the FLAC bytes of the recordings in ``names``, batch by batch.

    Each usable recording has its audio under exactly one of the
    ``audio_columns`` (``mic_con`` in the studio, ``mic_zoom`` on Zoom).

    Args:
        source_root: Directory from :func:`resolve_source_root`.
        names: File names (``<recording>.flac``) to read.

    Yields:
        list[tuple[str, bytes]]: File name and FLAC bytes, in release order.

    Raises:
        ValueError: If a wanted recording has no audio.
    """
    import pyarrow.parquet as pq

    audio_columns = [str(c) for c in _CFG["audio_columns"]]
    for shard in _shard_paths():
        parquet = pq.ParquetFile(source_root / shard)
        for batch in parquet.iter_batches(
            batch_size=32, columns=["audio_id"] + audio_columns
        ):
            items = []
            for row in batch.to_pylist():
                name = _flac_name(row["audio_id"])
                if name not in names:
                    continue
                audio = next(
                    (
                        row[c]["bytes"]
                        for c in audio_columns
                        if row[c] and row[c]["bytes"]
                    ),
                    None,
                )
                if audio is None:
                    raise ValueError(f"{name} has no audio in {shard}")
                items.append((name, audio))
            if items:
                yield items


def _drop_duplicates(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Leave out the utterances listed in ``duplicate_ids`` of the config.

    Applies only when ``exclude_duplicates`` is true. Each listed utterance has
    the same sound and label as one that stays.

    Raises:
        ValueError: If a listed id is not among ``entries``.
    """
    if not _CFG["exclude_duplicates"]:
        return entries
    drop = {str(i) for i in _CFG["duplicate_ids"]}
    kept = [e for e in entries if e["utt_id"] not in drop]
    missing = drop - {e["utt_id"] for e in entries}
    if missing:
        raise ValueError(f"`duplicate_ids` not found: {sorted(missing)}")
    return kept


def read_entries(source_root: Path) -> list[dict[str, Any]]:
    """Collect the usable recordings with their labels.

    Args:
        source_root: Directory holding the parquet files.

    Returns:
        list[dict[str, Any]]: Keys ``utt_id``, ``name``, ``speaker``,
        ``label``, ``assigned``, ``agreement`` and ``n_annotators``.

    Raises:
        ValueError: If the release does not keep ``expected_files``
            recordings or a recording name occurs twice.
    """
    labels = load_labels(read_label_columns(source_root))
    entries = [
        {
            "utt_id": f"thaiser-{Path(name).stem}",
            "name": name,
            **labels[name],
        }
        for name in sorted(labels)
    ]
    logger.info(
        "Read %d utterance(s) from %d speaker(s)",
        len(entries),
        len({e["speaker"] for e in entries}),
    )
    return _drop_duplicates(entries)


def assign_splits(entries: list[dict[str, Any]]) -> dict[str, str]:
    """Split the utterances at random within each label.

    Each label's utterances are shuffled with ``split_seed`` and cut by
    ``train_ratio``/``valid_ratio``/``test_ratio``. Speakers are not held out, so the
    splits share speakers.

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


class ThaiSERBuilder(DatasetBuilder):
    """Prepare Thai SER for the classification recipe.

    The release holds 44.1 kHz FLAC inside parquet files; `build()` reads the
    recordings kept by :func:`load_labels` straight from them, converts them to
    16 kHz mono WAV with ffmpeg and writes one manifest per split, drawn as a
    label-stratified random split (see :func:`assign_splits`).
    """

    def is_source_prepared(
        self,
        recipe_dir: str | Path,
        source_dir: str | Path | None = None,
        **_kwargs,
    ) -> bool:
        """Check whether every parquet file of the release is reachable."""
        try:
            resolve_source_root(Path(recipe_dir).resolve(), source_dir)
        except FileNotFoundError:
            return False
        return True

    def prepare_source(
        self,
        recipe_dir: str | Path,
        source_dir: str | Path | None = None,
        **_kwargs,
    ) -> None:
        """Download the parquet files unless they are already available.

        The files are kept as published; `build()` reads the labels and the
        recordings from them.

        Args:
            recipe_dir: Recipe directory, used to resolve relative locations.
            source_dir: Explicit corpus location, tried before the environment
                variable and the recipe-local download directory.

        Raises:
            FileNotFoundError: If a file is still missing afterwards.
        """
        recipe_root = Path(recipe_dir).resolve()
        if self.is_source_prepared(recipe_dir, source_dir):
            logger.info("Thai SER already present; skipping download")
            return

        destination = next(iter_source_candidates(recipe_root, source_dir))
        _download_source(destination)
        resolve_source_root(recipe_root, source_dir)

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

        Every recording with a majority label is converted, by ``num_workers``
        ffmpeg processes at a time. The manifests list those whose
        ``agreement`` is at least ``min_agreement``; ``agreement.tsv`` in the
        data directory lists all of them with their split and agreement.

        Args:
            recipe_dir: Recipe directory, used to resolve relative locations.
            source_dir: Explicit corpus location.

        Raises:
            FileNotFoundError: If the corpus or ``ffmpeg`` cannot be found.
            subprocess.CalledProcessError: If a resample fails.
        """
        recipe_root = Path(recipe_dir).resolve()
        source_root = resolve_source_root(recipe_root, source_dir)
        data_root = resolve_data_root(recipe_root)

        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise FileNotFoundError(
                "ffmpeg is required to resample the recordings to 16 kHz"
            )

        wav_dir = data_root / str(_CFG["wav_subdir"])
        wav_dir.mkdir(parents=True, exist_ok=True)
        sampling_rate = str(_CFG["sampling_rate"])

        entries = read_entries(source_root)
        assignment = assign_splits(entries)

        rows: dict[str, list[tuple[str, str, str]]] = {
            split: [] for split in _CFG["manifest_paths"]
        }

        def convert(item: tuple[Path, bytes]) -> None:
            wav, audio = item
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
                input=audio,
                check=True,
            )
            part.replace(wav)

        wavs = [wav_dir / f"{entry['utt_id']}.wav" for entry in entries]
        pending = {
            entry["name"]: wav for entry, wav in zip(entries, wavs) if not wav.is_file()
        }
        if pending:
            with ThreadPoolExecutor(max_workers=int(_CFG["num_workers"])) as pool:
                for items in iter_audio(source_root, set(pending)):
                    list(pool.map(convert, [(pending[n], audio) for n, audio in items]))
        min_agreement = float(_CFG["min_agreement"])
        for entry, wav in zip(entries, wavs):
            if entry["agreement"] >= min_agreement:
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

        sidecar = data_root / "agreement.tsv"
        part = sidecar.with_suffix(".tsv.part")
        with part.open("w", encoding="utf-8") as fh:
            fh.write("utt_id\tsplit\tlabel\tassigned\tagreement\tn_annotators\n")
            for entry in sorted(entries, key=lambda e: e["utt_id"]):
                fh.write(
                    f"{entry['utt_id']}\t{assignment[entry['utt_id']]}\t"
                    f"{entry['label']}\t{entry['assigned']}\t"
                    f"{entry['agreement']:.6f}\t{entry['n_annotators']}\n"
                )
        part.replace(sidecar)
