"""BERSt dataset builder (Hugging Face clips, published speaker-disjoint split)."""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import subprocess
from importlib import resources
from pathlib import Path
from typing import Iterator

from espnet3.components.data.dataset_builder import DatasetBuilder
from espnet3.utils.config_utils import load_config_with_defaults
from espnet3.utils.download_utils import download_url

logger = logging.getLogger(__name__)


def _load_builder_config() -> dict:
    config_resource = resources.files(__package__).joinpath("config.yaml")
    with resources.as_file(config_resource) as config_path:
        return load_config_with_defaults(str(config_path), resolve=False)["builder"]


_CFG = _load_builder_config()
_EMOTION_MAP = {str(k): str(v) for k, v in _CFG["emotion_map"].items()}
_SPLIT_SHARDS = {str(k): list(v) for k, v in _CFG["split_shards"].items()}


def iter_source_candidates(
    recipe_root: Path, source_dir: str | Path | None = None
) -> Iterator[Path]:
    """Yield the directories that may hold the BERSt parquet shards, in order.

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


def _shard_names() -> list[str]:
    return [str(name) for names in _SPLIT_SHARDS.values() for name in names]


def resolve_source_root(
    recipe_root: Path, source_dir: str | Path | None = None
) -> Path:
    """Return the first candidate holding every parquet shard of the release.

    Args:
        recipe_root: Resolved recipe directory.
        source_dir: Explicit location, tried first when given.

    Returns:
        Path: Directory holding the shards under their repository paths
        (``data/<split>-NNNNN-of-NNNNN.parquet``).

    Raises:
        FileNotFoundError: If no candidate holds every shard.
    """
    checked = []
    for candidate in iter_source_candidates(recipe_root, source_dir):
        missing = [n for n in _shard_names() if not (candidate / n).is_file()]
        if not missing:
            return candidate
        checked.append(f"{candidate} ({len(missing)} missing, e.g. {missing[0]})")
    raise FileNotFoundError(
        "BERSt parquet shards not found. Checked:\n  "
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
        Path: ``$BERST_OUTPUT`` when set, else ``<recipe_dir>/data``.
    """
    env_value = os.environ.get(str(_CFG["output_env_var"]))
    if env_value:
        return Path(env_value).expanduser()
    return recipe_root / _CFG["data_path"]


def _verify_sha256(path: Path, expected: str) -> None:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(
            f"{path.name} has sha256 {digest.hexdigest()}, but the pinned "
            f"revision lists {expected}. Delete it and let this stage fetch it "
            "again."
        )


def _download_source(destination: Path) -> None:
    """Fetch the parquet shards of the pinned revision, kept as published.

    Args:
        destination: Directory to store the shards in (under ``data/``).

    Raises:
        urllib.error.URLError: If a download fails.
        ValueError: If a shard fails its checksum.
    """
    base = str(_CFG["base_url"]).rstrip("/") + "/"
    for name in _shard_names():
        path = destination / name
        if path.is_file():
            continue
        part = path.with_suffix(path.suffix + ".part")
        download_url(base + name, part, logger=logger)
        _verify_sha256(part, str(_CFG["shard_sha256"][name]))
        part.rename(path)


def iter_clips(source_root: Path) -> Iterator[dict]:
    """Yield every clip of the release with its audio bytes, split by split.

    Args:
        source_root: Directory from :func:`resolve_source_root`.

    Yields:
        dict: Keys ``utt_id``, ``split``, ``speaker``, ``affect`` and ``audio``
        (the clip's WAV bytes as published).
    """
    import pyarrow.parquet as pq

    columns = ["audio", "audio_id", "affect", "user_id"]
    for split, names in _SPLIT_SHARDS.items():
        for name in names:
            parquet = pq.ParquetFile(source_root / str(name))
            for batch in parquet.iter_batches(batch_size=32, columns=columns):
                for row in batch.to_pylist():
                    # `audio_id` names the recording and `audio.path` its chunk:
                    # `shout_data_<id>.wav` and `chunk20.wav`.
                    recording = Path(row["audio_id"]).stem
                    chunk = Path(row["audio"]["path"]).stem
                    yield {
                        "utt_id": f"berst-{recording}-{chunk}",
                        "split": split,
                        "speaker": row["user_id"],
                        "affect": row["affect"].strip(),
                        "audio": row["audio"]["bytes"],
                    }


def _check_entry(entry: dict, seen: set, excluded: set) -> bool:
    """Validate one clip; return False when it is listed in `exclude_files`."""
    if entry["affect"] not in _EMOTION_MAP:
        raise ValueError(
            f"Unknown affect {entry['affect']!r} for {entry['utt_id']}. "
            f"Known: {sorted(_EMOTION_MAP)}"
        )
    if entry["utt_id"] in seen:
        raise ValueError(f"Duplicate utterance id: {entry['utt_id']}")
    seen.add(entry["utt_id"])
    if entry["utt_id"] in excluded:
        excluded.discard(entry["utt_id"])
        return False
    return True


class BerstBuilder(DatasetBuilder):
    """Prepare BERSt for the classification recipe.

    `build()` resamples every clip to 16 kHz mono and writes one manifest per
    split, following the published speaker-disjoint train/validation/test split.
    """

    def is_source_prepared(
        self,
        recipe_dir: str | Path,
        source_dir: str | Path | None = None,
        **_kwargs,
    ) -> bool:
        """Check whether every parquet shard is reachable."""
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
        """Download the parquet shards unless they are already available.

        The shards are kept as published; `build()` reads the clips from them.

        Args:
            recipe_dir: Recipe directory, used to resolve relative locations.
            source_dir: Explicit corpus location, tried before the environment
                variable and the recipe-local download directory.

        Raises:
            FileNotFoundError: If a shard is still missing afterwards.
        """
        recipe_root = Path(recipe_dir).resolve()
        if self.is_source_prepared(recipe_dir, source_dir):
            logger.info("BERSt already present; skipping download")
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

        rows: dict[str, list[tuple[str, str, str]]] = {
            split: [] for split in _CFG["manifest_paths"]
        }
        seen: set = set()
        excluded = set(_CFG["exclude_files"])
        speakers = set()
        for entry in iter_clips(source_root):
            if not _check_entry(entry, seen, excluded):
                continue
            speakers.add(entry["speaker"])
            wav = wav_dir / f"{entry['utt_id']}.wav"
            if not wav.is_file():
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
                    input=entry["audio"],
                    check=True,
                )
                part.replace(wav)
            rows[entry["split"]].append(
                (entry["utt_id"], str(wav.resolve()), _EMOTION_MAP[entry["affect"]])
            )
        if excluded:
            raise ValueError(f"`exclude_files` names not found: {sorted(excluded)}")
        logger.info(
            "Read %d utterance(s) from %d speaker(s)",
            sum(len(r) for r in rows.values()),
            len(speakers),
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
