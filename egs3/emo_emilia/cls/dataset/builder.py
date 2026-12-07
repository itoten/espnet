"""Emo-Emilia dataset builder (English and Mandarin speech, 7 emotions)."""

from __future__ import annotations

import io
import json
import logging
import os
import shutil
import subprocess
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from importlib import resources
from pathlib import Path, PurePosixPath
from random import Random
from typing import Iterator

from espnet3.components.data.dataset_builder import DatasetBuilder
from espnet3.utils.archive_utils import (
    iter_archive_members,
    list_archive_members,
    pack_directory_to_tar,
    read_archive_member,
)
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
    """Yield the directories that may hold the Emo-Emilia archive, in order.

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


def read_annotations(archive: Path) -> list[dict[str, str]]:
    """Read the JSONL annotation file of the release from the archive.

    Args:
        archive: Archive from :func:`resolve_source_archive`.

    Returns:
        list[dict[str, str]]: One dict per non-empty line.
    """
    text = read_archive_member(archive, str(_CFG["annotation_file"])).decode("utf-8")
    return [
        json.loads(line) for line in io.StringIO(text, newline=None) if line.strip()
    ]


def _audio_member(row: dict[str, str]) -> str:
    """Return the archive member holding the audio of one annotation row.

    The ``wav`` field holds a path from the authors' layout
    (``./Emo-Emilia/wav/<index>.wav``); only its file name is used.
    """
    name = PurePosixPath(str(row["wav"])).name
    return f"{_CFG['audio_subdir']}/{name}"


def resolve_source_archive(
    recipe_root: Path, source_dir: str | Path | None = None
) -> Path:
    """Return the first candidate directory's copy of the packed release.

    Args:
        recipe_root: Resolved recipe directory.
        source_dir: Explicit location, tried first when given.

    Returns:
        Path: The tar holding ``Emo-Emilia-ALL.jsonl`` and ``wav/``
        (``archive_name``).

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
        "Emo-Emilia archive not found. Checked:\n  "
        + "\n  ".join(checked)
        + f"\nSet ${_CFG['source_env_var']} to the directory holding "
        f"{archive_name}, or let `prepare_source` download and pack the release "
        "from Hugging Face."
    )


def resolve_data_root(recipe_root: Path) -> Path:
    """Return the directory the converted audio and manifests are written into.

    Args:
        recipe_root: Resolved recipe directory.

    Returns:
        Path: ``$EMO_EMILIA_OUTPUT`` when set, else ``<recipe_dir>/data``.
    """
    env_value = os.environ.get(str(_CFG["output_env_var"]))
    if env_value:
        return Path(env_value).expanduser()
    return recipe_root / _CFG["data_path"]


def _download_source(destination: Path) -> None:
    """Fetch the release from Hugging Face and pack it into one tar.

    The files of the pinned revision are downloaded into a staging folder,
    packed into ``archive_name`` (members named by their repository path) and
    the staging folder is removed. An interrupted download resumes from the
    staging folder.

    Args:
        destination: Directory to store the archive in.
    """
    from huggingface_hub import snapshot_download

    archive_name = str(_CFG["archive_name"])
    staging = destination / f"{archive_name}.staging"
    staging.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading %s into %s", _CFG["hf_repo"], staging)
    snapshot_download(
        str(_CFG["hf_repo"]),
        repo_type="dataset",
        revision=str(_CFG["hf_revision"]),
        allow_patterns=[str(p) for p in _CFG["allow_patterns"]],
        local_dir=staging,
    )
    # `snapshot_download` keeps its bookkeeping in `.cache/`; it is not part of
    # the release.
    shutil.rmtree(staging / ".cache", ignore_errors=True)
    names = pack_directory_to_tar(staging, destination / archive_name)
    logger.info("Packed %d file(s) into %s", len(names), archive_name)
    shutil.rmtree(staging)


def read_entries(archive: Path) -> list[dict[str, str]]:
    """Collect the clips and their labels from the annotation file.

    Args:
        archive: Archive from :func:`resolve_source_archive`.

    Returns:
        list[dict[str, str]]: Keys ``utt_id``, ``source`` (member name) and
        ``label``.

    Raises:
        ValueError: If an emotion is not in ``emotion_map`` or an id repeats.
        FileNotFoundError: If the annotation file lists no clip, or a listed
            clip is not in the archive.
    """
    entries = []
    seen: set[str] = set()
    members = set(list_archive_members(archive))
    for row in read_annotations(archive):
        emotion = str(row["emotion"]).strip()
        if emotion not in _EMOTION_MAP:
            raise ValueError(
                f"Unknown emotion {emotion!r} for {row['index']}. "
                f"Known: {sorted(_EMOTION_MAP)}"
            )
        utt_id = f"emo_emilia-{row['index']}"
        if utt_id in seen:
            raise ValueError(f"Duplicate utterance id: {utt_id}")
        seen.add(utt_id)
        member = _audio_member(row)
        if member not in members:
            raise FileNotFoundError(f"{member} is not in {archive}")
        entries.append(
            {
                "utt_id": utt_id,
                "source": member,
                "label": _EMOTION_MAP[emotion],
            }
        )
    if not entries:
        raise FileNotFoundError(f"No Emo-Emilia clip listed in {archive}")
    listed = [str(i) for i in _CFG["duplicate_ids"]]
    missing = [i for i in listed if i not in seen]
    if missing:
        raise ValueError(f"`duplicate_ids` not found: {missing}")
    if _CFG["exclude_duplicates"]:
        entries = [e for e in entries if e["utt_id"] not in set(listed)]
        logger.info("Left out %d listed duplicate clip(s)", len(listed))
    logger.info("Read %d clip(s)", len(entries))
    return entries


def assign_splits(entries: list[dict[str, str]]) -> dict[str, str]:
    """Split the clips at random within each label.

    Each label's clips are shuffled with ``split_seed`` and cut by
    ``train_ratio``/``valid_ratio``/``test_ratio``. Speakers are not known,
    so they are not held out.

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


def _convert(ffmpeg: str, data: bytes, wav: Path, sampling_rate: str) -> None:
    """Write one clip (its file content) as 16 kHz mono 16-bit PCM."""
    part = wav.with_suffix(wav.suffix + ".part")
    subprocess.run(
        [ffmpeg, "-i", "pipe:0", "-ac", "1", "-ar", sampling_rate]
        + ["-c:a", "pcm_s16le", "-f", "wav", "-y", "-hide_banner"]
        + ["-loglevel", "error", str(part)],
        input=data,
        check=True,
    )
    part.replace(wav)


class EmoEmiliaBuilder(DatasetBuilder):
    """Prepare Emo-Emilia for the classification recipe.

    `build()` converts every clip to 16 kHz mono and writes one manifest per
    split, drawn as a label-stratified random split (see
    :func:`assign_splits`).
    """

    def is_source_prepared(
        self,
        recipe_dir: str | Path,
        source_dir: str | Path | None = None,
        **_kwargs,
    ) -> bool:
        """Check whether the packed Emo-Emilia release is reachable."""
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
        """Download and pack the corpus unless the archive is already available.

        The tar is not extracted; `build()` reads the clips from it.

        Args:
            recipe_dir: Recipe directory, used to resolve relative locations.
            source_dir: Explicit source location, tried before the environment
                variable and the recipe-local download directory.

        Raises:
            FileNotFoundError: If the archive is still missing afterwards.
        """
        recipe_root = Path(recipe_dir).resolve()
        if self.is_source_prepared(recipe_dir, source_dir):
            logger.info("Emo-Emilia already present; skipping download")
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
        num_workers: int = 8,
        **_kwargs,
    ) -> None:
        """Convert the clips and write one TSV manifest per split.

        Args:
            recipe_dir: Recipe directory, used to resolve relative locations.
            source_dir: Explicit source location.
            num_workers: ffmpeg processes run at the same time.

        Raises:
            FileNotFoundError: If the source or ``ffmpeg`` cannot be found.
            ValueError: If an emotion is not listed in ``emotion_map``.
            subprocess.CalledProcessError: If a conversion fails.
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

        todo: dict[str, list[Path]] = {}
        for e in entries:
            wav = wav_dir / f"{e['utt_id']}.wav"
            if not wav.is_file():
                todo.setdefault(e["source"], []).append(wav)
        logger.info("Converting %d of %d clip(s)", len(todo), len(entries))
        # At most two clips per worker wait in memory.
        with ThreadPoolExecutor(max_workers=int(num_workers)) as pool:
            running: set = set()
            for name, data in iter_archive_members(archive, todo):
                if len(running) >= 2 * int(num_workers):
                    done, running = wait(running, return_when=FIRST_COMPLETED)
                    for future in done:
                        future.result()
                for wav in todo[name]:
                    running.add(pool.submit(_convert, ffmpeg, data, wav, sampling_rate))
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
