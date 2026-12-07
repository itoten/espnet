"""KazEmoTTS dataset builder."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
import subprocess
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from importlib import resources
from pathlib import Path, PurePosixPath
from random import Random
from typing import Iterator

from espnet3.components.data.dataset_builder import DatasetBuilder
from espnet3.utils.archive_utils import iter_archive_members, list_archive_members
from espnet3.utils.config_utils import load_config_with_defaults
from espnet3.utils.download_utils import download_url

logger = logging.getLogger(__name__)

# `399172782_fear_23989.wav` -> narrator 399172782, emotion fear, utterance 23989.
FILENAME_RE = re.compile(r"^(?P<speaker>\d+)_(?P<emotion>[a-z]+)_(?P<item>\d+)\.wav$")


def _load_builder_config() -> dict:
    config_resource = resources.files(__package__).joinpath("config.yaml")
    with resources.as_file(config_resource) as config_path:
        return load_config_with_defaults(str(config_path), resolve=False)["builder"]


_CFG = _load_builder_config()
_EMOTION_MAP = {str(k): str(v) for k, v in _CFG["emotion_map"].items()}


def iter_source_candidates(
    recipe_root: Path, source_dir: str | Path | None = None
) -> Iterator[Path]:
    """Yield the directories that may hold the KazEmoTTS archive, in order.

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
        "KazEmoTTS archive not found. Checked:\n  "
        + "\n  ".join(checked)
        + f"\nSet ${_CFG['source_env_var']} to the directory holding "
        f"{archive_name}, or let `prepare_source` download it from Hugging Face."
    )


def resolve_data_root(recipe_root: Path) -> Path:
    """Return the directory the converted audio and manifests are written into.

    Args:
        recipe_root: Resolved recipe directory.

    Returns:
        Path: ``$KAZEMOTTS_OUTPUT`` when set, else ``<recipe_dir>/data``.
    """
    env_value = os.environ.get(str(_CFG["output_env_var"]))
    if env_value:
        return Path(env_value).expanduser()
    return recipe_root / _CFG["data_path"]


def _sha256sum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_sha256(archive: Path) -> None:
    """Check the archive against the LFS hash shown on the Hub.

    Args:
        archive: Archive to read.

    Raises:
        ValueError: If the digest does not match.
    """
    digest = _sha256sum(archive)
    if digest != str(_CFG["sha256"]):
        raise ValueError(
            f"{archive.name}: sha256 {digest} does not match {_CFG['sha256']}. "
            "Delete it and let this stage fetch it again."
        )
    logger.info("Checksum verified: %s", digest)


def _download_source(destination: Path) -> None:
    """Fetch and verify the archive, keeping it as published.

    Args:
        destination: Directory to store the archive in.

    Raises:
        urllib.error.URLError: If the download fails.
        ValueError: If the download does not match its published checksum.
    """
    destination.mkdir(parents=True, exist_ok=True)
    archive_path = destination / str(_CFG["archive_name"])
    part = archive_path.with_suffix(archive_path.suffix + ".part")
    download_url(str(_CFG["archive_url"]), part, logger=logger)
    _verify_sha256(part)
    part.rename(archive_path)


def read_entries(archive: Path) -> list[dict[str, str]]:
    """Collect the recordings of the archive, taking the label from the name.

    Each file sits in ``<narrator>/<train|eval>/``. The narrator folder must
    agree with the file name, and the folder name gives the official split.

    Args:
        archive: Corpus archive.

    Returns:
        list[dict[str, str]]: Keys ``utt_id``, ``source`` (member name),
        ``speaker``, ``label`` and ``official`` (``train`` or ``test``).

    Raises:
        ValueError: If a file name is unexpected, an emotion or split folder is
            unknown, the narrator folder disagrees with the file name, or two
            files get the same utterance id.
        FileNotFoundError: If the archive holds fewer than ``expected_files``
            recordings.
    """
    official = {str(k): str(v) for k, v in _CFG["official_splits"].items()}
    members = sorted(
        (
            name
            for name in list_archive_members(archive)
            if name.endswith(".wav")
            and "__MACOSX" not in name.split("/")
            and not PurePosixPath(name).name.startswith("._")
        ),
        key=PurePosixPath,
    )
    n_matching = sum(
        1 for name in members if FILENAME_RE.match(PurePosixPath(name).name)
    )
    if n_matching < int(_CFG["expected_files"]):
        raise FileNotFoundError(
            f"{archive} holds {n_matching} recording(s); expected "
            f"{_CFG['expected_files']}. Download it again."
        )
    entries = []
    seen: dict[str, str] = {}
    for name in members:
        wav = PurePosixPath(name)
        fields = FILENAME_RE.match(wav.name)
        if fields is None:
            raise ValueError(f"Unexpected file name: {wav}")
        if fields["emotion"] not in _EMOTION_MAP:
            raise ValueError(
                f"Unknown emotion {fields['emotion']!r} in {wav}. "
                f"Known: {sorted(_EMOTION_MAP)}"
            )
        if wav.parent.name not in official:
            raise ValueError(f"{wav} is not in a {sorted(official)} folder")
        if wav.parent.parent.name != fields["speaker"]:
            raise ValueError(f"{wav} does not sit in its narrator's folder")
        utt_id = f"kazemotts-{wav.stem}"
        if utt_id in seen:
            raise ValueError(f"Duplicate utterance id: {wav} and {seen[utt_id]}")
        seen[utt_id] = name
        entries.append(
            {
                "utt_id": utt_id,
                "source": name,
                "speaker": fields["speaker"],
                "label": _EMOTION_MAP[fields["emotion"]],
                "official": official[wav.parent.name],
            }
        )
    if not entries:
        raise FileNotFoundError(f"No KazEmoTTS audio in {archive}")
    logger.info(
        "Read %d utterance(s) from %d speaker(s)",
        len(entries),
        len({e["speaker"] for e in entries}),
    )
    return entries


def assign_splits(entries: list[dict[str, str]]) -> dict[str, str]:
    """Keep the official train/test split and draw the validation set from train.

    The recordings in the ``eval`` folders are the test set. A ``valid_ratio``
    share of the ``train`` recordings of each label, shuffled with
    ``split_seed``, becomes the validation set. Narrators are not held out.

    Args:
        entries: Rows from :func:`read_entries`.

    Returns:
        dict[str, str]: Utterance id to split name.

    Raises:
        ValueError: If ``valid_ratio`` is not in [0, 1).
    """
    valid_ratio = float(_CFG["valid_ratio"])
    if not 0.0 <= valid_ratio < 1.0:
        raise ValueError(f"`valid_ratio` must be in [0, 1), got {valid_ratio}")

    rng = Random(int(_CFG["split_seed"]))
    assignment: dict[str, str] = {}
    train_by_label: dict[str, list[str]] = {}
    for entry in sorted(entries, key=lambda e: e["utt_id"]):
        if entry["official"] == "test":
            assignment[entry["utt_id"]] = "test"
        else:
            train_by_label.setdefault(entry["label"], []).append(entry["utt_id"])

    for _, utt_ids in sorted(train_by_label.items()):
        shuffled = list(utt_ids)
        rng.shuffle(shuffled)
        n_valid = round(len(shuffled) * valid_ratio)
        for utt_id in shuffled[:n_valid]:
            assignment[utt_id] = "valid"
        for utt_id in shuffled[n_valid:]:
            assignment[utt_id] = "train"
    return assignment


class KazEmoTTSBuilder(DatasetBuilder):
    """Prepare KazEmoTTS for the classification recipe.

    The release is 22.05 kHz mono 16-bit WAV, so `build()` resamples every
    recording to 16 kHz and writes one manifest per split. The test set is the
    official ``eval`` folders; validation is drawn from ``train`` (see
    :func:`assign_splits`).
    """

    def is_source_prepared(
        self,
        recipe_dir: str | Path,
        source_dir: str | Path | None = None,
        **_kwargs,
    ) -> bool:
        """Check whether the KazEmoTTS archive is reachable."""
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
            logger.info("KazEmoTTS already present; skipping download")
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

        The archive is read in one pass; recordings are converted by
        ``num_workers`` ffmpeg processes at a time.

        Args:
            recipe_dir: Recipe directory, used to resolve relative locations.
            source_dir: Explicit corpus location.

        Raises:
            FileNotFoundError: If the corpus or ``ffmpeg`` cannot be found.
            ValueError: If the archive fails its checksum.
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

        _verify_sha256(archive)
        entries = read_entries(archive)
        assignment = assign_splits(entries)

        def convert(wav: Path, data: bytes) -> None:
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
        workers = int(_CFG["num_workers"])
        with ThreadPoolExecutor(max_workers=workers) as pool:
            running: set = set()
            for name, data in iter_archive_members(archive, pending):
                # Bound the recordings held in memory while ffmpeg catches up.
                if len(running) >= 2 * workers:
                    done, running = wait(running, return_when=FIRST_COMPLETED)
                    for future in done:
                        future.result()
                wav = wav_dir / f"{by_member[name]['utt_id']}.wav"
                running.add(pool.submit(convert, wav, data))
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
