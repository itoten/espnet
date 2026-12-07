"""EmoSpeech (keyword) dataset builder (Kaggle archive, read without extracting)."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
import subprocess
from importlib import resources
from pathlib import Path, PurePosixPath
from random import Random
from typing import Iterator

from espnet3.components.data.dataset_builder import DatasetBuilder
from espnet3.utils.archive_utils import iter_archive_members, list_archive_members
from espnet3.utils.config_utils import load_config_with_defaults

logger = logging.getLogger(__name__)

# `bacho-safe-angry-1562907046662-<56 hex>.wav`: keyword, environment (may hold a
# space, e.g. `glass break`), emotion, time stamp (may hold a decimal point or a
# " copy" suffix) and the recording user's hash.
FILENAME_RE = re.compile(
    r"^(?P<keyword>[^-]+)-(?P<environment>.+)-(?P<emotion>[A-Za-z]+)-"
    r"(?P<stamp>\d+(?:\.\d+)?(?: copy)?)-(?P<user>[0-9a-f]{56})\.wav$"
)


def _load_builder_config() -> dict:
    config_resource = resources.files(__package__).joinpath("config.yaml")
    with resources.as_file(config_resource) as config_path:
        return load_config_with_defaults(str(config_path), resolve=False)["builder"]


_CFG = _load_builder_config()
_EMOTION_MAP = {str(k).lower(): str(v) for k, v in _CFG["emotion_map"].items()}
_DROP_CODES = {str(c).lower() for c in _CFG["drop_codes"]}
_DROP_KEYWORDS = {str(k).lower() for k in _CFG["drop_keywords"]}


def iter_source_candidates(
    recipe_root: Path, source_dir: str | Path | None = None
) -> Iterator[Path]:
    """Yield the directories that may hold the Kaggle archive, in order.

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
    """Return the first candidate directory's copy of the Kaggle archive.

    Args:
        recipe_root: Resolved recipe directory.
        source_dir: Explicit location, tried first when given.

    Returns:
        Path: The archive as downloaded (``archive_name``).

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
        "EmoSpeech (keyword) archive not found. Checked:\n  "
        + "\n  ".join(checked)
        + "\nLet `prepare_source` download it with the Kaggle CLI (an API token "
        "in ~/.kaggle/access_token or $KAGGLE_API_TOKEN), or download the "
        f"archive from {_CFG['kaggle_url']} (a free Kaggle "
        f"account is needed), save it as {archive_name} without extracting it, "
        f"and set ${_CFG['source_env_var']} to the directory holding it."
    )


def resolve_data_root(recipe_root: Path) -> Path:
    """Return the directory the converted audio and manifests are written into.

    Args:
        recipe_root: Resolved recipe directory.

    Returns:
        Path: ``$EMOSPEECH_KEYWORDS_OUTPUT`` when set, else ``<recipe_dir>/data``.
    """
    env_value = os.environ.get(str(_CFG["output_env_var"]))
    if env_value:
        return Path(env_value).expanduser()
    return recipe_root / _CFG["data_path"]


def _list_wavs(archive: Path) -> list[str]:
    """List the recordings of the archive, in path order.

    Args:
        archive: Kaggle archive.

    Returns:
        list[str]: Member names ending in ``.wav``, sorted as paths. macOS
        metadata (``__MACOSX/``, ``._*``) is left out.

    Raises:
        FileNotFoundError: If fewer than ``expected_files`` recordings are found.
    """
    names = [
        name
        for name in list_archive_members(archive)
        if name.endswith(".wav")
        and "__MACOSX" not in name.split("/")
        and not PurePosixPath(name).name.startswith("._")
    ]
    if len(names) < int(_CFG["expected_files"]):
        raise FileNotFoundError(
            f"{archive} holds {len(names)} wav file(s); expected "
            f"{_CFG['expected_files']}. Download it again."
        )
    return sorted(names, key=PurePosixPath)


def read_entries(archive: Path) -> list[dict[str, str]]:
    """Collect the recordings, taking the label from the file name.

    Recordings with the same audio content are kept once (the first path in
    sorted order), and recordings labelled with a ``drop_codes`` value or
    holding a ``drop_keywords`` keyword are skipped. Both counts are logged.

    Args:
        archive: Kaggle archive.

    Returns:
        list[dict[str, str]]: Keys ``utt_id``, ``source`` (member name) and
        ``label``.

    Raises:
        ValueError: If a file name does not parse, an emotion is unknown, or
            two files map to the same utterance id.
        FileNotFoundError: If no recording is left.
    """
    kept = []
    n_dropped = 0
    for name in _list_wavs(archive):
        wav = PurePosixPath(name)
        fields = FILENAME_RE.match(wav.name)
        if fields is None:
            raise ValueError(f"Unexpected file name: {name}")
        emotion = fields["emotion"].lower()
        if emotion in _DROP_CODES or fields["keyword"].lower() in _DROP_KEYWORDS:
            n_dropped += 1
            continue
        if emotion not in _EMOTION_MAP:
            raise ValueError(
                f"Unknown emotion {fields['emotion']!r} in {name}. "
                f"Known: {sorted(_EMOTION_MAP)}"
            )
        kept.append((name, emotion))

    digests = {
        name: hashlib.md5(data).hexdigest()
        for name, data in iter_archive_members(archive, [n for n, _ in kept])
    }

    entries = []
    seen_ids: dict[str, str] = {}
    seen_audio: dict[str, str] = {}
    n_duplicate = 0
    for name, emotion in kept:
        wav = PurePosixPath(name)
        digest = digests[name]
        if _CFG["exclude_duplicates"] and digest in seen_audio:
            n_duplicate += 1
            continue
        seen_audio[digest] = name
        stem = f"{wav.parent.name}-{wav.stem}".replace(" ", "_")
        if stem in seen_ids:
            raise ValueError(f"Duplicate utterance id: {name} and {seen_ids[stem]}")
        seen_ids[stem] = name
        entries.append(
            {
                "utt_id": f"emospeech_keywords-{stem}",
                "source": name,
                "label": _EMOTION_MAP[emotion],
            }
        )
    logger.info(
        "Read %d utterance(s); skipped %d duplicate recording(s) and %d with a "
        "dropped label",
        len(entries),
        n_duplicate,
        n_dropped,
    )
    if not entries:
        raise FileNotFoundError(f"No EmoSpeech (keyword) audio in {archive}")
    return entries


def assign_splits(entries: list[dict[str, str]]) -> dict[str, str]:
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


def _download_source(destination: Path) -> None:
    """Fetch the Kaggle archive into ``destination``, keeping it as downloaded.

    Kaggle is the only distribution point, so the Kaggle CLI and an API token
    are required, as in ``egs3/jlcorpus/cls``. The CLI writes into a staging
    folder; the archive is moved to ``archive_name`` once it holds every
    recording. Kaggle publishes no checksum.

    Args:
        destination: Directory to store the archive in.

    Raises:
        RuntimeError: If the Kaggle CLI is missing.
        subprocess.CalledProcessError: If the download fails.
        FileNotFoundError: If Kaggle wrote no archive, or it holds too few
            recordings.
    """
    if shutil.which("kaggle") is None:
        raise RuntimeError(
            "The `kaggle` command is required to download EmoSpeech (keyword), "
            "which is published on Kaggle. Install it with `pip install kaggle`, "
            "then put an API token from https://www.kaggle.com/settings/api in "
            "~/.kaggle/access_token or in $KAGGLE_API_TOKEN."
        )
    archive_name = str(_CFG["archive_name"])
    staging = destination / f"{archive_name}.part"
    staging.mkdir(parents=True, exist_ok=True)
    dataset = str(_CFG["kaggle_dataset"])
    logger.info("Downloading %s from Kaggle", dataset)
    subprocess.run(
        ["kaggle", "datasets", "download", "-d", dataset, "-p", str(staging)],
        check=True,
    )
    downloaded = staging / archive_name
    if not downloaded.is_file():
        raise FileNotFoundError(f"Kaggle wrote no {archive_name} into {staging}")
    _list_wavs(downloaded)
    downloaded.rename(destination / archive_name)
    staging.rmdir()


class EmospeechKeywordsBuilder(DatasetBuilder):
    """Prepare EmoSpeech (keyword) for the classification recipe.

    `build()` reads every recording (already 16 kHz mono) from the Kaggle
    archive, writes it in the shared layout and writes one manifest per split,
    drawn as a label-stratified random split (see :func:`assign_splits`).
    """

    def is_source_prepared(
        self,
        recipe_dir: str | Path,
        source_dir: str | Path | None = None,
        **_kwargs,
    ) -> bool:
        """Check whether the EmoSpeech (keyword) archive is reachable."""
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
        """Download the Kaggle archive unless it is already available.

        The archive is kept as downloaded; `build()` reads the recordings from
        it without extracting them.

        Args:
            recipe_dir: Recipe directory, used to resolve relative locations.
            source_dir: Explicit corpus location, tried before the environment
                variable and the recipe-local download directory.

        Raises:
            FileNotFoundError: If the archive is still missing afterwards.
            RuntimeError: If the Kaggle CLI is missing.
        """
        recipe_root = Path(recipe_dir).resolve()
        if self.is_source_prepared(recipe_dir, source_dir):
            logger.info("EmoSpeech (keyword) already present; skipping download")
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
