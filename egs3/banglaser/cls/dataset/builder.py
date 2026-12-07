"""BanglaSER dataset builder."""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import urllib.request
from importlib import resources
from pathlib import Path, PurePosixPath
from random import Random
from typing import Iterator

from espnet3.components.data.dataset_builder import DatasetBuilder
from espnet3.utils.archive_utils import iter_archive_members, list_archive_members
from espnet3.utils.config_utils import load_config_with_defaults

logger = logging.getLogger(__name__)

_USER_AGENT = "espnet"

# `03-01-03-02-02-02-05.wav`: mode, statement type, emotion, intensity,
# statement, repetition, actor. The mode is 03 (audio only) except in a few files.
FILENAME_RE = re.compile(
    r"^(?P<mode>\d\d)-(?P<type>\d\d)-(?P<emotion>\d\d)-(?P<intensity>\d\d)-"
    r"(?P<statement>\d\d)-(?P<repetition>\d\d)-(?P<actor>\d\d)\.wav$"
)
ACTOR_DIR_RE = re.compile(r"^Actor (?P<actor>\d\d)$")


def _load_builder_config() -> dict:
    config_resource = resources.files(__package__).joinpath("config.yaml")
    with resources.as_file(config_resource) as config_path:
        return load_config_with_defaults(str(config_path), resolve=False)["builder"]


_CFG = _load_builder_config()
_EMOTION_MAP = {str(k): str(v) for k, v in _CFG["emotion_map"].items()}


def iter_source_candidates(
    recipe_root: Path, source_dir: str | Path | None = None
) -> Iterator[Path]:
    """Yield the directories that may hold the BanglaSER archive, in order.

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
        "BanglaSER archive not found. Checked:\n  "
        + "\n  ".join(checked)
        + f"\nSet ${_CFG['source_env_var']} to the directory holding "
        f"{archive_name}, or let `prepare_source` download it from Mendeley Data."
    )


def resolve_data_root(recipe_root: Path) -> Path:
    """Return the directory the converted audio and manifests are written into.

    Args:
        recipe_root: Resolved recipe directory.

    Returns:
        Path: ``$BANGLASER_OUTPUT`` when set, else ``<recipe_dir>/data``.
    """
    env_value = os.environ.get(str(_CFG["output_env_var"]))
    if env_value:
        return Path(env_value).expanduser()
    return recipe_root / _CFG["data_path"]


def _check_size(archive: Path) -> None:
    # Mendeley publishes no checksum; the byte size of the archive is checked.
    if archive.stat().st_size != int(_CFG["archive_bytes"]):
        raise ValueError(
            f"Size mismatch for {archive.name}: {archive.stat().st_size} bytes, "
            f"expected {_CFG['archive_bytes']}"
        )


def _download_source(destination: Path) -> None:
    """Fetch the archive and keep it as published.

    Args:
        destination: Directory to store the archive in.

    Raises:
        urllib.error.URLError: If the download fails.
        ValueError: If the archive has an unexpected size.
    """
    destination.mkdir(parents=True, exist_ok=True)
    archive_path = destination / str(_CFG["archive_name"])
    part = archive_path.with_suffix(archive_path.suffix + ".part")
    # Mendeley answers urllib's default User-Agent with 403, so
    # `download_url` (urlretrieve) cannot be used here.
    url = str(_CFG["archive_url"])
    logger.info("Downloading %s", url)
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(request) as response, part.open("wb") as fh:
        shutil.copyfileobj(response, fh)
    _check_size(part)
    part.rename(archive_path)


def _drop_duplicates(entries: list[dict[str, str]]) -> list[dict[str, str]]:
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


def read_entries(archive: Path) -> list[dict[str, str]]:
    """Collect the recordings, taking the label from the file name.

    The speaker is the number of the ``Actor NN`` folder, not the last field of
    the file name: one file in the release carries another actor's number.
    Utterance ids include the folder number for the same reason, since that
    file's name is also used by another actor's recording.

    Args:
        archive: Corpus archive with the ``Actor NN`` folders somewhere below
            its top level.

    Returns:
        list[dict[str, str]]: Keys ``utt_id``, ``source`` (member name),
        ``speaker`` and ``label``.

    Raises:
        ValueError: If a file is outside an ``Actor NN`` folder, its emotion
            code is unknown, or two files get the same utterance id.
        FileNotFoundError: If the archive holds fewer than ``expected_files``
            recordings.
    """
    members = [
        PurePosixPath(name)
        for name in list_archive_members(archive)
        if name.endswith(".wav")
        and "__MACOSX" not in name.split("/")
        and not PurePosixPath(name).name.startswith("._")
    ]
    n_recordings = sum(1 for wav in members if FILENAME_RE.match(wav.name))
    if n_recordings < int(_CFG["expected_files"]):
        raise FileNotFoundError(
            f"{archive} holds {n_recordings} recording(s); expected "
            f"{_CFG['expected_files']}. Download it again."
        )
    entries = []
    seen: dict[str, PurePosixPath] = {}
    mismatched = []
    for wav in sorted(members):
        fields = FILENAME_RE.match(wav.name)
        folder = ACTOR_DIR_RE.match(wav.parent.name)
        if fields is None or folder is None:
            raise ValueError(f"Unexpected file name or location: {wav}")
        if fields["emotion"] not in _EMOTION_MAP:
            raise ValueError(
                f"Unknown emotion code {fields['emotion']!r} in {wav}. "
                f"Known: {sorted(_EMOTION_MAP)}"
            )
        actor = folder["actor"]
        if fields["actor"] != actor:
            mismatched.append(wav.name)
        utt_id = f"banglaser-a{actor}-{wav.stem}"
        if utt_id in seen:
            raise ValueError(f"Duplicate utterance id: {wav} and {seen[utt_id]}")
        seen[utt_id] = wav
        entries.append(
            {
                "utt_id": utt_id,
                "source": str(wav),
                "speaker": actor,
                "label": _EMOTION_MAP[fields["emotion"]],
            }
        )
    if mismatched:
        logger.warning(
            "Actor field disagrees with the folder in %d file(s): %s",
            len(mismatched),
            mismatched,
        )
    logger.info(
        "Read %d utterance(s) from %d speaker(s)",
        len(entries),
        len({e["speaker"] for e in entries}),
    )
    return _drop_duplicates(entries)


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


class BanglaSERBuilder(DatasetBuilder):
    """Prepare BanglaSER for the classification recipe.

    The release is 44.1 or 48 kHz WAV, mono or stereo, so `build()`
    resamples every recording to 16 kHz and writes one manifest per split, drawn
    as a label-stratified random split (see :func:`assign_splits`).
    """

    def is_source_prepared(
        self,
        recipe_dir: str | Path,
        source_dir: str | Path | None = None,
        **_kwargs,
    ) -> bool:
        """Check whether the BanglaSER archive is reachable."""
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
            ValueError: If the archive has an unexpected size.
        """
        recipe_root = Path(recipe_dir).resolve()
        if self.is_source_prepared(recipe_dir, source_dir):
            logger.info("BanglaSER already present; skipping download")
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

        _check_size(archive)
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
