"""UTeMo dataset builder."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
import subprocess
import tempfile
import urllib.request
from importlib import resources
from pathlib import Path
from random import Random
from typing import Iterator

from espnet3.components.data.dataset_builder import DatasetBuilder
from espnet3.utils.archive_utils import iter_archive_members, list_archive_members
from espnet3.utils.config_utils import load_config_with_defaults

logger = logging.getLogger(__name__)

# `Happiness_Actor10_P2_F3.avi`: emotion, actor 10, repetition 2, phrase 3.
FILENAME_RE = re.compile(
    r"^(?P<emotion>[A-Za-z]+)_Actor(?P<speaker>\d+)_P(?P<rep>\d+)_"
    r"F(?P<phrase>\d+)\.avi$"
)


def _load_builder_config() -> dict:
    config_resource = resources.files(__package__).joinpath("config.yaml")
    with resources.as_file(config_resource) as config_path:
        return load_config_with_defaults(str(config_path), resolve=False)["builder"]


_CFG = _load_builder_config()
_EMOTION_MAP = {str(k): str(v) for k, v in _CFG["emotion_map"].items()}


def iter_source_candidates(
    recipe_root: Path, source_dir: str | Path | None = None
) -> Iterator[Path]:
    """Yield the directories that may hold the UTeMo archive, in order.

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
        "UTeMo archive not found. Checked:\n  "
        + "\n  ".join(checked)
        + f"\nSet ${_CFG['source_env_var']} to the directory holding "
        f"{archive_name}, or let `prepare_source` download it."
    )


def resolve_data_root(recipe_root: Path) -> Path:
    """Return the directory the converted audio and manifests are written into.

    Args:
        recipe_root: Resolved recipe directory.

    Returns:
        Path: ``$UTEMO_OUTPUT`` when set, else ``<recipe_dir>/data``.
    """
    env_value = os.environ.get(str(_CFG["output_env_var"]))
    if env_value:
        return Path(env_value).expanduser()
    return recipe_root / _CFG["data_path"]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fetch(url: str, path: Path) -> None:
    """Download ``url`` to ``path``; Mendeley rejects the default user agent.

    The same request as ``egs3/uftbesd/cls``, which downloads from Mendeley Data
    too: with urllib's default user agent the server answers 403 Forbidden.
    """
    logger.info("Downloading %s", url)
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=60) as resp, path.open("wb") as out:
        shutil.copyfileobj(resp, out, 1 << 20)


def _download_source(destination: Path) -> None:
    """Fetch the archive and check its SHA-256, keeping it as published.

    Args:
        destination: Directory to store the archive in.

    Raises:
        urllib.error.URLError: If the download fails.
        ValueError: If the archive has the wrong SHA-256.
    """
    destination.mkdir(parents=True, exist_ok=True)
    archive_path = destination / str(_CFG["archive_name"])
    part = archive_path.with_suffix(archive_path.suffix + ".part")
    _fetch(str(_CFG["archive_url"]), part)
    digest = _sha256(part)
    if digest != str(_CFG["archive_sha256"]):
        raise ValueError(f"SHA-256 mismatch for {archive_path.name}: {digest}")
    part.rename(archive_path)


def read_entries(archive: Path) -> list[dict[str, str]]:
    """Collect the recordings, taking emotion and actor from the file name.

    Args:
        archive: Corpus archive.

    Returns:
        list[dict[str, str]]: Keys ``utt_id``, ``source`` (member name),
        ``speaker`` and ``label``.

    Raises:
        ValueError: If a file's emotion is unknown, two files share a name
            (the name is the utterance id), or an `duplicate_files` name is absent.
        FileNotFoundError: If the archive holds fewer than ``expected_files``
            videos.
    """
    entries = []
    seen: dict[str, Path] = {}
    skipped = 0
    excluded = set(_CFG["duplicate_files"]) if _CFG["exclude_duplicates"] else set()
    members = sorted(
        (
            name
            for name in list_archive_members(archive)
            if name.endswith(".avi") and not name.startswith("__MACOSX/")
        ),
        key=lambda name: name.split("/"),
    )
    n_videos = sum(1 for name in members if FILENAME_RE.match(Path(name).name))
    if n_videos < int(_CFG["expected_files"]):
        raise FileNotFoundError(
            f"{archive} holds {n_videos} video(s); expected "
            f"{_CFG['expected_files']}. Download it again."
        )
    for name in members:
        avi = Path(name)
        if avi.name in excluded:
            excluded.discard(avi.name)
            continue
        fields = FILENAME_RE.match(avi.name)
        if fields is None:
            skipped += 1
            continue
        emotion = fields["emotion"].lower()
        if emotion not in _EMOTION_MAP:
            raise ValueError(
                f"Unknown emotion {fields['emotion']!r} in {avi}. "
                f"Known: {sorted(_EMOTION_MAP)}"
            )
        if avi.stem in seen:
            raise ValueError(f"Duplicate recording name: {avi} and {seen[avi.stem]}")
        seen[avi.stem] = avi
        entries.append(
            {
                "utt_id": f"utemo-{avi.stem}",
                "source": name,
                "speaker": fields["speaker"],
                "label": _EMOTION_MAP[emotion],
            }
        )
    if skipped:
        logger.warning("Skipped %d file(s) with an unexpected name", skipped)
    if excluded:
        raise ValueError(f"`duplicate_files` names not found: {sorted(excluded)}")
    if not entries:
        raise FileNotFoundError(f"No UTeMo videos in {archive}")
    logger.info(
        "Read %d recording(s) from %d actor(s)",
        len(entries),
        len({e["speaker"] for e in entries}),
    )
    return entries


def assign_splits(entries: list[dict[str, str]]) -> dict[str, str]:
    """Hold out whole actors: ``n_test_actors``, ``n_valid_actors``, rest train.

    Actors are shuffled with ``split_seed``, so every split has actors the
    others never see.

    Args:
        entries: Rows from :func:`read_entries`.

    Returns:
        dict[str, str]: Utterance id to split name.

    Raises:
        ValueError: If fewer actors exist than the two held-out splits need
            plus one for training.
    """
    n_test = int(_CFG["n_test_actors"])
    n_valid = int(_CFG["n_valid_actors"])
    actors = sorted({e["speaker"] for e in entries}, key=int)
    if len(actors) < n_test + n_valid + 1:
        raise ValueError(f"Only {len(actors)} actors for {n_test}+{n_valid}+train")
    Random(int(_CFG["split_seed"])).shuffle(actors)
    split_of = {a: "test" for a in actors[:n_test]}
    split_of.update({a: "valid" for a in actors[n_test : n_test + n_valid]})
    return {e["utt_id"]: split_of.get(e["speaker"], "train") for e in entries}


class UtemoBuilder(DatasetBuilder):
    """Prepare UTeMo for the classification recipe.

    The recordings are AVI videos, so `build()` extracts the audio as 16 kHz
    mono WAV and writes one manifest per split, drawn as an actor-held-out
    split (see :func:`assign_splits`).
    """

    def is_source_prepared(
        self,
        recipe_dir: str | Path,
        source_dir: str | Path | None = None,
        **_kwargs,
    ) -> bool:
        """Check whether the UTeMo archive is reachable."""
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
            logger.info("UTeMo already present; skipping download")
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
        """Extract the audio and write one TSV manifest per split.

        Args:
            recipe_dir: Recipe directory, used to resolve relative locations.
            source_dir: Explicit corpus location.

        Raises:
            FileNotFoundError: If the corpus or ``ffmpeg`` cannot be found.
            ValueError: If the archive has the wrong SHA-256.
            subprocess.CalledProcessError: If an extraction fails.
        """
        recipe_root = Path(recipe_dir).resolve()
        archive = resolve_source_archive(recipe_root, source_dir)
        data_root = resolve_data_root(recipe_root)

        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise FileNotFoundError(
                "ffmpeg is required to extract the audio from the AVI files"
            )

        wav_dir = data_root / str(_CFG["wav_subdir"])
        wav_dir.mkdir(parents=True, exist_ok=True)
        sampling_rate = str(_CFG["sampling_rate"])

        digest = _sha256(archive)
        if digest != str(_CFG["archive_sha256"]):
            raise ValueError(f"SHA-256 mismatch for {archive.name}: {digest}")
        entries = read_entries(archive)
        assignment = assign_splits(entries)

        by_member = {entry["source"]: entry for entry in entries}
        pending = [
            name
            for name, entry in by_member.items()
            if not (wav_dir / f"{entry['utt_id']}.wav").is_file()
        ]
        logger.info("Converting %d video(s) from %s", len(pending), archive.name)
        # AVI keeps its index after the data, so each video is written to a
        # temporary file for ffmpeg rather than piped.
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.avi"
            for name, data in iter_archive_members(archive, pending):
                wav = wav_dir / f"{by_member[name]['utt_id']}.wav"
                part = wav.with_suffix(wav.suffix + ".part")
                source.write_bytes(data)
                subprocess.run(
                    [
                        ffmpeg,
                        "-i",
                        str(source),
                        "-vn",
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
