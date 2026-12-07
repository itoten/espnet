"""MCAE-SPPS dataset builder."""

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
from espnet3.utils.download_utils import download_url

logger = logging.getLogger(__name__)

# `33189.wav` -> speaker 3, emotion 3 (anger), sentence 189.
FILENAME_RE = re.compile(r"^(?P<speaker>\d)(?P<emotion>\d)(?P<sentence>\d{3})\.wav$")


def _load_builder_config() -> dict:
    config_resource = resources.files(__package__).joinpath("config.yaml")
    with resources.as_file(config_resource) as config_path:
        return load_config_with_defaults(str(config_path), resolve=False)["builder"]


_CFG = _load_builder_config()
_EMOTION_MAP = {str(k): str(v) for k, v in _CFG["emotion_map"].items()}


def iter_source_candidates(
    recipe_root: Path, source_dir: str | Path | None = None
) -> Iterator[Path]:
    """Yield the directories that may hold the MCAE-SPPS source tree, in order.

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


def resolve_source_archives(
    recipe_root: Path, source_dir: str | Path | None = None
) -> list[Path]:
    """Return the first candidate directory's copies of the per-emotion zips.

    Args:
        recipe_root: Resolved recipe directory.
        source_dir: Explicit location, tried first when given.

    Returns:
        list[Path]: The archives as published, in the order of ``archives``.

    Raises:
        FileNotFoundError: If no candidate holds every archive.
    """
    checked = []
    for candidate in iter_source_candidates(recipe_root, source_dir):
        paths = [candidate / str(archive["name"]) for archive in _CFG["archives"]]
        if all(path.is_file() for path in paths):
            return paths
        checked.append(str(candidate))
    raise FileNotFoundError(
        "MCAE-SPPS archives not found. Checked:\n  "
        + "\n  ".join(checked)
        + f"\nSet ${_CFG['source_env_var']} to the directory holding the "
        "seven per-emotion zip files, or let `prepare_source` download them "
        "from OSF."
    )


def resolve_data_root(recipe_root: Path) -> Path:
    """Return the directory the converted audio and manifests are written into.

    Args:
        recipe_root: Resolved recipe directory.

    Returns:
        Path: ``$MCAESPPS_OUTPUT`` when set, else ``<recipe_dir>/data``.
    """
    env_value = os.environ.get(str(_CFG["output_env_var"]))
    if env_value:
        return Path(env_value).expanduser()
    return recipe_root / _CFG["data_path"]


def _md5sum(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_md5(archive: Path, expected: str) -> None:
    """Check an archive against the checksum OSF lists for it.

    Raises:
        ValueError: If the digest does not match.
    """
    digest = _md5sum(archive)
    if digest != expected:
        raise ValueError(
            f"{archive.name}: md5 {digest} does not match {expected}. Delete it "
            "and let `prepare_source` fetch it again."
        )


def _download_source(destination: Path) -> None:
    """Fetch and verify the missing per-emotion archives, keeping them as published.

    Args:
        destination: Directory to store the archives in.

    Raises:
        urllib.error.URLError: If a download fails.
        ValueError: If a download does not match its published checksum.
    """
    destination.mkdir(parents=True, exist_ok=True)
    for archive in _CFG["archives"]:
        archive_path = destination / str(archive["name"])
        if archive_path.is_file():
            continue
        part = archive_path.with_suffix(archive_path.suffix + ".part")
        url = str(_CFG["base_url"]).rstrip("/") + "/" + str(archive["osf_id"]) + "/"
        download_url(url, part, logger=logger)
        _verify_md5(part, str(archive["md5"]))
        part.rename(archive_path)


def read_entries(archives: list[Path]) -> list[dict[str, str]]:
    """Collect the recordings of the archives, taking the label from the name.

    Each file also sits in a folder named after its emotion; the two must
    agree. The macOS ``__MACOSX/`` and ``._*`` entries are skipped. A member
    found in several archives is read from the last one, as extracting them in
    turn would have kept.

    Args:
        archives: The per-emotion zips, in the order of ``archives``.

    Returns:
        list[dict[str, str]]: Keys ``utt_id``, ``archive``, ``source`` (member
        name), ``speaker`` and ``label``.

    Raises:
        ValueError: If a file's emotion code is unknown or disagrees with its
            folder, or a file name is unexpected.
        FileNotFoundError: If fewer than ``expected_files`` recordings are found.
    """
    owner: dict[str, Path] = {}
    for archive in archives:
        for name in list_archive_members(archive):
            parts = name.split("/")
            if (
                len(parts) == 2
                and parts[1].endswith(".wav")
                and not parts[1].startswith("._")
            ):
                owner[name] = archive
    entries = []
    for archive in _CFG["archives"]:
        folder = str(archive["folder"])
        code = str(archive["code"])
        for name in sorted(n for n in owner if n.split("/")[0] == folder):
            wav = PurePosixPath(name)
            fields = FILENAME_RE.match(wav.name)
            if fields is None:
                raise ValueError(f"Unexpected file name: {name}")
            if fields["emotion"] != code:
                raise ValueError(
                    f"{name} has emotion code {fields['emotion']} but sits in "
                    f"the {folder!r} folder (code {code})"
                )
            entries.append(
                {
                    "utt_id": f"mcaespps-{wav.stem}",
                    "archive": str(owner[name]),
                    "source": name,
                    "speaker": fields["speaker"],
                    "label": _EMOTION_MAP[fields["emotion"]],
                }
            )
    if len(entries) < int(_CFG["expected_files"]):
        raise FileNotFoundError(
            f"The archives hold {len(entries)} recording(s); expected "
            f"{_CFG['expected_files']}. Download them again."
        )
    logger.info(
        "Read %d utterance(s) from %d speaker(s)",
        len(entries),
        len({e["speaker"] for e in entries}),
    )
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


class MCAESPPSBuilder(DatasetBuilder):
    """Prepare MCAE-SPPS for the classification recipe.

    The release is 48 kHz mono WAV, so `build()` resamples every recording
    to 16 kHz and writes one manifest per split, drawn as a label-stratified
    random split (see :func:`assign_splits`).
    """

    def is_source_prepared(
        self,
        recipe_dir: str | Path,
        source_dir: str | Path | None = None,
        **_kwargs,
    ) -> bool:
        """Check whether the MCAE-SPPS archives are reachable."""
        try:
            resolve_source_archives(Path(recipe_dir).resolve(), source_dir)
        except FileNotFoundError:
            return False
        return True

    def prepare_source(
        self,
        recipe_dir: str | Path,
        source_dir: str | Path | None = None,
        **_kwargs,
    ) -> None:
        """Download the corpus archives unless they are already available.

        The archives are kept as published; `build()` reads the recordings from
        them without extracting them.

        Args:
            recipe_dir: Recipe directory, used to resolve relative locations.
            source_dir: Explicit corpus location, tried before the environment
                variable and the recipe-local download directory.

        Raises:
            FileNotFoundError: If an archive is still missing afterwards.
            ValueError: If an archive fails its checksum.
        """
        recipe_root = Path(recipe_dir).resolve()
        if self.is_source_prepared(recipe_dir, source_dir):
            logger.info("MCAE-SPPS already present; skipping download")
            return

        destination = next(iter_source_candidates(recipe_root, source_dir))
        _download_source(destination)
        resolve_source_archives(recipe_root, source_dir)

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
        archives = resolve_source_archives(recipe_root, source_dir)
        data_root = resolve_data_root(recipe_root)

        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise FileNotFoundError(
                "ffmpeg is required to resample the recordings to 16 kHz"
            )

        wav_dir = data_root / str(_CFG["wav_subdir"])
        wav_dir.mkdir(parents=True, exist_ok=True)
        sampling_rate = str(_CFG["sampling_rate"])

        for archive, spec in zip(archives, _CFG["archives"]):
            _verify_md5(archive, str(spec["md5"]))
        entries = read_entries(archives)
        assignment = assign_splits(entries)

        for archive in archives:
            by_member = {
                entry["source"]: entry
                for entry in entries
                if entry["archive"] == str(archive)
            }
            pending = [
                name
                for name, entry in by_member.items()
                if not (wav_dir / f"{entry['utt_id']}.wav").is_file()
            ]
            logger.info(
                "Converting %d recording(s) from %s", len(pending), archive.name
            )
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
