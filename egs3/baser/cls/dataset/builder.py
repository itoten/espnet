"""BASER dataset builder (5 classes, speaker-held-out split).

Takes the label and speaker from the file names and resamples every recording
to 16 kHz mono into `$BASER_OUTPUT/wav`.
"""

from __future__ import annotations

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

# `M_4_RIAD_S_2_ANGRY_3.wav`: male speaker 4 (RIAD), sentence 2, angry, take 3.
# A few names have no take number, and one speaker name is in mixed case.
NAME_RE = re.compile(
    r"^(?P<sex>[FM])_(?P<num>\d+)_(?P<name>[A-Za-z]+)_S_(?P<sentence>\d+)"
    r"_(?P<emotion>[A-Z]+)_(?P<take>\d*)\.wav$"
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
    """Yield the directories that may hold the corpus zip, in order."""
    if source_dir:
        yield Path(source_dir).expanduser()
    env_value = os.environ.get(str(_CFG["source_env_var"]))
    if env_value:
        yield Path(env_value).expanduser()
    yield recipe_root / _CFG["dataset_path"]


def resolve_source_archive(
    recipe_root: Path, source_dir: str | Path | None = None
) -> Path:
    """Return the first candidate directory's copy of the Kaggle zip.

    Raises:
        FileNotFoundError: If no candidate holds ``archive_name``.
    """
    archive_name = str(_CFG["archive_name"])
    checked = []
    for candidate in iter_source_candidates(recipe_root, source_dir):
        archive = candidate / archive_name
        if archive.is_file():
            return archive
        checked.append(str(archive))
    raise FileNotFoundError(
        "BASER archive not found. Checked:\n  "
        + "\n  ".join(checked)
        + "\n\nLet `prepare_source` download it with the Kaggle CLI (an API token "
        "in ~/.kaggle/access_token or $KAGGLE_API_TOKEN), or download\n  "
        f"{_CFG['request_url']}\n"
        f"and set ${_CFG['source_env_var']} to the directory holding "
        f"{archive_name}, kept as downloaded."
    )


def resolve_data_root(recipe_root: Path) -> Path:
    """Return the directory holding the manifests, token list and WAV files.

    Returns:
        Path: ``$BASER_OUTPUT`` when set, else ``<recipe_dir>/data``.
    """
    env_value = os.environ.get(str(_CFG["output_env_var"]))
    if env_value:
        return Path(env_value).expanduser()
    return recipe_root / str(_CFG["data_path"])


def read_entries(archive: Path) -> list[dict[str, str]]:
    """Collect the recordings of the zip, taking label and speaker from the name.

    Returns:
        list[dict[str, str]]: Keys ``utt_id``, ``source`` (member name),
        ``speaker``, ``sex`` and ``label``.

    Raises:
        ValueError: If a name does not match, an emotion is unknown, two
            files map to the same utterance id, or an `duplicate_files` name is
            absent.
        FileNotFoundError: If the zip holds fewer than ``expected_files``
            recordings.
    """
    entries = []
    seen: set[str] = set()
    excluded = set(_CFG["duplicate_files"]) if _CFG["exclude_duplicates"] else set()
    # The wav files directly inside `audio_subdir/`, as the extracted tree had.
    members = sorted(
        PurePosixPath(name)
        for name in list_archive_members(archive)
        if name.startswith(f"{_CFG['audio_subdir']}/")
        and name.count("/") == 1
        and name.endswith(".wav")
    )
    if len(members) < int(_CFG["expected_files"]):
        raise FileNotFoundError(
            f"{archive} holds {len(members)} wav file(s) in "
            f"{_CFG['audio_subdir']}/; expected {_CFG['expected_files']}. "
            "Download it again."
        )
    for wav in members:
        if wav.name in excluded:
            excluded.discard(wav.name)
            continue
        fields = NAME_RE.match(wav.name)
        if fields is None:
            raise ValueError(f"Unexpected recording name {wav.name!r}")
        if fields["emotion"] not in _EMOTION_MAP:
            raise ValueError(
                f"Unknown emotion {fields['emotion']!r} in {wav.name}. "
                f"Known: {sorted(_EMOTION_MAP)}"
            )
        utt_id = f"baser-{wav.stem.rstrip('_')}"
        if utt_id in seen:
            raise ValueError(f"Duplicate utterance id {utt_id}")
        seen.add(utt_id)
        entries.append(
            {
                "utt_id": utt_id,
                "source": str(wav),
                "speaker": f"{fields['sex']}{fields['num']}",
                "sex": fields["sex"],
                "label": _EMOTION_MAP[fields["emotion"]],
            }
        )
    if excluded:
        raise ValueError(f"`duplicate_files` names not found: {sorted(excluded)}")
    if not entries:
        raise FileNotFoundError(f"No BASER audio in {archive}")
    logger.info(
        "Read %d utterance(s) from %d speaker(s)",
        len(entries),
        len({e["speaker"] for e in entries}),
    )
    return entries


def assign_splits(entries: list[dict[str, str]]) -> dict[str, str]:
    """Hold out whole speakers: one female and one male for test, one for valid.

    Speakers are shuffled with ``split_seed``; the valid speaker is drawn from
    those left after the test speakers.

    Returns:
        dict[str, str]: Utterance id to split name.

    Raises:
        ValueError: If a sex has no speaker for test or too few speakers remain.
    """
    rng = Random(int(_CFG["split_seed"]))
    sex_of = {e["speaker"]: e["sex"] for e in entries}
    test = []
    for sex in ("F", "M"):
        pool = sorted(s for s, x in sex_of.items() if x == sex)
        if not pool:
            raise ValueError(f"No speaker of sex {sex} for the test split")
        test.append(rng.choice(pool))
    rest = sorted(set(sex_of) - set(test))
    if len(rest) < 2:
        raise ValueError(f"Only {len(sex_of)} speakers for test (2) + valid + train")
    valid = rng.choice(rest)
    split_of = {s: "test" for s in test}
    split_of[valid] = "valid"
    return {e["utt_id"]: split_of.get(e["speaker"], "train") for e in entries}


def _download_source(destination: Path) -> None:
    """Fetch the corpus zip from Kaggle into ``destination``, keeping it as is.

    Kaggle is the only distribution point, so the Kaggle CLI and an API token
    are required, as in ``egs3/jlcorpus/cls``. The CLI writes into a staging
    folder, so an interrupted download leaves no zip under the final name.

    Args:
        destination: Directory to store the zip in.

    Raises:
        RuntimeError: If the Kaggle CLI is missing.
        subprocess.CalledProcessError: If the download fails.
        FileNotFoundError: If Kaggle wrote no ``archive_name``.
    """
    if shutil.which("kaggle") is None:
        raise RuntimeError(
            "The `kaggle` command is required to download BASER, which is "
            "published on Kaggle. Install it with `pip install kaggle`, then put "
            "an API token from https://www.kaggle.com/settings/api in "
            "~/.kaggle/access_token or in $KAGGLE_API_TOKEN."
        )
    destination.mkdir(parents=True, exist_ok=True)
    archive_name = str(_CFG["archive_name"])
    staging = destination / f"{archive_name}.part"
    staging.mkdir(exist_ok=True)
    dataset = str(_CFG["kaggle_dataset"])
    logger.info("Downloading %s from Kaggle", dataset)
    subprocess.run(
        ["kaggle", "datasets", "download", "-d", dataset, "-p", str(staging)],
        check=True,
    )
    downloaded = staging / archive_name
    if not downloaded.is_file():
        raise FileNotFoundError(f"Kaggle wrote no {archive_name} into {staging}")
    downloaded.rename(destination / archive_name)
    staging.rmdir()


class BaserBuilder(DatasetBuilder):
    """Prepare BASER for the classification recipe.

    `build()` resamples every recording to 16 kHz mono and writes one manifest per
    split (see :func:`assign_splits`).
    """

    def is_source_prepared(
        self,
        recipe_dir: str | Path,
        source_dir: str | Path | None = None,
        **_kwargs,
    ) -> bool:
        """Check whether the BASER zip is reachable."""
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
            RuntimeError: If the Kaggle CLI is missing.
        """
        recipe_root = Path(recipe_dir).resolve()
        if self.is_source_prepared(recipe_dir, source_dir):
            logger.info("BASER already present; skipping download")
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
