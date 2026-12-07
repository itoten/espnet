"""USC-EMO-MRI dataset builder (Zenodo archive, speaker-held-out split)."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from importlib import resources
from pathlib import Path
from random import Random
from typing import Callable, Iterator

import numpy as np
import soundfile as sf
import yaml

from espnet3.components.data.dataset_builder import DatasetBuilder
from espnet3.utils.archive_utils import (
    iter_archive_members,
    list_archive_members,
    read_archive_member,
)
from espnet3.utils.config_utils import load_config_with_defaults
from espnet3.utils.download_utils import download_url

logger = logging.getLogger(__name__)

UTT_ID_RE = re.compile(r"_\d{3}$")


def _load_builder_config() -> dict:
    config_resource = resources.files(__package__).joinpath("config.yaml")
    with resources.as_file(config_resource) as config_path:
        return load_config_with_defaults(str(config_path), resolve=False)["builder"]


_CFG = _load_builder_config()
_EMOTION_MAP = {str(k): str(v) for k, v in _CFG["emotion_map"].items()}


def iter_source_candidates(
    recipe_root: Path, source_dir: str | Path | None = None
) -> Iterator[Path]:
    """Yield the directories that may hold the USC-EMO-MRI archive, in order.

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
        "USC-EMO-MRI archive not found. Checked:\n  "
        + "\n  ".join(checked)
        + f"\nSet ${_CFG['source_env_var']} to the directory holding "
        f"{archive_name}, or let `prepare_source` download it from Zenodo."
    )


def resolve_data_root(recipe_root: Path) -> Path:
    """Return the directory the converted audio and manifests are written into.

    Args:
        recipe_root: Resolved recipe directory.

    Returns:
        Path: ``$USC_EMO_MRI_OUTPUT`` when set, else ``<recipe_dir>/data``.
    """
    env_value = os.environ.get(str(_CFG["output_env_var"]))
    if env_value:
        return Path(env_value).expanduser()
    return recipe_root / _CFG["data_path"]


def _verify_md5(archive: Path) -> None:
    """Check the archive against the checksum the Zenodo record lists.

    Raises:
        ValueError: If the MD5 checksum does not match.
    """
    md5 = hashlib.md5()
    with archive.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            md5.update(chunk)
    if md5.hexdigest() != str(_CFG["archive_md5"]):
        raise ValueError(f"MD5 mismatch for {archive.name}: {md5.hexdigest()}")


def _download_source(destination: Path) -> None:
    """Fetch and verify the archive, keeping it as published.

    Args:
        destination: Directory to store the archive in.

    Raises:
        urllib.error.URLError: If the download fails.
        ValueError: If the MD5 checksum does not match.
    """
    destination.mkdir(parents=True, exist_ok=True)
    archive_name = str(_CFG["archive_name"])

    archive_path = destination / archive_name
    part = archive_path.with_suffix(archive_path.suffix + ".part")
    download_url(str(_CFG["archive_url"]), part, logger=logger)
    _verify_md5(part)
    part.rename(archive_path)


def _read_table(archive: Path, member: str) -> list[list[str]]:
    """Return the tab-separated rows of ``member`` without the header line."""
    lines = read_archive_member(archive, member).decode("utf-8").splitlines()
    return [line.split("\t") for line in lines[1:] if line.strip()]


def read_entries(archive: Path) -> list[dict]:
    """Collect the labelled utterances of every speaker.

    Utterances with no ``meta`` row (no label) or with an emotion ID outside
    ``emotion_map`` are dropped and counted in the log.

    Args:
        archive: Corpus archive.

    Returns:
        list[dict]: Keys ``utt_id``, ``speaker``, ``avi`` (member name),
        ``start``, ``end`` and ``label``.

    Raises:
        ValueError: If an utterance id repeats or its AVI file is missing.
        FileNotFoundError: If the archive holds fewer than ``expected_avi`` AVI
            files, or no utterance is found.
    """
    members = [
        name
        for name in list_archive_members(archive)
        if not name.startswith("__MACOSX/")
    ]
    n_avi = sum(1 for name in members if name.endswith(".avi"))
    if n_avi < int(_CFG["expected_avi"]):
        raise FileNotFoundError(
            f"{archive} holds {n_avi} AVI file(s); expected {_CFG['expected_avi']}. "
            "Download it again."
        )
    member_set = set(members)
    label_dirs = sorted(
        {
            Path(name).parent
            for name in members
            if Path(name).parent.name == "labels"
            and Path(name).name in ("meta", "utt_time_stamp")
        }
    )
    entries = []
    dropped: Counter = Counter()
    for label_dir in label_dirs:
        speaker = label_dir.parent.name
        emotion_of = {
            row[0]: row[1]
            for row in _read_table(archive, (label_dir / "meta").as_posix())
        }
        for row in _read_table(archive, (label_dir / "utt_time_stamp").as_posix()):
            # One speaker's file has the id and AVI-name columns swapped.
            utt, base = (
                (row[0], row[1]) if UTT_ID_RE.search(row[0]) else (row[1], row[0])
            )
            if utt not in emotion_of:
                dropped["no label"] += 1
                continue
            if emotion_of[utt] not in _EMOTION_MAP:
                dropped[f"emotion ID {emotion_of[utt]}"] += 1
                continue
            avi = (label_dir.parent / "avi" / f"{base}_withaudio.avi").as_posix()
            if avi not in member_set:
                raise ValueError(f"AVI file missing for {utt}: {avi}")
            entries.append(
                {
                    "utt_id": f"usc-emo-mri-{speaker}-{utt}",
                    "speaker": speaker,
                    "avi": avi,
                    "start": row[2],
                    "end": row[3],
                    "label": _EMOTION_MAP[emotion_of[utt]],
                }
            )
    if dropped:
        logger.warning("Dropped utterances: %s", dict(dropped))
    if not entries:
        raise FileNotFoundError(f"No USC-EMO-MRI utterance in {archive}")
    names = Counter(e["utt_id"] for e in entries)
    duplicated = [name for name, n in names.items() if n > 1]
    if duplicated:
        raise ValueError(f"Utterance ids are not unique, e.g. {duplicated[:3]}")
    logger.info(
        "Read %d utterance(s) from %d speaker(s)",
        len(entries),
        len({e["speaker"] for e in entries}),
    )
    return entries


def assign_splits(entries: list[dict]) -> dict[str, str]:
    """Hold out whole speakers: ``n_test_speakers``, ``n_valid_speakers``, rest train.

    Speakers are shuffled with ``split_seed``, so every split has speakers the
    others never see.

    Args:
        entries: Rows from :func:`read_entries`.

    Returns:
        dict[str, str]: Utterance id to split name.

    Raises:
        ValueError: If fewer speakers exist than the two held-out splits need
            plus one for training.
    """
    n_test = int(_CFG["n_test_speakers"])
    n_valid = int(_CFG["n_valid_speakers"])
    speakers = sorted({e["speaker"] for e in entries})
    if len(speakers) < n_test + n_valid + 1:
        raise ValueError(f"Only {len(speakers)} speakers for {n_test}+{n_valid}+train")
    Random(int(_CFG["split_seed"])).shuffle(speakers)
    split_of = {s: "test" for s in speakers[:n_test]}
    split_of.update({s: "valid" for s in speakers[n_test : n_test + n_valid]})
    return {
        e["utt_id"]: split_of.get(e["speaker"], "train")
        for e in sorted(entries, key=lambda e: e["utt_id"])
    }


def load_enhancer(model_tag: str, enhanced_weight: float) -> Callable:
    """Return a function that reduces the reverberation of a waveform.

    The pretrained ESPnet enhancement model ``model_tag`` is applied, and its
    output (scaled to the input level) is mixed with the input as
    ``enhanced_weight * enhanced + (1 - enhanced_weight) * input``, since the
    model output alone sounded choppy.

    Args:
        model_tag: Hugging Face id of an ESPnet enhancement model.
        enhanced_weight: Share of the enhanced signal in the mix, 0 to 1.

    Returns:
        Callable: Maps ``(waveform, sampling_rate)`` to the processed waveform.
    """
    import torch
    from huggingface_hub import snapshot_download

    from espnet2.bin.enh_inference import SeparateSpeech

    root = Path(snapshot_download(model_tag))
    (config_path,) = root.glob("exp/*/config.yaml")
    model_file = max(root.glob("exp/*/*.pth"), key=lambda p: p.stat().st_size)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    # Training losses are not used at inference and need extra packages.
    config["criterions"] = None
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with tempfile.TemporaryDirectory() as tmp:
        patched = Path(tmp) / "config.yaml"
        patched.write_text(yaml.safe_dump(config), encoding="utf-8")
        model = SeparateSpeech(
            train_config=str(patched),
            model_file=str(model_file),
            device=device,
            normalize_output_wav=True,
        )
    logger.info("Enhancement model %s (%s) on %s", model_tag, model_file.name, device)

    def enhance(wave: np.ndarray, sampling_rate: int) -> np.ndarray:
        with torch.no_grad():
            enhanced = np.asarray(model(wave[None, :], fs=sampling_rate)[0]).reshape(-1)
        energy = float(enhanced @ enhanced)
        if energy > 0:
            enhanced = enhanced * float(wave @ enhanced) / energy
        mixed = enhanced_weight * enhanced + (1.0 - enhanced_weight) * wave
        return np.clip(mixed, -1.0, 1.0)

    return enhance


class UscEmoMriBuilder(DatasetBuilder):
    """Prepare USC-EMO-MRI for the classification recipe.

    `build()` cuts every labelled utterance out of its AVI as 16 kHz mono
    audio, optionally reduces its reverberation (see :func:`load_enhancer`) and
    writes one manifest per split, drawn as a speaker-held-out split (see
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

        The archive is kept as published; `build()` reads the AVI and label
        files from it without extracting it.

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
            logger.info("USC-EMO-MRI already present; skipping download")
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
        """Cut, resample and enhance the utterances; write one manifest per split.

        Args:
            recipe_dir: Recipe directory, used to resolve relative locations.
            source_dir: Explicit corpus location.

        Raises:
            FileNotFoundError: If the corpus or ``ffmpeg`` cannot be found.
            subprocess.CalledProcessError: If a conversion fails.
        """
        recipe_root = Path(recipe_dir).resolve()
        archive = resolve_source_archive(recipe_root, source_dir)
        data_root = resolve_data_root(recipe_root)

        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise FileNotFoundError("ffmpeg is required to extract the audio")

        wav_dir = data_root / str(_CFG["wav_subdir"])
        wav_dir.mkdir(parents=True, exist_ok=True)
        sampling_rate = str(_CFG["sampling_rate"])
        enhancement = _CFG["enhancement"]
        use_enhancement = bool(enhancement["enabled"])
        enhance = None

        _verify_md5(archive)
        entries = read_entries(archive)
        assignment = assign_splits(entries)

        by_avi: dict[str, list[dict]] = {}
        for entry in entries:
            if not (wav_dir / f"{entry['utt_id']}.wav").is_file():
                by_avi.setdefault(entry["avi"], []).append(entry)
        logger.info(
            "Converting %d utterance(s) from %d AVI file(s) in %s",
            sum(len(v) for v in by_avi.values()),
            len(by_avi),
            archive.name,
        )
        for avi, data in iter_archive_members(archive, by_avi):
            # ffmpeg seeks inside the AVI, so each one is written to a
            # temporary file, removed once its utterances are cut.
            with tempfile.NamedTemporaryFile(suffix=".avi", dir=wav_dir) as source:
                source.write(data)
                source.flush()
                for entry in by_avi[avi]:
                    wav = wav_dir / f"{entry['utt_id']}.wav"
                    part = wav.with_suffix(wav.suffix + ".part")
                    subprocess.run(
                        [
                            ffmpeg,
                            "-i",
                            source.name,
                            "-ss",
                            entry["start"],
                            "-to",
                            entry["end"],
                            "-vn",
                            "-ac",
                            "1",
                            "-ar",
                            sampling_rate,
                            "-f",
                            "wav",
                            "-c:a",
                            "pcm_f32le" if use_enhancement else "pcm_s16le",
                            "-y",
                            "-hide_banner",
                            "-loglevel",
                            "error",
                            str(part),
                        ],
                        check=True,
                    )
                    if use_enhancement:
                        if enhance is None:
                            enhance = load_enhancer(
                                str(enhancement["model_tag"]),
                                float(enhancement["enhanced_weight"]),
                            )
                        wave, rate = sf.read(part, dtype="float32")
                        sf.write(
                            part,
                            enhance(wave, rate),
                            rate,
                            subtype="PCM_16",
                            format="WAV",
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
