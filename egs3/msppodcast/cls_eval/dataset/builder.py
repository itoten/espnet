"""MSP-Podcast evaluation builder (Test1 and Test2, seven classes).

Reads `labels_consensus.csv` and the `Audios/` tree, keeps the rows of the
`Test1` and `Test2` partitions whose consensus class is one of the seven
basic emotions (see `dataset/config.yaml`), resamples their audio to 16 kHz
mono and writes one manifest per partition and the token list.
"""

from __future__ import annotations

import csv
import logging
import os
import shutil
import subprocess
from importlib import resources
from pathlib import Path

from espnet3.components.data.dataset_builder import DatasetBuilder
from espnet3.utils.config_utils import load_config_with_defaults

logger = logging.getLogger(__name__)


def _load_builder_config() -> dict:
    config_resource = resources.files(__package__).joinpath("config.yaml")
    with resources.as_file(config_resource) as config_path:
        return load_config_with_defaults(str(config_path), resolve=False)["builder"]


_CFG = _load_builder_config()
_EMOTION_CODES = {str(k): str(v) for k, v in _CFG["emotion_codes"].items()}
_DROP_CODES = {str(c) for c in _CFG["drop_codes"]}
_SPLIT_MAP = {str(k): str(v) for k, v in _CFG["split_map"].items()}


def resolve_source_root(source_dir: str | Path | None = None) -> Path:
    """Return the corpus root holding both the audio and the label table.

    Raises:
        FileNotFoundError: If neither ``source_dir`` nor ``$MSPPODCAST``
            holds the corpus.
    """
    candidates = [source_dir, os.environ.get(str(_CFG["source_env_var"]))]
    checked = []
    for candidate in candidates:
        if not candidate:
            continue
        root = Path(candidate).expanduser()
        audio = root / str(_CFG["audio_subdir"])
        labels = root / str(_CFG["labels_csv"])
        if audio.is_dir() and labels.is_file():
            return root
        checked.append(str(root))
    raise FileNotFoundError(
        "MSP-Podcast not found"
        + (f" (checked: {', '.join(checked)})" if checked else "")
        + f". Set ${_CFG['source_env_var']} to the directory holding "
        f"{_CFG['audio_subdir']}/ and {_CFG['labels_csv']}. The corpus is "
        f"available from the MSP lab: {_CFG['request_url']}"
    )


def resolve_data_root(recipe_root: Path) -> Path:
    """Return ``$MSPPODCAST_EVAL_OUTPUT``, else ``<recipe_dir>/data``."""
    env_value = os.environ.get(str(_CFG["output_env_var"]))
    if env_value:
        return Path(env_value).expanduser()
    return recipe_root / str(_CFG["data_path"])


def manifest_path(data_root: Path, split: str) -> Path:
    """Return the manifest of one split (``test1`` or ``test2``)."""
    return data_root / str(_CFG["manifest_subdir"]) / f"{split}.tsv"


def read_entries(source_root: Path) -> list[dict[str, str]]:
    """Read the rows of the configured splits and classes.

    Returns:
        list[dict[str, str]]: Keys ``utt_id``, ``source``, ``label``, ``split``.

    Raises:
        ValueError: If a row carries an emotion code that is neither kept nor
            listed for dropping.
        FileNotFoundError: If more than ``max_missing_audio`` recordings named
            in the table are absent.
    """
    audio_dir = source_root / str(_CFG["audio_subdir"])
    wanted = {v: k for k, v in _SPLIT_MAP.items()}
    entries = []
    dropped: dict[tuple[str, str], int] = {}
    with (source_root / str(_CFG["labels_csv"])).open(
        "r", encoding="utf-8", newline=""
    ) as fh:
        for row in csv.DictReader(fh):
            split = wanted.get(row["Split_Set"].strip())
            if split is None:
                continue
            code = row["EmoClass"].strip()
            if code in _DROP_CODES:
                dropped[(split, code)] = dropped.get((split, code), 0) + 1
                continue
            if code not in _EMOTION_CODES:
                raise ValueError(
                    f"Unknown emotion code {code!r} for {row['FileName']}. "
                    f"Kept: {sorted(_EMOTION_CODES)}; dropped: {sorted(_DROP_CODES)}"
                )
            name = row["FileName"].strip()
            entries.append(
                {
                    "utt_id": f"msppodcast-{Path(name).stem}",
                    "source": str(audio_dir / name),
                    "label": _EMOTION_CODES[code],
                    "split": split,
                }
            )
    for (split, code), n in sorted(dropped.items()):
        logger.info("%s: not scored: %d row(s) with code %s", split, n, code)

    missing = [e for e in entries if not Path(e["source"]).is_file()]
    allowed = int(_CFG["max_missing_audio"])
    if len(missing) > allowed:
        raise FileNotFoundError(
            f"{len(missing)} recording(s) named in the table are absent under "
            f"{audio_dir}, starting with {Path(missing[0]['source']).name}."
        )
    if missing:
        logger.warning(
            "Skipped %d recording(s) without audio: %s",
            len(missing),
            ", ".join(sorted(Path(e["source"]).name for e in missing)),
        )
        gone = {e["utt_id"] for e in missing}
        entries = [e for e in entries if e["utt_id"] not in gone]
    return entries


class MSPPodcastEvalBuilder(DatasetBuilder):
    """Prepare MSP-Podcast Test1/Test2 (seven classes) for scoring."""

    def is_source_prepared(self, source_dir=None, **_kwargs) -> bool:
        """Check whether the corpus is reachable."""
        try:
            resolve_source_root(source_dir)
        except FileNotFoundError:
            return False
        return True

    def prepare_source(self, source_dir=None, **_kwargs) -> None:
        """Check that the hand-placed corpus is there; never download."""
        resolve_source_root(source_dir)

    def is_built(self, recipe_dir: str | Path, **_kwargs) -> bool:
        """Check whether the manifests and the token list exist."""
        data_root = resolve_data_root(Path(recipe_dir).resolve())
        paths = [manifest_path(data_root, s) for s in _SPLIT_MAP]
        paths.append(data_root / "token_list")
        return all(p.is_file() for p in paths)

    def build(self, recipe_dir: str | Path, source_dir=None, **_kwargs) -> None:
        """Resample the recordings and write the manifests and token list.

        Raises:
            FileNotFoundError: If the corpus or ``ffmpeg`` cannot be found.
            subprocess.CalledProcessError: If a resample fails.
        """
        source_root = resolve_source_root(source_dir)
        data_root = resolve_data_root(Path(recipe_dir).resolve())
        wav_dir = data_root / str(_CFG["wav_subdir"])
        wav_dir.mkdir(parents=True, exist_ok=True)
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise FileNotFoundError("ffmpeg is required to resample the audio")

        entries = read_entries(source_root)
        rows: dict[str, list[tuple[str, str, str]]] = {s: [] for s in _SPLIT_MAP}
        for done, entry in enumerate(entries, 1):
            wav = wav_dir / f"{entry['utt_id']}.wav"
            if not wav.is_file():
                part = wav.with_suffix(".wav.part")
                subprocess.run(
                    [
                        ffmpeg,
                        "-i",
                        entry["source"],
                        "-ac",
                        "1",
                        "-ar",
                        str(_CFG["sampling_rate"]),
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
            rows[entry["split"]].append(
                (entry["utt_id"], str(wav.resolve()), entry["label"])
            )
            if done % 10000 == 0:
                logger.info("Prepared %d/%d recordings", done, len(entries))

        for split, split_rows in rows.items():
            path = manifest_path(data_root, split)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", encoding="utf-8") as fh:
                for utt_id, wav, label in sorted(split_rows):
                    fh.write(f"{utt_id}\t{wav}\t{label}\n")
            counts: dict[str, int] = {}
            for _u, _w, label in split_rows:
                counts[label] = counts.get(label, 0) + 1
            logger.info(
                "%s: %d recording(s) (%s) -> %s",
                split,
                len(split_rows),
                ", ".join(f"{k}={v}" for k, v in sorted(counts.items())),
                path,
            )
        (data_root / "token_list").write_text(
            "".join(f"{t}\n" for t in _CFG["token_list"]), encoding="utf-8"
        )
