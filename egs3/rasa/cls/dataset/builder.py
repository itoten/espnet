"""Rasa dataset builder."""

from __future__ import annotations

import io
import json
import logging
import os
import random
import shutil
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from importlib import resources
from pathlib import Path
from typing import Iterator

from espnet3.components.data.dataset_builder import DatasetBuilder
from espnet3.utils.config_utils import load_config_with_defaults

logger = logging.getLogger(__name__)


def _load_builder_config() -> dict:
    config_resource = resources.files(__package__).joinpath("config.yaml")
    with resources.as_file(config_resource) as config_path:
        return load_config_with_defaults(str(config_path), resolve=False)["builder"]


_CFG = _load_builder_config()


def iter_source_candidates(
    recipe_root: Path, source_dir: str | Path | None = None
) -> Iterator[Path]:
    """Yield the directories that may hold the parquet files, in order.

    Args:
        recipe_root: Resolved recipe directory.
        source_dir: Explicit location, tried first when given.

    Yields:
        Path: Candidate download roots, most specific first.
    """
    if source_dir:
        yield Path(source_dir).expanduser()
    env_value = os.environ.get(str(_CFG["source_env_var"]))
    if env_value:
        yield Path(env_value).expanduser()
    yield recipe_root / _CFG["dataset_path"]


def _parquet_paths() -> list[str]:
    """Return the repository paths of every parquet file of the pinned revision."""
    paths = []
    for language, counts in _CFG["parquet_files"].items():
        for split, total in counts.items():
            paths.extend(
                f"{language}/{split}-{i:05d}-of-{int(total):05d}.parquet"
                for i in range(int(total))
            )
    return paths


def resolve_source_root(
    recipe_root: Path, source_dir: str | Path | None = None
) -> Path:
    """Return the first candidate holding every parquet file.

    Args:
        recipe_root: Resolved recipe directory.
        source_dir: Explicit location, tried first when given.

    Returns:
        Path: Directory holding the files under their repository paths
        (``<Language>/<split>-NNNNN-of-NNNNN.parquet``).

    Raises:
        FileNotFoundError: If no candidate holds every file.
    """
    checked = []
    for candidate in iter_source_candidates(recipe_root, source_dir):
        missing = [p for p in _parquet_paths() if not (candidate / p).is_file()]
        if not missing:
            return candidate
        checked.append(f"{candidate} ({len(missing)} missing, e.g. {missing[0]})")
    raise FileNotFoundError(
        "Rasa parquet files not found. Checked:\n  "
        + "\n  ".join(checked)
        + f"\nSet ${_CFG['source_env_var']} to a directory holding "
        "`<Language>/*.parquet` of the release, or let `prepare_source` download "
        "them from Hugging Face."
    )


def resolve_data_root(recipe_root: Path) -> Path:
    """Return the directory the converted audio and manifests are written into.

    Args:
        recipe_root: Resolved recipe directory.

    Returns:
        Path: ``$RASA_OUTPUT`` when set, else ``<recipe_dir>/data``.
    """
    env_value = os.environ.get(str(_CFG["output_env_var"]))
    if env_value:
        return Path(env_value).expanduser()
    return recipe_root / _CFG["data_path"]


def _hf_token() -> str | None:
    token = os.environ.get("HF_TOKEN")
    if token:
        return token
    token_file = Path.home() / ".cache" / "huggingface" / "token"
    if token_file.is_file():
        return token_file.read_text().strip() or None
    return None


def _consent_error() -> PermissionError:
    return PermissionError(
        f"Access to {_CFG['hf_repo']} was refused. Sign in to Hugging Face, open "
        f"https://huggingface.co/datasets/{_CFG['hf_repo']} and agree to share "
        "your username and email with the authors, then make the account's "
        "token available (`huggingface-cli login` or $HF_TOKEN)."
    )


def _hf_request(url: str, headers: dict | None = None):
    headers = dict(headers or {})
    token = _hf_token()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        return urllib.request.urlopen(
            urllib.request.Request(url, headers=headers), timeout=120
        )
    except urllib.error.HTTPError as err:
        if err.code in (401, 403):
            raise _consent_error() from err
        raise


def _list_parquet(language: str) -> list[tuple[str, int]]:
    """Return ``(path, size)`` of the parquet files of one language."""
    url = (
        f"https://huggingface.co/api/datasets/{_CFG['hf_repo']}/tree/"
        f"{_CFG['hf_revision']}/{language}?recursive=true"
    )
    with _hf_request(url) as response:
        entries = json.load(response)
    return sorted(
        (e["path"], int(e["size"])) for e in entries if e["path"].endswith(".parquet")
    )


def _fetch(job: tuple[str, int, str], attempts: int = 5) -> None:
    """Download one repository file, resuming a partial ``.part`` download."""
    path, size, download_root = job
    target = Path(download_root) / path
    if target.is_file():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(target.suffix + ".part")
    url = (
        f"https://huggingface.co/datasets/{_CFG['hf_repo']}/resolve/"
        f"{_CFG['hf_revision']}/{path}"
    )
    for _ in range(attempts):
        have = part.stat().st_size if part.is_file() else 0
        if have == size:
            break
        try:
            with _hf_request(url, {"Range": f"bytes={have}-"} if have else {}) as r:
                with part.open("ab" if have else "wb") as fh:
                    shutil.copyfileobj(r, fh, 1 << 20)
        except PermissionError:
            raise
        except OSError as err:
            logger.warning("Retrying %s: %s", path, err)
    if not part.is_file() or part.stat().st_size != size:
        raise ValueError(f"Incomplete download: {path}")
    part.rename(target)


def _convert_file(job: tuple[str, str, str]) -> int:
    """Write the utterances of one parquet file as 16 kHz wav.

    The rows are recorded in ``progress/<path>.tsv``, written last, so that a
    finished file is skipped on a re-run.

    Returns:
        int: Number of utterances in the file.
    """
    import pyarrow.parquet as pq
    import soundfile as sf
    import soxr

    path, source_root, data_root = job
    progress = Path(data_root) / _CFG["progress_subdir"] / (path + ".tsv")
    if progress.is_file():
        return sum(1 for _ in progress.open(encoding="utf-8"))
    parquet = Path(source_root) / path

    language = path.split("/", 1)[0]
    split = Path(path).name.split("-", 1)[0]
    wav_dir = Path(data_root) / _CFG["wav_subdir"] / language
    wav_dir.mkdir(parents=True, exist_ok=True)
    rate = int(_CFG["sampling_rate"])
    lines = []
    for batch in pq.ParquetFile(parquet).iter_batches(batch_size=64):
        for row in batch.to_pylist():
            data, source_rate = sf.read(
                io.BytesIO(row["audio"]["bytes"]), dtype="float32"
            )
            if data.ndim > 1:
                data = data.mean(axis=1)
            if source_rate != rate:
                data = soxr.resample(data, source_rate, rate)
            wav = wav_dir / f"{row['filename']}.wav"
            sf.write(wav.with_suffix(".part.wav"), data, rate, subtype="PCM_16")
            wav.with_suffix(".part.wav").replace(wav)
            lines.append(
                "\t".join(
                    [
                        f"rasa-{row['filename']}",
                        str(wav.resolve()),
                        row["style"],
                        language,
                        row["gender"],
                        split,
                        f"{len(data) / rate:.3f}",
                    ]
                )
            )
    progress.parent.mkdir(parents=True, exist_ok=True)
    part = progress.with_suffix(".tsv.part")
    part.write_text("\n".join(lines) + "\n", encoding="utf-8")
    part.replace(progress)
    return len(lines)


def _label(style: str) -> str:
    return style.strip().lower().replace(" ", "_")


def read_entries(data_root: Path) -> list[dict[str, str]]:
    """Read the progress files and assign each utterance to a split.

    Returns:
        list[dict[str, str]]: Keys ``utt_id``, ``wav``, ``label``, ``language``,
        ``gender`` and ``split``. The published ``test`` split is kept; a random
        ``valid_ratio`` of the published ``train`` utterances of each
        (language, gender, label) group becomes ``valid``.

    A filename that appears twice (same audio, different style) is left out
    in both places.
    """
    entries = []
    for path in sorted((data_root / _CFG["progress_subdir"]).glob("*/*.tsv")):
        for line in path.read_text(encoding="utf-8").splitlines():
            utt_id, wav, style, language, gender, split, _ = line.split("\t")
            entries.append(
                {
                    "utt_id": utt_id,
                    "wav": wav,
                    "label": _label(style),
                    "language": language,
                    "gender": gender,
                    "split": split,
                }
            )
    counts = Counter(e["utt_id"] for e in entries)
    clashing = {i for i, n in counts.items() if n > 1}
    if clashing:
        # A reused filename holds one recording under two texts and styles.
        logger.warning("Leaving out %d filenames used twice", len(clashing))
        entries = [e for e in entries if e["utt_id"] not in clashing]
    groups = defaultdict(list)
    for entry in entries:
        if entry["split"] == "train":
            groups[(entry["language"], entry["gender"], entry["label"])].append(entry)
    rng = random.Random(int(_CFG["split_seed"]))
    for key in sorted(groups):
        members = sorted(groups[key], key=lambda e: e["utt_id"])
        rng.shuffle(members)
        for entry in members[: round(len(members) * float(_CFG["valid_ratio"]))]:
            entry["split"] = "valid"
    if _CFG["exclude_duplicates"]:
        drop = {str(i) for i in _CFG["duplicate_ids"]}
        missing = drop - {e["utt_id"] for e in entries}
        if missing:
            raise ValueError(f"`duplicate_ids` not found: {sorted(missing)[:5]}")
        entries = [e for e in entries if e["utt_id"] not in drop]
    return entries


class RasaBuilder(DatasetBuilder):
    """Prepare Rasa for the classification recipe.

    `prepare_source` downloads the parquet files of the 22 languages (388 GB)
    and keeps them as published. `build()` reads the utterances straight from
    them, writes them as 16 kHz mono wav and writes one manifest per split.
    """

    def is_source_prepared(
        self,
        recipe_dir: str | Path,
        source_dir: str | Path | None = None,
        **_kwargs,
    ) -> bool:
        """Check whether every parquet file is reachable."""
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
        """Download the parquet files that are not there yet.

        Args:
            recipe_dir: Recipe directory, used to resolve relative locations.
            source_dir: Explicit location of the parquet files, tried before
                the environment variable and the recipe-local download
                directory.

        Raises:
            PermissionError: If the account has not agreed to the dataset's terms.
            FileNotFoundError: If a file is still missing afterwards.
        """
        recipe_root = Path(recipe_dir).resolve()
        if self.is_source_prepared(recipe_dir, source_dir):
            logger.info("Rasa already present; skipping download")
            return
        download_root = next(iter_source_candidates(recipe_root, source_dir))
        with ProcessPoolExecutor(int(_CFG["download_workers"])) as pool:
            for language in _CFG["parquet_files"]:
                jobs = [
                    (path, size, str(download_root))
                    for path, size in _list_parquet(language)
                ]
                list(pool.map(_fetch, jobs))
                logger.info("%s: %d file(s)", language, len(jobs))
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
        """Convert the utterances and write one TSV manifest per split.

        The parquet files are converted by ``num_workers`` processes; each
        finished file is recorded in ``progress/<path>.tsv`` and skipped on a
        re-run.

        Args:
            recipe_dir: Recipe directory, used to resolve relative locations.
            source_dir: Explicit location of the parquet files.

        Raises:
            FileNotFoundError: If a parquet file cannot be found.
        """
        recipe_root = Path(recipe_dir).resolve()
        source_root = resolve_source_root(recipe_root, source_dir)
        data_root = resolve_data_root(recipe_root)
        jobs = [(path, str(source_root), str(data_root)) for path in _parquet_paths()]
        with ProcessPoolExecutor(int(_CFG["num_workers"])) as pool:
            count = sum(pool.map(_convert_file, jobs))
        logger.info("Converted %d utterance(s) in %d file(s)", count, len(jobs))
        rows: dict[str, list[tuple[str, str, str]]] = {
            split: [] for split in _CFG["manifest_paths"]
        }
        for entry in read_entries(data_root):
            rows[entry["split"]].append((entry["utt_id"], entry["wav"], entry["label"]))
        for split, relpath in _CFG["manifest_paths"].items():
            manifest = data_root / str(relpath)
            manifest.parent.mkdir(parents=True, exist_ok=True)
            part = manifest.with_suffix(manifest.suffix + ".part")
            with part.open("w", encoding="utf-8") as fh:
                for utt_id, wav, label in sorted(rows[split]):
                    fh.write(f"{utt_id}\t{wav}\t{label}\n")
            part.replace(manifest)
            logger.info("%s: wrote %d entries to %s", split, len(rows[split]), manifest)
