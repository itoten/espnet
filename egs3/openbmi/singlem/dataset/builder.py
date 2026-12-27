"""Cut every OpenBMI recording into single-channel pieces for SingLEM.

The files are those of the OpenBMI classification recipe and are kept and
downloaded by its :class:`OpenBMISourceBuilder`; this module only adds the
``build`` of the pretraining pieces (see ``dataset/config.yaml``).
"""

from __future__ import annotations

import hashlib
import logging
from concurrent.futures import ProcessPoolExecutor
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np

from egs3.openbmi.eegcls.dataset.source import (
    OpenBMISourceBuilder,
    assign_split,
    read_file_list,
    resolve_archives_root,
    resolve_blob_dir,
    resolve_data_root,
)
from espnet3.components.data.omniio_dataset import dump_blob, is_blob_dumped
from espnet3.systems.singlem.src.preprocess import cut_clean_pieces, preprocess_signal
from espnet3.utils.config_utils import load_config_with_defaults

logger = logging.getLogger(__name__)

PHASES = ("train", "test")


def load_config() -> dict:
    """Return this package's ``config.yaml`` as a plain dict."""
    config_resource = resources.files(__package__).joinpath("config.yaml")
    with resources.as_file(config_resource) as config_path:
        return load_config_with_defaults(str(config_path), resolve=False)


_CFG = load_config()["builder"]


def make_piece_id(
    subject: int, session: int, task: str, phase: str, part: str, ch: int, start: int
) -> str:
    """Return the id of a piece, e.g. ``s07_sess2_MI_test_x_ch05_0012544``."""
    return f"s{subject:02d}_sess{session}_{task}_{phase}_{part}_ch{ch:02d}_{start:07d}"


def parse_relpath(relpath: str) -> tuple[int, int, str]:
    """Return subject, session and task of ``session1/s7/sess01_subj07_EEG_MI.mat``."""
    name = Path(relpath).stem
    session_part, subject_part, _, task = name.split("_")
    return int(subject_part[4:]), int(session_part[4:]), task


def read_file_pieces(args: tuple[str, dict]) -> dict[str, Any]:
    """Read one task file and return its pieces, rows and statistics.

    Args:
        args: ``(path, cfg)``; a tuple so that a process pool can map it.

    Returns:
        dict: ``pieces`` (list of float32 arrays, scaled), ``rows`` (one
        dict per piece), ``channels`` (names), and counters ``samples``
        (128 Hz samples read, all channels), ``kept`` (samples in pieces,
        each counted once although consecutive pieces overlap),
        ``median_abs_uv`` (median absolute value of the raw recordings) and
        ``skipped_parts`` (resting periods that repeat one already read).
    """
    from scipy.io import loadmat

    path, cfg = args
    subject, session, task = parse_relpath(path)
    scale = np.float32(cfg["scale"])
    parts = list(cfg["parts"])

    pieces, rows, seen = [], [], set()
    channels = None
    samples = kept = skipped = 0
    medians = []
    structs = [f"EEG_{task}_{phase}" for phase in PHASES]
    data = loadmat(path, variable_names=structs)
    for phase, struct_name in zip(PHASES, structs):
        struct = data[struct_name][0, 0]
        rate = int(np.asarray(struct["fs"]).item())
        names = [str(np.asarray(name).item()) for name in np.ravel(struct["chan"])]
        if channels is None:
            channels = names
        elif names != channels:
            raise ValueError(f"{path}: {struct_name} has other channels")
        for part in parts:
            raw = np.asarray(struct[part], dtype=np.float64)
            if raw.ndim != 2 or raw.shape[1] != len(names):
                raise ValueError(
                    f"{path}: {struct_name}.{part} has shape {raw.shape}, "
                    f"not (time, {len(names)})"
                )
            digest = hashlib.sha1(raw.tobytes()).hexdigest()
            if digest in seen:
                skipped += 1
                continue
            seen.add(digest)
            medians.append(float(np.median(np.abs(raw))))
            signal = preprocess_signal(raw.T, rate, cfg["line_freq_hz"], cfg)
            samples += signal.size
            for ch in range(len(signal)):
                covered = 0
                for start, n_tokens, values in cut_clean_pieces(signal[ch], cfg):
                    pieces.append(values.astype(np.float32) * scale)
                    rows.append(
                        {
                            "id": make_piece_id(
                                subject, session, task, phase, part, ch, start
                            ),
                            "subject": subject,
                            "session": session,
                            "task": task,
                            "phase": phase,
                            "part": part,
                            "channel": names[ch],
                            "start": start,
                            "n_tokens": n_tokens,
                        }
                    )
                    # Pieces of a segment overlap: count each sample once.
                    kept += start + len(values) - max(start, covered)
                    covered = start + len(values)
    return {
        "pieces": pieces,
        "rows": rows,
        "channels": channels,
        "samples": samples,
        "kept": kept,
        "median_abs_uv": float(np.median(medians)) if medians else float("nan"),
        "skipped_parts": skipped,
    }


class OpenBMISingLEMBuilder(OpenBMISourceBuilder):
    """Prepare OpenBMI as single-channel token pieces for SingLEM pretraining.

    ``prepare_source`` and ``is_source_prepared`` come from the
    classification recipe and cover every task file. ``build`` writes one
    omniio blob of pieces, a table of where each piece comes from
    (``pieces.parquet``), and one manifest per split.

    Examples:
        >>> OpenBMISingLEMBuilder().is_built(recipe_dir="/nonexistent")
        False
    """

    cfg = _CFG
    file_suffix = _CFG["file_suffix"]

    def list_mat_files(self) -> list[str]:
        """Return the paths of the task files, relative to ``ARCHIVES/``."""
        return [
            source.relpath
            for source in read_file_list(self.file_suffix)
            if source.relpath.endswith(".mat")
        ]

    def is_built(self, recipe_dir: str | Path, **_kwargs) -> bool:
        """Return whether the blob, its table and every manifest exist."""
        data_root = resolve_data_root(Path(recipe_dir).resolve())
        blob_dir = resolve_blob_dir(data_root, self.cfg["blob_subset"])
        manifests = self.cfg["manifest_paths"]
        return (
            is_blob_dumped(blob_dir)
            and (blob_dir / "pieces.parquet").is_file()
            and all((data_root / manifests[split]).is_file() for split in manifests)
        )

    def build(
        self,
        recipe_dir: str | Path,
        source_dir: str | Path | None = None,
        num_workers: int | None = None,
        subjects: list[int] | None = None,
        **_kwargs,
    ) -> None:
        """Preprocess every recording and write the pieces.

        Args:
            recipe_dir: Recipe directory.
            source_dir: Corpus directory, else ``$OPENBMI``.
            num_workers: Processes that read the files; defaults to
                ``build_workers`` of the config.
            subjects: Only these subjects, for a quick check; ``None`` takes
                all 54.

        Raises:
            FileNotFoundError: If a task file is missing.
            ValueError: If the files disagree on channels.
        """
        import pyarrow as pa
        import pyarrow.parquet as pq

        cfg = self.cfg
        archives_root = resolve_archives_root(source_dir)
        relpaths = self.list_mat_files()
        if subjects is not None:
            wanted = {int(s) for s in subjects}
            relpaths = [p for p in relpaths if parse_relpath(p)[0] in wanted]
        missing = [p for p in relpaths if not (archives_root / p).is_file()]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} file(s) absent under {archives_root}, starting "
                f"with {missing[0]}. Run `prepare_source` or fix $OPENBMI."
            )

        workers = int(cfg["build_workers"] if num_workers is None else num_workers)
        jobs = [(str(archives_root / p), cfg) for p in relpaths]
        pieces, rows = [], []
        channels = None
        samples = kept = skipped = 0
        with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
            for done, (relpath, result) in enumerate(
                zip(relpaths, pool.map(read_file_pieces, jobs)), start=1
            ):
                if channels is None:
                    channels = result["channels"]
                elif result["channels"] != channels:
                    raise ValueError(f"{relpath} has other channels")
                pieces.extend(result["pieces"])
                rows.extend(result["rows"])
                samples += result["samples"]
                kept += result["kept"]
                skipped += result["skipped_parts"]
                logger.info(
                    "%d/%d %s: %d pieces, median |raw| %.2f uV, %d repeated "
                    "part(s) skipped",
                    done,
                    len(jobs),
                    relpath,
                    len(result["pieces"]),
                    result["median_abs_uv"],
                    result["skipped_parts"],
                )
        rate = int(cfg["sample_rate"])
        logger.info(
            "%d pieces (%.1f channel-hours) from %.1f channel-hours at %d Hz: "
            "%.1f%% kept; %d repeated part(s) skipped",
            len(pieces),
            kept / rate / 3600,
            samples / rate / 3600,
            rate,
            100.0 * kept / max(samples, 1),
            skipped,
        )

        data_root = resolve_data_root(Path(recipe_dir).resolve())
        blob_dir = resolve_blob_dir(data_root, cfg["blob_subset"])
        blob_dir.mkdir(parents=True, exist_ok=True)
        dump_blob(
            blob_dir,
            "audio",
            # (time, channels) with one channel, as the classification recipe stores.
            [(values.reshape(-1, 1), rate) for values in pieces],
            [row["id"] for row in rows],
            num_workers=max(1, workers),
            target_format="wav",
            target_bit_depth=int(cfg["bit_depth"]),
        )
        table = {name: [row[name] for row in rows] for name in rows[0]}
        part = blob_dir / "pieces.parquet.part"
        pq.write_table(pa.table(table), part)
        part.replace(blob_dir / "pieces.parquet")

        valid_every = int(cfg["valid_every"])
        entries = {"train": [], "valid": []}
        valid_seen = 0
        for row in sorted(rows, key=lambda r: r["id"]):
            if assign_split(int(row["subject"])) == "valid":
                if valid_seen % valid_every == 0:
                    entries["valid"].append(row)
                valid_seen += 1
            else:
                entries["train"].append(row)
        for split, relpath in cfg["manifest_paths"].items():
            manifest = data_root / relpath
            manifest.parent.mkdir(parents=True, exist_ok=True)
            tmp = manifest.with_suffix(manifest.suffix + ".part")
            with tmp.open("w", encoding="utf-8") as fh:
                for row in entries[split]:
                    fh.write(f"{row['id']}\t{row['subject']}\t{row['n_tokens']}\n")
            tmp.replace(manifest)
            logger.info(
                "%s: wrote %d pieces to %s", split, len(entries[split]), manifest
            )
