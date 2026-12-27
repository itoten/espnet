"""Builder and dataset for SingLEM pretraining on a BIDS EEG dataset.

A recipe subclasses :class:`BidsSingLEMBuilder` and
:class:`BidsSingLEMDataset` with its own ``config.yaml``; everything else is
shared. The published tree is read in place and never written to.

``config.yaml`` holds:

- ``corpus``: name used for the outputs.
- ``openneuro_id``: accession, named when the data is missing.
- ``source_env_var`` / ``output_env_var``: variables giving the corpus
  directory (the one holding ``ARCHIVES/``) and the output directory.
- ``file_glob``: the recordings, relative to ``ARCHIVES/``.
- ``line_freq_hz``: mains frequency where the data was recorded.
- ``channel_groups``: lists of EEG channel names, for a dataset whose
  ``channels.tsv`` types other signals as EEG; a recording's channels are
  those of the one group it holds. Without it the
  channels typed ``EEG`` in each recording's ``channels.tsv`` are taken.
- ``person_column``: column of ``participants.tsv`` naming the person, for a
  dataset where one person has several participant ids; else empty.
"""

from __future__ import annotations

import csv
import logging
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from espnet3.components.data.dataset_builder import DatasetBuilder
from espnet3.components.data.omniio_dataset import (
    OmniIODataset,
    dump_blob,
    is_blob_dumped,
)
from espnet3.contract import Field
from espnet3.systems.singlem.src.preprocess import (
    DEFAULT_SETTINGS,
    cut_clean_pieces,
    draw_sequence,
    preprocess_signal,
)

__all__ = ["BidsSingLEMBuilder", "BidsSingLEMDataset"]

logger = logging.getLogger(__name__)

SPLITS = ("train", "valid")
# One person in VALID_PERSON_EVERY is held out for validation, and one in
# VALID_PIECE_EVERY of their pieces is kept, so validation stays short.
VALID_PERSON_EVERY = 20
VALID_PIECE_EVERY = 20
# A recording whose value does not change at all for this long carries no
# signal (device off, padding); the amplitude threshold does not catch it.
FLAT_SECONDS = 1.0
# Recordings whose pieces are held in memory before they are written.
FILES_PER_WRITE = 200
COLUMNS = ("id", "person", "recording", "channel", "start", "n_tokens")


def read_table(path: Path) -> list[dict[str, str]]:
    """Return the rows of a BIDS ``.tsv`` file."""
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def select_channels(
    names: Sequence[str], table: Sequence[Mapping[str, str]], wanted: Sequence[str]
) -> list[int]:
    """Return the indices of the EEG channels of a recording.

    Names are compared without case, because some headers and tables differ
    in it (``Cpz`` and ``CPz``).

    Args:
        names: Channel names of the signal file.
        table: Rows of its ``channels.tsv``.
        wanted: Channels to take; empty takes the rows of type ``EEG``.

    Raises:
        ValueError: If a channel to take is not in the signal file.

    Examples:
        >>> rows = [{"name": "CPz", "type": "EEG"}, {"name": "HR", "type": "ECG"}]
        >>> select_channels(["HR", "Cpz"], rows, [])
        [1]
    """
    wanted = list(wanted) or [r["name"] for r in table if r["type"].upper() == "EEG"]
    index = {name.lower(): i for i, name in enumerate(names)}
    missing = [name for name in wanted if name.lower() not in index]
    if missing or not wanted:
        raise ValueError(f"EEG channels {missing or wanted} not among {list(names)}")
    return [index[name.lower()] for name in wanted]


def find_flat_runs(channel: np.ndarray, min_samples: int) -> list[tuple[int, int]]:
    """Return ``(start, end)`` of the runs of at least ``min_samples`` equal values.

    Examples:
        >>> find_flat_runs(np.array([1, 2, 2, 2, 3, 3]), 3)
        [(1, 4)]
    """
    same = np.concatenate(([0], (np.diff(channel) == 0).astype(np.int8), [0]))
    edges = np.diff(same)
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return [
        (int(s), int(e) + 1) for s, e in zip(starts, ends) if e + 1 - s >= min_samples
    ]


def read_recording(path: Path):
    """Return ``mne``'s reader result for a ``.edf``, ``.set`` or ``.vhdr`` file."""
    import mne

    readers = {
        ".edf": mne.io.read_raw_edf,
        ".set": mne.io.read_raw_eeglab,
        ".vhdr": mne.io.read_raw_brainvision,
    }
    return readers[path.suffix](path, preload=False, verbose="ERROR")


def extract_pieces(args: tuple[str, str, Mapping[str, Any]]) -> dict[str, Any]:
    """Read one recording and return the pieces sequences are drawn from.

    Args:
        args: ``(path, person, cfg)``; a tuple so that a process pool can map
            it. ``cfg`` is the recipe's ``builder`` section.

    Returns:
        dict: ``pieces`` (float32 arrays, scaled), ``rows`` (tuples in the
        order of :data:`COLUMNS`), and counters ``samples`` and ``kept``
        (128 Hz samples, all channels; ``kept`` counts each once),
        ``flat`` (samples without signal), ``boundaries`` (discontinuities
        the file marks) and ``median_abs_uv``.
    """
    path, person, cfg = Path(args[0]), args[1], args[2]
    settings = DEFAULT_SETTINGS
    raw = read_recording(path)
    stem = path.name[: -len("_eeg" + path.suffix)]
    table = read_table(path.with_name(stem + "_channels.tsv"))
    wanted: Sequence[str] = []
    if cfg.get("channel_groups"):
        present = {name.lower() for name in raw.ch_names}
        held = [
            group
            for group in cfg["channel_groups"]
            if any(name.lower() in present for name in group)
        ]
        if len(held) != 1:
            raise ValueError(f"{path}: holds {len(held)} channel groups, not one")
        # A recording may lack some electrodes of its group.
        wanted = [name for name in held[0] if name.lower() in present]
    picks = select_channels(raw.ch_names, table, wanted)
    names = [raw.ch_names[i] for i in picks]
    signal = raw.get_data(picks=picks) * 1e6  # volts to microvolts
    rate = float(raw.info["sfreq"])
    boundaries = sum("boundary" in str(d).lower() for d in raw.annotations.description)

    out = preprocess_signal(signal, rate, float(cfg["line_freq_hz"]), settings)
    target = int(settings["sample_rate"])
    scale = np.float32(settings["scale"])
    pieces, rows = [], []
    kept = flat = 0
    for ch, name in enumerate(names):
        for start, end in find_flat_runs(signal[ch], int(FLAT_SECONDS * rate)):
            first = int(start * target / rate)
            last = min(int(np.ceil(end * target / rate)), out.shape[1])
            # Above any threshold: cut out like a high-amplitude sample.
            out[ch, first:last] = np.inf
            flat += last - first
        covered = 0
        for start, n_tokens, values in cut_clean_pieces(out[ch], settings):
            pieces.append(values.astype(np.float32) * scale)
            uid = f"{stem}_{name}_{start:08d}"
            rows.append((uid, person, stem, name, start, n_tokens))
            # Pieces of a segment overlap: count each sample once.
            kept += start + len(values) - max(start, covered)
            covered = start + len(values)
    return {
        "pieces": pieces,
        "rows": rows,
        "samples": int(out.size),
        "kept": kept,
        "flat": flat,
        "boundaries": boundaries,
        "median_abs_uv": float(
            np.median(np.abs(signal - np.median(signal, axis=1, keepdims=True)))
        ),
    }


def pick_valid_persons(persons: Sequence[str]) -> set[str]:
    """Return the persons held out for validation: every 20th in sorted order.

    Examples:
        >>> sorted(pick_valid_persons([f"{i:03d}" for i in range(40)]))
        ['010', '030']
    """
    ordered = sorted(set(persons))
    return set(ordered[VALID_PERSON_EVERY // 2 :: VALID_PERSON_EVERY])


def resolve_output_root(cfg: Mapping[str, Any], recipe_root: Path) -> Path:
    """Return ``$<output_env_var>`` if set, else ``<recipe>/data``."""
    value = os.environ.get(cfg["output_env_var"])
    return Path(value).expanduser() if value else recipe_root / "data"


def make_blob_relpath(cfg: Mapping[str, Any]) -> str:
    """Return the blob directory relative to the output directory."""
    return f"omniio/eeg/{cfg['corpus']}/singlem"


class BidsSingLEMBuilder(DatasetBuilder):
    """Cut the recordings of a BIDS dataset for SingLEM pretraining.

    ``build`` writes one omniio blob of single-channel pieces of clean
    segments (see ``cut_clean_pieces``), a table of where each comes from
    (``pieces.parquet``) and one manifest per split.
    The split is by person.

    Class attributes set by a recipe:
        cfg: The ``builder`` section of its ``config.yaml``.
        recipe_root: Its recipe directory, where ``data/`` goes when the
            output variable is not set. The ``recipe_dir`` the stage passes is
            not used: it is another recipe's when datasets are mixed.
    """

    cfg: Mapping[str, Any]
    recipe_root: Path

    def _find_archives(self) -> Path | None:
        value = os.environ.get(self.cfg["source_env_var"])
        return Path(value).expanduser() / "ARCHIVES" if value else None

    def list_recordings(self) -> list[Path]:
        """Return the recordings, sorted by path."""
        archives = self._find_archives()
        return sorted(archives.glob(self.cfg["file_glob"])) if archives else []

    def is_source_prepared(self, **_kwargs) -> bool:
        """Return whether the published tree is there with some recording."""
        archives = self._find_archives()
        return (
            archives is not None
            and (archives / "participants.tsv").is_file()
            and next(archives.glob(self.cfg["file_glob"]), None) is not None
        )

    def prepare_source(self, **_kwargs) -> None:
        """Say how to obtain the data; it is not downloaded here.

        Raises:
            FileNotFoundError: Always.
        """
        uid = self.cfg["openneuro_id"]
        raise FileNotFoundError(
            f"No {uid} recording under ${self.cfg['source_env_var']}/ARCHIVES. "
            f"Download it with `aws s3 sync --no-sign-request "
            f"s3://openneuro.org/{uid} <dir>/ARCHIVES` and set "
            f"{self.cfg['source_env_var']}=<dir>."
        )

    def is_built(self, **_kwargs) -> bool:
        """Return whether the blob, its table and every manifest exist."""
        root = resolve_output_root(self.cfg, self.recipe_root)
        blob_dir = root / make_blob_relpath(self.cfg)
        return (
            is_blob_dumped(blob_dir)
            and (blob_dir / "pieces.parquet").is_file()
            and all((root / f"manifest/singlem/{s}.tsv").is_file() for s in SPLITS)
        )

    def _map_persons(self, recordings: Sequence[Path]) -> list[str]:
        """Return the person of each recording."""
        column = self.cfg.get("person_column")
        persons = {}
        if column:
            table = read_table(self._find_archives() / "participants.tsv")
            persons = {r["participant_id"]: f"{column}-{r[column]}" for r in table}
        subjects = [path.name.split("_")[0] for path in recordings]
        return [persons[s] if column else s for s in subjects]

    def build(self, num_workers: int | None = None, **_kwargs) -> None:
        """Preprocess every recording and write the pieces.

        A run that was interrupted continues: pieces already in the blob
        are not written again.

        Args:
            num_workers: Processes that read the recordings; defaults to
                ``build_workers`` of the config.

        Raises:
            FileNotFoundError: If there is no recording.
        """
        import pyarrow as pa
        import pyarrow.parquet as pq

        recordings = self.list_recordings()
        if not recordings:
            self.prepare_source()
        persons = self._map_persons(recordings)
        workers = max(1, int(num_workers or self.cfg["build_workers"]))
        rate = int(DEFAULT_SETTINGS["sample_rate"])
        root = resolve_output_root(self.cfg, self.recipe_root)
        blob_dir = root / make_blob_relpath(self.cfg)
        blob_dir.mkdir(parents=True, exist_ok=True)

        rows: list[tuple] = []
        total: Counter = Counter()
        jobs = [(str(p), who, dict(self.cfg)) for p, who in zip(recordings, persons)]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for first in range(0, len(jobs), FILES_PER_WRITE):
                pieces, ids = [], []
                group = jobs[first : first + FILES_PER_WRITE]
                for job, result in zip(group, pool.map(extract_pieces, group)):
                    pieces += result["pieces"]
                    ids += [row[0] for row in result["rows"]]
                    rows += result["rows"]
                    for key in ("samples", "kept", "flat", "boundaries"):
                        total[key] += result[key]
                    logger.info(
                        "%s: median |x| %.2f uV, %.1f%% kept",
                        Path(job[0]).name,
                        result["median_abs_uv"],
                        100.0 * result["kept"] / max(result["samples"], 1),
                    )
                if ids:
                    dump_blob(
                        blob_dir,
                        "audio",
                        [(values.reshape(-1, 1), rate) for values in pieces],
                        ids,
                        num_workers=workers,
                        target_format="wav",
                        # Within [-1, 1] after the rejection: stored as it is.
                        target_bit_depth=16,
                    )
        logger.info(
            "%s: %d recordings, %d pieces, %.1f of %.1f channel-hours kept "
            "(%.1f%%); without signal %.1f channel-hours; %d boundaries marked",
            self.cfg["corpus"],
            len(recordings),
            len(rows),
            total["kept"] / rate / 3600,
            total["samples"] / rate / 3600,
            100.0 * total["kept"] / max(total["samples"], 1),
            total["flat"] / rate / 3600,
            total["boundaries"],
        )

        rows.sort()
        table = {name: [row[i] for row in rows] for i, name in enumerate(COLUMNS)}
        part = blob_dir / "pieces.parquet.part"
        pq.write_table(pa.table(table), part)
        part.replace(blob_dir / "pieces.parquet")

        held_out = pick_valid_persons(persons)
        valid = [row for row in rows if row[1] in held_out][::VALID_PIECE_EVERY]
        entries = {
            "train": [row for row in rows if row[1] not in held_out],
            "valid": valid,
        }
        for split, split_rows in entries.items():
            manifest = root / f"manifest/singlem/{split}.tsv"
            manifest.parent.mkdir(parents=True, exist_ok=True)
            part = manifest.with_suffix(".tsv.part")
            with part.open("w", encoding="utf-8") as fh:
                for row in split_rows:
                    fh.write(f"{row[0]}\t{row[1]}\t{row[5]}\n")
            part.replace(manifest)
            logger.info("%s: wrote %d pieces", manifest, len(split_rows))


class BidsSingLEMDataset(OmniIODataset):
    """Token sequences written by :class:`BidsSingLEMBuilder`.

    Each item is ``{"eeg": float32 (time,)}``: one sequence of one channel at
    128 Hz, in microvolts times 1e-2. In ``train`` its start is drawn anew
    each time the item is read; in ``valid`` it is fixed.
    ``get_item_lengths()`` returns numbers of tokens, from which
    ``SameLengthBatchSampler`` makes batches.

    Class attributes set by a recipe: ``cfg`` and ``recipe_root``, as for the
    builder.

    Args:
        split: ``train`` or ``valid``.

    Raises:
        ValueError: If ``split`` is unknown or lists no piece.
        FileNotFoundError: If the split was not built.
    """

    cfg: Mapping[str, Any]
    recipe_root: Path

    def __init__(self, split: str, **_kwargs) -> None:
        """Check the split's manifest, then index its rows."""
        if split not in SPLITS:
            raise ValueError(f"Unknown split '{split}'. Expected one of: {SPLITS}")
        root = resolve_output_root(self.cfg, self.recipe_root)
        manifest = f"manifest/singlem/{split}.tsv"
        if not (root / manifest).is_file():
            raise FileNotFoundError(
                f"{root / manifest} not found. Run the `create_dataset` stage first."
            )
        if (root / manifest).stat().st_size == 0:
            raise ValueError(f"{root / manifest} lists no piece")
        query = f"""
            SELECT m.id, m.n_tokens AS length, a.path AS eeg_path,
                   a.start_byte AS eeg_start,
                   a.end_byte - a.start_byte AS eeg_size
            FROM read_csv('{manifest}', delim = '\\t', header = false,
                          columns = {{'id': 'VARCHAR', 'person': 'VARCHAR',
                                      'n_tokens': 'INTEGER'}}) AS m
            JOIN read_parquet('{make_blob_relpath(self.cfg)}/metadata.parquet') AS a
              USING (id)
            ORDER BY m.id
        """
        super().__init__(query=query, fields={"eeg": "audio"}, dump_root=root)
        self.fields = (Field("eeg", "audio", channels=None),)
        self.random = split == "train"

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Return one sequence as a flat float32 array."""
        item = super().__getitem__(idx)
        piece = np.asarray(item["eeg"], dtype=np.float32).reshape(-1)
        n_tokens = int(self.get_item_lengths()[idx])
        return {"eeg": draw_sequence(piece, n_tokens, self.random)}
