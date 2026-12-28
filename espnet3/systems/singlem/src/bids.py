"""Builder and dataset for SingLEM pretraining on a BIDS EEG dataset.

A recipe subclasses :class:`BidsSingLEMBuilder` and
:class:`BidsSingLEMDataset` with its own ``config.yaml``; everything else is
shared. The published tree is read in place and never written to.

``config.yaml`` holds:

- ``corpus``: name used for the outputs.
- ``openneuro_id``: accession, named when the data is missing; or
  ``source_url``, for a dataset published elsewhere.
- ``source_subdir``: directory of the corpus directory the recordings are in,
  where it is not ``ARCHIVES`` (a dataset published as zip files).
- ``source_env_var`` / ``output_env_var``: variables giving the corpus
  directory (the one holding ``ARCHIVES/``) and the output directory.
- ``file_glob``: the recordings, relative to that directory. A name that does
  not end in ``_eeg``, as BIDS has it, is replaced by its path joined with
  ``_``; what precedes the first ``_`` is the participant.
- ``line_freq_hz``: mains frequency where the data was recorded.
- ``channel_groups``: lists of EEG channel names, for a dataset whose
  ``channels.tsv`` types other signals as EEG; a recording's channels are
  those of the one group it holds. Without it the
  channels typed ``EEG`` in each recording's ``channels.tsv`` are taken.
- ``exclude_channels``: names to leave out; every other channel of the signal
  file is taken and ``channels.tsv``, which may not exist, is not read.
- ``trim_end_seconds``: left out at the end of the signal of every recording,
  for a dataset whose files end in an artefact; 0 when not given.
- ``person_column``: column of ``participants.tsv`` naming the person, for a
  dataset where one person has several participant ids; else empty.
"""

from __future__ import annotations

import csv
import logging
import os
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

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
    scale_piece,
    sequence_samples,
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
# Values (channels x samples) of a recording preprocessed at once, 2 GB as
# float64: a night of high-density EEG does not fit in memory as a whole.
VALUES_AT_ONCE = 250_000_000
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


def name_recording(path: Path, root: Path) -> str:
    """Return the name of a recording, which starts with its participant.

    Examples:
        >>> root = Path("/d")
        >>> name_recording(root / "sub-1/eeg/sub-1_task-rest_eeg.set", root)
        'sub-1_task-rest'
        >>> name_recording(root / "sub-1/ses-1/eeg/Rest.set", root)
        'sub-1_ses-1_eeg_Rest'
        >>> name_recording(root / "S01/S01 - fixed.edf", root)
        'S01_S01-fixed'
    """
    if path.stem.endswith("_eeg"):
        return path.stem[: -len("_eeg")]
    name = "_".join(path.relative_to(root).with_suffix("").parts)
    return re.sub(r"[^\w.-]+", "-", name)


def pick_channels(raw, table_path: Path, cfg: Mapping[str, Any]) -> list[int]:
    """Return the indices of the EEG channels of a recording, as ``cfg`` says.

    Args:
        raw: Result of :func:`read_recording`.
        table_path: Its ``channels.tsv``, read only if ``cfg`` names no channel.
        cfg: The recipe's ``builder`` section.

    Raises:
        ValueError: If the recording does not hold exactly one of the
            ``channel_groups``, or lacks a channel to take or to leave out.
    """
    if cfg.get("exclude_channels"):
        left_out = {name.lower() for name in cfg["exclude_channels"]}
        missing = left_out - {name.lower() for name in raw.ch_names}
        if missing:
            raise ValueError(f"{table_path}: no channel {sorted(missing)} to leave out")
        return [i for i, c in enumerate(raw.ch_names) if c.lower() not in left_out]
    if not cfg.get("channel_groups"):
        return select_channels(raw.ch_names, read_table(table_path), [])
    present = {name.lower() for name in raw.ch_names}
    held = [
        group
        for group in cfg["channel_groups"]
        if any(name.lower() in present for name in group)
    ]
    if len(held) != 1:
        raise ValueError(f"{table_path}: holds {len(held)} channel groups, not one")
    # A recording may lack some electrodes of its group.
    wanted = [name for name in held[0] if name.lower() in present]
    return select_channels(raw.ch_names, [], wanted)


def find_boundaries(raw) -> list[int]:
    """Return the samples at which the file marks a break in the recording."""
    rate = float(raw.info["sfreq"])
    found = {
        int(round(onset * rate))
        for onset, text in zip(raw.annotations.onset, raw.annotations.description)
        if "boundary" in str(text).lower()
    }
    return sorted(sample for sample in found if 0 < sample < raw.n_times)


def find_stretches(
    channel: np.ndarray, breaks: Sequence[int], min_flat: int, trim_end: int = 0
) -> list[tuple[int, int]]:
    """Return the ``(start, end)`` of the parts of a channel to filter apart.

    A part ends at a break and where the value stops changing: for
    ``min_flat`` samples, or for any number at either end of the recording.
    EDF files fill up their last second with a constant, often the lowest
    value of the scale, and a filter would spread the jump to it over seconds.
    ``trim_end`` more samples are left out before the end of the last part.

    Examples:
        >>> find_stretches(np.array([1, 2, 3, 3, 3, 3, 4, 5, -9, -9]), [], 4)
        [(0, 2), (6, 8)]
        >>> find_stretches(np.arange(6), [2], 4)
        [(0, 2), (2, 6)]
        >>> find_stretches(np.array([1, 2, 3, 4, 5, -9, -9]), [], 4, trim_end=2)
        [(0, 3)]
    """
    size = len(channel)
    cuts = [
        (start, end)
        for start, end in find_flat_runs(channel, 2)
        if end - start >= min_flat or start == 0 or end == size
    ]
    cuts = sorted(cuts + [(at, at) for at in breaks])
    starts = [0] + [end for _, end in cuts]
    ends = [start for start, _ in cuts] + [size]
    parts = [(s, e) for s, e in zip(starts, ends) if e > s]
    last = parts[-1][1] - trim_end if parts else 0
    return [(s, min(e, last)) for s, e in parts if last > s]


def iterate_channels(
    raw,
    picks: Sequence[int],
    line_freq_hz: float,
    settings: Mapping[str, Any],
    trim_end_seconds: float = 0.0,
) -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
    """Yield the preprocessed channels of a recording.

    The parts of a channel (see :func:`find_stretches`) are filtered
    separately, so a jump between them does not spread, and no clean segment
    runs from one into the next.

    Yields:
        tuple: ``(name, signal, out)``: the channel as recorded, in
        microvolts, and the channel at 128 Hz, infinite where it is to be cut
        because it carries no signal or because of a break.
    """
    rate, target = float(raw.info["sfreq"]), int(settings["sample_rate"])
    shortest = sequence_samples(settings["min_tokens"], settings) * rate / target
    size = int(np.ceil(raw.n_times * target / rate))
    breaks = find_boundaries(raw)
    per_step = max(1, VALUES_AT_ONCE // max(raw.n_times, 1))
    for step in range(0, len(picks), per_step):
        part = list(picks[step : step + per_step])
        signal = raw.get_data(picks=part) * 1e6  # volts to microvolts
        out = np.full((len(part), size), np.inf)
        # Channels cut at the same places are filtered together.
        groups: dict[tuple, list[int]] = {}
        for ch, values in enumerate(signal):
            parts = find_stretches(
                values, breaks, int(FLAT_SECONDS * rate), int(trim_end_seconds * rate)
            )
            groups.setdefault(tuple(parts), []).append(ch)
        for parts, members in groups.items():
            for start, end in parts:
                if end - start < shortest:
                    continue
                values = preprocess_signal(
                    signal[members, start:end], rate, line_freq_hz, settings
                )
                first = int(np.ceil(start * target / rate))
                values = values[:, : size - first]
                out[members, first : first + values.shape[1]] = values
                if start:
                    out[members, first] = np.inf
        for ch, index in enumerate(part):
            yield raw.ch_names[index], signal[ch], out[ch]


def extract_pieces(args: tuple[str, str, str, Mapping[str, Any]]) -> dict[str, Any]:
    """Read one recording and return the pieces sequences are drawn from.

    Args:
        args: ``(path, name, person, cfg)``; a tuple so that a process pool
            can map it. ``name`` is that of :func:`name_recording`, ``cfg``
            the recipe's ``builder`` section.

    Returns:
        dict: ``pieces`` (float32 arrays, scaled), ``rows`` (tuples in the
        order of :data:`COLUMNS`), and counters ``samples`` and ``kept``
        (128 Hz samples, all channels; ``kept`` counts each once),
        ``flat`` (samples cut because they carry no signal or by a break),
        ``boundaries`` (breaks the file marks) and ``median_abs_uv``.
    """
    path, stem, person, cfg = Path(args[0]), args[1], args[2], args[3]
    settings = DEFAULT_SETTINGS
    raw = read_recording(path)
    picks = pick_channels(raw, path.with_name(stem + "_channels.tsv"), cfg)
    pieces, rows, medians = [], [], []
    samples = kept = flat = 0
    channels = iterate_channels(
        raw,
        picks,
        float(cfg["line_freq_hz"]),
        settings,
        float(cfg.get("trim_end_seconds") or 0),
    )
    for name, signal, out in channels:
        medians.append(np.median(np.abs(signal - np.median(signal))))
        samples += len(out)
        flat += int(np.isinf(out).sum())
        covered = 0
        for start, n_tokens, values in cut_clean_pieces(out, settings):
            pieces.append(scale_piece(values, settings))
            uid = f"{stem}_{name}_{start:08d}"
            rows.append((uid, person, stem, name, start, n_tokens))
            # Pieces of a segment overlap: count each sample once.
            kept += start + len(values) - max(start, covered)
            covered = start + len(values)
    return {
        "pieces": pieces,
        "rows": rows,
        "samples": samples,
        "kept": kept,
        "flat": flat,
        "boundaries": len(find_boundaries(raw)),
        "median_abs_uv": float(np.median(medians)),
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
        subdir = self.cfg.get("source_subdir") or "ARCHIVES"
        return Path(value).expanduser() / subdir if value else None

    def list_recordings(self) -> list[Path]:
        """Return the recordings, sorted by path."""
        archives = self._find_archives()
        return sorted(archives.glob(self.cfg["file_glob"])) if archives else []

    def is_source_prepared(self, **_kwargs) -> bool:
        """Return whether the published tree is there with some recording."""
        archives = self._find_archives()
        return (
            archives is not None
            and (
                not self.cfg.get("person_column")
                or (archives / "participants.tsv").is_file()
            )
            and next(archives.glob(self.cfg["file_glob"]), None) is not None
        )

    def prepare_source(self, **_kwargs) -> None:
        """Say how to obtain the data; it is not downloaded here.

        Raises:
            FileNotFoundError: Always.
        """
        if self.cfg.get("source_url"):
            raise FileNotFoundError(
                f"No recording of {self.cfg['corpus']} under "
                f"${self.cfg['source_env_var']}. Download it from "
                f"{self.cfg['source_url']}; the recipe's README says where to "
                "put it."
            )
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
        root = self._find_archives()
        subjects = [name_recording(path, root).split("_")[0] for path in recordings]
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
        archives = self._find_archives()
        jobs = [
            (str(path), name_recording(path, archives), person, dict(self.cfg))
            for path, person in zip(recordings, persons)
        ]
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
                        job[1],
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
