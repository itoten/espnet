"""Dataset of experiment multidataset_ser_05."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from egs3.multidataset_ser_05.cls.dataset.builder import (
    MultidatasetSer05Builder,
    read_rows,
    resolve_data_root,
    resolve_source_root,
)
from egs3.multidataset_ser_05.cls.dataset.tar_audio import is_tar_spec, read_tar_audio
from espnet3.components.data.base_dataset import BaseDataset
from espnet3.contract import Field

# What `candidates` gives as `label`: the set is unlabeled, and only `speech`
# is read by inference.
PLACEHOLDER_LABEL = "neutral"


def read_audio(path: str) -> np.ndarray:
    """Read a waveform from a WAV path or a tar member address."""
    if is_tar_spec(path):
        return read_tar_audio(path)
    array, _sr = sf.read(path, dtype="float32")
    return np.asarray(array, dtype=np.float32)


class MultidatasetSer05Dataset(BaseDataset):
    """Samples ``{"speech", "label"}`` (plus ``label_prob`` in training).

    Args:
        split: ``train`` or ``valid`` (this recipe's data directory, see
            ``dataset/builder.py``); ``valid_id`` (the in-domain dev: every
            ``dev_id_<corpus>`` of multidataset_ser_04, 5 % of each training
            corpus, as one set, for the learning curve beside ``valid``; see
            ``extra_valid`` in ``conf/training.yaml``); ``candidates`` (unlabeled utterances to
            pseudo-label, from ``candidates``); or any evaluation or
            development set of multidataset_ser_04 (e.g. ``ravdess``,
            ``dev_ood_resd``), read through that recipe.
        recipe_dir: Optional recipe root (for the default data directory).
        candidates: For ``candidates``: a list with ``utt_id`` and audio path
            (a tar member address) per line, tab-separated.

    ``train`` and ``valid`` samples also hold ``label_prob``, the target
    distribution over the classes (``token_list`` order): the row's
    probabilities when the manifest has them (soft labels), else the one-hot
    vector of its label. ``ClsModel`` trains on it.

    Raises:
        ValueError: If ``candidates`` is missing for that split, or a row's
            label is not a class.
        FileNotFoundError: If the data of ``split`` is missing.

    Examples:
        >>> Dataset("candidates", candidates="data/candidates/shard000.tsv")[0]
        {'speech': array([...], dtype=float32), 'label': 'neutral'}
    """

    fields = (Field("speech", "audio"), Field("label", "text"))

    def __init__(
        self,
        split: str,
        recipe_dir: str | Path | None = None,
        candidates: str | Path | None = None,
    ) -> None:
        self.split = str(split)
        recipe_root = (
            Path(recipe_dir).resolve()
            if recipe_dir is not None
            else Path(__file__).resolve().parents[1]
        )
        self._delegate = None
        self._classes: list[str] = []
        if self.split == "candidates":
            if candidates is None:
                raise ValueError("split 'candidates' needs candidates=<list path>")
            self._rows = [row[:2] for row in read_rows(Path(candidates))]
            if not self._rows:
                raise ValueError(f"No candidate in {candidates}")
            return
        if self.split in ("train", "valid"):
            data_root = resolve_data_root(recipe_root)
            if not MultidatasetSer05Builder().is_built(recipe_dir=recipe_root):
                raise FileNotFoundError(
                    f"{data_root} is missing or was built with other settings; "
                    "run the create_dataset stage"
                )
            self._rows = read_rows(data_root / "manifest_filtered" / f"{self.split}.tsv")
            self._classes = (data_root / "token_list").read_text().split()[:-1]
            return
        if self.split == "valid_id":
            data_root = resolve_data_root(recipe_root)
            if not MultidatasetSer05Builder().is_built(recipe_dir=recipe_root):
                raise FileNotFoundError(
                    f"{data_root} is missing or was built with other settings; "
                    "run the create_dataset stage"
                )
            paths = sorted(
                (resolve_source_root() / "manifest_filtered").glob("dev_id_*.tsv")
            )
            if not paths:
                raise FileNotFoundError(
                    "No dev_id_*.tsv in multidataset_ser_04's manifest_filtered"
                )
            self._rows = [row for path in paths for row in read_rows(path)]
            self._classes = (data_root / "token_list").read_text().split()[:-1]
            return
        from egs3.multidataset_ser_04.cls.dataset.dataset import (
            MultidatasetSer04Dataset,
        )

        self._delegate = MultidatasetSer04Dataset(self.split)

    def __len__(self) -> int:
        if self._delegate is not None:
            return len(self._delegate)
        return len(self._rows)

    @property
    def utt_ids(self) -> list[str]:
        """Return the utterance id of every row, in row order."""
        if self._delegate is not None:
            return self._delegate.utt_ids
        return [row[0] for row in self._rows]

    @property
    def labels(self) -> list[str]:
        """Return the label of every row, in row order, without reading audio."""
        if self._delegate is not None:
            return self._delegate.labels
        if self.split == "candidates":
            return [PLACEHOLDER_LABEL] * len(self._rows)
        return [row[2] for row in self._rows]

    def label_prob(self, row: list[str]) -> np.ndarray:
        """Return the target distribution of a training/validation row."""
        if len(row) >= 4:
            return np.asarray([float(v) for v in row[3].split()], dtype=np.float32)
        if row[2] not in self._classes:
            raise ValueError(f"{row[0]}: label {row[2]!r} is not one of {self._classes}")
        prob = np.zeros(len(self._classes), dtype=np.float32)
        prob[self._classes.index(row[2])] = 1.0
        return prob

    def __getitem__(self, idx: int) -> dict[str, Any]:
        if self._delegate is not None:
            return self._delegate[int(idx)]
        row = self._rows[int(idx)]
        speech = read_audio(row[1])
        if self.split == "candidates":
            return {"speech": speech, "label": PLACEHOLDER_LABEL}
        return {"speech": speech, "label": row[2], "label_prob": self.label_prob(row)}
