"""Evaluation corpora of multidataset_ser_05, each with its closed label set."""

from __future__ import annotations

from typing import Any

import numpy as np

from egs3.multidataset_ser_04.cls.dataset.builder import LABELS
from egs3.multidataset_ser_05.cls.dataset.dataset import MultidatasetSer05Dataset
from espnet3.components.data.base_dataset import BaseDataset
from espnet3.contract import Field

__all__ = ["VoxEmoEvalDataset"]


class VoxEmoEvalDataset(BaseDataset):
    """One evaluation corpus as the `cls` recipe reads it, for prompting.

    The rows are those of ``MultidatasetSer05Dataset(split)``, so the test
    sets are the ones the trained models of ``../cls`` are scored on. Each
    item adds:

    - ``utt_id``: the manifest's utterance id.
    - ``label_set``: the closed label set put in the prompt, joined by
      ``", "``. With ``label_set="corpus"`` (VoxEmo's protocol) it is the
      seven labels of the experiment (``labels`` in multidataset_ser_04's
      ``dataset/config.yaml``) that occur in the corpus, in that order,
      taken from every row of the corpus before any subsampling. With
      ``label_set="all"`` it is all seven labels for every corpus, the
      choice the trained models of ``../cls`` make.

    Args:
        split: Name of an evaluation corpus, e.g. ``ravdess``.
        max_utterances: Keep at most this many rows, drawn uniformly at
            random without replacement with ``seed`` and kept in manifest
            order; ``None`` keeps every row.
        seed: Seed of the draw.
        label_set: ``corpus`` or ``all`` (see above).

    Raises:
        ValueError: If a row's label is not one of the seven labels, or
            ``label_set`` is neither ``corpus`` nor ``all``.

    Examples:
        >>> ds = VoxEmoEvalDataset("legov2", max_utterances=100)  # doctest: +SKIP
        >>> ds[0]["label_set"]  # doctest: +SKIP
        'neutral, angry'
    """

    fields = (
        Field("utt_id", "text"),
        Field("speech", "audio"),
        Field("label", "text"),
        Field("label_set", "text"),
    )

    def __init__(
        self,
        split: str,
        max_utterances: int | None = None,
        seed: int = 0,
        label_set: str = "corpus",
    ) -> None:
        """Read the corpus's rows and choose the ones to keep."""
        if label_set not in ("corpus", "all"):
            raise ValueError(f"label_set must be 'corpus' or 'all', got {label_set!r}")
        self.corpus = MultidatasetSer05Dataset(split)
        labels = self.corpus.labels
        present = set(labels)
        unknown = sorted(present - set(LABELS))
        if unknown:
            raise ValueError(f"{split}: labels outside {LABELS}: {unknown}")
        if label_set == "all":
            self.label_set = list(LABELS)
        else:
            self.label_set = [label for label in LABELS if label in present]
        self.utt_ids = self.corpus.utt_ids

        num_rows = len(labels)
        if max_utterances is None or max_utterances >= num_rows:
            self.indices = list(range(num_rows))
        else:
            rng = np.random.default_rng(seed)
            chosen = rng.choice(num_rows, size=int(max_utterances), replace=False)
            self.indices = sorted(int(i) for i in chosen)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.indices[int(idx)]
        item = dict(self.corpus[row])
        item["utt_id"] = self.utt_ids[row]
        item["label_set"] = ", ".join(self.label_set)
        return item
