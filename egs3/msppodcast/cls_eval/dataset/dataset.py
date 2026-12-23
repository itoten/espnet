"""MSP-Podcast Test1/Test2 (seven classes), read from this recipe's manifests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from egs3.msppodcast.cls_eval.dataset.builder import (
    _SPLIT_MAP,
    manifest_path,
    resolve_data_root,
)
from espnet3.components.data.base_dataset import BaseDataset
from espnet3.contract import Field


class MSPPodcastEvalDataset(BaseDataset):
    """One MSP-Podcast test partition.

    Args:
        split: ``test1`` or ``test2``.
        recipe_dir: Recipe root; defaults to this recipe.

    Raises:
        ValueError: If ``split`` is unknown.
        FileNotFoundError: If the manifest has not been built (run the
            ``create_dataset`` stage first).
    """

    fields = (Field("speech", "audio"), Field("label", "text"))

    def __init__(self, split: str, recipe_dir: str | Path | None = None) -> None:
        self.split = str(split)
        if self.split not in _SPLIT_MAP:
            raise ValueError(
                f"Unknown split {self.split!r}; expected one of {sorted(_SPLIT_MAP)}"
            )
        recipe_root = (
            Path(recipe_dir).resolve()
            if recipe_dir is not None
            else Path(__file__).resolve().parents[1]
        )
        path = manifest_path(resolve_data_root(recipe_root), self.split)
        if not path.is_file():
            raise FileNotFoundError(
                f"{path} does not exist; run the create_dataset stage first"
            )
        self._entries = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    utt_id, wav, label = line.rstrip("\n").split("\t", maxsplit=2)
                    self._entries.append((utt_id, wav, label))
        if not self._entries:
            raise RuntimeError(f"Manifest is empty: {path}")

    def __len__(self) -> int:
        return len(self._entries)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        _utt_id, wav, label = self._entries[int(idx)]
        array, _sr = sf.read(wav)
        return {"speech": np.asarray(array, dtype=np.float32), "label": label}
