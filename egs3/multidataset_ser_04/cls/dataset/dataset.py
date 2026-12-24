"""Dataset of experiment multidataset_ser_04, backed by the merged manifests."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from egs3.multidataset_ser_04.cls.dataset.builder import (
    EVAL_CORPORA,
    EVAL_SPLITS,
    MultidatasetSer04Builder,
    dev_manifest_path,
    dev_splits,
    eval_manifest_path,
    resolve_data_root,
)
from espnet3.components.data.base_dataset import BaseDataset
from espnet3.contract import Field
from espnet3.utils.config_utils import load_config_with_defaults

_CONFIG_RESOURCE = resources.files(__package__).joinpath("config.yaml")
with resources.as_file(_CONFIG_RESOURCE) as _CONFIG_PATH:
    _CONFIG = load_config_with_defaults(str(_CONFIG_PATH), resolve=False)

# Every split reads the `remove_long_short` output: `train`/`valid` from
# `split_manifest_paths`, each evaluation corpus, each evaluation set made from
# some splits of one corpus (`eval_splits`) and each development set
# (`dev_ood_<corpus>`, `dev_id_<corpus>`), under its own name, from the file of
# the same name as its unfiltered manifest in `eval_manifest_dir`.
_SPLIT_MANIFEST_PATHS: dict[str, str] = {
    str(split): str(relpath)
    for split, relpath in _CONFIG["dataset"]["split_manifest_paths"].items()
}
_EVAL_MANIFEST_DIR = str(_CONFIG["dataset"]["eval_manifest_dir"])
_SPLIT_MANIFEST_PATHS.update(
    {
        name: f"{_EVAL_MANIFEST_DIR}/{Path(eval_manifest_path(name)).name}"
        for name in [*EVAL_CORPORA, *EVAL_SPLITS]
    }
)
_SPLIT_MANIFEST_PATHS.update(
    {
        split: f"{_EVAL_MANIFEST_DIR}/{Path(dev_manifest_path(split)).name}"
        for split in dev_splits()
    }
)


@dataclass(frozen=True)
class ManifestEntry:
    """One manifest row: utterance id, wav path, and emotion label."""

    utt_id: str
    wav_path: Path
    label: str


def _read_manifest(manifest_path: Path) -> list[ManifestEntry]:
    """Read ``utt_id<TAB>wav_path<TAB>label`` lines as manifest entries."""
    entries: list[ManifestEntry] = []
    with manifest_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            utt_id, wav_path, label = line.split("\t", maxsplit=2)
            entries.append(ManifestEntry(utt_id, Path(wav_path), label))
    if not entries:
        raise RuntimeError(f"Manifest is empty: {manifest_path}")
    return entries


class MultidatasetSer04Dataset(BaseDataset):
    """Merged dataset that returns ``{"speech", "label"}`` samples.

    Args:
        split: ``train``, ``valid``, or the name of an evaluation set
            (``eval_corpora`` or ``eval_splits`` in ``dataset/config.yaml``,
            e.g. ``ravdess`` or ``msppodcast_test1``).
        recipe_dir: Optional recipe root. When omitted, defaults to the
            recipe directory inferred from this module.

    Raises:
        ValueError: If ``split`` is unknown.
        FileNotFoundError: If the manifest for ``split`` does not exist.
    """

    fields = (Field("speech", "audio"), Field("label", "text"))

    def __init__(self, split: str, recipe_dir: str | Path | None = None) -> None:
        self.split = str(split)
        recipe_root = (
            Path(recipe_dir).resolve()
            if recipe_dir is not None
            else Path(__file__).resolve().parents[1]
        )
        self.data_dir = resolve_data_root(recipe_root)

        if self.split not in _SPLIT_MANIFEST_PATHS:
            known = ", ".join(sorted(_SPLIT_MANIFEST_PATHS))
            raise ValueError(f"Unknown split '{self.split}'. Expected one of: {known}")

        builder = MultidatasetSer04Builder()
        if not builder.is_built(recipe_dir=recipe_root):
            raise FileNotFoundError(
                f"The merged manifests under {self.data_dir} are missing or were "
                "built with other settings; run the create_dataset stage."
            )

        manifest_path = self.data_dir / _SPLIT_MANIFEST_PATHS[self.split]
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Manifest not found: {manifest_path}")
        self._entries = _read_manifest(manifest_path)

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def labels(self) -> list[str]:
        """Return the label of every row, in row order, without reading audio."""
        return [entry.label for entry in self._entries]

    @property
    def utt_ids(self) -> list[str]:
        """Return the utterance id of every row, in row order."""
        return [entry.utt_id for entry in self._entries]

    def __getitem__(self, idx: int) -> dict[str, Any]:
        entry = self._entries[int(idx)]
        array, _sr = sf.read(str(entry.wav_path))
        return {
            "speech": np.asarray(array, dtype=np.float32),
            "label": entry.label,
        }
