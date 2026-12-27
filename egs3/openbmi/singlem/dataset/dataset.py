"""OpenBMI single-channel token sequences for SingLEM, read from the omniio blob."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from egs3.openbmi.eegcls.dataset.source import resolve_data_root
from egs3.openbmi.singlem.dataset.builder import load_config
from espnet3.components.data.omniio_dataset import OmniIODataset
from espnet3.contract import Field
from espnet3.systems.singlem.src.preprocess import draw_sequence

_RECIPE_ROOT = Path(__file__).resolve().parents[1]


class OpenBMISingLEMDataset(OmniIODataset):
    """OpenBMI token sequences as ``{"eeg"}`` samples.

    ``eeg`` is one sequence of one channel, shape ``(time,)``, float32, at
    128 Hz in microvolts times 1e-2 (see ``dataset/config.yaml``). In
    ``train`` its start within the stored piece is drawn anew each time the
    item is read; in ``valid`` it is fixed. Sequences
    hold 2 to 16 tokens; ``get_item_lengths()`` returns each one's number of
    tokens, from which ``SameLengthBatchSampler`` makes batches of one
    length.

    The blob and manifests must already exist: run the ``create_dataset``
    stage first. This class never builds them, so that the processes of a
    multi-GPU run do not repeat the data preparation.

    Args:
        split: ``train`` or ``valid``.
        recipe_dir: Optional recipe root, used to find the output directory
            when ``$OPENBMI_OUTPUT`` is not set. Defaults to this recipe.
        query: DuckDB query over the output directory; defaults to
            ``dataset.default_query`` of the config.

    Raises:
        ValueError: If ``split`` is unknown.
        FileNotFoundError: If the manifest for ``split`` does not exist.
        ValueError: If the manifest lists no sequence.

    Examples:
        >>> dataset = OpenBMISingLEMDataset(split="valid")  # doctest: +SKIP
        >>> dataset[0]["eeg"].shape  # doctest: +SKIP
        (1568,)
        >>> int(dataset.get_item_lengths()[0])  # doctest: +SKIP
        16
    """

    config: dict = load_config()

    def __init__(
        self,
        split: str,
        recipe_dir: str | Path | None = None,
        query: str | None = None,
    ) -> None:
        """Check that the split's manifest exists, then index its rows."""
        manifests = self.config["builder"]["manifest_paths"]
        self.split = str(split)
        if self.split not in manifests:
            known = ", ".join(sorted(manifests))
            raise ValueError(f"Unknown split '{self.split}'. Expected one of: {known}")

        recipe_root = (
            Path(recipe_dir).resolve() if recipe_dir is not None else _RECIPE_ROOT
        )
        self.data_dir = resolve_data_root(recipe_root)
        manifest_path = self.data_dir / manifests[self.split]
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Manifest not found: {manifest_path}. "
                "Run the `create_dataset` stage first."
            )
        if manifest_path.stat().st_size == 0:
            raise ValueError(f"Manifest lists no sequence: {manifest_path}")

        super().__init__(
            query=query or str(self.config["dataset"]["default_query"]),
            fields={"eeg": "audio"},
            params={"split": self.split},
            dump_root=self.data_dir,
        )
        self.fields = (Field("eeg", "audio", channels=None),)
        self.random = self.split == "train"

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Return one sequence as a flat float32 array."""
        item = super().__getitem__(idx)
        piece = np.asarray(item["eeg"], dtype=np.float32).reshape(-1)
        n_tokens = int(self.get_item_lengths()[idx])
        return {
            "eeg": draw_sequence(piece, n_tokens, self.random, self.config["builder"])
        }
