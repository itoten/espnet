"""OpenBMI motor-imagery dataset: trials selected by SQL from the ``mi`` blob."""

from __future__ import annotations

from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np

from egs3.openbmi.eegcls.dataset.source import resolve_data_root
from espnet3.components.data.omniio_dataset import OmniIODataset
from espnet3.contract import Field
from espnet3.utils.config_utils import load_config_with_defaults

_CONFIG_RESOURCE = resources.files(__package__).joinpath("config.yaml")
with resources.as_file(_CONFIG_RESOURCE) as _CONFIG_PATH:
    _CONFIG = load_config_with_defaults(str(_CONFIG_PATH), resolve=False)
DEFAULT_QUERY = str(_CONFIG["dataset"]["default_query"])
_SPLITS = tuple(str(split) for split in _CONFIG["builder"]["manifest_paths"])


class OpenBMIMIDataset(OmniIODataset):
    """OpenBMI motor-imagery dataset that returns ``{"eeg", "label"}`` samples.

    ``eeg`` is one trial of shape ``(time, channels)`` in microvolts, as
    float32; ``label`` is the class name (``left`` or ``right``). The trial
    is read from the omniio blob, where it is stored divided by its peak,
    and multiplied back by that peak.

    The blob and manifests must already exist: this class never builds
    them, so that each process of a multi-GPU run does not repeat the data
    preparation. Run the `create_dataset` stage first.

    Args:
        split: One of ``train``, ``valid``, or ``test``.
        recipe_dir: Optional recipe root, used to find the output directory
            when ``$OPENBMI_OUTPUT`` is not set. Defaults to this recipe.
        query: DuckDB query over the output directory; defaults to
            ``default_query`` in ``dataset/mi/config.yaml``.

    Raises:
        ValueError: If ``split`` is unknown.
        FileNotFoundError: If the manifest for ``split`` does not exist.

    Examples:
        >>> dataset = OpenBMIMIDataset(split="valid")  # doctest: +SKIP
        >>> sorted(dataset[0].keys())  # doctest: +SKIP
        ['eeg', 'label']
    """

    def __init__(
        self,
        split: str,
        recipe_dir: str | Path | None = None,
        query: str | None = None,
    ) -> None:
        """Check that the split's manifest exists, then index its rows."""
        self.split = str(split)
        if self.split not in _SPLITS:
            known = ", ".join(sorted(_SPLITS))
            raise ValueError(f"Unknown split '{self.split}'. Expected one of: {known}")

        recipe_root = (
            Path(recipe_dir).resolve()
            if recipe_dir is not None
            else Path(__file__).resolve().parents[2]
        )
        self.data_dir = resolve_data_root(recipe_root)
        manifest_path = self.data_dir / _CONFIG["builder"]["manifest_paths"][self.split]
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Manifest not found: {manifest_path}. "
                "Run the `create_dataset` stage first."
            )

        super().__init__(
            query=query or DEFAULT_QUERY,
            fields={"eeg": "audio", "peak": "number", "label": "text"},
            params={"split": self.split},
            dump_root=self.data_dir,
        )
        # What an item holds once the peak is applied.
        self.fields = (Field("eeg", "audio", channels=None), Field("label", "text"))

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Return one trial in its original unit, with its label."""
        item = super().__getitem__(idx)
        eeg = np.asarray(item["eeg"], dtype=np.float32) * np.float32(item["peak"])
        return {"eeg": eeg, "label": item["label"]}
