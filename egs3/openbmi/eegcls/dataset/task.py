"""Builder and dataset shared by the OpenBMI tasks (MI, ERP, SSVEP).

Every task file holds an ``EEG_<TASK>_train`` and an ``EEG_<TASK>_test``
struct with the same fields: ``smt`` (time, trials, channels), already cut
from the cue onset, ``y_dec`` (class number per trial), ``class`` (number to
name), ``chan`` and ``fs``. A task package (``dataset/mi`` ...) only gives its
``config.yaml`` and binds these classes to it.
"""

from __future__ import annotations

import logging
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np

from egs3.openbmi.eegcls.dataset.source import (
    NUM_SUBJECTS,
    PHASES,
    SESSIONS,
    OpenBMISourceBuilder,
    make_source_relpath,
    resolve_archives_root,
    resolve_blob_dir,
    resolve_data_root,
    write_trials,
)
from espnet3.components.data.omniio_dataset import OmniIODataset, is_blob_dumped
from espnet3.contract import Field
from espnet3.utils.config_utils import load_config_with_defaults

logger = logging.getLogger(__name__)

_RECIPE_ROOT = Path(__file__).resolve().parents[1]


def load_task_config(package: str) -> dict:
    """Return the ``config.yaml`` of a task package as a plain dict."""
    config_resource = resources.files(package).joinpath("config.yaml")
    with resources.as_file(config_resource) as config_path:
        return load_config_with_defaults(str(config_path), resolve=False)


def make_utt_id(subject: int, session: int, phase: str, trial: int) -> str:
    """Return the id of one trial, e.g. ``s07_sess2_test_042``."""
    return f"s{subject:02d}_sess{session}_{phase}_{trial:03d}"


def read_trials(
    mat_path: Path, struct_name: str, decimate_factor: int
) -> tuple[np.ndarray, list[str], list[str], int]:
    """Read one struct of a task file as decimated trials with their labels.

    Args:
        mat_path: A task `.mat` file of the corpus.
        struct_name: e.g. ``EEG_MI_train``.
        decimate_factor: Keep one sample in this many
            (``scipy.signal.decimate``, which low-pass filters first).

    Returns:
        tuple: Trials of shape ``(trials, time, channels)`` as float32, one
        label name per trial, the channel names, and the sampling rate after
        decimation.

    Raises:
        ValueError: If the file's rate is not a multiple of the factor, or
            the channel count does not match the signal.
    """
    from scipy.io import loadmat
    from scipy.signal import decimate

    struct = loadmat(str(mat_path), variable_names=[struct_name])[struct_name][0, 0]

    # `smt` is (time, trials, channels), already cut from the cue onset.
    # `y_dec` is the class number per trial; `class` maps it to a name.
    signal = struct["smt"]
    label_ids = struct["y_dec"].ravel()
    names = {int(row[0].item()): str(row[1].item()) for row in struct["class"]}
    labels = [names[int(i)] for i in label_ids]
    channels = [str(np.asarray(name).item()) for name in np.ravel(struct["chan"])]
    if len(channels) != signal.shape[2]:
        raise ValueError(
            f"{mat_path}: {len(channels)} channel names for "
            f"{signal.shape[2]} channels"
        )
    rate = int(np.asarray(struct["fs"]).item())
    factor = int(decimate_factor)
    if rate % factor:
        raise ValueError(f"{mat_path}: {rate} Hz is not divisible by {factor}")

    # Decimate along time, then put trials first: (trials, time, channels).
    signal = decimate(signal, factor, axis=0)
    trials = np.ascontiguousarray(signal.transpose(1, 0, 2), dtype=np.float32)
    return trials, labels, channels, rate // factor


class OpenBMITaskBuilder(OpenBMISourceBuilder):
    """Prepare one OpenBMI task, as set by the ``builder`` section of ``cfg``.

    A task package subclasses it and sets ``cfg`` and ``file_suffix``.
    """

    cfg: dict = {}

    @property
    def struct_prefix(self) -> str:
        """``EEG_MI`` for ``_EEG_MI.mat``."""
        return self.file_suffix[1:].removesuffix(".mat")

    def source_relpath(self, subject: int, session: int) -> str:
        """Return the path of one task file relative to ``ARCHIVES/``."""
        return make_source_relpath(subject, session, self.file_suffix)

    def is_built(self, recipe_dir: str | Path, **_kwargs) -> bool:
        """Return whether the blob, its trial table and every manifest exist."""
        data_root = resolve_data_root(Path(recipe_dir).resolve())
        blob_dir = resolve_blob_dir(data_root, self.cfg["blob_subset"])
        manifests = self.cfg["manifest_paths"]
        return (
            is_blob_dumped(blob_dir)
            and (blob_dir / "trials.parquet").is_file()
            and all((data_root / manifests[split]).is_file() for split in manifests)
        )

    def build(
        self,
        recipe_dir: str | Path,
        source_dir: str | Path | None = None,
        num_workers: int | None = None,
        **_kwargs,
    ) -> None:
        """Decimate every trial of the task and write the blob and manifests.

        ``trials.parquet`` keeps the subject, session, phase, trial index,
        label and peak of each trial.

        Raises:
            FileNotFoundError: If a task file is missing.
            ValueError: If the files disagree on channels or sampling rate.
        """
        archives_root = resolve_archives_root(source_dir)
        missing = [
            self.source_relpath(subject, session)
            for subject in range(1, NUM_SUBJECTS + 1)
            for session in SESSIONS
            if not (archives_root / self.source_relpath(subject, session)).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} file(s) absent under {archives_root}, starting "
                f"with {missing[0]}. Run `prepare_source` or fix $OPENBMI."
            )

        trials, rows = [], []
        channel_names, sample_rate = None, None
        for subject in range(1, NUM_SUBJECTS + 1):
            for session in SESSIONS:
                mat_path = archives_root / self.source_relpath(subject, session)
                for phase in PHASES:
                    signal, labels, channels, rate = read_trials(
                        mat_path,
                        f"{self.struct_prefix}_{phase}",
                        self.cfg["decimate_factor"],
                    )
                    if channel_names is None:
                        channel_names, sample_rate = channels, rate
                    elif channels != channel_names or rate != sample_rate:
                        raise ValueError(
                            f"{mat_path} ({phase}) has other channels or "
                            "another rate than the first file"
                        )
                    for index, label in enumerate(labels):
                        trials.append(signal[index])
                        rows.append(
                            {
                                "id": make_utt_id(subject, session, phase, index),
                                "subject": subject,
                                "session": session,
                                "phase": phase,
                                "trial": index,
                                "label": label,
                            }
                        )
            logger.info("subject %d/%d read", subject, NUM_SUBJECTS)

        write_trials(
            resolve_data_root(Path(recipe_dir).resolve()),
            self.cfg["blob_subset"],
            trials,
            rows,
            sample_rate,
            channel_names,
            self.cfg["manifest_paths"],
            num_workers=num_workers,
        )


class OpenBMITaskDataset(OmniIODataset):
    """OpenBMI task dataset that returns ``{"eeg", "label"}`` samples.

    ``eeg`` is one trial of shape ``(time, channels)`` in microvolts, as
    float32; ``label`` is the class name. The trial is read from the task's
    omniio blob, where it is stored divided by its peak, and multiplied back
    by that peak. A task package subclasses it and sets ``config`` (its whole
    ``config.yaml``).

    The blob and manifests must already exist: this class never builds
    them, so that each process of a multi-GPU run does not repeat the data
    preparation. Run the `create_dataset` stage first.

    Args:
        split: One of ``train``, ``valid``, or ``test``.
        recipe_dir: Optional recipe root, used to find the output directory
            when ``$OPENBMI_OUTPUT`` is not set. Defaults to this recipe.
        query: DuckDB query over the output directory; defaults to the
            task's ``dataset.default_query``.

    Raises:
        ValueError: If ``split`` is unknown.
        FileNotFoundError: If the manifest for ``split`` does not exist.
    """

    config: dict = {}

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

        super().__init__(
            query=query or str(self.config["dataset"]["default_query"]),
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
