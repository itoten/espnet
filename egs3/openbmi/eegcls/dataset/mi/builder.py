"""OpenBMI motor-imagery (MI) task: 4-second trials of right or left hand imagery.

``prepare_source`` (from :class:`OpenBMISourceBuilder`) keeps the 108
``*_EEG_MI.mat`` files under ``$OPENBMI/ARCHIVES``; ``build`` decimates every
trial to 250 Hz and writes the 21,600 trials into the ``mi`` blob.
"""

from __future__ import annotations

import logging
from importlib import resources
from pathlib import Path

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
from espnet3.components.data.omniio_dataset import is_blob_dumped
from espnet3.utils.config_utils import load_config_with_defaults

logger = logging.getLogger(__name__)


def _load_builder_config() -> dict:
    """Return the ``builder`` section of this package's ``config.yaml``."""
    config_resource = resources.files(__package__).joinpath("config.yaml")
    with resources.as_file(config_resource) as config_path:
        return load_config_with_defaults(str(config_path), resolve=False)["builder"]


_CFG = _load_builder_config()


def source_relpath(subject: int, session: int) -> str:
    """Return the path of one MI file relative to ``ARCHIVES/``.

    Examples:
        >>> source_relpath(7, 1)
        'session1/s7/sess01_subj07_EEG_MI.mat'
    """
    return make_source_relpath(subject, session, _CFG["file_suffix"])


def make_utt_id(subject: int, session: int, phase: str, trial: int) -> str:
    """Return the id of one trial, e.g. ``s07_sess2_test_042``."""
    return f"s{subject:02d}_sess{session}_{phase}_{trial:03d}"


def read_trials(
    mat_path: Path, phase: str
) -> tuple[np.ndarray, list[str], list[str], int]:
    """Read one phase of one MI file as decimated trials with their labels.

    Args:
        mat_path: A motor-imagery `.mat` file of the corpus.
        phase: ``train`` or ``test``.

    Returns:
        tuple: Trials of shape ``(trials, time, channels)`` as float32, one
        label name per trial, the channel names, and the sampling rate after
        decimation.

    Raises:
        ValueError: If the file's rate is not a multiple of the decimation
            factor, or the channel count does not match the signal.
    """
    from scipy.io import loadmat
    from scipy.signal import decimate

    struct_name = f"EEG_MI_{phase}"
    struct = loadmat(str(mat_path), variable_names=[struct_name])[struct_name][0, 0]

    # `smt` is (time, trials, channels), already cut to 0-4 s after the cue.
    # `y_dec` is 1 or 2 per trial; `class` maps it to a name: [['1', 'right'], ...].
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
    factor = int(_CFG["decimate_factor"])
    if rate % factor:
        raise ValueError(f"{mat_path}: {rate} Hz is not divisible by {factor}")

    # Decimate along time, then put trials first: (trials, time, channels).
    signal = decimate(signal, factor, axis=0)
    trials = np.ascontiguousarray(signal.transpose(1, 0, 2), dtype=np.float32)
    return trials, labels, channels, rate // factor


class OpenBMIMIBuilder(OpenBMISourceBuilder):
    """Prepare the OpenBMI motor-imagery task.

    Examples:
        >>> OpenBMIMIBuilder().is_built(recipe_dir="/nonexistent")
        False
    """

    file_suffix = _CFG["file_suffix"]

    def is_built(self, recipe_dir: str | Path, **_kwargs) -> bool:
        """Return whether the blob, its trial table and every manifest exist."""
        data_root = resolve_data_root(Path(recipe_dir).resolve())
        blob_dir = resolve_blob_dir(data_root, _CFG["blob_subset"])
        manifests = _CFG["manifest_paths"]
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
        """Decimate every MI trial and write the blob and the split manifests.

        ``trials.parquet`` keeps the subject, session, phase, trial index,
        label and peak of each trial.

        Args:
            recipe_dir: Recipe directory.
            source_dir: Explicit corpus location, else ``$OPENBMI``.
            num_workers: ``Blob.append`` worker processes.

        Raises:
            FileNotFoundError: If an MI `.mat` file is missing.
            ValueError: If the files disagree on channels or sampling rate.
        """
        archives_root = resolve_archives_root(source_dir)
        missing = [
            source_relpath(subject, session)
            for subject in range(1, NUM_SUBJECTS + 1)
            for session in SESSIONS
            if not (archives_root / source_relpath(subject, session)).is_file()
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
                mat_path = archives_root / source_relpath(subject, session)
                for phase in PHASES:
                    signal, labels, channels, rate = read_trials(mat_path, phase)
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
            _CFG["blob_subset"],
            trials,
            rows,
            sample_rate,
            channel_names,
            _CFG["manifest_paths"],
            num_workers=num_workers,
        )
