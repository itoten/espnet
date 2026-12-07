"""OpenBMI SSVEP dataset: trials selected by SQL from the ``ssvep`` blob."""

from egs3.openbmi.eegcls.dataset.task import OpenBMITaskDataset, load_task_config


class OpenBMISSVEPDataset(OpenBMITaskDataset):
    """OpenBMI SSVEP trials as ``{"eeg", "label"}`` samples.

    Examples:
        >>> dataset = OpenBMISSVEPDataset(split="valid")  # doctest: +SKIP
        >>> sorted(dataset[0].keys())  # doctest: +SKIP
        ['eeg', 'label']
    """

    config = load_task_config(__package__)
