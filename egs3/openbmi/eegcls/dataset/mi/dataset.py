"""OpenBMI MI dataset: trials selected by SQL from the ``mi`` blob."""

from egs3.openbmi.eegcls.dataset.task import OpenBMITaskDataset, load_task_config


class OpenBMIMIDataset(OpenBMITaskDataset):
    """OpenBMI MI trials as ``{"eeg", "label"}`` samples.

    Examples:
        >>> dataset = OpenBMIMIDataset(split="valid")  # doctest: +SKIP
        >>> sorted(dataset[0].keys())  # doctest: +SKIP
        ['eeg', 'label']
    """

    config = load_task_config(__package__)
