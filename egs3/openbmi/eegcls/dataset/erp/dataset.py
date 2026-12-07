"""OpenBMI ERP dataset: trials selected by SQL from the ``erp`` blob."""

from egs3.openbmi.eegcls.dataset.task import OpenBMITaskDataset, load_task_config


class OpenBMIERPDataset(OpenBMITaskDataset):
    """OpenBMI ERP trials as ``{"eeg", "label"}`` samples.

    Examples:
        >>> dataset = OpenBMIERPDataset(split="valid")  # doctest: +SKIP
        >>> sorted(dataset[0].keys())  # doctest: +SKIP
        ['eeg', 'label']
    """

    config = load_task_config(__package__)
