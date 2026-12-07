"""OpenBMI event-related potential (ERP) task: P300 speller, 0.8 s per flash."""

from egs3.openbmi.eegcls.dataset.task import OpenBMITaskBuilder, load_task_config

_CFG = load_task_config(__package__)["builder"]


class OpenBMIERPBuilder(OpenBMITaskBuilder):
    """Prepare the OpenBMI ERP task (see ``dataset/erp/config.yaml``).

    Examples:
        >>> OpenBMIERPBuilder().is_built(recipe_dir="/nonexistent")
        False
    """

    cfg = _CFG
    file_suffix = _CFG["file_suffix"]
