"""OpenBMI SSVEP task: which of four flickering targets is gazed at, 4 s."""

from egs3.openbmi.eegcls.dataset.task import OpenBMITaskBuilder, load_task_config

_CFG = load_task_config(__package__)["builder"]


class OpenBMISSVEPBuilder(OpenBMITaskBuilder):
    """Prepare the OpenBMI SSVEP task (see ``dataset/ssvep/config.yaml``).

    Examples:
        >>> OpenBMISSVEPBuilder().is_built(recipe_dir="/nonexistent")
        False
    """

    cfg = _CFG
    file_suffix = _CFG["file_suffix"]
