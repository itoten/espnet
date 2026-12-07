"""OpenBMI motor-imagery (MI) task: right or left hand imagery, 4 s."""

from egs3.openbmi.eegcls.dataset.task import OpenBMITaskBuilder, load_task_config

_CFG = load_task_config(__package__)["builder"]


class OpenBMIMIBuilder(OpenBMITaskBuilder):
    """Prepare the OpenBMI MI task (see ``dataset/mi/config.yaml``).

    Examples:
        >>> OpenBMIMIBuilder().is_built(recipe_dir="/nonexistent")
        False
    """

    cfg = _CFG
    file_suffix = _CFG["file_suffix"]
