"""OpenBMI datasets, one package per task (``dataset/mi``, ...).

Point ``data_src`` at a task package, e.g. ``egs3.openbmi.eegcls.dataset.mi``.
This package re-exports the motor-imagery task as its default.
"""

from egs3.openbmi.eegcls.dataset.mi import Dataset, DatasetBuilder

__all__ = ["Dataset", "DatasetBuilder"]
