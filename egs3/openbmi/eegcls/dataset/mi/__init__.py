"""OpenBMI motor-imagery (MI) task: right or left hand imagery, 4 s."""

from egs3.openbmi.eegcls.dataset.mi.builder import OpenBMIMIBuilder as DatasetBuilder
from egs3.openbmi.eegcls.dataset.mi.dataset import OpenBMIMIDataset as Dataset

__all__ = ["Dataset", "DatasetBuilder"]
