"""OpenBMI SSVEP task: which of four flickering targets is gazed at, 4 s."""

from egs3.openbmi.eegcls.dataset.ssvep.builder import (
    OpenBMISSVEPBuilder as DatasetBuilder,
)
from egs3.openbmi.eegcls.dataset.ssvep.dataset import OpenBMISSVEPDataset as Dataset

__all__ = ["Dataset", "DatasetBuilder"]
