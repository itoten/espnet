"""OpenBMI event-related potential (ERP) task: P300 speller, 0.8 s per flash."""

from egs3.openbmi.eegcls.dataset.erp.builder import OpenBMIERPBuilder as DatasetBuilder
from egs3.openbmi.eegcls.dataset.erp.dataset import OpenBMIERPDataset as Dataset

__all__ = ["Dataset", "DatasetBuilder"]
